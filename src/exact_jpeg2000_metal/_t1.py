"""Tier-1 on the GPU (Metal): the per-code-block tables from the geometry and Tier-2, and the kernel launch.

The kernels are in shaders/t1.metal (the driver, a port of exact-gpu-jpeg2000's t1_decode) around shaders/t1_port.h
(the passes, generated from OpenJPEG 2.5.4's t1.c by tools/gen_t1_metal.py). Run-time compilation reads one source
string, so the header is put in place of its #include here.
"""
from __future__ import annotations

import os
import threading

import numpy as np

from . import _env, _metal, _native

HERE = os.path.dirname(os.path.abspath(__file__))
SHADERS = os.path.join(HERE, "shaders")

# SIMD groups of the one-code-block-per-group kernel (the CUDA library used 15 x 64 warps on 15 multiprocessors)
T1_WPB_SLOTS = _env.num("EJ2KM_T1_WPB_SLOTS", 10 * 64, int, 1, 1 << 16)
# lanes (code-blocks in flight) of the 32-per-group interleaved kernel; each has 28.7 KB of scratch
T1_IL_SLOTS = _env.num("EJ2KM_T1_IL_SLOTS", 10 * 1024, int, 32, 1 << 20)
ROUTES = {"wpb": ({"T1_CPW": 1}, "t1_decode_wpb"), "il": ({"T1_CPW": 32, "T1_LANES": 32}, "t1_decode_il"),
          "wpb8": ({"T1_CPW": 8}, "t1_decode_wpb8"),
          "shared32": ({"T1_CPW": 1, "T1_SMEM": 1}, "t1_decode_smem"),
          "shared16": ({"T1_CPW": 1, "T1_SMEM": 1, "T1_SMEM16": 1, "T1_DATA_T": "short"}, "t1_decode_smem16")}
# "shared": the 16-bit kernel when every code-block's magnitudes stay below 2^14 (numbps + ROI shift <= 13, the
# CUDA library's rule), else the 32-bit one. "shared16" alone is only for files that meet the rule.
# threadgroups of the shared-memory kernels (one SIMD group each; the queue hands out the code-blocks)
T1_SMEM_SLOTS = _env.num("EJ2KM_T1_SMEM_SLOTS", 10 * 64, int, 1, 1 << 16)
TG_MEMORY = 32768
T1_DATA_CAP = 4096
T1_FLAGS_CAP = 3080

_libs = {}
_lock = threading.Lock()


def source(defines: dict | None = None) -> str:
    with open(os.path.join(SHADERS, "t1.metal")) as fh:
        main = fh.read()
    with open(os.path.join(SHADERS, "t1_port.h")) as fh:
        port = fh.read()
    assert main.count('#include "t1_port.h"') == 1
    pre = "".join(f"#define {k} {v}\n" for k, v in (defines or {}).items())
    return pre + main.replace('#include "t1_port.h"', port)


def library(defines: dict | None = None) -> _metal.Library:
    key = tuple(sorted((defines or {}).items()))
    with _lock:
        lib = _libs.get(key)
        if lib is None:
            lib = _libs[key] = _metal.Library(source(defines))
        return lib


class Tables:
    """Per-code-block inputs that depend on the geometry only (kept with it, so a later file of the same layout
    reuses them)."""

    def __init__(self, prep):
        g = prep.g
        cbtc = g.cb["tc"]
        self.cb_w = np.ascontiguousarray(g.cb["x1"] - g.cb["x0"], dtype=np.int32)
        self.cb_h = np.ascontiguousarray(g.cb["y1"] - g.cb["y0"], dtype=np.int32)
        self.cb_band = np.ascontiguousarray(g.cb["bandno"], dtype=np.int32)
        self.cb_style = np.ascontiguousarray(g.tc["cblk_style"][cbtc], dtype=np.int32)
        self.cb_roi = np.ascontiguousarray(g.tc["roishift"][cbtc], dtype=np.int32)
        self.cb_rev = np.ascontiguousarray(g.tc["transform"][cbtc], dtype=np.int32)
        self.cb_halfstep = np.ascontiguousarray(prep.halfstep, dtype=np.float32)
        self.cb_out = np.ascontiguousarray(g.tc["offset"][cbtc] + g.cb["oy"] * g.tc["w"][cbtc] + g.cb["ox"],
                                           dtype=np.int64)
        self.cb_stride = np.ascontiguousarray(g.tc["w"][cbtc], dtype=np.int32)


def order(tab, t2):
    """Code-blocks longest first (passes, then bit-planes, width, height), as the CUDA library sorts them."""
    o = _native.t1_order(tab.cb_w, tab.cb_h, t2.numbps, t2.passes) if t2.ncb else np.zeros(0, np.int32)
    if o is None:
        keys = (tab.cb_h, tab.cb_w, t2.numbps.astype(np.int64), -t2.passes.astype(np.int64))
        o = np.lexsort(np.stack(keys)).astype(np.int32)
    return np.ascontiguousarray(o, dtype=np.int32)


def decode(prep, t2, route: str = "wpb", out: _metal.Buffer | None = None):
    """Run Tier-1 alone into a buffer of g.out_size int32; returns (buffer, error bits, GPU ms)."""
    if out is None:
        out = _metal.Buffer(4 * max(int(prep.g.out_size), 1))
    err = _metal.Buffer(4)
    cmd = _metal.Command()
    encode(cmd, prep, t2, route, out, err)
    ms = cmd.end()
    return out, int(err.array(np.uint32, 1)[0]), ms


def encode(cmd, prep, t2, route, out, err):
    """Encode Tier-1 into cmd: its output into out (g.out_size int32; Tier-1 writes every sample of every code-block,
    so out need not be zeroed), its error bits into err. The scratch arrays are this thread's pooled buffers (the
    kernel clears what it uses); the caller waits for cmd before this thread's next decode reuses them."""
    ncb = t2.ncb
    tab = Tables(prep)
    if route == "shared":
        narrow = bool(((t2.numbps.astype(np.int64) + tab.cb_roi) <= 13).all())
        route = "shared16" if narrow else "shared32"
    if route not in ROUTES:
        raise ValueError(f"unknown Tier-1 route {route!r}")
    defines, kname = ROUTES[route]
    k = library(defines).kernel(kname)
    if k.simd_width != 32:
        raise _metal.MetalError(f"SIMD width {k.simd_width}, the kernel assumes 32")
    smem_words = tg_bytes = 0
    if route in ("shared32", "shared16"):
        area = int((tab.cb_w.astype(np.int64) * tab.cb_h).max()) if ncb else 1
        fwords = int((((tab.cb_h.astype(np.int64) + 3) // 4 + 2) * (tab.cb_w.astype(np.int64) + 2)).max()) if ncb else 1
        smem_words = area if route == "shared32" else (area + 1) // 2
        tg_bytes = -(-4 * (smem_words + fwords) // 16) * 16
        if tg_bytes > TG_MEMORY:
            raise ValueError(f"code-blocks need {tg_bytes} bytes of threadgroup memory, more than {TG_MEMORY}")
        nslots = max(1, min(ncb, T1_SMEM_SLOTS))
        nthreads = nslots * 32
    elif route == "wpb":
        nslots = max(1, min(ncb, T1_WPB_SLOTS))      # SIMD groups
        nthreads = nslots * 32
    elif route == "wpb8":
        groups = max(1, min(ncb, T1_WPB_SLOTS * 8))  # groups of four lanes, eight per SIMD group
        nthreads = -(-groups * 4 // 32) * 32
        nslots = nthreads // 4
    else:
        nthreads = max(32, min(-(-ncb // 32) * 32, T1_IL_SLOTS // 32 * 32))
        nslots = nthreads                             # one code-block per lane
    seg0 = (np.arange(ncb, dtype=np.int64) * t2.segcap).astype(np.int32)
    B = _metal.Buffer.of
    bufs = [B(order(tab, t2)), B(tab.cb_w), B(tab.cb_h), B(tab.cb_band), B(t2.numbps), B(t2.numsegs), B(seg0),
            B(t2.seg_len), B(t2.seg_passes), B(t2.cb_dst.astype(np.int64)), B(t2.gathered), B(tab.cb_style),
            B(tab.cb_roi), B(tab.cb_rev), B(tab.cb_halfstep), B(tab.cb_out), B(tab.cb_stride), out,
            _metal.scratch("t1_data", nslots * T1_DATA_CAP * 4 if tg_bytes == 0 else 16),
            _metal.scratch("t1_flags", nslots * T1_FLAGS_CAP * 4 if tg_bytes == 0 else 16),
            err, _metal.Buffer(4)]
    if ncb:
        cmd.dispatch(k, bufs, (nthreads,), (32,), args=np.array([ncb, smem_words], np.int32).tobytes(),
                     tg_memory=tg_bytes)
    return route
