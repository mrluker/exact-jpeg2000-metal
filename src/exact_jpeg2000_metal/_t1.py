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
ROUTES = {"wpb": ({"T1_CPW": 1}, "t1_decode_wpb"), "il": ({"T1_CPW": 32, "T1_LANES": 32}, "t1_decode_il")}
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
    """Run Tier-1 into a buffer of g.out_size int32 (zeroed); returns (buffer, error bits, GPU ms)."""
    g = prep.g
    ncb = t2.ncb
    tab = Tables(prep)
    if out is None:
        out = _metal.Buffer(4 * max(int(g.out_size), 1))
    if route not in ROUTES:
        raise ValueError(f"unknown Tier-1 route {route!r}")
    defines, kname = ROUTES[route]
    k = library(defines).kernel(kname)
    if k.simd_width != 32:
        raise _metal.MetalError(f"SIMD width {k.simd_width}, the kernel assumes 32")
    if route == "wpb":
        nslots = max(1, min(ncb, T1_WPB_SLOTS))      # SIMD groups
        nthreads = nslots * 32
    else:
        nthreads = max(32, min(-(-ncb // 32) * 32, T1_IL_SLOTS // 32 * 32))
        nslots = nthreads                             # one code-block per lane
    seg0 = (np.arange(ncb, dtype=np.int64) * t2.segcap).astype(np.int32)
    B = _metal.Buffer.of
    bufs = [B(order(tab, t2)), B(tab.cb_w), B(tab.cb_h), B(tab.cb_band), B(t2.numbps), B(t2.numsegs), B(seg0),
            B(t2.seg_len), B(t2.seg_passes), B(t2.cb_dst.astype(np.int64)), B(t2.gathered), B(tab.cb_style),
            B(tab.cb_roi), B(tab.cb_rev), B(tab.cb_halfstep), B(tab.cb_out), B(tab.cb_stride), out,
            _metal.Buffer(nslots * T1_DATA_CAP * 4), _metal.Buffer(nslots * T1_FLAGS_CAP * 4),
            _metal.Buffer(4), _metal.Buffer(4)]
    err = bufs[20]
    cmd = _metal.Command()
    if ncb:
        cmd.dispatch(k, bufs, (nthreads,), (32,), args=np.int32(ncb).tobytes())
    ms = cmd.end()
    return out, int(err.array(np.uint32, 1)[0]), ms
