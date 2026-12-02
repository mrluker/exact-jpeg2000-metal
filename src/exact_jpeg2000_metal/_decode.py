"""The whole GPU decode of one file: host side (_host), Tier-1 (_t1), then the inverse wavelets and the finish
(shaders/dwt.metal), into NumPy arrays over shared memory.

decode(data) returns an Image, or raises Unsupported / CodestreamError / GpuDeclined with a reason; a caller that
needs OpenJPEG's result for every file falls back to _openjpeg.decode for those (the public API will do it).
The wavelet plan follows exact-gpu-jpeg2000's _dwt_plan: per level, rows then columns, every tile component with
that level in one launch per wavelet and direction. EJ2KM_DWT=fast (default): rows of up to 8,192 samples in
threadgroup memory (one threadgroup per row), longer rows one thread each; 5/3 columns one thread each (adjacent
threads, adjacent columns); 9/7 columns in tiles of 32 x 64 with a halo, copied back. EJ2KM_DWT=lines: one thread
per line throughout (the first form; the same arithmetic).
"""
from __future__ import annotations

import math
import os
import threading
from dataclasses import dataclass, field

import numpy as np

from . import _host, _metal, _t1
from ._host import GpuDeclined

HERE = os.path.dirname(os.path.abspath(__file__))
E_TINY = 1 << 14              # _host.ERR_NAMES[14]
DWT_MODE = os.environ.get("EJ2KM_DWT", "fast")
ROW_TG_MAX = 8192             # samples of a row in 32 KB of threadgroup memory

_lib = None
_lock = threading.Lock()


def library():
    global _lib
    with _lock:
        if _lib is None:
            with open(os.path.join(HERE, "shaders", "dwt.metal")) as fh:
                _lib = _metal.Library(fh.read())
        return _lib


@dataclass
class Image:
    components: list           # NumPy arrays (h, w), one per component, OpenJPEG's sample values
    info: list                 # per component: dx, dy, x0, y0, w, h, prec, sgnd
    x0: int
    y0: int
    x1: int
    y1: int
    route: str = ""
    gpu_ms: dict = field(default_factory=dict)


def comp_dtypes(prec, sgnd, dtype="narrow"):
    """As exact-gpu-jpeg2000: uint8 / int8 up to 8 bits, uint16 / int16 up to 16, int32 above (or int32 for all)."""
    out = []
    for p, s in zip(prec, sgnd):
        p, s = int(p), bool(s)
        if dtype == "int32" or p > 16:
            out.append(np.dtype(np.int32))
        elif p > 8:
            out.append(np.dtype(np.int16 if s else np.uint16))
        else:
            out.append(np.dtype(np.int8 if s else np.uint8))
    return out


_route_table = None


def t1_route(prep, t2) -> str:
    """The Tier-1 kernel for this file, from the route table (_route_table.json, fitted by bench/route_study.py on
    half of the corpus and checked on the other half): per (lossless, floor(log2(code-blocks)), floor(log2(2 *
    passes per code-block))) the kernel with the lowest total time; a cell without data takes the nearest one."""
    global _route_table
    if _route_table is None:
        import json
        with open(os.path.join(HERE, "_route_table.json")) as fh:
            _route_table = {tuple(map(int, k.split(","))): v for k, v in json.load(fh)["table"].items()}
    ncb = max(int(t2.ncb), 1)
    lossless = int(bool((prep.g.tc["transform"] == 1).all()))
    k = (lossless, int(math.log2(ncb)), int(math.log2(max(float(t2.passes.sum()) / ncb, 1.0) * 2)))
    r = _route_table.get(k)
    if r is None:
        near = [t for t in _route_table if t[0] == k[0]]
        r = _route_table[min(near, key=lambda t: abs(t[1] - k[1]) * 4 + abs(t[2] - k[2]))] if near else "wpb8"
    if r == "shared" and t2.ncb > 5000:
        r = "wpb8"
    return r


def _i32(a):
    return _metal.Buffer.of(np.ascontiguousarray(a, dtype=np.int32))


def _i64(a):
    return _metal.Buffer.of(np.ascontiguousarray(a, dtype=np.int64))


def _jobs(sel, counts):
    """(tile component, index within it) for every line: sel[i] repeated counts[i] times."""
    job_tc = np.repeat(sel, counts)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]]) if len(counts) else np.zeros(0, np.int64)
    job_k = np.arange(int(counts.sum())) - np.repeat(starts, counts)
    return job_tc, job_k


def _idwt(cmd, prep, out, tmp, err):
    """Encode every inverse-DWT launch: per level, the rows then the columns of every tile component with that
    level (5/3 for reversible tile components, 9/7 for irreversible ones)."""
    g = prep.g
    ntc = len(g.tc["tile"])
    if not ntc:
        return
    lib = library()
    k53, k97 = lib.kernel("idwt53_lines"), lib.kernel("idwt97_lines")
    fast = DWT_MODE != "lines"
    numres = g.tc["numres"]
    is_float = g.tc["transform"] == 0
    rx0, ry0, rx1, ry1 = (g.res[k] for k in ("x0", "y0", "x1", "y1"))
    tc_res0 = prep.tc_res0
    d_off, d_stride = _i64(g.tc["offset"]), _i32(g.tc["w"])
    for r in range(1, int(numres.max())):
        sel0 = np.nonzero(numres > r)[0]
        if not len(sel0):
            continue
        cur, prv = tc_res0[sel0] + r, tc_res0[sel0] + r - 1
        rw, rh = (rx1[cur] - rx0[cur]).astype(np.int64), (ry1[cur] - ry0[cur]).astype(np.int64)
        live = (rw > 0) & (rh > 0)
        p = {k: np.zeros(ntc, np.int64) for k in ("rw", "rh", "hsn", "vsn", "hc", "vc")}
        p["rw"][sel0], p["rh"][sel0] = rw, rh
        p["hsn"][sel0], p["vsn"][sel0] = rx1[prv] - rx0[prv], ry1[prv] - ry0[prv]
        p["hc"][sel0], p["vc"][sel0] = rx0[cur] % 2, ry0[cur] % 2
        d = {k: _i32(v) for k, v in p.items()}
        for vertical in (0, 1):
            for flt, kern in ((False, k53), (True, k97)):
                m = live & (is_float[sel0] == flt)
                sel = sel0[m]
                if not len(sel):
                    continue
                if fast and not vertical:
                    small = rw[m] <= ROW_TG_MAX
                    if small.any():
                        job_tc, job_y = _jobs(sel[small], rh[m][small])
                        mrw = int(rw[m][small].max())
                        nthr = min(256, max(32, ((mrw // 2 + 31) // 32) * 32))
                        kt = lib.kernel("idwt97_rows_tg" if flt else "idwt53_rows_tg")
                        cmd.dispatch(kt, [out, _i32(job_tc), _i32(job_y), d_off, d_stride, d["rw"], d["hsn"],
                                          d["hc"], err], (len(job_tc),), (nthr,),
                                     args=np.int32(len(job_tc)).tobytes(), by_groups=True,
                                     tg_memory=-(-4 * mrw // 16) * 16)
                    sel = sel[~small]
                    m = m.copy()
                    m[m] = ~small
                    if not len(sel):
                        continue
                if fast and vertical and flt:
                    ncx, ncy = (rw[m] + 31) // 32, (rh[m] + 63) // 64
                    nt_ = ncx * ncy
                    job_tc, t_in = _jobs(sel, nt_)
                    rep_ncx = np.repeat(ncx, nt_)
                    jx, jy = 32 * (t_in % rep_ncx), 64 * (t_in // rep_ncx)
                    nj = len(job_tc)
                    bt, bx, by = _i32(job_tc), _i32(jx), _i32(jy)
                    cmd.dispatch(lib.kernel("idwt97_cols_tiled"),
                                 [out, tmp, bt, bx, by, d_off, d_stride, d["rw"], d["rh"], d["vsn"], d["vc"], err],
                                 (nj,), (32, 8), args=np.int32(nj).tobytes(), by_groups=True)
                    cmd.dispatch(lib.kernel("idwt97_cols_back"),
                                 [out, tmp, bt, bx, by, d_off, d_stride, d["rw"], d["rh"]],
                                 (nj,), (32, 8), by_groups=True)
                    continue
                job_tc, job_k = _jobs(sel, (rw if vertical else rh)[m])
                nj = len(job_tc)
                if not nj:
                    continue
                length, sn, cas = (d["rh"], d["vsn"], d["vc"]) if vertical else (d["rw"], d["hsn"], d["hc"])
                cmd.dispatch(kern, [out, tmp, _i32(job_tc), _i32(job_k), d_off, d_stride, length, sn, cas, err],
                             (nj,), (64,), args=np.array([nj, vertical], np.int32).tobytes())


def _finish(cmd, prep, out, err, dtype):
    """Encode the finish; returns (output buffer, per component (byte offset, dtype, h, w))."""
    g = prep.g
    C = prep.comp
    ntc = len(g.tc["tile"])
    nc = len(C["x0"])
    dts = comp_dtypes(C["prec"], C["sgnd"], dtype)
    sizes = [int(C["h"][c]) * int(C["w"][c]) * dts[c].itemsize for c in range(nc)]
    offs = np.concatenate([[0], np.cumsum([-(-s // 16) * 16 for s in sizes])]).astype(np.int64)
    dst = _metal.Buffer(max(int(offs[-1]), 16))
    if ntc:
        off = g.tc["offset"].astype(np.int64)
        size = np.diff(np.append(off, np.int64(g.out_size)))
        mct = prep.tile_mct[g.tc["tile"]].astype(bool)
        cidx = g.tc["cidx"]
        work = ~(mct & ((cidx == 1) | (cidx == 2))) & (size > 0)
        tcs = np.nonzero(work)[0]
        sz = size[tcs]
        total = int(sz.sum())
        if total:
            r0 = np.concatenate([[0], np.cumsum(sz)[:-1]]).astype(np.int64)
            k = library().kernel("finish")
            bufs = [out, _i64(r0), _i32(tcs), _i64(off), _i32(g.tc["w"]), _i32(g.tc["x0"]), _i32(g.tc["y0"]),
                    _i32(g.tc["comp"]), _i32(mct), _i32(g.tc["transform"] == 0), _i32(cidx), _i32(C["dc"]),
                    _i32(C["vmin"]), _i32(C["vmax"]), dst, _i64(offs[:-1] if nc else np.zeros(1)),
                    _i32(C["x0"]), _i32(C["y0"]), _i32(C["w"]), _i32([dt.itemsize for dt in dts]), err]
            cmd.dispatch(k, bufs, (total,), (256,),
                         args=np.array([total], np.int64).tobytes() + np.array([len(tcs), 0], np.int32).tobytes())
    return dst, [(int(offs[c]), dts[c], int(C["h"][c]), int(C["w"][c])) for c in range(nc)]


def _raise_on(err):
    if err & ~_host.NONFATAL:
        names = [_host.ERR_NAMES[b] for b in range(32)
                 if err & (1 << b) and b in _host.ERR_NAMES and (1 << b) != _host.NONFATAL]
        raise GpuDeclined("; ".join(names))


def decode(data: bytes, route: str | None = None, dtype: str = "narrow", stage_times: bool = False,
           _before_t1=None, _after_t1=None, _pre=None) -> Image:
    """One file on the GPU. All GPU work is one command buffer (stage_times: one per stage, to time them apart), and
    this call waits for it, so this thread's pooled buffers (Tier-1 scratch and output, the wavelet's second buffer)
    are free again when it returns; decodes on other threads use their own pools. The components are views of a
    buffer of their own (never pooled). _before_t1(prep, t2) and _after_t1(prep, out_buffer): test hooks only
    (tests/test_tiny.py); _after_t1 implies stage_times."""
    prep, t2 = _pre if _pre is not None else (None, None)      # _pre: (prep, t2) already made by the caller
    if prep is None:
        prep = _host.prepare(data)
        t2 = _host.tier2(prep)
    g = prep.g
    rt = route or t1_route(prep, t2)
    if _before_t1 is not None:
        _before_t1(prep, t2)
    split = stage_times or _after_t1 is not None
    nbytes = 4 * max(int(g.out_size), 1)
    out = _metal.scratch("out", nbytes)
    tmp = _metal.scratch("tmp", nbytes)
    err = _metal.Buffer(4)
    ms = {}
    cmd = _metal.Command()
    used = _t1.encode(cmd, prep, t2, rt, out, err)
    if split:
        ms["t1"] = cmd.end()
        _raise_on(int(err.array(np.uint32, 1)[0]))
        if _after_t1 is not None:
            _after_t1(prep, out)
        cmd = _metal.Command()
    _idwt(cmd, prep, out, tmp, err)
    if split:
        ms["dwt"] = cmd.end()
        cmd = _metal.Command()
    dst, layout = _finish(cmd, prep, out, err, dtype)
    ms["finish" if split else "all"] = cmd.end()
    _raise_on(int(err.array(np.uint32, 1)[0]))
    C = prep.comp
    comps = [dst.array(dt, h * w, off).reshape(h, w) for off, dt, h, w in layout]
    info = [dict(dx=int(C["dx"][c]), dy=int(C["dy"][c]), x0=int(C["x0"][c]), y0=int(C["y0"][c]),
                 w=int(C["w"][c]), h=int(C["h"][c]), prec=int(C["prec"][c]), sgnd=int(C["sgnd"][c]))
            for c in range(len(layout))]
    x0, y0, x1, y1 = prep.image_box[0]
    return Image(comps, info, x0, y0, x1, y1, route=used, gpu_ms=ms)
