"""The whole GPU decode of one file: host side (_host), Tier-1 (_t1), then the inverse wavelets and the finish
(shaders/dwt.metal), into NumPy arrays over shared memory.

decode(data) returns an Image, or raises Unsupported / CodestreamError / GpuDeclined with a reason; a caller that
needs OpenJPEG's result for every file falls back to _openjpeg.decode for those (the public API will do it).
The wavelet plan follows exact-gpu-jpeg2000's _dwt_plan in its simplest form for now: one thread per line, rows
then columns per level, every tile component with that level in one launch per wavelet and direction.
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field

import numpy as np

from . import _host, _metal, _t1
from ._host import GpuDeclined

HERE = os.path.dirname(os.path.abspath(__file__))
E_TINY = 1 << 14
_host.ERR_NAMES.setdefault(14, "a 9/7 or ICT value below 2^-90 in magnitude (Apple GPUs flush denormal results to "
                               "zero; OpenJPEG on the CPU keeps them)")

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


def t1_route(prep, t2) -> str:
    """A first rule from step 3's measurements (to be tuned on whole decodes): few code-blocks on the shared-memory
    kernel; otherwise lossless on the interleaved kernel and lossy on eight code-blocks per SIMD group."""
    if t2.ncb < 600:
        return "shared"
    lossless = bool((prep.g.tc["transform"] == 1).all())
    return "il" if lossless else "wpb8"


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


def decode(data: bytes, route: str | None = None, dtype: str = "narrow") -> Image:
    prep = _host.prepare(data)
    t2 = _host.tier2(prep)
    g = prep.g
    rt = route or t1_route(prep, t2)
    out, e1, ms1 = _t1.decode(prep, t2, rt)
    _raise_on(e1)
    err = _metal.Buffer(4)
    tmp = _metal.Buffer(4 * max(int(g.out_size), 1))
    cmd = _metal.Command()
    _idwt(cmd, prep, out, tmp, err)
    dst, layout = _finish(cmd, prep, out, err, dtype)
    ms2 = cmd.end()
    _raise_on(int(err.array(np.uint32, 1)[0]))
    C = prep.comp
    comps = [dst.array(dt, h * w, off).reshape(h, w) for off, dt, h, w in layout]
    info = [dict(dx=int(C["dx"][c]), dy=int(C["dy"][c]), x0=int(C["x0"][c]), y0=int(C["y0"][c]),
                 w=int(C["w"][c]), h=int(C["h"][c]), prec=int(C["prec"][c]), sgnd=int(C["sgnd"][c]))
            for c in range(len(layout))]
    x0, y0, x1, y1 = prep.image_box[0]
    return Image(comps, info, x0, y0, x1, y1, route=rt, gpu_ms={"t1": ms1, "dwt_finish": ms2})
