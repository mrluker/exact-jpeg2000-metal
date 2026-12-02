"""exact-jpeg2000-metal: JPEG 2000 decoding on Apple GPUs (Metal) with the samples of OpenJPEG 2.5.4 built without
floating-point contraction (-ffp-contract=off, or MSVC / x86-64 without FMA): every sample equals that OpenJPEG's.

decode(data) decodes one file on the GPU when that is faster and the GPU path reproduces the file, else with
OpenJPEG itself (libopenjp2, found as _openjpeg.load describes: $EJ2K_OPENJPEG, next to this package, or the system's
search path; for the same lossy samples it must be built without floating-point contraction). The result says
which side decoded it and why. Work in progress: no release yet.
"""
from __future__ import annotations

import json
import math
import os
import threading
from dataclasses import dataclass, field

import numpy as np

__version__ = "0.0.1"
__all__ = ["decode", "decode_batch", "Image", "DecodeError", "self_check", "device_report"]

HERE = os.path.dirname(os.path.abspath(__file__))


class DecodeError(Exception):
    """The file is not one OpenJPEG decodes (it rejects it too)."""


@dataclass
class Image:
    components: list           # NumPy arrays (h, w), one per component
    info: list                 # per component: dx, dy, x0, y0, w, h, prec, sgnd
    x0: int
    y0: int
    x1: int
    y1: int
    path: str                  # "gpu" or "cpu" (OpenJPEG)
    why: str = ""              # why the CPU took it, when it did
    route: str = ""            # the Tier-1 kernel, for a GPU decode
    warnings: list = field(default_factory=list)


_table = None
_lock = threading.Lock()


def _crossover(lossless, samples, passes, codeblocks):
    """'gpu' or 'cpu' from the crossover table (_crossover_table.json, fitted by bench/crossover_study.py on half of
    the corpus and checked on the other half), by (lossless, floor(log2(samples)), floor(log2(4 * passes per 1,000
    samples)), floor(log2(64 * code-blocks per 1,000 samples))); a cell without data takes the nearest one (samples
    weigh 4, the rest 1)."""
    global _table
    with _lock:
        if _table is None:
            with open(os.path.join(HERE, "_crossover_table.json")) as fh:
                _table = {tuple(map(int, k.split(","))): v for k, v in json.load(fh)["table"].items()}
    s = max(samples, 1)
    k = (int(lossless), int(math.log2(s)), int(math.log2(max(4.0 * passes * 1000.0 / s, 1.0))),
         int(math.log2(max(64.0 * codeblocks * 1000.0 / s, 1.0))))
    if k in _table:
        return _table[k]
    near = [t for t in _table if t[0] == k[0]]
    if not near:
        return "cpu"
    return _table[min(near, key=lambda t: 4 * abs(t[1] - k[1]) + sum(abs(a - b) for a, b in zip(t[2:], k[2:])))]


def _cpu(data, dtype, threads, why):
    from . import _decode, _openjpeg
    try:
        ref = _openjpeg.decode(data, threads=threads or (os.cpu_count() or 1))
    except _openjpeg.OpenJPEGError as e:
        raise DecodeError(str(e)) from None
    dts = _decode.comp_dtypes([i["prec"] for i in ref.info], [i["sgnd"] for i in ref.info], dtype)
    comps = [c.astype(dt, copy=False) for c, dt in zip(ref.comps, dts)]
    info = [dict(dx=i["dx"], dy=i["dy"], x0=i["x0"], y0=i["y0"], w=int(c.shape[1]), h=int(c.shape[0]),
                 prec=i["prec"], sgnd=i["sgnd"]) for i, c in zip(ref.info, ref.comps)]
    return Image(comps, info, ref.x0, ref.y0, ref.x1, ref.y1, path="cpu", why=why, warnings=list(ref.warnings))


def decode(data: bytes, dtype: str = "narrow", prefer: str = "auto", threads: int | None = None) -> Image:
    """Decode one JPEG 2000 file (JP2 or codestream). Every sample equals OpenJPEG 2.5.4's (built without
    floating-point contraction), whichever side decodes it.

    prefer: "auto" (the GPU when the crossover table says it is faster), "gpu" (the GPU whenever its path
    reproduces the file), "cpu" (always OpenJPEG). dtype: "narrow" (uint8/int8 up to 8 bits, uint16/int16 up to 16,
    int32 above) or "int32". threads: OpenJPEG's threads when it decodes (default: every CPU)."""
    from . import _decode, _host, _metal, _selfcheck
    from ._codestream import CodestreamError, Unsupported
    if prefer not in ("auto", "gpu", "cpu"):
        raise ValueError(f"prefer must be 'auto', 'gpu' or 'cpu', not {prefer!r}")
    data = bytes(data)
    if prefer == "cpu":
        return _cpu(data, dtype, threads, "prefer='cpu'")
    if not _metal.available():
        return _cpu(data, dtype, threads, "no Metal device: " + _metal.why_unavailable())
    try:
        prep = _host.prepare(data)
        t2 = _host.tier2(prep)
    except (Unsupported, _host.GpuDeclined) as e:
        return _cpu(data, dtype, threads, f"declined: {e}")
    except CodestreamError as e:
        return _cpu(data, dtype, threads, f"declined (header): {e}")      # OpenJPEG rejects it too, or decodes it
    lossless = bool((prep.g.tc["transform"] == 1).all())
    if not lossless:
        sc = _selfcheck.run()
        if not sc.get("ok"):
            return _cpu(data, dtype, threads, "the float self-check failed on this GPU and macOS: lossy files go to "
                                              "OpenJPEG")
    if prefer == "auto" and _crossover(lossless, prep.samples, int(t2.passes.sum()), int(t2.ncb)) == "cpu":
        return _cpu(data, dtype, threads, "faster on the CPU (crossover table)")
    try:
        img = _decode.decode(data, dtype=dtype, _pre=(prep, t2))
    except (Unsupported, _host.GpuDeclined) as e:
        return _cpu(data, dtype, threads, f"declined: {e}")
    return Image(img.components, img.info, img.x0, img.y0, img.x1, img.y1, path="gpu", route=img.route)


def _plan(data, prefer):
    """(side, sort key, prepared) for one file of a batch: side "gpu" or "cpu" as decode() would choose it."""
    from . import _host, _metal, _selfcheck
    from ._codestream import CodestreamError, Unsupported
    if prefer == "cpu" or not _metal.available():
        return "cpu", 0, None, "prefer='cpu'" if prefer == "cpu" else "no Metal device"
    try:
        prep = _host.prepare(data)
        t2 = _host.tier2(prep)
    except (Unsupported, _host.GpuDeclined, CodestreamError) as e:
        return "cpu", 0, None, f"declined: {e}"
    lossless = bool((prep.g.tc["transform"] == 1).all())
    if not lossless and not _selfcheck.run().get("ok"):
        return "cpu", 0, None, "the float self-check failed"
    side = "gpu" if prefer == "gpu" else _crossover(lossless, prep.samples, int(t2.passes.sum()), int(t2.ncb))
    return side, int(t2.passes.sum()), (prep, t2), "" if side == "gpu" else "faster on the CPU (crossover table)"


def decode_batch(datas, dtype: str = "narrow", prefer: str = "auto", cpu_workers: int | None = None) -> list:
    """Decode several files with the GPU and the CPU at once; returns one Image (or DecodeError) per file, in order.
    Every sample equals OpenJPEG's whichever side decodes a file.

    The files the GPU would take (as decode() chooses) are ordered by their Tier-1 coding passes, most first, then
    the files for the CPU. One thread feeds the GPU from the front of that order; cpu_workers threads (default: the
    CPU count minus one) each run OpenJPEG on one thread from the back. They meet in the middle, so a GPU-friendly
    file goes to the CPU only when the CPU would otherwise sit idle, and the reverse. A file the GPU path declines
    after all goes to the CPU. prefer="cpu": OpenJPEG only (the same workers); prefer="gpu": every file the GPU path
    reproduces goes to the GPU queue."""
    from . import _decode, _host
    from ._codestream import Unsupported
    if prefer not in ("auto", "gpu", "cpu"):
        raise ValueError(f"prefer must be 'auto', 'gpu' or 'cpu', not {prefer!r}")
    datas = [bytes(d) for d in datas]
    n = len(datas)
    plans = [_plan(d, prefer) for d in datas]
    gpu_idx = sorted((i for i in range(n) if plans[i][0] == "gpu"), key=lambda i: -plans[i][1])
    cpu_idx = [i for i in range(n) if plans[i][0] != "gpu"]
    order = gpu_idx + cpu_idx                     # front: the GPU's; back: the CPU's
    out = [None] * n
    lo, hi = [0], [len(order)]                    # the next index from the front, one past the next from the back
    lk = threading.Lock()

    def take(front):
        with lk:
            if lo[0] >= hi[0]:
                return None
            if front:
                lo[0] += 1
                return order[lo[0] - 1]
            hi[0] -= 1
            return order[hi[0]]

    def cpu_one(i, why):
        try:
            out[i] = _cpu(datas[i], dtype, 1, why)
        except DecodeError as e:
            out[i] = e

    def gpu_worker():
        while True:
            i = take(True)
            if i is None:
                return
            side, _, pre, why = plans[i]
            if side != "gpu":                      # only CPU files left: decode them here too
                cpu_one(i, why)
                continue
            try:
                img = _decode.decode(datas[i], dtype=dtype, _pre=pre)
                out[i] = Image(img.components, img.info, img.x0, img.y0, img.x1, img.y1, path="gpu",
                               route=img.route)
            except (Unsupported, _host.GpuDeclined) as e:
                cpu_one(i, f"declined: {e}")

    def cpu_worker():
        while True:
            i = take(False)
            if i is None:
                return
            side, _, _, why = plans[i]
            cpu_one(i, why or "taken by a CPU worker (the GPU queue was busy)")

    nw = max(1, (os.cpu_count() or 2) - 1) if cpu_workers is None else max(0, int(cpu_workers))
    ts = [threading.Thread(target=cpu_worker) for _ in range(nw)]
    if prefer != "cpu":
        ts.append(threading.Thread(target=gpu_worker))
    elif not ts:
        ts.append(threading.Thread(target=cpu_worker))
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return out


def self_check(use_cache: bool = True) -> dict:
    """Does this GPU compute OpenJPEG's float expressions bit for bit? Cached per macOS build, GPU and Metal
    compiler; see _selfcheck.py."""
    from . import _selfcheck
    return _selfcheck.run(use_cache)


def device_report() -> dict:
    from . import _metal, _openjpeg, _selfcheck
    rep = {"metal": _metal.available()}
    if rep["metal"]:
        rep["device"] = _metal.device_info()
    else:
        rep["why"] = _metal.why_unavailable()
    rep["environment"] = _selfcheck.environment()
    try:
        _openjpeg.load()
        rep["openjpeg"] = _openjpeg.version()
        rep["openjpeg_path"] = _openjpeg.library_path()
    except OSError as e:
        rep["openjpeg"] = None
        rep["openjpeg_why"] = str(e)
    return rep
