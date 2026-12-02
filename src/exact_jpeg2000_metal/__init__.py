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


_model = None
_gpu_min = None
# decode_batch counts each GPU estimate as this many times itself (1: as estimated; 1.5 and 2 were measured and
# lost more on the large lossless batches than they gained on series of small slices); EJ2KM_GPU_MARGIN overrides it
GPU_MARGIN = float(os.environ.get("EJ2KM_GPU_MARGIN", "1.0"))
# a file whose header-only estimate on one CPU thread is below this goes to the CPU without Tier-2 planning: a GPU
# decode takes a few milliseconds at the least, and planning (Tier-2) costs about 0.1 ms a file, which a series of
# small slices pays hundreds of times before any decode starts
PLAN_CPU_MS = 3.0


def _load_model():
    """decode_batch's time model (_batch_model.json, bench/batch_model.py) and, per kind (lossless or not), the
    smallest floor(log2(samples)) for which the crossover table ever chooses the GPU."""
    global _model, _gpu_min
    with _lock:
        if _model is None:
            with open(os.path.join(HERE, "_batch_model.json")) as fh:
                _model = json.load(fh)
            with open(os.path.join(HERE, "_crossover_table.json")) as fh:
                cells = [tuple(map(int, k.split(","))) for k, v in json.load(fh)["table"].items() if v == "gpu"]
            _gpu_min = {kind: min((c[1] for c in cells if c[0] == kind), default=99) for kind in (0, 1)}
    return _model, _gpu_min


def _est(coef, feats):
    return math.exp(sum(c * f for c, f in zip(coef, feats)))


def _plan(data, prefer):
    """One file of a batch: (gpu_ok, est_gpu_ms, est_cpu1_ms, prepared, why). gpu_ok: the GPU path may take it
    (Metal, not declined, the self-check for a lossy file, and, with prefer="auto", large enough that the crossover
    table chooses the GPU for some file of its size); otherwise it goes to OpenJPEG for `why`."""
    from . import _host, _metal, _selfcheck
    from ._codestream import CodestreamError, Unsupported
    model, gpu_min = _load_model()
    if prefer == "cpu" or not _metal.available():
        return False, 0.0, float(len(data)), None, "prefer='cpu'" if prefer == "cpu" else "no Metal device"
    try:
        prep = _host.prepare(data)
    except (Unsupported, CodestreamError) as e:
        return False, 0.0, float(len(data)), None, f"declined: {e}"
    lossless = int(bool((prep.g.tc["transform"] == 1).all()))
    L = lambda v: math.log(max(v, 1))                                     # noqa: E731
    cpu_h = _est(model["cpu1_header"], [1.0, L(prep.samples), lossless, L(len(data))])
    if prefer == "auto" and int(math.log2(max(prep.samples, 1))) < gpu_min[lossless]:
        return False, 0.0, cpu_h, None, "faster on the CPU (crossover table)"
    if prefer == "auto" and cpu_h < PLAN_CPU_MS:
        return False, 0.0, cpu_h, None, "a small file: faster on the CPU"
    if not lossless and not _selfcheck.run().get("ok"):
        return False, 0.0, cpu_h, None, "the float self-check failed"
    try:
        t2 = _host.tier2(prep)
    except _host.GpuDeclined as e:
        return False, 0.0, cpu_h, None, f"declined: {e}"
    passes, ncb = int(t2.passes.sum()), int(t2.ncb)
    f = [1.0, L(prep.samples), L(passes), L(ncb), lossless, L(len(data))]
    fl = model["gpu_floor"]
    gpu = max(_est(model["gpu"], f), fl["floor_ms"] + fl["us_per_byte"] * (int(t2.cb_bytes.max()) if ncb else 0) / 1e3)
    return True, gpu, _est(model["cpu1"], f), (prep, t2), ""


def decode_batch(datas, dtype: str = "narrow", prefer: str = "auto", cpu_workers: int | None = None) -> list:
    """Decode several files with the GPU and the CPU at once; returns one Image (or DecodeError) per file, in input
    order. Every sample equals OpenJPEG's whichever side decodes a file.

    Each file is planned from its header and Tier-2 (both on the CPU, fractions of a millisecond): may the GPU path
    take it, and roughly how long would it take on the GPU and on one CPU thread (_batch_model.json). Then, largest
    first, each file goes to whichever finishes it sooner: the GPU (one thread feeds it, file after file) or the
    least-loaded of cpu_workers OpenJPEG threads (default: the CPU count minus one). The CPU workers share their list
    (largest first); the GPU thread, once its list is done, helps with the CPU list from the smallest end. A file
    the GPU path declines after all is decoded by OpenJPEG on the GPU thread, once. The estimates only share the work
    out: the samples never depend on them. prefer="gpu": every file the GPU path may take goes to the GPU;
    prefer="cpu": OpenJPEG only."""
    import heapq
    from . import _decode, _host
    from ._codestream import Unsupported
    if prefer not in ("auto", "gpu", "cpu"):
        raise ValueError(f"prefer must be 'auto', 'gpu' or 'cpu', not {prefer!r}")
    datas = [bytes(d) for d in datas]
    n = len(datas)
    nw = max(1, (os.cpu_count() or 2) - 1) if cpu_workers is None else max(0, int(cpu_workers))
    plans = [_plan(d, prefer) for d in datas]
    # largest first (by the one-thread CPU estimate): to the GPU or to the least-loaded CPU worker
    gpu_list, cpu_list = [], []
    gpu_load = 0.0
    loads = [0.0] * max(nw, 1)
    heapq.heapify(loads)
    for i in sorted(range(n), key=lambda i: -plans[i][2]):
        ok, tg, tc, _, _ = plans[i]
        tg = tg * GPU_MARGIN
        # the GPU takes a file only when it decodes it faster than one CPU thread would: its feeding thread is a CPU
        # thread too, so a file it takes longer on is better left to a CPU worker
        if ok and (prefer == "gpu" or nw == 0 or (tg < tc and gpu_load + tg <= loads[0] + tc)):
            gpu_list.append(i)
            gpu_load += tg
        else:
            cpu_list.append(i)
            heapq.heapreplace(loads, loads[0] + tc)
    out = [None] * n
    lo, hi = [0], [len(cpu_list)]
    lk = threading.Lock()

    def take_cpu(largest):
        with lk:
            if lo[0] >= hi[0]:
                return None
            if largest:
                lo[0] += 1
                return cpu_list[lo[0] - 1]
            hi[0] -= 1
            return cpu_list[hi[0]]

    def cpu_one(i, why):
        try:
            out[i] = _cpu(datas[i], dtype, 1, why)
        except DecodeError as e:
            out[i] = e

    def cpu_worker():
        while (i := take_cpu(True)) is not None:
            cpu_one(i, plans[i][4] or "the CPU finishes it sooner in this batch")

    def gpu_worker():
        for i in gpu_list:
            try:
                img = _decode.decode(datas[i], dtype=dtype, _pre=plans[i][3])
                out[i] = Image(img.components, img.info, img.x0, img.y0, img.x1, img.y1, path="gpu",
                               route=img.route)
            except (Unsupported, _host.GpuDeclined) as e:
                cpu_one(i, f"declined: {e}")
        while (i := take_cpu(False)) is not None:
            cpu_one(i, plans[i][4] or "the CPU finishes it sooner in this batch")

    ts = [threading.Thread(target=cpu_worker) for _ in range(nw)]
    ts.append(threading.Thread(target=gpu_worker))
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
