"""exact-jpeg2000-metal: JPEG 2000 decoding on Apple GPUs (Metal) with the samples of OpenJPEG 2.5.4 built without
floating-point contraction (-ffp-contract=off, or MSVC / x86-64 without FMA): every sample equals that OpenJPEG's.

decode(data) decodes one file on the GPU when that is faster and the GPU path reproduces the file, else with
OpenJPEG itself (libopenjp2, found as _openjpeg.load describes: $EJ2K_OPENJPEG, next to this package, or the system's
search path; for the same lossy samples it must be built without floating-point contraction). The result says
which side decoded it and why.
"""
from __future__ import annotations

import json
import math
import os
import struct
import threading
from dataclasses import dataclass, field

import numpy as np

__version__ = "0.1.0"
__all__ = ["decode", "decode_batch", "Image", "DecodeError", "self_check", "device_report"]

HERE = os.path.dirname(os.path.abspath(__file__))


class DecodeError(Exception):
    """The file is not decoded: OpenJPEG rejects it; or it would need more memory than the limit (the message names
    EJ2K_MAX_IMAGE_BYTES); or OpenJPEG 2.5.4 would write outside a buffer on it (a TLM listing fewer tile-parts than
    the file has; the message says "outside a buffer"; refused before OpenJPEG runs); or memory ran out while copying
    OpenJPEG's output (the message says so). An invalid argument (prefer, dtype) raises ValueError instead."""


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


def _crossover(lossless, samples, passes, codeblocks, nbytes):
    """'gpu' or 'cpu' from the crossover table (_crossover_table.json, fitted by bench/crossover_study.py on half of
    the corpus and checked on the other half), by (lossless, floor(log2(samples)), floor(log2(4 * passes per 1,000
    samples)), floor(log2(64 * code-blocks per 1,000 samples)), floor(log2(64 * coded bytes per sample))); a cell
    without data takes the nearest one (samples weigh 4, the rest 1)."""
    global _table
    with _lock:
        if _table is None:
            with open(os.path.join(HERE, "_crossover_table.json")) as fh:
                _table = {tuple(map(int, k.split(","))): v for k, v in json.load(fh)["table"].items()}
    s = max(samples, 1)
    k = (int(lossless), int(math.log2(s)), int(math.log2(max(4.0 * passes * 1000.0 / s, 1.0))),
         int(math.log2(max(64.0 * codeblocks * 1000.0 / s, 1.0))), int(math.log2(max(64.0 * nbytes / s, 1.0))))
    if k in _table:
        return _table[k]
    near = [t for t in _table if t[0] == k[0]]
    if not near:
        return "cpu"
    return _table[min(near, key=lambda t: 4 * abs(t[1] - k[1]) + sum(abs(a - b) for a, b in zip(t[2:], k[2:])))]


def _phys_mem():
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        return 16 << 30


# OpenJPEG 2.5.4 allocates the whole image (int32 per sample) before decoding it, whatever the file's size, and its
# code-block records, per-tile structures and wavelet buffers besides: a header of a hundred bytes can claim more than
# the Mac has, and macOS then ends the process. A file whose estimate (_alloc.estimate: the main allocations from the
# headers, not every allocation) is above this many bytes is refused with DecodeError instead, before OpenJPEG is
# called. The default is the Mac's physical memory (half the memory refused a fuzzed file OpenJPEG decodes in 8.4 GB
# on a 16 GB Mac: seed 289 case 8768, pinned by bench/fuzz_pins.py); EJ2K_MAX_IMAGE_BYTES overrides it.
# decode_batch holds the sum of the estimates of the files OpenJPEG decodes at once within the same limit (a file
# waits until it fits). The estimate counts our output copy and the input copies too, so a file is refused before
# OpenJPEG alone would run out.
MAX_IMAGE_BYTES = None


def _max_image_bytes():
    global MAX_IMAGE_BYTES
    if MAX_IMAGE_BYTES is None:
        from . import _env
        MAX_IMAGE_BYTES = _env.num("EJ2K_MAX_IMAGE_BYTES", _phys_mem(), int, 1)
    return MAX_IMAGE_BYTES


def _guard(data, dtype="narrow", out=True, threads=1):
    """_alloc.estimate for decoding data with OpenJPEG on `threads` threads (an Estimate: need, parts, wide), or
    None when the headers cannot be read here (OpenJPEG then decides). wide: the file's palette has a signed or
    direct-use channel, so every component comes out as int32, also under "narrow" (OpenJPEG gives such a channel
    values outside its stated type: a signed 8-bit entry 0xFF is 255; every component, because a cdef box can
    reorder them after the palette)."""
    from . import _alloc as g
    return g.estimate(data, dtype, threads=threads, out=out)


def _image_bytes(data, dtype=None, threads=1):
    """_guard's estimate in bytes, or None; with dtype None, without the output copy (OpenJPEG's own allocations)."""
    e = _guard(data, dtype or "narrow", out=dtype is not None, threads=threads)
    return None if e is None else e.need


def _unsafe(data):
    """None, or why OpenJPEG 2.5.4 would write outside a buffer on this file (_alloc.openjpeg_overflow): such a file
    is refused on every side (DecodeError), before OpenJPEG or the GPU path touches it, since OpenJPEG's own result
    is undefined there."""
    from . import _alloc
    return _alloc.openjpeg_overflow(data)


def _too_big(e):
    return DecodeError(f"the decode would need {e.need / 2**30:.1f} GiB in OpenJPEG ({e.describe()}), more than the "
                       f"limit of {_max_image_bytes() / 2**30:.1f} GiB (this Mac's physical memory; "
                       f"EJ2K_MAX_IMAGE_BYTES changes it): OpenJPEG would allocate it and macOS would end the process")


def _cpu(data, dtype, threads, why, guard=False):
    from . import _decode, _openjpeg
    _openjpeg.require_reference()
    threads = threads or (os.cpu_count() or 1)
    g = _guard(data, dtype, threads=threads) if guard is False else guard
    bad = g.overflow if g is not None else _unsafe(data)    # from the guard's own header walk when it read one
    if bad:
        raise DecodeError(bad)
    if g is not None and g.need > _max_image_bytes():
        raise _too_big(g)
    wide = g is not None and g.wide

    def dtypes(prec, sgnd):
        return _decode.comp_dtypes(prec, sgnd, "int32" if wide else dtype)
    try:
        ref = _openjpeg.decode(data, threads=threads, dtypes=dtypes)
    except _openjpeg.OpenJPEGError as e:
        raise DecodeError(str(e)) from None
    dts = dtypes([i["prec"] for i in ref.info], [i["sgnd"] for i in ref.info])
    comps = [c.astype(dt, copy=False) for c, dt in zip(ref.comps, dts)]
    info = [dict(dx=i["dx"], dy=i["dy"], x0=i["x0"], y0=i["y0"], w=int(c.shape[1]), h=int(c.shape[0]),
                 prec=i["prec"], sgnd=i["sgnd"]) for i, c in zip(ref.info, ref.comps)]
    return Image(comps, info, ref.x0, ref.y0, ref.x1, ref.y1, path="cpu", why=why, warnings=list(ref.warnings))


def decode(data: bytes, dtype: str = "narrow", prefer: str = "auto", threads: int | None = None) -> Image:
    """Decode one JPEG 2000 file (JP2 or codestream). Every sample equals OpenJPEG 2.5.4's (built without
    floating-point contraction), whichever side decodes it.

    prefer: "auto" (the GPU when the crossover table says it is faster), "gpu" (the GPU whenever its path
    reproduces the file), "cpu" (always OpenJPEG). dtype: "narrow" (uint8/int8 up to 8 bits, uint16/int16 up to 16,
    int32 above) or "int32". threads: OpenJPEG's threads when it decodes (default: every CPU).

    A file that is not decoded raises DecodeError. Any other prefer or dtype raises ValueError, before any work."""
    from . import _decode, _host, _metal, _selfcheck
    from ._codestream import CodestreamError, Unsupported
    if prefer not in ("auto", "gpu", "cpu"):
        raise ValueError(f"prefer must be 'auto', 'gpu' or 'cpu', not {prefer!r}")
    if dtype not in ("narrow", "int32"):
        raise ValueError(f"dtype must be 'narrow' or 'int32', not {dtype!r}")
    data = bytes(data)
    if prefer == "cpu":
        return _cpu(data, dtype, threads, "prefer='cpu'")
    if not _metal.available():
        return _cpu(data, dtype, threads, "no Metal device: " + _metal.why_unavailable())
    try:
        prep = _host.prepare(data)
        if prep.has_tlm and _unsafe(data):   # refused on every side (_cpu refuses it from the guard's walk)
            raise DecodeError(_unsafe(data))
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
    if prefer == "auto" and _crossover(lossless, prep.samples, int(t2.passes.sum()), int(t2.ncb), len(data)) == "cpu":
        return _cpu(data, dtype, threads, "faster on the CPU (crossover table)")
    try:
        img = _decode.decode(data, dtype=dtype, _pre=(prep, t2))
    except (Unsupported, _host.GpuDeclined) as e:
        return _cpu(data, dtype, threads, f"declined: {e}")
    except _metal.MetalError as e:          # a GPU failure (allocation, command buffer): OpenJPEG decodes the file
        return _cpu(data, dtype, threads, f"GPU error: {e}")
    return Image(img.components, img.info, img.x0, img.y0, img.x1, img.y1, path="gpu", route=img.route)


_model = None
_gpu_min = None
# decode_batch counts each GPU estimate as this many times itself (1: as estimated; 1.5 and 2 were measured and
# lost more on the large lossless batches than they gained on series of small slices); EJ2KM_GPU_MARGIN overrides it
from . import _env  # noqa: E402
GPU_MARGIN = _env.num("EJ2KM_GPU_MARGIN", 1.0, float, 0.01, 100.0)
# a file whose header-only estimate on one CPU thread is below this goes to the CPU without Tier-2 planning: a GPU
# decode takes a few milliseconds at the least, and planning (Tier-2) costs about 0.1 ms a file, which a series of
# small slices pays hundreds of times before any decode starts
PLAN_CPU_MS = 3.0
# decode_batch stops planning after this many files in a row (largest first) that are faster on the CPU
BATCH_STOP_AFTER = 16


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


def _plan_header(data, prefer):
    """A batch file's header pass: (prepared or None, est_cpu1_ms, why). prepared is None when the file goes to
    OpenJPEG for `why` without a Tier-2 plan (no Metal, prefer="cpu", declined, or, with prefer="auto", smaller
    than the crossover table's least GPU size or a small file)."""
    from . import _host, _metal, _selfcheck
    from ._codestream import CodestreamError, Unsupported
    model, gpu_min = _load_model()
    if prefer == "cpu" or not _metal.available():
        return None, float(len(data)), "prefer='cpu'" if prefer == "cpu" else "no Metal device"
    try:
        prep = _host.prepare(data)
    except (Unsupported, CodestreamError) as e:
        return None, float(len(data)), f"declined: {e}"
    lossless = int(bool((prep.g.tc["transform"] == 1).all()))
    L = lambda v: math.log(max(v, 1))                                     # noqa: E731
    cpu_h = _est(model["cpu1_header"], [1.0, L(prep.samples), lossless, L(len(data))])
    if prefer == "auto" and int(math.log2(max(prep.samples, 1))) < gpu_min[lossless]:
        return None, cpu_h, "faster on the CPU (crossover table)"
    if prefer == "auto" and cpu_h < PLAN_CPU_MS:
        return None, cpu_h, "a small file: faster on the CPU"
    if not lossless and not _selfcheck.run().get("ok"):
        return None, cpu_h, "the float self-check failed"
    return prep, cpu_h, ""


def _plan_tier2(data, prep):
    """A GPU candidate's Tier-2 plan: (gpu_ok, est_gpu_ms, est_cpu1_ms, (prep, t2), why)."""
    from . import _host
    from ._codestream import Unsupported
    model, _ = _load_model()
    try:
        t2 = _host.tier2(prep)
    except (Unsupported, _host.GpuDeclined) as e:
        return False, 0.0, 0.0, None, f"declined: {e}"
    lossless = int(bool((prep.g.tc["transform"] == 1).all()))
    L = lambda v: math.log(max(v, 1))                                     # noqa: E731
    passes, ncb = int(t2.passes.sum()), int(t2.ncb)
    f = [1.0, L(prep.samples), L(passes), L(ncb), lossless, L(len(data))]
    fl = model["gpu_floor"]
    gpu = max(_est(model["gpu"], f), fl["floor_ms"] + fl["us_per_byte"] * (int(t2.cb_bytes.max()) if ncb else 0) / 1e3)
    return True, gpu, _est(model["cpu1"], f), (prep, t2), ""


def decode_batch(datas, dtype: str = "narrow", prefer: str = "auto", cpu_workers: int | None = None) -> list:
    """Decode several files with the GPU and the CPU at once; returns one Image (or DecodeError) per file, in input
    order. Every sample equals OpenJPEG's whichever side decodes a file.

    A planner thread takes the files largest first (by coded size) and decides each at once, so cpu_workers
    OpenJPEG threads (default: the CPU count minus one) start within a fraction of a millisecond, largest first. A
    file the GPU path cannot take, or one smaller than the crossover table's least GPU size, goes to the CPU from
    its header; any other file is planned from its Tier-2, with its time estimated on the GPU and on one CPU thread
    (_batch_model.json), and goes to the GPU (one thread feeds it, file after file) when the GPU decodes it faster
    than one CPU thread and the GPU's queue stays within the least-loaded CPU worker's; otherwise to the CPU. After
    BATCH_STOP_AFTER files in a row that are faster on the CPU, the rest (all smaller) go to the CPU without a plan.
    The GPU thread, once its queue is empty and planning done, helps with the CPU queue from the smallest end. A
    file the GPU path declines after all is decoded by OpenJPEG on the GPU thread, once. The estimates only share
    the work out: the samples never depend on them. prefer="gpu": every file the GPU path may take goes to the GPU
    (no early stop); prefer="cpu": OpenJPEG only.

    Memory: the files OpenJPEG decodes at once stay within the memory limit together (EJ2K_MAX_IMAGE_BYTES, see
    _guard): a file whose estimate does not fit beside the ones in progress waits for them; a file above the limit
    on its own is refused with DecodeError, as decode() refuses it.

    Failures: a file OpenJPEG rejects comes back as its DecodeError. A GPU failure on a file (MetalError) or a failure
    while planning sends the file to OpenJPEG (a planning failure also warns, once per call). Anything else a worker
    raises (NotReference: the OpenJPEG library is not the reference; OSError: no libopenjp2) is raised by
    decode_batch once every thread has stopped; it never returns a list with a missing entry. Any other prefer or
    dtype raises ValueError, before any file is read."""
    import bisect
    import heapq
    from . import _decode, _host, _metal
    from ._codestream import Unsupported
    if prefer not in ("auto", "gpu", "cpu"):
        raise ValueError(f"prefer must be 'auto', 'gpu' or 'cpu', not {prefer!r}")
    if dtype not in ("narrow", "int32"):
        raise ValueError(f"dtype must be 'narrow' or 'int32', not {dtype!r}")
    datas = [bytes(d) for d in datas]
    fatal = []                      # what a thread raised that is not a file's own result (re-raised after join)
    n = len(datas)
    nw = max(1, (os.cpu_count() or 2) - 1) if cpu_workers is None else max(0, int(cpu_workers))
    order = sorted(range(n), key=lambda i: -len(datas[i]))        # largest first, by coded size (free to know)
    why = [""] * n
    out = [None] * n
    cv = threading.Condition()
    cpu_q = []                      # (coded bytes, index), ascending: workers pop the end, the GPU thread the front
    gpu_q = []
    state = {"planning": True}
    planning_failed = []
    limit = _max_image_bytes()
    mem = {"used": 0}               # the estimates of the files OpenJPEG decodes now (within limit together)
    mem_cv = threading.Condition()

    def cpu_one(i, reason):
        if fatal:                   # the library failed for an earlier file: it would fail again; stop early
            return
        try:
            g = _guard(datas[i], dtype, threads=1)                     # one OpenJPEG thread per file here
        except Exception as e:      # noqa: BLE001 - the estimate must never lose the batch (audit 8)
            out[i] = DecodeError(f"the file's headers could not be read for the memory limit ({type(e).__name__})")
            return
        hold = g.need if g is not None and g.need <= limit else 0      # above the limit: _cpu refuses it
        if hold:
            with mem_cv:
                while mem["used"] and mem["used"] + hold > limit:
                    mem_cv.wait()
                mem["used"] += hold
        try:
            out[i] = _cpu(datas[i], dtype, 1, reason, guard=g)
        except DecodeError as e:
            out[i] = e
        except BaseException as e:  # NotReference, OSError, ...: not this file's result; raised after join
            fatal.append(e)
        finally:
            if hold:
                with mem_cv:
                    mem["used"] -= hold
                    mem_cv.notify_all()

    def take_cpu(largest):
        with cv:
            while True:
                if cpu_q:
                    return (cpu_q.pop() if largest else cpu_q.pop(0))[1]
                if not state["planning"]:
                    return None
                cv.wait()

    placed = set()                  # files the planner has sent to a queue

    def to_cpu(i, w):
        placed.add(i)
        why[i] = w
        bisect.insort(cpu_q, (len(datas[i]), i))

    def planner():
        # largest first: each file is planned and released at once, so the CPU workers start within a fraction of a
        # millisecond. A candidate goes to the GPU when tg < tc and the GPU's load stays within the least-loaded CPU
        # worker's. After STOP_AFTER files in a row that are faster on the CPU (too small, or tg >= tc), the rest
        # (all smaller) go to the CPU without a plan: the GPU's advantage only grows with size.
        loads = [0.0] * max(nw, 1)
        gpu_load = 0.0
        run = 0
        k = 0
        try:
            for k, i in enumerate(order):
                if prefer == "auto" and run >= BATCH_STOP_AFTER:
                    with cv:
                        for j in order[k:]:
                            to_cpu(j, "faster on the CPU (smaller than the batch's last GPU candidates)")
                        cv.notify_all()
                    break
                prep, cpu_h, w = _plan_header(datas[i], prefer)
                if prep is None:
                    run += w.startswith("faster") or w.startswith("a small file")
                    with cv:
                        to_cpu(i, w)
                        heapq.heapreplace(loads, loads[0] + cpu_h)
                        cv.notify_all()
                    continue
                ok, tg, tc, pre, w = _plan_tier2(datas[i], prep)
                tg *= GPU_MARGIN
                with cv:
                    if ok and (prefer == "gpu" or nw == 0 or (tg < tc and gpu_load + tg <= loads[0] + tc)):
                        gpu_q.append((i, pre))
                        placed.add(i)
                        gpu_load += tg
                        run = 0
                    else:
                        run += ok and tg >= tc
                        to_cpu(i, w)
                        heapq.heapreplace(loads, loads[0] + (tc if ok else cpu_h))
                    cv.notify_all()
        except BaseException as e:  # a planning failure: this file and every one not yet planned go to OpenJPEG
            planning_failed.append(e)
            with cv:
                for j in order[k:]:
                    if j not in placed:
                        to_cpu(j, f"planning failed: {type(e).__name__}: {e}")
                cv.notify_all()
        finally:
            with cv:
                state["planning"] = False
                cv.notify_all()

    def cpu_worker():
        while (i := take_cpu(True)) is not None:
            cpu_one(i, why[i] or "the CPU finishes it sooner in this batch")

    def gpu_worker():
        while True:
            with cv:
                while not gpu_q and state["planning"]:
                    cv.wait()
                if not gpu_q:
                    break
                i, pre = gpu_q.pop(0)
            # a file OpenJPEG would decode out of bounds is refused on every side (_cpu refuses it from the guard's
            # header walk on the CPU workers; here only files with a TLM are checked, on this thread)
            bad = _unsafe(datas[i]) if pre[0].has_tlm else None
            if bad:
                out[i] = DecodeError(bad)
                continue
            try:
                img = _decode.decode(datas[i], dtype=dtype, _pre=pre)
                out[i] = Image(img.components, img.info, img.x0, img.y0, img.x1, img.y1, path="gpu",
                               route=img.route)
            except (Unsupported, _host.GpuDeclined) as e:
                cpu_one(i, f"declined: {e}")
            except _metal.MetalError as e:      # a GPU failure: OpenJPEG decodes the file
                cpu_one(i, f"GPU error: {e}")
            except BaseException as e:
                fatal.append(e)
        while (i := take_cpu(False)) is not None:
            cpu_one(i, why[i] or "the CPU finishes it sooner in this batch")

    ts = [threading.Thread(target=planner), threading.Thread(target=gpu_worker)]
    ts += [threading.Thread(target=cpu_worker) for _ in range(nw)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    if fatal:
        raise fatal[0]
    if planning_failed:
        import warnings
        e = planning_failed[0]
        warnings.warn(f"decode_batch: planning failed ({type(e).__name__}: {e}); the files not yet planned were "
                      f"decoded by OpenJPEG", RuntimeWarning, stacklevel=2)
    if any(o is None for o in out):         # cannot happen: every file is decoded, rejected or raised above
        raise RuntimeError("decode_batch: a file was left without a result")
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
        rep["openjpeg_reference"] = _openjpeg.reference_check()
        rep["openjpeg_path"] = _openjpeg.library_path()
    except OSError as e:
        rep["openjpeg"] = None
        rep["openjpeg_why"] = str(e)
    return rep
