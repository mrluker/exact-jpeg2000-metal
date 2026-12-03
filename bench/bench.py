"""Whole-decode times, one image at a time: this library on the GPU against OpenJPEG on all cores and on one.

python -I bench/bench.py --lib <libopenjp2 2.5.4, -ffp-contract=off> --files <bench_files.tsv> --out <json>
       [--runs 7] [--threads 10]

bench_files.tsv: "set<TAB>path" per line, paths relative to $EJ2K_DATA (exact-gpu-jpeg2000's 117 benchmark files:
bench/results/20261202_step1/bench_files.tsv). Per file: every result is checked first; then each way is timed
warm: a warm-up of repeated calls for at least 0.2 s (so that no way is timed on cores still clocked down), then the
median of --runs wall-clock decodes (time.perf_counter around the call, from the file's bytes in memory to the
samples in memory). decode() and OpenJPEG on all cores are timed one after the other, which goes first alternating
from file to file ("order"); then OpenJPEG on 1 thread, the GPU path and ImageIO; the after-idle figures come last.
- "gpu": _decode.decode (route rule), samples in NumPy arrays over shared memory (no copy needed afterwards);
- "opj_N": OpenJPEG through ctypes (_openjpeg.decode) with N threads, and with 1 thread;
- "imageio": Apple ImageIO (bench/imageio_compare.py: CGImageSource, the image's own pixel bytes copied out), and
  how its samples compare with OpenJPEG's ("imageio_class", the classes of imageio_compare.py); --no-imageio skips it;
- "api": the public decode() (the crossover table picks the side), the same way, on every file (a file the GPU
  path declines goes to OpenJPEG), its samples checked first;
- "_idle": one decode after 1 s with nothing running (the median of 3 such), for decode(), OpenJPEG with N threads
  and the GPU path: what a program that decodes one file now and then sees (clocks drop when the machine is idle).
  Reported apart from the warm times, never mixed with them.
Every GPU result is checked against OpenJPEG's (refhash.py) before it is timed; a file the GPU path declines is
timed as OpenJPEG would decode it and marked "declined". Also recorded: megapixels, bytes per pixel, the route and the
GPU's own kernel times (command-buffer timestamps).
"""
import argparse
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

import corpus  # noqa: E402
import imageio_compare  # noqa: E402
import refhash  # noqa: E402
import exact_jpeg2000_metal as ej  # noqa: E402
from exact_jpeg2000_metal import _decode, _host, _openjpeg  # noqa: E402
from exact_jpeg2000_metal._codestream import CodestreamError, Unsupported  # noqa: E402

P = time.perf_counter


WARM_S = 0.2


def timed(fn, runs):
    # warm-up: repeated calls for at least WARM_S (at least one call: compiles, caches the layout, as a later call
    # would find it). One call is not enough after a sleep (idle() below): the cores are still clocked down, and
    # the next small decode would be timed slow; every column gets the same warm-up, so none follows a sleep cold.
    t0 = P()
    fn()
    while P() - t0 < WARM_S:
        fn()
    ts = []
    for _ in range(runs):
        t0 = P()
        r = fn()
        ts.append((P() - t0) * 1e3)
        del r
    return statistics.median(ts), ts


def idle(fn, n=3):
    ts = []
    for _ in range(n):
        time.sleep(1.0)
        t0 = P()
        fn()
        ts.append((P() - t0) * 1e3)
    return round(statistics.median(ts), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--files", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", type=int, default=7)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--no-imageio", action="store_true")
    a = ap.parse_args()
    _openjpeg.load(a.lib)
    rows = []
    for line in open(a.files):
        if not line.strip():
            continue
        setname, rel = line.rstrip("\n").split("\t")
        data = open(os.path.join(corpus.ROOT, rel), "rb").read()
        ref = _openjpeg.decode(data)
        px = (ref.x1 - ref.x0) * (ref.y1 - ref.y0)
        rec = {"set": setname, "file": rel, "bytes": len(data), "mp": round(px / 1e6, 6),
               "bpp": round(8 * len(data) / px, 4), "ncomp": len(ref.comps)}
        # checks first, so every timed block below follows another timed block, never a sleep
        gpu_ok = True
        try:
            img = _decode.decode(data)
            if refhash.gpu_hash(img) != refhash.ref_hash(ref):
                raise SystemExit(f"{rel}: GPU samples differ from OpenJPEG; not timing")
            rec.update(status="identical", route=img.route)
        except (Unsupported, CodestreamError, _host.GpuDeclined) as e:
            rec.update(status="declined", reason=str(e)[:200], gpu_ms=None)
            gpu_ok = False
        # the public decode(), on every file (a declined file goes to OpenJPEG): checked, then timed
        api = ej.decode(data)
        if refhash.image_hash((api.x0, api.y0, api.x1, api.y1), api.components, api.info) != refhash.ref_hash(ref):
            raise SystemExit(f"{rel}: decode() samples differ from OpenJPEG; not timing")
        rec["api_path"] = api.path
        io_ok = False
        if not a.no_imageio:
            d, pxs = imageio_compare.imageio_decode(data)
            rec["imageio_class"] = "imageio_failed" if pxs is None else imageio_compare.classify(ref, d, pxs)[0]
            io_ok = pxs is not None
        # warm timings: decode() and OpenJPEG on all cores side by side, which goes first alternating file by file
        opj_all = lambda: _openjpeg.decode(data, threads=a.threads)                  # noqa: E731
        api_fn = lambda: ej.decode(data)                                             # noqa: E731
        first = ("api", "opj_all") if len(rows) % 2 else ("opj_all", "api")
        rec["order"] = list(first)
        fns = {"api": api_fn, "opj_all": opj_all}
        for k in first:
            rec[f"{k}_ms"] = round(timed(fns[k], a.runs)[0], 3)
        rec["opj_threads"] = a.threads
        rec["opj_1_ms"] = round(timed(lambda: _openjpeg.decode(data, threads=1), a.runs)[0], 3)
        if gpu_ok:
            med, _ = timed(lambda: _decode.decode(data), a.runs)
            k = _decode.decode(data)
            rec.update(gpu_ms=round(med, 3), gpu_kernel_ms={x: round(v, 3) for x, v in k.gpu_ms.items()})
        if io_ok:
            rec["imageio_ms"] = round(timed(lambda: imageio_compare.imageio_decode(data), a.runs)[0], 3)
        # after 1 s idle, on purpose (a program that decodes a file now and then): last, in the same alternating order
        for k in first:
            rec[f"{k}_idle_ms"] = idle(fns[k])
        if gpu_ok:
            rec["gpu_idle_ms"] = idle(lambda: _decode.decode(data))
        rows.append(rec)
        print(f"{setname:16s} {rel[-38:]:38s} {rec['mp']:7.2f} MP {rec['bpp']:6.2f} bpp  "
              f"GPU {rec['gpu_ms'] if rec['gpu_ms'] is not None else float('nan'):9.1f}  "
              f"OpenJPEG {a.threads}t {rec['opj_all_ms']:9.1f}  1t {rec['opj_1_ms']:9.1f} ms  {rec.get('route', '')}",
              flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump({"runs": a.runs, "threads": a.threads, "files": rows}, fh, indent=1)


if __name__ == "__main__":
    main()
