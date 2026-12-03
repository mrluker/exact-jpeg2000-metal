"""CPU/GPU crossover study: for every corpus file the GPU path decodes, the whole-decode time on the GPU and with
OpenJPEG on all CPU threads; a table of which side to use, fitted on one half of the files and checked on the other.

python -I bench/crossover_study.py measure --lib <libopenjp2> --out <times.json> [--runs 3] [--threads 10]
python -I bench/crossover_study.py fit <times.json> --table <out table json> [--report <json>]

measure: per file, after a warm-up of each, the median of --runs back-to-back decodes (a stream: the GPU's clocks
up) by _decode.decode and by OpenJPEG with --threads threads, from the bytes in memory to the samples in memory;
and the features the table uses, from the header and Tier-2 only (what decode() knows before deciding): lossless or
not, samples, code-blocks, coding passes, bytes, and the largest code-block's coded bytes (bench/batch_model.py).
fit: files split by a hash of their name (as bench/route_study.py). Cells: see cell(). Per cell the side with the lower total time on the fitting files. A
"miss" is a held-out file whose chosen side takes more than 10% longer than the other; reported with the worst
ratio and the totals against always-GPU, always-CPU and the per-file best.
"""
import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)


def cell(f):
    """(lossless, floor(log2(samples)), floor(log2(4 * passes per 1,000 samples)), floor(log2(64 * code-blocks per
    1,000 samples)), floor(log2(64 * coded bytes per sample))). The code-block one is there because OpenJPEG on the
    CPU is slow when a file has very many code-blocks for its size (4 x 4 code-blocks, thousands of tiny tiles):
    without it the worst held-out file took 16.4 times as long as on the other side. The bytes one is there because
    the GPU's time for a photo of a given size hardly depends on its coded bytes while the CPU's grows with them:
    without it, lossless 6 to 7 MP photos at 3 to 7 bits per pixel went to the GPU at up to 1.6 times the CPU's
    time (bench/results/20261202_crossover2/fit.json: held-out misses 27 -> 14 and 11 -> 10, the halves swapped)."""
    s = max(f["samples"], 1)
    return (int(f["lossless"]), int(math.log2(s)), int(math.log2(max(4.0 * f["passes"] * 1000.0 / s, 1.0))),
            int(math.log2(max(64.0 * f["codeblocks"] * 1000.0 / s, 1.0))),
            int(math.log2(max(64.0 * f["bytes"] / s, 1.0))))


def nearest(table_keys, k):
    """The table cell nearest k among cells of the same kind (lossless or not): samples weigh 4, the rest 1."""
    near = [t for t in table_keys if t[0] == k[0]]
    if not near:
        return None
    return min(near, key=lambda t: 4 * abs(t[1] - k[1]) + sum(abs(a - b) for a, b in zip(t[2:], k[2:])))


def measure(a):
    import corpus
    from exact_jpeg2000_metal import _decode, _host, _openjpeg
    from exact_jpeg2000_metal._codestream import CodestreamError, Unsupported
    _openjpeg.load(a.lib)
    P = time.perf_counter

    def timed(fn):
        fn()
        ts = []
        for _ in range(a.runs):
            t0 = P()
            fn()
            ts.append((P() - t0) * 1e3)
        return round(statistics.median(ts), 3)
    rows = []
    for setname, path in corpus.files([]):
        data = open(path, "rb").read()
        try:
            prep = _host.prepare(data)
            t2 = _host.tier2(prep)
            _decode.decode(data)
            _openjpeg.decode(data)
        except (Unsupported, CodestreamError, _host.GpuDeclined, _openjpeg.OpenJPEGError):
            continue
        rec = {"set": setname, "file": os.path.relpath(path, corpus.ROOT).replace(os.sep, "/"),
               "lossless": bool((prep.g.tc["transform"] == 1).all()), "samples": int(prep.samples),
               "codeblocks": int(t2.ncb), "passes": int(t2.passes.sum()), "bytes": len(data),
               "max_cb_bytes": int(t2.cb_bytes.max()) if t2.ncb else 0}
        rec["gpu_ms"] = timed(lambda: _decode.decode(data))
        rec["cpu_ms"] = timed(lambda: _openjpeg.decode(data, threads=a.threads))
        rows.append(rec)
        print(f"{setname:14s} {rec['file'][-50:]:50s} {rec['samples']:11d} GPU {rec['gpu_ms']:9.2f} "
              f"CPU {rec['cpu_ms']:9.2f}", flush=True)
    with open(a.out, "w") as fh:
        json.dump({"runs": a.runs, "threads": a.threads, "files": rows}, fh, indent=1)


def evaluate(rows, choose):
    miss, worst, tot, best, gpu, cpu = 0, (1.0, None, None), 0.0, 0.0, 0.0, 0.0
    for r in rows:
        side = choose(r)
        t = r["gpu_ms"] if side == "gpu" else r["cpu_ms"]
        b = min(r["gpu_ms"], r["cpu_ms"])
        ratio = t / b if b > 0 else 1.0
        miss += ratio > 1.10
        if ratio > worst[0]:
            worst = (ratio, r["file"], side)
        tot, best, gpu, cpu = tot + t, best + b, gpu + r["gpu_ms"], cpu + r["cpu_ms"]
    return {"files": len(rows), "misses": miss, "worst_ratio": round(worst[0], 3), "worst_file": worst[1],
            "worst_chosen": worst[2], "chosen_ms": round(tot, 1), "best_ms": round(best, 1),
            "always_gpu_ms": round(gpu, 1), "always_cpu_ms": round(cpu, 1)}


def fit(a):
    d = json.load(open(a.times))
    rows = d["files"]
    half = lambda r: int(hashlib.sha256(r["file"].encode()).hexdigest(), 16) % 2      # noqa: E731
    train = [r for r in rows if half(r) == 0]
    test = [r for r in rows if half(r) == 1]
    cells = {}
    for r in train:
        c = cells.setdefault(cell(r), [0.0, 0.0])
        c[0] += r["gpu_ms"]
        c[1] += r["cpu_ms"]
    table = {",".join(map(str, k)): ("gpu" if v[0] < v[1] else "cpu") for k, v in cells.items()}

    keys = [tuple(map(int, t.split(","))) for t in table]

    def choose(r):
        k = cell(r)
        key = ",".join(map(str, k))
        if key in table:
            return table[key]
        n = nearest(keys, k)
        return table[",".join(map(str, n))] if n else "cpu"
    rep = {"fit_files": len(train), "cells": len(table), "threads": d["threads"],
           "held_out": evaluate(test, choose), "fit_set": evaluate(train, choose)}
    # the same fit on the other half, checked on the first: not shipped, a second held-out check
    cells2 = {}
    for r in test:
        c = cells2.setdefault(cell(r), [0.0, 0.0])
        c[0] += r["gpu_ms"]
        c[1] += r["cpu_ms"]
    table2 = {k: ("gpu" if v[0] < v[1] else "cpu") for k, v in cells2.items()}

    def choose2(r):
        k = cell(r)
        if k in table2:
            return table2[k]
        n = nearest(list(table2), k)
        return table2[n] if n else "cpu"
    rep["held_out_swapped"] = evaluate(train, choose2)
    with open(a.table, "w") as fh:
        json.dump({"features": "lossless, floor(log2(samples)), floor(log2(4 * passes per 1,000 samples)), "
                               "floor(log2(64 * code-blocks per 1,000 samples)), "
                               "floor(log2(64 * coded bytes per sample))",
                   "measured_with_cpu_threads": d["threads"], "table": dict(sorted(table.items()))}, fh, indent=1)
    if a.report:
        with open(a.report, "w") as fh:
            json.dump(rep, fh, indent=1)
    print(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--lib", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--runs", type=int, default=3)
    m.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    f = sub.add_parser("fit")
    f.add_argument("times")
    f.add_argument("--table", required=True)
    f.add_argument("--report")
    a = ap.parse_args()
    measure(a) if a.cmd == "measure" else fit(a)


if __name__ == "__main__":
    main()
