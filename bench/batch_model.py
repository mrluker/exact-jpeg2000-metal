"""Fit decode_batch's time model (src/exact_jpeg2000_metal/_batch_model.json): estimated whole-decode times, used
only to share a batch's files between the GPU and the CPU workers (the samples never depend on it).

python -I bench/batch_model.py <crossover times.json> <bench.json> <out json>

Least squares on logarithms: ln(ms) = c . [1, ln samples, ln passes, ln code-blocks, lossless, ln bytes]
- "gpu": the GPU decode, from bench/crossover_study.py's times (the corpus files the GPU path decodes);
- "cpu1": OpenJPEG on one thread, from bench/bench.py's 1-thread column (the benchmark files);
- "cpu1_header": the same from [1, ln samples, lossless, ln bytes] only, for files planned without Tier-2.
- "gpu_floor": a GPU decode cannot finish before its longest code-block (one lane decodes it, serially): the
  estimate is raised to at least floor_ms + us_per_byte * (the largest code-block's coded bytes) / 1000, with
  us_per_byte the 5th percentile of (GPU ms / largest code-block bytes) over the corpus, rounded down to a whole us,
  and floor_ms 0.5. (Without it, series of small 16-bit slices, with few code-blocks of many passes, were estimated
  at a third of their GPU time.)
Reported: the factor between estimate and measurement (median, 90th percentile, largest), and how many corpus files
the floor puts more than 1.2 times above their GPU time.
"""
import json
import sys

import numpy as np


def L(v):
    return float(np.log(max(v, 1)))


def full(r):
    return [1.0, L(r["samples"]), L(r["passes"]), L(r["codeblocks"]), float(r["lossless"]), L(r["bytes"])]


def header(r):
    return [1.0, L(r["samples"]), float(r["lossless"]), L(r["bytes"])]


def fit(rows, ys, feat):
    A = np.array([feat(r) for r in rows])
    y = np.maximum(np.array(ys, dtype=float), 0.05)
    coef, *_ = np.linalg.lstsq(A, np.log(y), rcond=None)
    pred = np.exp(A @ coef)
    f = np.maximum(pred / y, y / pred)
    return [round(float(c), 6) for c in coef], {"files": len(rows), "factor_median": round(float(np.median(f)), 3),
                                                "factor_p90": round(float(np.percentile(f, 90)), 3),
                                                "factor_max": round(float(f.max()), 3)}


def main():
    times = json.load(open(sys.argv[1]))["files"]
    bench = json.load(open(sys.argv[2]))["files"]
    by_file = {r["file"]: r for r in times}
    pairs = [(by_file[b["file"]], b["opj_1_ms"]) for b in bench if b["file"] in by_file]
    out = {"features": "[1, ln samples, ln passes, ln code-blocks, lossless, ln bytes]; cpu1_header: "
                       "[1, ln samples, lossless, ln bytes]", "fit": {}}
    out["gpu"], out["fit"]["gpu"] = fit(times, [r["gpu_ms"] for r in times], full)
    out["cpu1"], out["fit"]["cpu1"] = fit([p for p, _ in pairs], [v for _, v in pairs], full)
    out["cpu1_header"], out["fit"]["cpu1_header"] = fit([p for p, _ in pairs], [v for _, v in pairs], header)
    g = np.array([r["gpu_ms"] for r in times])
    mb = np.array([max(r["max_cb_bytes"], 1) for r in times])
    us = float(np.floor(np.percentile(1000.0 * g / mb, 5)))
    floor = 0.5 + us * mb / 1000.0
    out["gpu_floor"] = {"floor_ms": 0.5, "us_per_byte": us}
    out["fit"]["gpu_floor"] = {"us_per_byte": us, "files_over_1.2x": int((floor > 1.2 * g).sum()),
                               "worst_over": round(float(np.max(floor / g)), 3)}
    with open(sys.argv[3], "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out["fit"], indent=1))


if __name__ == "__main__":
    main()
