"""The memory limit's header read against OpenJPEG's decode time, per benchmark file: the read (__init__._guard, the
estimate decode() makes before every CPU-route decode, at OpenJPEG's 10 threads) as a share of OpenJPEG's decode time
on all cores from the timed run's bench.json. Each read is the fastest of 7. Must be under 1 % on every CPU-routed
benchmark file (the route that pays it).

python -I bench/header_cost.py --bench <bench.json of the timed run> --out <json> [--data DIR]
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import exact_jpeg2000_metal as ej  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=os.environ.get("EJ2K_DATA") or os.path.join(HERE, "..", "data"))
    a = ap.parse_args()
    rows = []
    for f in json.load(open(a.bench))["files"]:
        data = open(os.path.join(a.data, f["file"]), "rb").read()
        ts = []
        for _ in range(7):
            t = time.perf_counter()
            ej._guard(data, "narrow", threads=10)
            ts.append(time.perf_counter() - t)
        ms = min(ts) * 1e3
        rows.append({"file": f["file"], "route": f["api_path"], "read_ms": round(ms, 4), "opj_all_ms": f["opj_all_ms"],
                     "share": ms / f["opj_all_ms"]})
    cpu = [r["share"] for r in rows if r["route"] == "cpu"]
    git = lambda *c: subprocess.run(["git", "-C", os.path.join(HERE, ".."), *c], capture_output=True,  # noqa: E731
                                    text=True).stdout.strip()
    res = {"commit": git("rev-parse", "HEAD"), "tree_clean": git("status", "--porcelain", "--", "src") == "",
           "bench": os.path.relpath(os.path.abspath(a.bench), os.path.join(HERE, "..")), "files": len(rows), "cpu_routed": len(cpu), "median_share_cpu": statistics.median(cpu), "worst_share_cpu": max(cpu),
           "median_share_all": statistics.median(r["share"] for r in rows), "worst_share_all": max(r["share"] for r in rows),
           "slowest_read_ms": max(r["read_ms"] for r in rows), "over_1_percent_cpu": sum(1 for s in cpu if s > 0.01),
           "rows": rows}
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"header read: {res['cpu_routed']} CPU-routed benchmark files, median {100 * res['median_share_cpu']:.3f} %, worst "
          f"{100 * res['worst_share_cpu']:.3f} % of OpenJPEG's time; over 1 %: {res['over_1_percent_cpu']}; slowest read "
          f"{res['slowest_read_ms']:.3f} ms")
    return 1 if res["over_1_percent_cpu"] else 0


if __name__ == "__main__":
    sys.exit(main())
