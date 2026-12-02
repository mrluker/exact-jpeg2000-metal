"""Tier-1 route study: time every Tier-1 kernel on every corpus file the GPU path decodes, fit the route table on one
half of the files and count misroutes on the other half.

python -I bench/route_study.py measure --out <times.json> [--sets a,b] [--runs 3]
python -I bench/route_study.py fit <times.json> --table <out table json> [--report <json>]

measure: per file (Tier-2 once), each route's Tier-1 kernel time (GPU timestamps; the median of --runs after a
warm-up), with the features the table uses: lossless or not, code-blocks, coding passes. The shared-memory kernel is
not timed above 5,000 code-blocks (it holds very few code-blocks at once and is far slower there).
fit: the files are split by a hash of their name (even: fit, odd: held out). Each file falls in a cell of
(lossless, log2 of the code-block count, log2 of the passes per code-block); per cell the route with the lowest
total time on the fitting files is chosen (an empty cell takes the nearest cell's choice). A misroute is a held-out
file whose chosen route takes more than 10% longer than its fastest route; reported with the worst ratio, the total
time of the chosen routes against the per-file best, and the same for the hand rule it replaces.
"""
import argparse
import hashlib
import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

ROUTES = ["shared", "wpb", "wpb8", "il"]
SHARED_MAX_CB = 5000


def features(rec):
    ncb, passes = rec["codeblocks"], rec["passes"]
    return (int(rec["lossless"]), int(math.log2(max(ncb, 1))), int(math.log2(max(passes / max(ncb, 1), 1) * 2)))


def measure(a):
    import numpy as np
    import corpus
    from exact_jpeg2000_metal import _host, _t1
    from exact_jpeg2000_metal._codestream import CodestreamError, Unsupported
    sets = [s for s in a.sets.split(",") if s]
    rows = []
    for setname, path in corpus.files(sets):
        data = open(path, "rb").read()
        try:
            prep = _host.prepare(data)
            t2 = _host.tier2(prep)
        except (Unsupported, CodestreamError, _host.GpuDeclined):
            continue
        rec = {"set": setname, "file": os.path.relpath(path, corpus.ROOT).replace(os.sep, "/"),
               "codeblocks": int(t2.ncb), "passes": int(t2.passes.sum()),
               "lossless": bool((prep.g.tc["transform"] == 1).all()), "ms": {}}
        if not t2.ncb:
            continue
        for r in ROUTES:
            if r == "shared" and t2.ncb > SHARED_MAX_CB:
                continue
            _, err, _ = _t1.decode(prep, t2, r)
            if err & ~_host.NONFATAL:
                break
            rec["ms"][r] = round(statistics.median(_t1.decode(prep, t2, r)[2] for _ in range(a.runs)), 3)
        else:
            rows.append(rec)
            print(f"{setname:14s} {rec['file'][-50:]:50s} {rec['codeblocks']:8d} cb " +
                  " ".join(f"{r} {v:8.2f}" for r, v in rec["ms"].items()), flush=True)
    with open(a.out, "w") as fh:
        json.dump({"runs": a.runs, "files": rows}, fh, indent=1)


def hand_rule(rec):
    if rec["codeblocks"] < 600:
        return "shared"
    return "il" if rec["lossless"] else "wpb8"


def evaluate(rows, choose):
    mis, worst, tot, best = 0, (1.0, None), 0.0, 0.0
    for rec in rows:
        ms = rec["ms"]
        r = choose(rec)
        if r not in ms:
            r = min(ms, key=ms.get)
        b = min(ms.values())
        ratio = ms[r] / b if b > 0 else 1.0
        mis += ratio > 1.10
        if ratio > worst[0]:
            worst = (ratio, rec["file"], r, min(ms, key=ms.get))
        tot += ms[r]
        best += b
    return {"files": len(rows), "misroutes": mis, "worst_ratio": round(worst[0], 3), "worst_file": worst[1],
            "worst_chosen": worst[2] if len(worst) > 2 else None, "worst_best": worst[3] if len(worst) > 3 else None,
            "chosen_ms": round(tot, 1), "best_ms": round(best, 1)}


def fit(a):
    rows = json.load(open(a.times))["files"]
    half = lambda r: int(hashlib.sha256(r["file"].encode()).hexdigest(), 16) % 2      # noqa: E731
    train = [r for r in rows if half(r) == 0]
    test = [r for r in rows if half(r) == 1]
    cells = {}
    for rec in train:
        c = cells.setdefault(features(rec), {})
        for r in ROUTES:
            # a route not timed (shared above its limit) counts as unusable in the cell
            c[r] = c.get(r, 0.0) + rec["ms"].get(r, float("inf"))
    table = {",".join(map(str, k)): min(v, key=v.get) for k, v in cells.items()}

    def choose(rec, table=table):
        k = features(rec)
        key = ",".join(map(str, k))
        if key in table:
            return table[key]
        near = min((tuple(map(int, t.split(","))) for t in table if int(t.split(",")[0]) == k[0]),
                   key=lambda t: abs(t[1] - k[1]) * 4 + abs(t[2] - k[2]), default=None)
        return table[",".join(map(str, near))] if near else "wpb8"
    rep = {"cells": len(table), "fit_files": len(train), "held_out": evaluate(test, choose),
           "held_out_hand_rule": evaluate(test, hand_rule), "fit_set": evaluate(train, choose)}
    with open(a.table, "w") as fh:
        json.dump({"features": "lossless, floor(log2(code-blocks)), floor(log2(2 * passes per code-block))",
                   "table": dict(sorted(table.items()))}, fh, indent=1)
    if a.report:
        with open(a.report, "w") as fh:
            json.dump(rep, fh, indent=1)
    print(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--out", required=True)
    m.add_argument("--sets", default="")
    m.add_argument("--runs", type=int, default=3)
    f = sub.add_parser("fit")
    f.add_argument("times")
    f.add_argument("--table", required=True)
    f.add_argument("--report")
    a = ap.parse_args()
    measure(a) if a.cmd == "measure" else fit(a)


if __name__ == "__main__":
    main()
