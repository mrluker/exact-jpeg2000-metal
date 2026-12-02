"""Tier-1 times from t1_gate.py runs, per benchmark set, beside OpenJPEG's own Tier-1 (tools/openjpeg/opj_stage).

python -I bench/t1_times.py <bench_files.tsv> <opj_stage 10-thread .jsonl> <opj_stage 1-thread .jsonl> NAME=<gate json> ...
The GPU times are single runs inside the gate (kernel only: from the command buffer's GPU timestamps), so they are a
first look, not a benchmark. Over the identical files of the benchmark set only.
"""
import collections
import json
import sys


def main():
    setof = dict(reversed(l.rstrip("\n").split("\t")) for l in open(sys.argv[1]) if l.strip())
    o10 = {json.loads(l)["file"]: json.loads(l)["ms"]["t1"] for l in open(sys.argv[2])}
    o1 = {json.loads(l)["file"]: json.loads(l)["ms"]["t1"] for l in open(sys.argv[3])}
    runs = []
    for spec in sys.argv[4:]:
        name, path = spec.split("=", 1)
        runs.append((name, {r["file"]: r for r in json.load(open(path))["files"]}))
    rows = collections.defaultdict(lambda: collections.Counter())
    for f, s in setof.items():
        rs = [d.get(f) for _, d in runs]
        if not all(r and r["status"] == "identical" for r in rs):
            continue
        c = rows[s]
        c["files"] += 1
        c["cb"] += rs[0]["codeblocks"]
        c["opj10"] += o10[f]
        c["opj1"] += o1[f]
        for (name, _), r in zip(runs, rs):
            c[name] += r["gpu_ms"]
    names = [n for n, _ in runs]
    print(f"{'set':18s}{'files':>6s}{'code-blocks':>12s}" + "".join(f"{n + ' ms':>11s}" for n in names) +
          f"{'OpenJPEG 10t':>14s}{'OpenJPEG 1t':>13s}")
    tot = collections.Counter()
    for s, c in sorted(rows.items()) + [("ALL", None)]:
        if c is None:
            c = tot
        else:
            tot.update(c)
        print(f"{s:18s}{c['files']:6d}{c['cb']:12d}" + "".join(f"{c[n]:11.1f}" for n in names) +
              f"{c['opj10']:14.1f}{c['opj1']:13.1f}")
    for n in names:
        print(f"{n}: {1000 * tot[n] / max(tot['cb'], 1):.2f} us per code-block over the benchmark set")


if __name__ == "__main__":
    main()
