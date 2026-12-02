"""Summarise tools/openjpeg/opj_stage output: per benchmark set, the total time and each stage's share.

python -I bench/stage_summary.py <bench_files.tsv> <opj_stage .jsonl> [...]
bench_files.tsv: one "set<TAB>path" line per file (paths relative to the data root, as in the .jsonl).
The stage times are medians taken one by one, so "other" (total minus the stages) is approximate.
"""
import collections
import json
import sys

STAGES = ["header", "t2", "t1", "dwt", "mct", "dc_shift", "other"]


def summary(setof, path):
    agg = collections.defaultdict(collections.Counter)
    errors = 0
    for line in open(path):
        r = json.loads(line)
        if "error" in r:
            errors += 1
            continue
        g = agg[setof[r["file"]]]
        g.update(r["ms"])
        g["n"] += 1
    total = collections.Counter()
    for g in agg.values():
        total.update(g)
    return agg, total, errors


def main():
    setof = {}
    for line in open(sys.argv[1]):
        if line.strip():
            s, p = line.rstrip("\n").split("\t")
            setof[p] = s
    for path in sys.argv[2:]:
        agg, total, errors = summary(setof, path)
        print(f"== {path}  ({errors} errors)")
        print(f"{'set':18s}{'files':>6s}{'total ms':>11s}  " + "".join(f"{s + ' %':>11s}" for s in STAGES))
        for name, g in sorted(agg.items()) + [("ALL", total)]:
            t = g["total"]
            print(f"{name:18s}{g['n']:6d}{t:11.1f}  " + "".join(f"{100 * g[s] / t:11.1f}" for s in STAGES))


if __name__ == "__main__":
    main()
