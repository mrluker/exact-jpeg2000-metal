"""Compare a gate run here with exact-gpu-jpeg2000's published gate, file by file.

python -I bench/compare_pc_gate.py <gate json here> <exact-gpu-jpeg2000 gate json, e.g. gate_native.json> [<out json>]
Here "identical" must be "identical" there; "declined" and "rejected" (header rejected by this library and by
OpenJPEG) must be "declined" there with the same reason text. Exit status 1 on any other pairing.
"""
import collections
import json
import re
import sys


def reason(r):
    return re.sub(r"\d+ MB", "N MB", r.get("reason") or "")


def main():
    here = {r["file"]: r for r in json.load(open(sys.argv[1]))["files"]}
    pc = {r["file"]: r for r in json.load(open(sys.argv[2]))["files"]}
    pairs = collections.Counter()
    bad = 0
    for f in sorted(set(here) | set(pc)):
        a, b = here.get(f), pc.get(f)
        sa = a["status"] if a else "absent"
        sb = b["status"] if b else "absent"
        pairs[(sa, sb)] += 1
        ok = (sa == sb == "identical") or (sa in ("declined", "rejected") and sb == "declined"
                                           and reason(a) == reason(b))
        if not ok:
            bad += 1
            print(f"DIFFER {f}: here {sa} ({reason(a) if a else ''}) / PC {sb} ({reason(b) if b else ''})")
    for k, v in sorted(pairs.items()):
        print(f"here {k[0]:9s} PC {k[1]:9s} {v}")
    print(f"{sum(pairs.values()) - bad} files agree with the PC gate, {bad} differ")
    if len(sys.argv) > 3:
        with open(sys.argv[3], "w") as fh:
            json.dump({"files": sum(pairs.values()), "agree": sum(pairs.values()) - bad, "differ": bad,
                       "pairs": {f"{k[0]}/{k[1]}": v for k, v in sorted(pairs.items())}}, fh, indent=1)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
