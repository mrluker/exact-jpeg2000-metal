"""The TLM overflow predicate (_alloc.openjpeg_overflow) against AddressSanitizer: regenerate the 1,500 files with a
TLM from bench/struct_fuzz.py's generator (make_case) and compare the predicate with OpenJPEG 2.5.4 built with
AddressSanitizer (tools/openjpeg/asan_driver.c), or with the labels recorded from that build (bench/tlm_overflow_
labels.json).

python -I bench/tlm_overflow_check.py --seeds <fuzz seeds dir> [--asan-driver BIN] [--write-labels] [--keep DIR]

Recipe: case i = 0, 1, 2, ...: rng = random.Random(777000 + i); the seed is rng.choice(multi-tile seeds) when
rng.random() < 0.6, else rng.choice(all seeds) (seeds: the codestreams in --seeds, sorted by name, then the package's
self-check codestreams); data = make_case(seed, rng); only files containing FF55 are kept, until 1,500. Fails on
any file the build overflows on that the predicate does not flag (a miss), or a label that differs from the run.
"""
import argparse
import base64
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "src"), HERE]
LABELS = os.path.join(HERE, "tlm_overflow_labels.json")


def cases(seed_dir, n=1500):
    import struct_fuzz as sf
    from exact_jpeg2000_metal import _selfcheck_data
    seeds = [open(os.path.join(seed_dir, f), "rb").read() for f in sorted(os.listdir(seed_dir))]
    seeds += [base64.b64decode(b) for _n, _c, _s, b in _selfcheck_data.CASES]
    seeds = [s for s in seeds if s[:4] == b"\xff\x4f\xff\x51"]
    multi = [s for s in seeds if len({p["isot"] for p in sf.split_cs(s)[1]}) > 1]
    out, i = [], 0
    while len(out) < n:
        rng = random.Random(777_000 + i)
        cs = rng.choice(multi if rng.random() < 0.6 else seeds)
        data, jp2, _ = sf.make_case(cs, rng)
        if b"\xff\x55" in data:
            out.append((i, jp2, data))
        i += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--asan-driver", help="tools/openjpeg/asan_driver.c built with AddressSanitizer")
    ap.add_argument("--write-labels", action="store_true", help="record the build's verdicts (needs --asan-driver)")
    ap.add_argument("--keep", default="", help="folder to write the 1,500 files to")
    ap.add_argument("--out", default="", help="write the counts as JSON here (validate.sh keeps it)")
    a = ap.parse_args()
    from exact_jpeg2000_metal import _alloc
    rows = []
    tmp = tempfile.mkdtemp(prefix="tlm_check_")
    for i, jp2, data in cases(a.seeds):
        row = {"i": i, "jp2": jp2, "sha256": hashlib.sha256(data).hexdigest(),
               "predicate": _alloc.openjpeg_overflow(data) is not None}
        if a.keep:
            os.makedirs(a.keep, exist_ok=True)
            open(os.path.join(a.keep, f"c{i}.{'jp2' if jp2 else 'j2k'}"), "wb").write(data)
        if a.asan_driver:
            path = os.path.join(tmp, "case")
            open(path, "wb").write(data)
            r = subprocess.run([a.asan_driver, path], capture_output=True, text=True)
            row["overflow"] = "ERROR: AddressSanitizer" in r.stderr
            row["decodes"] = "decode ok" in r.stdout
        rows.append(row)
    if a.write_labels:
        with open(LABELS, "w") as fh:
            json.dump({"recipe": "bench/tlm_overflow_check.py docstring", "cases": rows}, fh, indent=0)
    else:
        rec = {r["i"]: r for r in json.load(open(LABELS))["cases"]}
        for r in rows:
            old = rec.get(r["i"])
            if old is None or old["sha256"] != r["sha256"]:
                print(f"case {r['i']}: not the recorded file (the generator changed)")
                return 1
            r.setdefault("overflow", old["overflow"])
            r.setdefault("decodes", old["decodes"])
    miss = [r["i"] for r in rows if r["overflow"] and not r["predicate"]]
    over = [r for r in rows if r["predicate"] and not r["overflow"]]
    if a.out:
        with open(a.out, "w") as fh:
            json.dump({"files": len(rows), "overflow": sum(r["overflow"] for r in rows),
                       "flagged": sum(r["predicate"] for r in rows), "missed": len(miss),
                       "flagged_without_overflow": len(over), "flagged_and_decoded": sum(r["decodes"] for r in over)}, fh, indent=1)
    print(f"tlm overflow: {len(rows)} files with a TLM; overflow under AddressSanitizer {sum(r['overflow'] for r in rows)}, "
          f"flagged {sum(r['predicate'] for r in rows)}, missed {len(miss)}; flagged without an overflow "
          f"{len(over)}, of them OpenJPEG decodes {sum(r['decodes'] for r in over)}")
    return 1 if miss or any(r["decodes"] for r in over) else 0


if __name__ == "__main__":
    sys.exit(main())
