"""The public decode() on every corpus file: its samples must equal OpenJPEG's whichever side decodes it.

python -I bench/api_gate.py --lib <libopenjp2 2.5.4, -ffp-contract=off> --out <json> [--prefer auto|gpu] [--sets a,b]

Per file: exact_jpeg2000_metal.decode(data, prefer=...) (the GPU when the crossover table says so and its path
reproduces the file, else OpenJPEG through the same library), and OpenJPEG's own decode with --lib; both hashed with
refhash.py. "identical" (with the side that decoded it, and why the CPU did), "rejected" when both reject the file
(DecodeError and an OpenJPEG error), anything else a MISMATCH. Also compared with exact-gpu-jpeg2000's published
reference hash where it has one (--pc-survey).
"""
import argparse
import collections
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

import corpus  # noqa: E402
import refhash  # noqa: E402
import exact_jpeg2000_metal as ej  # noqa: E402
from exact_jpeg2000_metal import _openjpeg  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefer", default="auto", choices=["auto", "gpu"])
    ap.add_argument("--pc-survey")
    ap.add_argument("--sets", default="")
    a = ap.parse_args()
    _openjpeg.load(a.lib)
    pc = {f["file"]: f for f in json.load(open(a.pc_survey))["files"]} if a.pc_survey else {}
    sets = [s for s in a.sets.split(",") if s]
    res = {"prefer": a.prefer, "files": []}
    counts, paths, whys = collections.Counter(), collections.Counter(), collections.Counter()
    t0 = time.perf_counter()
    for setname, path in corpus.files(sets):
        data = open(path, "rb").read()
        rec = {"set": setname, "file": os.path.relpath(path, corpus.ROOT).replace(os.sep, "/")}
        try:
            ref_sha = refhash.ref_hash(_openjpeg.decode(data))
        except _openjpeg.OpenJPEGError:
            ref_sha = None
        try:
            img = ej.decode(data, prefer=a.prefer)
        except ej.DecodeError as e:
            rec.update(status="rejected" if ref_sha is None else "MISMATCH", reason=str(e)[:200])
        else:
            sha = refhash.image_hash((img.x0, img.y0, img.x1, img.y1), img.components, img.info)
            p = pc.get(rec["file"])
            if ref_sha is None or sha != ref_sha:
                rec.update(status="MISMATCH", reason="samples differ from OpenJPEG" if ref_sha else
                           "OpenJPEG rejects a file decode() returned")
            elif p is not None and p.get("ok") and p.get("sha256") != sha:
                rec.update(status="MISMATCH", reason="samples differ from exact-gpu-jpeg2000's published reference")
            else:
                rec.update(status="identical", path=img.path, why=img.why, route=img.route)
                paths[img.path] += 1
                whys[img.why.split(":")[0]] += 1 if img.path == "cpu" else 0
        counts[rec["status"]] += 1
        res["files"].append(rec)
    res.update(counts=dict(counts), paths=dict(paths), cpu_reasons={k: v for k, v in whys.items() if v},
               seconds=round(time.perf_counter() - t0, 1))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(dict(counts), "paths", dict(paths), "cpu reasons", res["cpu_reasons"], f"{res['seconds']} s")
    return 1 if counts["MISMATCH"] else 0


if __name__ == "__main__":
    sys.exit(main())
