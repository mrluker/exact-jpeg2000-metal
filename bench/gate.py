"""The end-to-end gate: every file of the corpus decoded on the GPU and compared with OpenJPEG, sample for sample.

python -I bench/gate.py --lib <libopenjp2 2.5.4, -ffp-contract=off> --out <json> [--pc-survey <survey.json>]
       [--route R] [--sets a,b] [--limit N]

Per file: this library's decode (_decode.decode; --route pins the Tier-1 kernel, else the rule picks it) or its
decline with the reason; OpenJPEG's decode with --lib; the identity hash of both (refhash.py: the image box, every
component's size, precision, signedness, subsampling and offset, then every sample as int32). A file is
"identical" when the hashes are equal, and with --pc-survey also equal to exact-gpu-jpeg2000's published reference
hash for that file. A declined file goes to OpenJPEG (counted apart, with its reason); a file whose header both
reject is "rejected".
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
from exact_jpeg2000_metal import _decode, _host, _openjpeg  # noqa: E402
from exact_jpeg2000_metal._codestream import CodestreamError, Unsupported  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pc-survey")
    ap.add_argument("--route")
    ap.add_argument("--sets", default="")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    _openjpeg.load(a.lib)
    pc = {f["file"]: f for f in json.load(open(a.pc_survey))["files"]} if a.pc_survey else {}
    sets = [s for s in a.sets.split(",") if s]
    res = {"route": a.route or "rule", "files": []}
    counts = collections.Counter()
    t_all = time.perf_counter()
    for n, (setname, path) in enumerate(corpus.files(sets)):
        if a.limit and n >= a.limit:
            break
        data = open(path, "rb").read()
        rec = {"set": setname, "file": os.path.relpath(path, corpus.ROOT).replace(os.sep, "/")}
        try:
            ref = _openjpeg.decode(data)
            ref_sha = refhash.ref_hash(ref)
        except Exception as e:                            # noqa: BLE001  (OpenJPEG rejects the file)
            ref_sha = None
            rec["opj_error"] = str(e)[:200]
        try:
            img = _decode.decode(data, route=a.route)
        except (Unsupported, GpuDeclinedT) as e:
            rec.update(status="declined", reason=f"{type(e).__name__}: {e}")
        except CodestreamError as e:
            rec.update(status="rejected" if ref_sha is None else "MISMATCH", reason=f"{type(e).__name__}: {e}")
        else:
            sha = refhash.gpu_hash(img)
            p = pc.get(rec["file"])
            if ref_sha is None:
                rec.update(status="MISMATCH", reason="OpenJPEG rejects a file this library decodes")
            elif sha != ref_sha:
                rec.update(status="MISMATCH", reason="samples differ from OpenJPEG")
            elif p is not None and p.get("ok") and p.get("sha256") != sha:
                rec.update(status="MISMATCH", reason="samples differ from exact-gpu-jpeg2000's published reference")
            else:
                rec.update(status="identical", route=img.route, gpu_ms={k: round(v, 3) for k, v in img.gpu_ms.items()})
            rec["sha256"] = sha
        counts[rec["status"]] += 1
        res["files"].append(rec)
        print(f"{rec['status']:9s} {setname:14s} {rec['file'][-60:]}" +
              (f"  ({rec.get('reason', '')[:110]})" if rec["status"] != "identical" else f"  {rec['route']}"),
              flush=True)
    res["counts"] = dict(counts)
    res["seconds"] = round(time.perf_counter() - t_all, 1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(dict(counts), f"{res['seconds']} s")
    return 1 if counts["MISMATCH"] else 0


GpuDeclinedT = _host.GpuDeclined

if __name__ == "__main__":
    sys.exit(main())
