"""Concurrency gate: several host threads decode different files on the GPU at the same time, every result checked
against OpenJPEG's samples.

python -I bench/concurrency_gate.py --lib <libopenjp2 2.5.4, -ffp-contract=off> --out <json> [--threads 4]
       [--rounds 3] <file> [<file> ...]

exact-gpu-jpeg2000's bench/concurrency_gate.py for this library: each round, each of --threads threads walks the file
list from a different starting point and decodes every file several ways at once with the others: _decode.decode
with the route rule, and with each Tier-1 kernel forced (wpb, whose code-blocks come from a queue; wpb8; il;
shared). Every result must equal OpenJPEG's samples (decoded once beforehand, single-threaded); a decline must be the
same decline every time. No public decode() or batch API yet, so those kinds are not run. Exit status 1 on any
difference or unexpected exception.
"""
import argparse
import json
import os
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from exact_jpeg2000_metal import _decode, _host, _openjpeg  # noqa: E402
from exact_jpeg2000_metal._codestream import CodestreamError, Unsupported  # noqa: E402

KINDS = [("rule", None), ("wpb_forced", "wpb"), ("wpb8_forced", "wpb8"), ("il_forced", "il"),
         ("shared_forced", "shared")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    _openjpeg.load(a.lib)
    datas = [open(f, "rb").read() for f in a.files]
    refs = [_openjpeg.decode(d).comps for d in datas]

    def same(comps, ref):
        if len(comps) != len(ref):
            return False, "component count"
        for c, r in zip(comps, ref):
            if c.shape != r.shape:
                return False, "shape"
            d = np.abs(c.astype(np.int64) - r.astype(np.int64))
            if d.size and d.max():
                return False, f"{int((d != 0).sum())} samples differ (max {int(d.max())})"
        return True, ""

    results, lock = [], threading.Lock()

    def record(kind, i, ok, why, path):
        with lock:
            results.append(dict(kind=kind, file=os.path.basename(a.files[i]), ok=ok, why=why, path=path))

    def work(w):
        n = len(datas)
        for k in range(n):
            i = (k + w * max(1, n // a.threads)) % n
            for kind, route in KINDS:
                try:
                    img = _decode.decode(datas[i], route=route, dtype="int32")
                except (Unsupported, CodestreamError, _host.GpuDeclined) as e:
                    record(kind, i, True, f"declined: {type(e).__name__}: {e}", "declined")
                    continue
                except Exception as e:                    # noqa: BLE001
                    record(kind, i, False, f"{type(e).__name__}: {e}", None)
                    continue
                ok, why = same(img.components, refs[i])
                record(kind, i, ok, why, "gpu")

    t0 = time.time()
    for _ in range(a.rounds):
        ts = [threading.Thread(target=work, args=(w,)) for w in range(a.threads)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    bad = [r for r in results if not r["ok"]]
    # a file must be declined every time or never, for each kind
    seen = {}
    for r in results:
        seen.setdefault((r["kind"], r["file"]), set()).add(r["path"])
    flaky = [k for k, v in seen.items() if len(v) > 1]
    out = dict(threads=a.threads, rounds=a.rounds, files=len(datas), decodes=len(results), failures=len(bad),
               inconsistent=len(flaky), seconds=round(time.time() - t0, 1),
               by_kind={k: sum(r["kind"] == k for r in results) for k, _ in KINDS},
               gpu_decodes=sum(r["path"] == "gpu" for r in results), failed=bad[:50],
               inconsistent_files=[list(k) for k in flaky[:50]],
               file_list=[os.path.basename(os.path.dirname(f)) + "/" + os.path.basename(f) for f in a.files])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"{out['decodes']} decodes ({out['gpu_decodes']} on the GPU) by {a.threads} threads x {a.rounds} rounds: "
          f"{len(bad)} different or failed, {len(flaky)} inconsistent")
    for r in bad[:10]:
        print("  FAIL", r)
    return 1 if bad or flaky else 0


if __name__ == "__main__":
    sys.exit(main())
