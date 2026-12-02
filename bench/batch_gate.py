"""decode_batch on every corpus file: in several batch sizes and orders, and two batches at once on two threads; every
result must equal OpenJPEG's, in input order.

python -I bench/batch_gate.py --lib <libopenjp2 2.5.4, -ffp-contract=off> --out <json> [--sets a,b]

The corpus (1,148 files) is decoded once by OpenJPEG for the reference hashes (refhash.py; a file it rejects must
come back as DecodeError). Then decode_batch(prefer="auto") on:
- batches of 1, 7 and 64 files, in corpus order, in reverse order and in a seeded shuffle;
- the whole corpus as one batch;
- two threads at once, each running the batches of 16 of one half of the shuffled corpus.
Each result is checked at its input position. Run it with EJ2KM_POISON=1 as validate.sh does. Exit status 1 on any
difference, any missing or extra result, or an exception that is not DecodeError for a file OpenJPEG rejects.
"""
import argparse
import collections
import json
import os
import random
import sys
import threading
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
    ap.add_argument("--sets", default="")
    a = ap.parse_args()
    _openjpeg.load(a.lib)
    sets = [s for s in a.sets.split(",") if s]
    files = [p for _, p in corpus.files(sets)]
    datas = [open(p, "rb").read() for p in files]
    refs = []
    for d in datas:
        try:
            refs.append(refhash.ref_hash(_openjpeg.decode(d)))
        except _openjpeg.OpenJPEGError:
            refs.append(None)
    n = len(datas)
    bad, counts = [], collections.Counter()
    lock = threading.Lock()

    def check(idx, outs, how):
        if len(outs) != len(idx):
            with lock:
                bad.append((how, f"{len(outs)} results for {len(idx)} files"))
            return
        for i, img in zip(idx, outs):
            ref = refs[i]
            if isinstance(img, ej.DecodeError):
                ok = ref is None
                kind = "rejected"
            elif isinstance(img, Exception) or img is None:
                ok, kind = False, f"error {img!r:.80}"
            else:
                ok = ref is not None and refhash.image_hash((img.x0, img.y0, img.x1, img.y1), img.components,
                                                            img.info) == ref
                kind = img.path
            with lock:
                counts[kind] += 1
                if not ok:
                    bad.append((how, os.path.relpath(files[i], corpus.ROOT), kind))

    def run(order, size, how):
        for k in range(0, len(order), size):
            idx = order[k:k + size]
            check(idx, ej.decode_batch([datas[i] for i in idx]), how)

    t0 = time.perf_counter()
    fwd = list(range(n))
    shuf = fwd[:]
    random.Random(20261202).shuffle(shuf)
    modes = []
    for size in (1, 7, 64):
        for name, order in (("forward", fwd), ("reverse", fwd[::-1]), ("shuffled", shuf)):
            run(order, size, f"{name}/{size}")
            modes.append(f"{name}/{size}")
    check(fwd, ej.decode_batch(datas), f"whole/{n}")
    modes.append(f"whole/{n}")
    halves = (shuf[: n // 2], shuf[n // 2:])
    ts = [threading.Thread(target=run, args=(h, 16, f"thread{j}/16")) for j, h in enumerate(halves)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    modes.append("two threads x batches of 16")
    res = {"files": n, "modes": modes, "results_checked": sum(counts.values()), "by_side": dict(counts),
           "failures": len(bad), "failed": bad[:50], "poison": os.environ.get("EJ2KM_POISON") == "1",
           "seconds": round(time.perf_counter() - t0, 1)}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"{res['results_checked']} results in {len(modes)} modes ({dict(counts)}): {len(bad)} different or "
          f"failed; poison {res['poison']}; {res['seconds']} s")
    for b in bad[:10]:
        print("  FAIL", b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
