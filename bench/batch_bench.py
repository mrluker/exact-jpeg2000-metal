"""Many files at once: decode_batch (GPU and CPU together) against OpenJPEG on every core and against the GPU alone,
every result checked.

python -I bench/batch_bench.py --lib <libopenjp2 2.5.4, -ffp-contract=off> --out <json> [--runs 3] <folder> ...

Per folder (every .j2k / .jp2 / .j2c in it): OpenJPEG's reference hash of each file (one thread, once), then the
median of --runs timed passes (after one warm-up pass) of each way, from the files' bytes in memory to every
file's samples in memory:
- "cpu_all_cores": decode_batch(prefer="cpu"): OpenJPEG, one file per worker thread, CPU-count workers;
- "gpu_alone": decode(prefer="gpu") file after file on one thread (OpenJPEG for any file the GPU path declines);
- "batch": decode_batch(prefer="auto"): its planner shares the files between the GPU (one feeding thread) and
  CPU-count-minus-one OpenJPEG workers;
- "imageio_all_cores": Apple ImageIO (bench/imageio_compare.py), one file per thread on CPU-count threads, its
  pixels copied out. ImageIO's output is not OpenJPEG's (classes recorded per folder: "imageio_classes"), so it is
  timed as it is. --no-imageio skips it.
Every result of the other ways, in every pass, must equal OpenJPEG's (refhash.py); the run stops at the first
difference. Recorded too: how many files each side decoded in the batch.
"""
import argparse
import json
import os
import statistics
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

import imageio_compare  # noqa: E402
import refhash  # noqa: E402
import exact_jpeg2000_metal as ej  # noqa: E402
from exact_jpeg2000_metal import _openjpeg  # noqa: E402


def h(img):
    return refhash.image_hash((img.x0, img.y0, img.x1, img.y1), img.components, img.info)


def imageio_all(datas, nthreads):
    """Apple ImageIO on every file, one file per thread on nthreads threads (its pixels copied out)."""
    res = [None] * len(datas)
    nxt = [0]
    lk = threading.Lock()

    def work():
        while True:
            with lk:
                i = nxt[0]
                nxt[0] += 1
            if i >= len(datas):
                return
            res[i] = imageio_compare.imageio_decode(datas[i])[1]
    ts = [threading.Thread(target=work) for _ in range(nthreads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--no-imageio", action="store_true")
    ap.add_argument("folders", nargs="+")
    a = ap.parse_args()
    _openjpeg.load(a.lib)
    os.environ.setdefault("EJ2K_OPENJPEG", a.lib)
    rows = []
    for folder in a.folders:
        names = sorted(f for f in os.listdir(folder) if f.endswith((".j2k", ".jp2", ".j2c")))
        datas = [open(os.path.join(folder, f), "rb").read() for f in names]
        refs = [refhash.ref_hash(_openjpeg.decode(d)) for d in datas]
        px = 0
        for d in datas[:1]:
            r = _openjpeg.decode(d)
            px = (r.x1 - r.x0) * (r.y1 - r.y0)

        def check(imgs, how):
            for f, img, ref in zip(names, imgs, refs):
                if isinstance(img, Exception) or h(img) != ref:
                    raise SystemExit(f"{folder}/{f}: {how} differs from OpenJPEG ({img!r:.100})")

        ways = {
            "cpu_all_cores": lambda: ej.decode_batch(datas, prefer="cpu", cpu_workers=os.cpu_count()),
            "gpu_alone": lambda: [ej.decode(d, prefer="gpu") for d in datas],
            "batch": lambda: ej.decode_batch(datas),
        }
        rec = {"folder": os.path.relpath(folder, os.environ.get("EJ2K_DATA", ".")), "files": len(datas),
               "bytes": sum(map(len, datas)), "mp_first": round(px / 1e6, 4), "ms": {}}
        if not a.no_imageio:
            ways["imageio_all_cores"] = lambda: imageio_all(datas, os.cpu_count() or 1)
            cls = []
            for d in datas:
                info, pxs = imageio_compare.imageio_decode(d)
                cls.append("imageio_failed" if pxs is None else
                           imageio_compare.classify(_openjpeg.decode(d), info, pxs)[0])
        for name, fn in ways.items():
            if name == "imageio_all_cores":           # not exact: timed as it is, its classes recorded
                fn()
                ts = []
                for _ in range(a.runs):
                    t0 = time.perf_counter()
                    fn()
                    ts.append((time.perf_counter() - t0) * 1e3)
                rec["ms"][name] = round(statistics.median(ts), 1)
                rec["imageio_classes"] = {c: cls.count(c) for c in sorted(set(cls))}
                continue
            check(fn(), name)
            ts = []
            for _ in range(a.runs):
                t0 = time.perf_counter()
                imgs = fn()
                ts.append((time.perf_counter() - t0) * 1e3)
                check(imgs, name)
            rec["ms"][name] = round(statistics.median(ts), 1)
            if name == "batch":
                rec["batch_sides"] = {s: sum(1 for i in imgs if i.path == s) for s in ("gpu", "cpu")}
        rows.append(rec)
        print(f"{rec['folder'][-40:]:40s} {rec['files']:4d} files  " +
              "  ".join(f"{k} {v:9.1f} ms" for k, v in rec["ms"].items()) + f"  sides {rec.get('batch_sides')}",
              flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump({"runs": a.runs, "cpu_count": os.cpu_count(), "folders": rows}, fh, indent=1)


if __name__ == "__main__":
    main()
