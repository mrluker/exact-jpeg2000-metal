"""The memory limit's estimate must not be below what a decode really takes: on crafted files that stress the parts
OpenJPEG allocates besides the image (4 x 4 code-blocks, 2 x 2 precincts, many tiles, 9/7), the estimate
(__init__._guard, OpenJPEG on 1 and on 10 threads) must be at least the decode's measured peak.

python -I bench/guard_peak.py --opj <opj_compress 2.5.4> --work <empty folder> --out <json> [--threads 1,10]

Files (18, made here; nothing is downloaded): a 4000 x 3000 gray image and an RGB one, a smooth sine pattern plus
Gaussian noise (sigma 12, fixed seed), each encoded by opj_compress -r 20 in 8 styles: default; -b 4,4;
-b 4,4 -c [2,2] for each resolution (on a 640 x 480 crop, see STYLES); -t 1000,1000 (12 tiles); -t 1500,1500 -b 4,4; -I -n 9;
-I -b 4,4 (the styles of exact-gpu-jpeg2000's check); -b 4,4 -M 4 (TERMALL: OpenJPEG keeps a segment record per coding
pass, added after audit 8); and a 16-bit 1000 x 1000 image (mid-grey, one sample in 16 at 0 or 65535) losslessly
with -b 8,8 -M 4 and -b 8,8 -M 4 -n 1 (every bit plane coded: the most segments and data chunks, audit 9).
Measure: each decode (decode(prefer="cpu", threads=t)) runs in a fresh process after a warm-up decode of a 64 x 64
file; measured = the process's peak physical footprint during the decode (proc_pid_rusage: interval maximum, reset
just before) minus its footprint just before. The footprint counts the memory the process has touched (dirty or
compressed); memory allocated and never touched is not in it, so this check is weaker than a commit charge one: it
shows that the estimate covers what the decode really uses. Pass: estimate >= measured, for every file and thread
count (no margin). The ratio is printed.
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
# (name, opj_compress arguments, small): small styles use 640 x 480 crops of the same images. 4 x 4 code-blocks
# with 2 x 2 precincts give 1 x 1 code-blocks above the lowest resolution (about 2,600 bytes of records a sample):
# at 4000 x 3000 the estimate is over this Mac's 16 GB (so the decode is refused and cannot be measured) and
# opj_compress itself runs out of memory encoding the RGB image. The precinct size is given for each of the 6
# resolutions: with "-c [2,2]" alone opj_compress halves it for the lower resolutions, writes precinct exponent 0
# there, and OpenJPEG's decoder refuses the file ("Invalid precinct size": exponent 0 is allowed only at the lowest
# resolution, Table A.21).
PREC2 = ",".join(["[2,2]"] * 6)
STYLES = [("default", [], False), ("cb4", ["-b", "4,4"], False), ("cb4-prec2", ["-b", "4,4", "-c", PREC2], True),
          ("tiles1000", ["-t", "1000,1000"], False), ("tiles1500-cb4", ["-t", "1500,1500", "-b", "4,4"], False),
          ("i97-n9", ["-I", "-n", "9"], False), ("i97-cb4", ["-I", "-b", "4,4"], False),
          ("cb4-termall", ["-b", "4,4", "-M", "4"], False)]       # TERMALL: a segment record per pass (audit 8)
# 16-bit, every bit plane coded (no rate target): TERMALL with 8 x 8 code-blocks keeps the most segment records and
# data chunks per code-block (audit 9 measured 0.662 of the estimate before the chunk term)
EXTRA = [("noise16", "cb8-termall", ["-b", "8,8", "-M", "4"]), ("noise16", "cb8-termall-n1", ["-b", "8,8", "-M", "4", "-n", "1"])]

CHILD = r'''
import ctypes, json, sys
sys.path.insert(0, sys.argv[1])
import exact_jpeg2000_metal as ej
libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
buf = (ctypes.c_uint64 * 40)()
def usage():
    if libc.proc_pid_rusage(libc.getpid(), 4, ctypes.byref(buf)) != 0:      # RUSAGE_INFO_V4
        raise OSError("proc_pid_rusage failed")
    w = list(buf)[2:]                       # after the 16 byte uuid
    return {"footprint": w[7], "lifetime_max": w[28], "interval_max": w[33]}
warm = open(sys.argv[2], "rb").read()
ej.decode(warm, prefer="cpu", threads=int(sys.argv[4]))
data = open(sys.argv[3], "rb").read()
try:
    reset = libc.proc_reset_footprint_interval(libc.getpid())   # private libproc call; else the lifetime maximum
except AttributeError:
    reset = -1
before = usage()
img = ej.decode(data, prefer="cpu", threads=int(sys.argv[4]))
after = usage()
print(json.dumps({"reset": reset, "before": before, "after": after, "path": img.path}))
'''


def write_pnm(path, a, maxval=255):
    with open(path, "wb") as fh:
        h, w = a.shape[:2]
        fh.write(f"{'P5' if a.ndim == 2 else 'P6'}\n{w} {h}\n{maxval}\n".encode())
        fh.write(a.astype(np.uint8 if maxval == 255 else ">u2").tobytes())


def images(work):
    rng = np.random.default_rng(20261203)
    y, x = np.mgrid[0:3000, 0:4000].astype(np.float64)
    base = 128 + 60 * np.sin(x / 97.0) * np.cos(y / 61.0) + 30 * np.sin((x + y) / 23.0)
    gray = np.clip(base + rng.normal(0, 12, base.shape), 0, 255)
    rgb = np.stack([np.clip(base + d + rng.normal(0, 12, base.shape), 0, 255) for d in (-20, 0, 25)], axis=2)
    small = np.clip(base[:64, :64] + rng.normal(0, 12, (64, 64)), 0, 255)
    out = {}
    for name, a in (("gray", gray), ("rgb", rgb), ("warm", small), ("gray-small", gray[:480, :640]),
                    ("rgb-small", rgb[:480, :640])):
        p = os.path.join(work, f"{name}.{'pgm' if a.ndim == 2 else 'ppm'}")
        write_pnm(p, a)
        out[name] = p
    n16 = np.full((1000, 1000), 32768, dtype=np.int64)          # mid-grey, one sample in 16 at 0 or 65535
    hit = rng.random(n16.shape) < 1 / 16
    n16[hit] = np.where(rng.random(n16.shape) < 0.5, 0, 65535)[hit]
    out["noise16"] = os.path.join(work, "noise16.pgm")
    write_pnm(out["noise16"], n16, maxval=65535)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opj", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", default="1,10")
    a = ap.parse_args()
    sys.path.insert(0, SRC)
    import exact_jpeg2000_metal as ej
    os.makedirs(a.work, exist_ok=True)
    src = images(a.work)
    warm = os.path.join(a.work, "warm.j2k")
    subprocess.run([a.opj, "-i", src["warm"], "-o", warm], check=True, capture_output=True)
    rows, ok = [], True
    jobs = [(kind, style, src[kind + ("-small" if small else "")], ["-r", "20"] + args) for kind in ("gray", "rgb")
            for style, args, small in STYLES] + [(kind, style, src[kind], args) for kind, style, args in EXTRA]
    for kind, style, source, args in jobs:
            f = os.path.join(a.work, f"{kind}-{style}.j2k")
            e = subprocess.run([a.opj, "-i", source, "-o", f] + args, capture_output=True)
            if e.returncode:
                rows.append({"file": f"{kind}-{style}", "error": f"opj_compress exit {e.returncode}"})
                ok = False
                print(f"{kind}-{style}: opj_compress FAILED (exit {e.returncode})", flush=True)
                continue
            data = open(f, "rb").read()
            for t in (int(x) for x in a.threads.split(",")):
                r = subprocess.run([sys.executable, "-I", "-c", CHILD, SRC, warm, f, str(t)], capture_output=True,
                                   text=True, env=dict(os.environ))
                if r.returncode:
                    rows.append({"file": f"{kind}-{style}", "threads": t, "error": r.stderr[-400:]})
                    ok = False
                    print(f"{kind}-{style} threads {t}: child FAILED", r.stderr[-300:], flush=True)
                    continue
                m = json.loads(r.stdout.strip().splitlines()[-1])
                est = ej._guard(data, "narrow", threads=t)
                peak = m["after"]["interval_max"] if m["reset"] == 0 else m["after"]["lifetime_max"]
                measured = peak - m["before"]["footprint"]
                na = m["reset"] != 0 and m["after"]["lifetime_max"] <= m["before"]["lifetime_max"]
                good = na or (est is not None and est.need >= measured)
                ok &= good
                row = {"file": f"{kind}-{style}", "bytes": len(data), "threads": t, "estimate": est.need if est else None,
                       "parts": est.parts if est else None, "measured": measured, "na": na,
                       "ratio": round(est.need / measured, 3) if est and measured > 0 else None, "ok": good}
                rows.append(row)
                print(f"{kind}-{style} threads {t}: estimate {row['estimate'] / 2**20:.0f} MB, measured "
                      f"{measured / 2**20:.0f} MB, ratio {row['ratio']}{' (n/a)' if na else ''}: "
                      f"{'ok' if good else 'UNDER'}", flush=True)
    with open(a.out, "w") as fh:
        json.dump({"rows": rows, "ok": ok}, fh, indent=1)
    worst = min((r["ratio"] for r in rows if r.get("ratio")), default=None)
    print(f"guard peak: {sum(1 for r in rows if r.get('ok'))} of {len(rows)} decodes within the estimate, lowest "
          f"ratio {worst}: {'ok' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
