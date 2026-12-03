"""Pinned fuzz cases, regenerated from their seed and index (the mutated bytes are not stored), checked against
decode() with the default memory limit (EJ2K_MAX_IMAGE_BYTES unset: the Mac's physical memory):

- seed 289 case 8542: a header claiming 536,871,040 x 96 samples (192 GiB of OpenJPEG buffers). OpenJPEG 2.5.4
  allocates it and macOS ends the process; decode() must raise DecodeError and the process must live on.
- seed 289 case 8768: 65,534 empty tiles, 8,388,480 x 96 x 3 samples (9 GiB of buffers), which OpenJPEG decodes on
  a 16 GB Mac. decode() must return OpenJPEG's samples ("identical"): the limit must not refuse a file OpenJPEG can
  decode on this machine. Checked by hashes, one image in memory at a time.
- --peak-file (validate.sh: the 120 MP Sentinel-2 TCI): decode(prefer="cpu") in a fresh process, whose peak RSS
  must stay within MARGIN x the guard's estimate (OpenJPEG's image plus the largest output component) + SLACK_MB.
  Copying the whole image while OpenJPEG's was alive peaked at 3,289 MB on it against 1,408 MB for plain OpenJPEG,
  above the allowance; copying and freeing one component at a time peaked at 1,910 MB. (The 8768 image is mostly
  zeros, which macOS compresses, so its RSS is printed but cannot show the difference.)

python -I bench/fuzz_pins.py --seeds <fuzz seed dir> --lib <libopenjp2> [--peak-file <large real image>]
Prints one line per case and "pins: ok" or "pins: FAILED".
"""
import argparse
import gc
import resource
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

import fuzz  # noqa: E402
import refhash  # noqa: E402
import exact_jpeg2000_metal as ej  # noqa: E402
from exact_jpeg2000_metal import _openjpeg  # noqa: E402

PINS = [(289, 8542, "refused"), (289, 8768, "identical")]
MARGIN, SLACK_MB = 1.25, 512          # stated allowance over the estimate: allocator and Python overhead


def case(seeds, seed, idx):
    data_s = [open(p, "rb").read() for p in seeds]
    rng = random.Random(seed * 1_000_003 + idx)
    si = rng.randrange(len(data_s))
    return fuzz.mutate(data_s[si], rng)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--lib", required=True)
    ap.add_argument("--peak-file")
    ap.add_argument("--child", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:                                    # decode one file on the CPU route; print the peak RSS in bytes
        _openjpeg.load(a.lib)
        ej.decode(open(a.child, "rb").read(), prefer="cpu")
        print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return 0
    os.environ.pop("EJ2K_MAX_IMAGE_BYTES", None)
    _openjpeg.load(a.lib)
    seeds = sorted(os.path.join(a.seeds, f) for f in os.listdir(a.seeds) if f.endswith((".j2k", ".jp2", ".j2c")))
    ok = True
    for seed, idx, want in PINS:
        data = case(seeds, seed, idx)
        need = ej._image_bytes(data, "narrow")
        peak = ""
        try:
            img = ej.decode(data, prefer="gpu")
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss          # bytes on macOS
            allow = MARGIN * need + SLACK_MB * 2**20
            peak = f"; decode() peak RSS {rss / 2**20:.0f} MB, allowed {allow / 2**20:.0f} MB"
            if rss > allow:
                ok = False
                peak += " OVER"
            got = refhash.image_hash((img.x0, img.y0, img.x1, img.y1), img.components, img.info)
            del img
            gc.collect()
            got = "identical" if got == refhash.ref_hash(_openjpeg.decode(data)) else "DIFFERENT"
        except ej.DecodeError as e:
            got = "refused" if "EJ2K_MAX_IMAGE_BYTES" in str(e) else f"rejected: {str(e)[:80]}"
        ok &= got == want
        print(f"seed {seed} case {idx}: {need / 2**30:.1f} GiB estimated (OpenJPEG's main allocations + largest output "
              f"component), limit {ej._max_image_bytes() / 2**30:.1f} GiB: {got} (want {want}){peak}", flush=True)
    if a.peak_file:
        import subprocess
        need = ej._image_bytes(open(a.peak_file, "rb").read(), "narrow")
        r = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--seeds", a.seeds, "--lib", a.lib,
                            "--child", a.peak_file], capture_output=True, text=True)
        rss = int(r.stdout.split()[-1]) if r.returncode == 0 and r.stdout.split() else None
        allow = MARGIN * need + SLACK_MB * 2**20
        good = rss is not None and rss <= allow
        ok &= good
        print(f"peak {os.path.basename(a.peak_file)}: decode(prefer='cpu') peak RSS "
              f"{rss / 2**20 if rss else float('nan'):.0f} MB, estimate {need / 2**20:.0f} MB, allowed "
              f"{allow / 2**20:.0f} MB: {'ok' if good else 'OVER'}" + ("" if r.returncode == 0 else
                                                                       f" (child exit {r.returncode})"), flush=True)
    print("pins: ok" if ok else "pins: FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
