"""Pinned fuzz cases, regenerated from their seed and index (the mutated bytes are not stored), checked against
decode() with the default memory limit (EJ2K_MAX_IMAGE_BYTES unset: the Mac's physical memory):

- seed 289 case 8542: a header claiming 536,871,040 x 96 samples (192 GiB of OpenJPEG buffers). OpenJPEG 2.5.4
  allocates it and macOS ends the process; decode() must raise DecodeError and the process must live on.
- seed 289 case 8768: 65,534 empty tiles, 8,388,480 x 96 x 3 samples (9 GiB of buffers), which OpenJPEG decodes on
  a 16 GB Mac. decode() must return OpenJPEG's samples ("identical"): the limit must not refuse a file OpenJPEG can
  decode on this machine. Checked by hashes, one image in memory at a time.

python -I bench/fuzz_pins.py --seeds <fuzz seed dir> --lib <libopenjp2>
Prints one line per case and "pins: ok" or "pins: FAILED".
"""
import argparse
import gc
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


def case(seeds, seed, idx):
    data_s = [open(p, "rb").read() for p in seeds]
    rng = random.Random(seed * 1_000_003 + idx)
    si = rng.randrange(len(data_s))
    return fuzz.mutate(data_s[si], rng)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--lib", required=True)
    a = ap.parse_args()
    os.environ.pop("EJ2K_MAX_IMAGE_BYTES", None)
    _openjpeg.load(a.lib)
    seeds = sorted(os.path.join(a.seeds, f) for f in os.listdir(a.seeds) if f.endswith((".j2k", ".jp2", ".j2c")))
    ok = True
    for seed, idx, want in PINS:
        data = case(seeds, seed, idx)
        need = ej._image_bytes(data)
        try:
            img = ej.decode(data, prefer="gpu")
            got = refhash.image_hash((img.x0, img.y0, img.x1, img.y1), img.components, img.info)
            del img
            gc.collect()
            got = "identical" if got == refhash.ref_hash(_openjpeg.decode(data)) else "DIFFERENT"
        except ej.DecodeError as e:
            got = "refused" if "EJ2K_MAX_IMAGE_BYTES" in str(e) else f"rejected: {str(e)[:80]}"
        ok &= got == want
        print(f"seed {seed} case {idx}: {need / 2**30:.1f} GiB of OpenJPEG buffers, limit "
              f"{ej._max_image_bytes() / 2**30:.1f} GiB: {got} (want {want})", flush=True)
    print("pins: ok" if ok else "pins: FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
