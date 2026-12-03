"""One 4 MP photo crop encoded lossy (9/7) at a ladder of rates, for the speed-by-bits-per-pixel chart: the size
stays the same and only the compressed bits per pixel change. OpenJPEG's encoder with -I -r <ratio>.

python -I bench/make_bpp.py --opj <opj_compress.exe> --rgb8 <dir of PPM> --out <dir> [--photo big_building]
Writes <out>/bpp/Y-rgb8/r<ratio>.j2k and <out>/bpp/L-rgb8/lossless.j2k.
"""
import argparse
import concurrent.futures as cf
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_generated as mg                                    # noqa: E402

RATIOS = [2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]           # 24 bits per pixel / ratio, 12 down to 0.375 (ratio 2 already keeps every pass: 9.2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opj", required=True)
    ap.add_argument("--rgb8", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--photo", default="big_building")
    a = ap.parse_args()
    rgb = mg.read_pnm(f"{a.rgb8}/{a.photo}.ppm")
    w = int(round((4e6 * 1.5) ** 0.5))
    h = int(round(w / 1.5))
    tmp = os.path.join(a.out, "_src_bpp")
    os.makedirs(tmp, exist_ok=True)
    src = f"{tmp}/4MP.ppm"
    mg.write_pnm(src, mg.crop(rgb, h, w), 255)
    jobs = [(a.opj, src, [], ["-I", "-r", f"{r:g}"], f"{a.out}/bpp/Y-rgb8/r{r:g}.j2k") for r in RATIOS]
    jobs.append((a.opj, src, [], [], f"{a.out}/bpp/L-rgb8/lossless.j2k"))
    bad = 0
    with cf.ThreadPoolExecutor(8) as ex:
        for out, ok, cmd, log in ex.map(mg.run_one, jobs):
            if not ok:
                bad += 1
                print("FAILED", out, log)
    print(f"{len(jobs) - bad} of {len(jobs)} written")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
