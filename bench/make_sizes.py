"""A size ladder for the speed charts: centre crops of one photo at 0.06 to 16 MP, lossless and lossy defaults.

python -I bench/make_sizes.py --opj <opj_compress.exe> --rgb8 <dir of PPM> --out <dir> [--photo big_building]
Writes <out>/sizes/L-rgb8/<MP>.j2k and <out>/sizes/Y-rgb8/<MP>.j2k (3:2 crops), with OpenJPEG's encoder.
"""
import argparse
import concurrent.futures as cf
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_generated as mg                                    # noqa: E402

SIZES_MP = [0.0625, 0.125, 0.25, 0.5, 1, 2, 4, 8, 16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opj", required=True)
    ap.add_argument("--rgb8", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--photo", default="big_building")
    a = ap.parse_args()
    rgb = mg.read_pnm(f"{a.rgb8}/{a.photo}.ppm")
    tmp = os.path.join(a.out, "_src")
    os.makedirs(tmp, exist_ok=True)
    jobs = []
    for mp in SIZES_MP:
        w = int(round((mp * 1e6 * 1.5) ** 0.5))
        h = int(round(w / 1.5))
        c = mg.crop(rgb, h, w)
        src = f"{tmp}/{mp}.ppm"
        mg.write_pnm(src, c, 255)
        for setting, args in (("L-rgb8", []), ("Y-rgb8", ["-I", "-r", "20"])):
            out = f"{a.out}/sizes/{setting}/{mp:g}MP.j2k"
            jobs.append((a.opj, src, [], args, out))
    with cf.ThreadPoolExecutor(8) as ex:
        for out, ok, cmd, log in ex.map(mg.run_one, jobs):
            if not ok:
                print("FAILED", out, log)
    print(f"{len(jobs)} files")


if __name__ == "__main__":
    main()
