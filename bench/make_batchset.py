"""Many different images of one size, for the throughput benchmark: crops at different places in the 14 photos of
imagecompression.info's 8-bit set, lossless and lossy (OpenJPEG's encoder defaults, as make_sizes.py).

python -I bench/make_batchset.py --opj <opj_compress.exe> --rgb8 <dir of PPM> --out <dir> [--count 64]
Writes <out>/batchset/<L-rgb8|Y-rgb8>/<MP>MP/<nn>.j2k.
"""
import argparse
import concurrent.futures as cf
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_generated as mg                                    # noqa: E402

SIZES_MP = [0.0625, 0.25, 1, 4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opj", required=True)
    ap.add_argument("--rgb8", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=64)
    a = ap.parse_args()
    photos = sorted(n for n in os.listdir(a.rgb8) if n.endswith(".ppm"))
    rgbs = [mg.read_pnm(os.path.join(a.rgb8, n)) for n in photos]
    tmp = os.path.join(a.out, "_src_batch")
    os.makedirs(tmp, exist_ok=True)
    jobs = []
    for mp in SIZES_MP:
        w = int(round((mp * 1e6 * 1.5) ** 0.5))
        h = int(round(w / 1.5))
        fit = [r for r in rgbs if r.shape[0] >= h and r.shape[1] >= w]      # (the photos large enough)
        for i in range(a.count):
            rgb = fit[i % len(fit)]
            H, W = rgb.shape[:2]
            k = i // len(fit)                        # the k-th crop of this photo: a different place each time
            fy = [0, -1, 1, -1, 1, 0][k % 6]
            fx = [0, -1, 1, 1, -1, 1][k % 6]
            c = mg.crop(rgb, h, w, dy=fy * max(0, (H - h) // 2), dx=fx * max(0, (W - w) // 2))
            src = f"{tmp}/{mp:g}_{i:02d}.ppm"
            mg.write_pnm(src, c, 255)
            for setting, args in (("L-rgb8", []), ("Y-rgb8", ["-I", "-r", "20"])):
                jobs.append((a.opj, src, [], args, f"{a.out}/batchset/{setting}/{mp:g}MP/{i:02d}.j2k"))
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
