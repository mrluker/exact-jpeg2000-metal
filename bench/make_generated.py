"""Make the generated part of the corpus with OpenJPEG's own encoder (opj_compress 2.5.4).

python -I bench/make_generated.py --opj <opj_compress.exe> --rgb8 <dir of PPM> --gray16 <dir of PGM> --out <dir>
    [--jobs 8] [--only name,name]

Sources: imagecompression.info's 8-bit RGB and 16-bit gray photos. Two groups:
- "matrix": one coding feature per setting, on centre crops of three photos (plus a few tiny sizes), so each
  feature of the format is covered by a file;
- "ladder": every photo at full size, lossless and lossy defaults, for speed by megapixels and bits per pixel.
A manifest (manifest.json) records the source, crop and command of every file. Inputs written as PPM/PGM/raw
in a temporary folder next to the output.
"""
import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys

import numpy as np

MATRIX_SRC = ["deer", "spider_web", "artificial"]
CROP = (1536, 2048)       # h, w


def read_pnm(path):
    with open(path, "rb") as f:
        data = f.read()
    # header: magic, w, h, maxval, separated by whitespace (no comments in these files)
    parts, o = [], 0
    while len(parts) < 4:
        while data[o:o + 1].isspace():
            o += 1
        s = o
        while not data[o:o + 1].isspace():
            o += 1
        parts.append(data[s:o])
    o += 1
    magic, w, h, mx = parts[0], int(parts[1]), int(parts[2]), int(parts[3])
    nc = 3 if magic == b"P6" else 1
    dt = np.dtype(">u2") if mx > 255 else np.uint8
    a = np.frombuffer(data, dtype=dt, count=w * h * nc, offset=o).reshape(h, w, nc)
    return a.astype(np.uint16 if mx > 255 else np.uint8)


def write_pnm(path, a, maxval):
    h, w = a.shape[:2]
    nc = 1 if a.ndim == 2 else a.shape[2]
    magic = b"P6" if nc == 3 else b"P5"
    with open(path, "wb") as f:
        f.write(b"%s\n%d %d\n%d\n" % (magic, w, h, maxval))
        f.write((a.astype(">u2") if maxval > 255 else a.astype(np.uint8)).tobytes())


def write_raw(path, planes, bits, signed):
    """opj_compress raw input: components one after another, big-endian for >8 bits."""
    with open(path, "wb") as f:
        for p in planes:
            if bits > 8:
                f.write(p.astype(">i2" if signed else ">u2").tobytes())
            else:
                f.write(p.astype(np.int8 if signed else np.uint8).tobytes())


def crop(a, h, w, dy=0, dx=0):
    H, W = a.shape[:2]
    y0 = max(0, (H - h) // 2 + dy)
    x0 = max(0, (W - w) // 2 + dx)
    return np.ascontiguousarray(a[y0:y0 + h, x0:x0 + w])


def luma(rgb):
    r, g, b = (rgb[..., i].astype(np.int32) for i in range(3))
    return ((77 * r + 150 * g + 29 * b + 128) >> 8).astype(np.uint8)


# setting -> (input kind, opj_compress arguments)
# kinds: rgb8, gray8, gray12, gray16, rgb12, rgb16, s16, ga8 (2 comp), rgba8, c5_8, yuv420_8, yuv422_8
MATRIX = {
    "L-default": ("rgb8", []),
    "L-tiles512": ("rgb8", ["-t", "512,512"]),
    "L-tiles-odd": ("rgb8", ["-t", "300,200", "-T", "17,13", "-d", "41,29"]),
    "L-offset": ("rgb8", ["-d", "3,7"]),
    "L-prec-rpcl": ("rgb8", ["-c", "[128,128],[64,64]", "-b", "32,32", "-p", "RPCL"]),
    "L-prec-pcrl": ("rgb8", ["-c", "[256,256]", "-p", "PCRL"]),
    "L-cprl": ("rgb8", ["-p", "CPRL"]),
    "L-rlcp-layers": ("rgb8", ["-p", "RLCP", "-r", "40,20,10,1"]),
    "L-layers7": ("rgb8", ["-r", "80,40,20,10,5,2,1"]),
    "L-cb16": ("rgb8", ["-b", "16,16"]),
    "L-cb256x16": ("rgb8", ["-b", "256,16"]),
    "L-cb4x4": ("gray8", ["-b", "4,4"]),
    "L-cb1024x4": ("gray8", ["-b", "1024,4"]),
    "L-M1-bypass": ("rgb8", ["-M", "1"]),
    "L-M2-reset": ("rgb8", ["-M", "2"]),
    "L-M4-termall": ("rgb8", ["-M", "4"]),
    "L-M8-vsc": ("rgb8", ["-M", "8"]),
    "L-M16-pterm": ("rgb8", ["-M", "16"]),
    "L-M32-segsym": ("rgb8", ["-M", "32"]),
    "L-M5-bypass-termall": ("rgb8", ["-M", "5"]),
    "L-M63-all": ("rgb8", ["-M", "63"]),
    "L-n1": ("rgb8", ["-n", "1"]),
    "L-n2": ("rgb8", ["-n", "2"]),
    "L-n9": ("rgb8", ["-n", "9"]),
    "L-nomct": ("rgb8", ["-mct", "0"]),
    "L-sop-eph": ("rgb8", ["-SOP", "-EPH"]),
    "L-plt-tlm": ("rgb8", ["-PLT", "-TLM"]),
    "L-roi": ("rgb8", ["-ROI", "c=0,U=6"]),
    "L-trunc-r20": ("rgb8", ["-r", "20"]),           # 5/3 reversible, truncated: integer path, lossy
    "L-trunc-layers": ("rgb8", ["-r", "60,30,15"]),
    "L-gray8": ("gray8", []),
    "L-gray12": ("gray12", []),
    "L-gray16": ("gray16", []),
    "L-gray16-tiles": ("gray16", ["-t", "1024,1024", "-b", "32,32"]),
    "L-rgb12": ("rgb12", []),
    "L-rgb16": ("rgb16", []),
    "L-signed16": ("s16", []),
    "L-ga8": ("ga8", []),
    "L-rgba8": ("rgba8", []),
    "L-c5": ("c5_8", []),
    "L-yuv420": ("yuv420_8", []),
    "L-yuv422-tiles": ("yuv422_8", ["-t", "640,480"]),
    "Y-default": ("rgb8", ["-I", "-r", "20"]),
    "Y-q40": ("rgb8", ["-I", "-q", "40"]),
    "Y-layers": ("rgb8", ["-I", "-r", "80,40,20"]),
    "Y-tiles-prec": ("rgb8", ["-I", "-r", "15", "-t", "512,512", "-c", "[128,128]"]),
    "Y-gray16": ("gray16", ["-I", "-r", "10"]),
    "Y-nomct": ("rgb8", ["-I", "-r", "20", "-mct", "0"]),
    "Y-M63": ("rgb8", ["-I", "-r", "20", "-M", "63"]),
}
# every lossless feature setting again with the 9/7 (irreversible) path: "Y9-<feature>" (rate 20 unless the setting
# already gives rates); the truncated-5/3 settings have no 9/7 counterpart
for _k, (_kind, _args) in list(MATRIX.items()):
    if _k.startswith("L-") and not _k.startswith("L-trunc"):
        MATRIX["Y9-" + _k[2:]] = (_kind, ["-I"] + (list(_args) if "-r" in _args else list(_args) + ["-r", "20"]))
TINY = [(1, 1), (1, 17), (13, 1), (3, 5), (33, 65), (129, 64), (257, 255)]
TINY_SETTINGS = ["L-default", "L-tiles-odd", "L-n9", "Y-default", "L-cb4x4", "L-M63-all"]


def make_input(kind, rgb, g16, tmp, tag):
    """Write the source for one setting; returns (path, extra opj_compress args)."""
    h, w = rgb.shape[:2]
    if kind == "rgb8":
        p = f"{tmp}/{tag}.ppm"
        write_pnm(p, rgb, 255)
        return p, []
    if kind == "gray8":
        p = f"{tmp}/{tag}.pgm"
        write_pnm(p, luma(rgb), 255)
        return p, []
    if kind in ("gray12", "gray16"):
        a = g16[..., 0] if kind == "gray16" else (g16[..., 0] >> 4)
        p = f"{tmp}/{tag}.pgm"
        write_pnm(p, a, 65535 if kind == "gray16" else 4095)
        return p, []
    if kind in ("rgb12", "rgb16"):
        # three different crops of the 16-bit photo as R, G, B
        planes = [g16[..., 0]]
        planes += [np.roll(g16[..., 0], s, axis=1) for s in (37, 91)]
        a = np.stack(planes, axis=2)
        if kind == "rgb12":
            a = a >> 4
        p = f"{tmp}/{tag}.ppm"
        write_pnm(p, a, 65535 if kind == "rgb16" else 4095)
        return p, []
    p = f"{tmp}/{tag}.raw"
    if kind == "s16":
        write_raw(p, [g16[..., 0].astype(np.int32) - 32768], 16, True)
        return p, ["-F", f"{w},{h},1,16,s"]
    if kind == "ga8":
        write_raw(p, [luma(rgb), rgb[..., 2]], 8, False)
        return p, ["-F", f"{w},{h},2,8,u"]
    if kind == "rgba8":
        write_raw(p, [rgb[..., 0], rgb[..., 1], rgb[..., 2], luma(rgb)], 8, False)
        return p, ["-F", f"{w},{h},4,8,u"]
    if kind == "c5_8":
        write_raw(p, [rgb[..., 0], rgb[..., 1], rgb[..., 2], luma(rgb), 255 - luma(rgb)], 8, False)
        return p, ["-F", f"{w},{h},5,8,u"]
    if kind in ("yuv420_8", "yuv422_8"):
        y = luma(rgb)
        sy = 2 if kind == "yuv420_8" else 1
        cb = rgb[::sy, ::2, 2]
        cr = rgb[::sy, ::2, 0]
        write_raw(p, [y, cb, cr], 8, False)
        return p, ["-F", f"{w},{h},3,8,u@1x1:2x{sy}:2x{sy}"]
    raise ValueError(kind)


def run_one(job):
    opj, src, extra, args, out = job
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cmd = [opj, "-i", src, "-o", out] + extra + args
    r = subprocess.run(cmd, capture_output=True, text=True)
    ok = r.returncode == 0 and os.path.exists(out)
    return out, ok, cmd, (r.stdout + r.stderr)[-400:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opj", required=True)
    ap.add_argument("--rgb8", required=True)
    ap.add_argument("--gray16", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--only", default="")
    ap.add_argument("--no-ladder", action="store_true")
    ap.add_argument("--seeds-only", action="store_true",
                    help="only the fuzz seeds: every setting on a 96x128 crop (group 'seeds')")
    a = ap.parse_args()
    only = set(s for s in a.only.split(",") if s)
    tmp = os.path.join(a.out, "_src")
    os.makedirs(tmp, exist_ok=True)
    jobs, manifest = [], []
    photos = sorted(f[:-4] for f in os.listdir(a.rgb8) if f.endswith(".ppm"))
    cache = {}

    def load(name):
        if name not in cache:
            cache[name] = (read_pnm(f"{a.rgb8}/{name}.ppm"), read_pnm(f"{a.gray16}/{name}.pgm"))
        return cache[name]

    if a.seeds_only:
        rgb, g16 = load(MATRIX_SRC[0])
        rc, gc = crop(rgb, 96, 128), crop(g16, 96, 128)
        for setting, (kind, args) in MATRIX.items():
            if setting in ("L-tiles512", "L-prec-pcrl", "Y9-tiles512", "Y9-prec-pcrl") or (only and setting not in only):
                continue
            if setting == "L-tiles-odd":
                args = ["-t", "40,24", "-T", "17,13", "-d", "41,29", "-n", "3"]
            elif setting == "L-gray16-tiles":
                args = ["-t", "64,64", "-b", "32,32", "-n", "4"]
            elif setting == "Y-tiles-prec":
                args = ["-I", "-r", "15", "-t", "64,64", "-c", "[32,32]", "-n", "4"]
            elif setting == "L-yuv422-tiles":
                args = ["-t", "64,48", "-n", "4"]
            elif setting == "L-n9":
                args = ["-n", "7"]
            elif setting == "L-prec-rpcl":
                args = ["-c", "[32,32],[16,16]", "-b", "16,16", "-p", "RPCL", "-n", "5"]
            elif setting == "L-cb1024x4":
                args = ["-b", "128,4"]
            src, extra = make_input(kind, rc, gc, tmp, f"seed_{setting}")
            out = f"{a.out}/seeds/{setting}.j2k"
            jobs.append((a.opj, src, extra, args, out))
            manifest.append(dict(group="seeds", setting=setting, source=MATRIX_SRC[0], crop=[96, 128], kind=kind,
                                 file=out))
        MATRIX_SRC_RUN = []
    else:
        MATRIX_SRC_RUN = MATRIX_SRC
    for name in MATRIX_SRC_RUN:
        rgb, g16 = load(name)
        rc, gc = crop(rgb, *CROP), crop(g16, *CROP)
        for setting, (kind, args) in MATRIX.items():
            if only and setting not in only:
                continue
            src, extra = make_input(kind, rc, gc, tmp, f"{setting}_{name}")
            out = f"{a.out}/matrix/{setting}/{name}.j2k"
            jobs.append((a.opj, src, extra, args, out))
            manifest.append(dict(group="matrix", setting=setting, source=name, crop=list(CROP), kind=kind, file=out))
    rgb, g16 = load(MATRIX_SRC[0])
    for (h, w) in ([] if a.seeds_only else TINY):
        rc, gc = crop(rgb, h, w), crop(g16, h, w)
        for setting in TINY_SETTINGS:
            if only and setting not in only:
                continue
            kind, args = MATRIX[setting]
            mind = min(h, w)
            if setting == "L-tiles-odd":
                args = ["-t", "7,5", "-T", "1,2", "-d", "3,4"]
                mind = min(mind, 5)
            # opj_compress needs 2^(numres-1) <= the smallest tile side
            args = [x for i, x in enumerate(args) if x != "-n" and (i == 0 or args[i - 1] != "-n")]
            nres = min(9 if setting == "L-n9" else 6, mind.bit_length())
            args = args + ["-n", str(nres)]
            src, extra = make_input(kind, rc, gc, tmp, f"tiny_{setting}_{h}x{w}")
            out = f"{a.out}/tiny/{setting}/{h}x{w}.j2k"
            jobs.append((a.opj, src, extra, args, out))
            manifest.append(dict(group="tiny", setting=setting, source=MATRIX_SRC[0], crop=[h, w], kind=kind, file=out))
    if not a.no_ladder and not a.seeds_only:
        for name in photos:
            rgb, g16 = load(name)
            for setting, kind, args in (("ladder-L-rgb8", "rgb8", []), ("ladder-Y-rgb8", "rgb8", ["-I", "-r", "20"]),
                                        ("ladder-L-gray16", "gray16", [])):
                if only and setting not in only:
                    continue
                src, extra = make_input(kind, rgb, g16, tmp, f"{setting}_{name}")
                out = f"{a.out}/ladder/{setting}/{name}.j2k"
                jobs.append((a.opj, src, extra, args, out))
                manifest.append(dict(group="ladder", setting=setting, source=name, crop=None, kind=kind, file=out))
            cache.pop(name, None)
    print(f"{len(jobs)} encodes", flush=True)
    failed = []
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        for out, ok, cmd, log in ex.map(run_one, jobs):
            if not ok:
                failed.append((out, cmd, log))
                print("FAILED", out, log, flush=True)
    for m in manifest:
        m["ok"] = os.path.exists(m["file"])
        m["file"] = os.path.relpath(m["file"], a.out).replace("\\", "/")
    for out, cmd, _ in failed:
        for m in manifest:
            if m["file"] == os.path.relpath(out, a.out).replace("\\", "/"):
                m["cmd"] = cmd
    for m, j in zip(manifest, jobs):
        m["args"] = j[2] + j[3]
    with open(f"{a.out}/{'seeds_manifest' if a.seeds_only else 'manifest'}.json", "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"done: {len(jobs) - len(failed)} ok, {len(failed)} failed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
