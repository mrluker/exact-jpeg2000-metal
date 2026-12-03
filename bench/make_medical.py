"""Medical series for the benchmark: uncompressed DICOM slices (TCIA zips) encoded by OpenJPEG's own encoder
(opj_compress 2.5.4), each slice lossless (5/3) and lossy (9/7, rate 10), with the signedness its header gives
(PixelRepresentation) and its precision (BitsStored), or 16 bits when a sample of the series lies outside BitsStored
(samples are never clipped). No DICOM library: a small reader for uncompressed little-endian Part 10 files
(implicit or explicit VR), enough to find the image attributes and the pixel data.

python -I bench/make_medical.py --opj <opj_compress.exe> --out <dir> <name>=<zip> [<name>=<zip> ...] [--workers 8]

Writes <out>/<name>/L/<nnnn>.j2k and <out>/<name>/Y/<nnnn>.j2k in slice order (InstanceNumber, then file name) and
<out>/<name>/series.json (size, precision, signedness, slice count, the source zip's SHA-256)."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import struct
import subprocess
import tempfile
import zipfile

import numpy as np

LONG_VR = {b"OB", b"OW", b"OF", b"SQ", b"UT", b"UN", b"UC", b"UR", b"OD", b"OL", b"OV", b"SV", b"UV"}
WANT = {(0x0028, 0x0002): "spp", (0x0028, 0x0010): "rows", (0x0028, 0x0011): "cols", (0x0028, 0x0100): "alloc",
        (0x0028, 0x0101): "stored", (0x0028, 0x0103): "signed", (0x0020, 0x0013): "instance"}
US_TAGS = {"spp", "rows", "cols", "alloc", "stored", "signed"}
IMPLICIT = "1.2.840.10008.1.2"
EXPLICIT = "1.2.840.10008.1.2.1"


class NotSupported(Exception):
    pass


def _one(b, o, end, explicit):
    """The data element at o: (group, element, value offset, length or None when undefined, offset after it)."""
    g, e = struct.unpack_from("<HH", b, o)
    if g == 0xFFFE:                                           # item and delimiters: always tag + 4-byte length
        n, v = struct.unpack_from("<I", b, o + 4)[0], o + 8
    elif explicit:
        if b[o + 4:o + 6] in LONG_VR:
            n, v = struct.unpack_from("<I", b, o + 8)[0], o + 12
        else:
            n, v = struct.unpack_from("<H", b, o + 6)[0], o + 8
    else:
        n, v = struct.unpack_from("<I", b, o + 4)[0], o + 8
    if n == 0xFFFFFFFF:
        if (g, e) == (0x7FE0, 0x0010):
            raise NotSupported("encapsulated (compressed) pixel data")
        return g, e, v, None, _skip_undefined(b, v, end, explicit)
    return g, e, v, n, v + n


def _skip_undefined(b, o, end, explicit):
    """Offset just past the delimiter that ends a sequence or item of undefined length starting at o."""
    while o + 8 <= end:
        g, e, v, n, nxt = _one(b, o, end, explicit)
        if g == 0xFFFE and e in (0xE0DD, 0xE00D):             # sequence / item delimitation
            return nxt
        o = nxt                                               # an item (defined or not) or an element inside one
    raise NotSupported("unterminated sequence")


def _elements(b, o, end, explicit):
    """Yields (group, element, value offset, length) of the elements at one nesting level, skipping undefined ones."""
    while o + 8 <= end:
        g, e, v, n, nxt = _one(b, o, end, explicit)
        if n is not None:
            yield g, e, v, n
        o = nxt


def read_dicom(raw):
    if raw[128:132] != b"DICM":
        raise NotSupported("not a DICOM Part 10 file")
    o, end = 132, len(raw)
    ts = None
    while o < end:                                            # file meta: always explicit VR little endian
        g = struct.unpack_from("<H", raw, o)[0]
        if g != 0x0002:
            break
        g, e, v, n, o = _one(raw, o, end, True)
        if e == 0x0010 and n:
            ts = raw[v:v + n].rstrip(b"\x00 ").decode()
    if ts not in (IMPLICIT, EXPLICIT):
        raise NotSupported(f"transfer syntax {ts}")
    info, pix = {}, None
    for g, e, v, n in _elements(raw, o, end, ts == EXPLICIT):
        k = WANT.get((g, e))
        if k in US_TAGS:
            info[k] = struct.unpack_from("<H", raw, v)[0]
        elif k == "instance":
            info[k] = int(raw[v:v + n].decode().strip("\x00 ") or 0)
        elif (g, e) == (0x7FE0, 0x0010):
            pix = (v, n)
    if pix is None or info.get("spp", 1) != 1 or info.get("alloc") != 16:
        raise NotSupported(f"not one 16-bit sample per pixel: {info}")
    h, w = info["rows"], info["cols"]
    a = np.frombuffer(raw, "<i2" if info["signed"] else "<u2", h * w, pix[0]).reshape(h, w)
    return info, a


def encode(job):
    opj, a, prec, signed, out, args = job
    h, w = a.shape
    with tempfile.TemporaryDirectory(dir=os.path.dirname(out)) as t:
        p = os.path.join(t, "s.raw")
        a.astype(">i2" if signed else ">u2").tofile(p)
        r = subprocess.run([opj, "-i", p, "-o", out, "-F", f"{w},{h},1,{prec},{'s' if signed else 'u'}"] + args,
                           capture_output=True, text=True)
    if r.returncode or not os.path.exists(out):
        raise RuntimeError(f"opj_compress failed on {out}: {r.stdout[-300:]} {r.stderr[-300:]}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opj", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("series", nargs="+")
    a = ap.parse_args()
    for spec in a.series:
        name, zp = spec.split("=", 1)
        sha = hashlib.sha256(open(zp, "rb").read()).hexdigest()
        slices, skipped = [], []
        with zipfile.ZipFile(zp) as z:
            for nm in sorted(z.namelist()):
                if nm.endswith("/"):
                    continue
                try:
                    info, px = read_dicom(z.read(nm))
                except NotSupported as e:
                    skipped.append((nm, str(e)))
                    continue
                slices.append((info.get("instance", 0), nm, info, px))
        slices.sort(key=lambda s: (s[0], s[1]))
        if not slices:
            raise SystemExit(f"{name}: no usable slices ({skipped[:3]})")
        shapes = {s[3].shape for s in slices}
        signed = bool(slices[0][2]["signed"])
        stored = max(s[2]["stored"] for s in slices)
        lo = min(int(s[3].min()) for s in slices)
        hi = max(int(s[3].max()) for s in slices)
        fits = (lo >= -(1 << (stored - 1)) and hi < 1 << (stored - 1)) if signed else hi < 1 << stored
        prec = stored if fits else 16                         # the samples as they are: never clipped
        jobs = []
        for kind, args in (("L", []), ("Y", ["-I", "-r", "10"])):
            d = os.path.join(a.out, name, kind)
            os.makedirs(d, exist_ok=True)
            for i, s in enumerate(slices):
                jobs.append((a.opj, s[3], prec, signed, os.path.join(d, f"{i:04d}.j2k"), args))
        with concurrent.futures.ThreadPoolExecutor(a.workers) as ex:
            for _ in ex.map(encode, jobs):
                pass
        meta = dict(name=name, source_zip=os.path.basename(zp), source_sha256=sha, slices=len(slices),
                    shapes=sorted(shapes), bits_stored=stored, precision=prec, signed=signed, value_range=[lo, hi],
                    skipped=len(skipped), skipped_reasons=sorted({r for _, r in skipped})[:5],
                    settings={"L": "opj_compress defaults (5/3 lossless)", "Y": "-I -r 10 (9/7, rate 10)"})
        json.dump(meta, open(os.path.join(a.out, name, "series.json"), "w"), indent=1)
        print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
