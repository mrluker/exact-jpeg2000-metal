"""Extract the JPEG 2000 codestream(s) from encapsulated DICOM files (the NEMA WG04 compression samples).

python -I tools/dicom_j2k.py <in_dir> <out_dir>

Reads the Pixel Data element (7FE0,0010) with undefined length, skips the basic offset table item, and
concatenates the fragments of each frame (one frame per file in WG04). Writes <name>.j2k. Only the bytes of the
codestream are written; nothing else of the DICOM file is kept.
"""
import os
import struct
import sys


def frames(data: bytes):
    tag = b"\xe0\x7f\x10\x00"
    i = data.rfind(tag)
    while i >= 0:
        vr = data[i + 4:i + 6]
        if vr in (b"OB", b"OW") and data[i + 8:i + 12] == b"\xff\xff\xff\xff":
            o = i + 12
            break
        if data[i + 4:i + 8] == b"\xff\xff\xff\xff":      # implicit VR
            o = i + 8
            break
        i = data.rfind(tag, 0, i)
    else:
        raise ValueError("no encapsulated pixel data")
    items = []
    while o + 8 <= len(data):
        g, e, ln = struct.unpack_from("<HHI", data, o)
        o += 8
        if (g, e) == (0xFFFE, 0xE0DD):
            break
        if (g, e) != (0xFFFE, 0xE000) or o + ln > len(data):
            raise ValueError("bad item")
        items.append(data[o:o + ln])
        o += ln
    frags = items[1:]
    # one frame per file here: the codestream is the fragments joined, trimmed after EOC
    cs = b"".join(frags)
    if not cs.startswith(b"\xff\x4f\xff\x51"):
        raise ValueError("fragment does not start with SOC+SIZ")
    end = cs.rfind(b"\xff\xd9")
    if end < 0:
        raise ValueError("no EOC")
    return [cs[:end + 2]]


def main(src, dst):
    os.makedirs(dst, exist_ok=True)
    n = 0
    for root, _, files in os.walk(src):
        for f in sorted(files):
            p = os.path.join(root, f)
            with open(p, "rb") as fh:
                data = fh.read()
            try:
                fr = frames(data)
            except ValueError as e:
                print(f"skip {p}: {e}")
                continue
            for k, cs in enumerate(fr):
                name = os.path.basename(root) if f.upper() == "IMAGE" or len(files) == 1 else f
                out = os.path.join(dst, f"{name}.j2k" if len(fr) == 1 else f"{name}_{k}.j2k")
                with open(out, "wb") as fh:
                    fh.write(cs)
                n += 1
    print(f"{n} codestreams written to {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
