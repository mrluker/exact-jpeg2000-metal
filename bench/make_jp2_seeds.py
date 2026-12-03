"""JP2 fuzz seeds, made from the codestream seeds (bench/make_generated.py --seeds-only, openly licensed), so that the
fuzzing reaches the JP2 boxes, the palette and the memory limit's JP2 branch. Deterministic: the same codestream
seeds give the same bytes. Nothing is downloaded.

python -I bench/make_jp2_seeds.py <codestream seeds dir> <out dir>

Each file wraps one codestream seed in the boxes OpenJPEG 2.5.4 reads (signature, ftyp, jp2h with ihdr and colr,
jp2c); the palette files add pclr and cmap boxes (component 0 through a palette):
  a-rgb8.jp2        L-default (RGB, 8-bit), sRGB
  b-gray8.jp2       L-gray8, greyscale
  c-gray16.jp2      L-gray16, greyscale
  d-lossy-rgb.jp2   Y-default (9/7), sRGB
  e-pal-rgb.jp2     L-gray8 through a 256-entry, 3-channel unsigned palette
  f-pal-signed.jp2  L-gray8 through a 256-entry palette with a signed 8-bit channel and a 12-bit channel
  g-pal-direct.jp2  L-default: channel 0 a palette column, channels 1 and 2 used directly (cmap type 0)
  h-xl-jp2c.jp2     L-gray8 with an XL jp2c box (LBox 1)
  i-xl-abort.jp2    L-gray8 after an XL box whose length's high word is set (OpenJPEG reads the codestream there)
  j-pal-before-jp2h.jp2  L-gray8 with a free box, then a palette (a signed channel) and cmap before jp2h
"""
import os
import struct
import sys


def box(t, body, xl=False):
    if xl:
        return struct.pack(">IIQ", 1, int.from_bytes(t, "big"), 16 + len(body)) + body
    return struct.pack(">I", 8 + len(body)) + t + body


def siz(cs):
    xsiz, ysiz, x0, y0 = struct.unpack_from(">4I", cs, 8)
    nc = struct.unpack_from(">H", cs, 40)[0]
    ss = [cs[42 + 3 * i] for i in range(nc)]
    return ysiz - y0, xsiz - x0, nc, ss


def jp2(cs, extra=b"", xl=False, before=b""):
    h, w, nc, ss = siz(cs)
    bpc = ss[0] if len(set(ss)) == 1 else 255
    sub = box(b"ihdr", struct.pack(">IIHBBBB", h, w, nc, bpc, 7, 0, 0))
    if bpc == 255:
        sub += box(b"bpcc", bytes(ss))
    sub += box(b"colr", bytes([1, 0, 0]) + struct.pack(">I", 16 if nc >= 3 else 17)) + extra
    return (box(b"jP  ", b"\r\n\x87\n") + box(b"ftyp", b"jp2 \x00\x00\x00\x00jp2 ") + before + box(b"jp2h", sub)
            + box(b"jp2c", cs, xl))


def pclr(bi, entries):
    def val(b, v):
        n = ((b & 0x7F) + 8) // 8
        return v.to_bytes(n, "big")
    rows = b"".join(b"".join(val(b, v) for b, v in zip(bi, row)) for row in entries)
    return box(b"pclr", struct.pack(">HB", len(entries), len(bi)) + bytes(bi) + rows)


def cmap(entries):
    return box(b"cmap", b"".join(struct.pack(">HBB", c, m, p) for c, m, p in entries))


def main():
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    rd = lambda n: open(os.path.join(src, n), "rb").read()     # noqa: E731
    gray8, rgb8 = rd("L-gray8.j2k"), rd("L-default.j2k")
    files = {
        "a-rgb8.jp2": jp2(rgb8),
        "b-gray8.jp2": jp2(gray8),
        "c-gray16.jp2": jp2(rd("L-gray16.j2k")),
        "d-lossy-rgb.jp2": jp2(rd("Y-default.j2k")),
        "e-pal-rgb.jp2": jp2(gray8, pclr([7, 7, 7], [[i, 255 - i, (i * 7) & 255] for i in range(256)])
                             + cmap([(0, 1, 0), (0, 1, 1), (0, 1, 2)])),
        "f-pal-signed.jp2": jp2(gray8, pclr([0x87, 11], [[(i * 5) & 255, i * 16] for i in range(256)])
                                + cmap([(0, 1, 0), (0, 1, 1)])),
        "g-pal-direct.jp2": jp2(rgb8, pclr([7, 7, 7], [[i, i, i] for i in range(256)])
                                + cmap([(0, 1, 0), (1, 0, 0), (2, 0, 0)])),
        "h-xl-jp2c.jp2": jp2(gray8, xl=True),
        # an XL box whose length has its high word set: OpenJPEG's box walk ends there and it reads the codestream
        # right after the box header (the memory limit must find it there too)
        # an unknown box, then a palette with a signed channel before jp2h: OpenJPEG applies it (JP2_STATE_UNKNOWN
        # sets its header bit), so the limit and the dtype rule must see it there
        "j-pal-before-jp2h.jp2": jp2(gray8, before=box(b"free", b"seed") + pclr([0x87, 7], [[(i * 5) & 255, i] for i in range(256)])
                                     + cmap([(0, 1, 0), (0, 1, 1)])),
        "i-xl-abort.jp2": jp2(gray8)[:-(8 + len(gray8))] + struct.pack(">I", 1) + b"free" + struct.pack(">II", 1, 0)
                          + gray8,
    }
    for name, data in files.items():
        with open(os.path.join(out, name), "wb") as fh:
            fh.write(data)
    print(f"{len(files)} JP2 seeds in {out}")


if __name__ == "__main__":
    main()
