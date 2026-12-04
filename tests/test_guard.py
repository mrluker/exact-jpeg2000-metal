"""The memory limit (__init__._guard) on crafted headers, and the palette rule of the "narrow" output.

- Headers whose image buffers are small but whose other OpenJPEG allocations are not: 65,535 tiles of 1,000
  components (about 71 GB of per-tile structures from a header of 3 KB), a JP2 palette of 255 channels (one
  full-size plane per channel), 4 x 4 code-blocks (about 30 bytes of records a sample). Each is refused before
  OpenJPEG is called. The other terms of the estimate (precincts, a COD in a tile-part header, several tiles,
  threads, MCT segments) are checked against their formulas; bench/guard_peak.py checks the estimate against
  measured decodes.
- An unknown marker between SOC and SIZ, which OpenJPEG skips; an XL box header OpenJPEG cannot read, after which it
  reads the codestream; jp2h sub-boxes before jp2h after an unknown box, which OpenJPEG applies; the canonical layout
  and the conservative limit for every other one.
- JP2 box layouts OpenJPEG reads and the GPU parser refuses: a jp2c box whose length runs past the end, a jp2c box of
  length 8 with the codestream after it, a second jp2h box, a palette after jp2h (outside it). The limit finds the
  codestream and the palette where OpenJPEG does: a huge image in each is refused, a normal one decodes like OpenJPEG.
- decode_batch keeps the files OpenJPEG decodes at once within the limit together: two files that fit one at a time
  but not together are decoded one after the other, not refused.
- A JP2 palette channel that is signed: OpenJPEG reads its entries unsigned (an 8-bit entry 0xFF is 255), so the
  file comes out as int32 under "narrow", with OpenJPEG's values.
In every refusal test OpenJPEG is replaced by a function that fails the test if called. Data: test_batch's files.
Runs as a script or under pytest.
"""
import os
import struct
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import exact_jpeg2000_metal as ej  # noqa: E402
from exact_jpeg2000_metal import _alloc, _openjpeg  # noqa: E402
from test_batch import BASE  # noqa: E402
from test_failures import huge_header, patched  # noqa: E402
from test_pool import h  # noqa: E402

RGB = BASE[0]                                   # 3 components, 8-bit, 160 x 96


def box(t, body):
    return struct.pack(">I", 8 + len(body)) + t + body


def siz_seg(xsiz, ysiz, tw, th, comps):
    body = struct.pack(">HIIIIIIIIH", 0, xsiz, ysiz, 0, 0, tw, th, 0, 0, len(comps))
    body += b"".join(bytes(c) for c in comps)
    return b"\xff\x51" + struct.pack(">H", 2 + len(body)) + body


def siz_only(xsiz, ysiz, tw, th, comps, extra=b""):
    """A main header with SOC, SIZ (comps: (Ssiz, XRsiz, YRsiz) each), extra segments and EOC: enough for the limit
    to read."""
    return b"\xff\x4f" + siz_seg(xsiz, ysiz, tw, th, comps) + extra + b"\xff\xd9"


def cod(xcb, ycb, nl, precincts=None):
    """A COD segment: code-blocks 2^(xcb+2) x 2^(ycb+2), nl decompositions, precinct bytes (PPy << 4 | PPx) or none."""
    pre = bytes(precincts or b"")
    body = bytes([1 if precincts else 0, 0]) + struct.pack(">H", 1) + bytes([0, nl, xcb, ycb, 0, 1]) + pre
    return b"\xff\x52" + struct.pack(">H", 2 + len(body)) + body


def pclr(prec_sign, entries):
    """prec_sign: one Bi byte per channel; entries: rows of one value per channel (1 byte each: 8 bits or fewer)."""
    return box(b"pclr", struct.pack(">HB", len(entries), len(prec_sign)) + bytes(prec_sign)
               + b"".join(bytes(r) for r in entries))


def cmap(n):
    return box(b"cmap", b"".join(struct.pack(">HBB", 0, 1, i) for i in range(n)))     # channel i: component 0


def jp2(cs, w=160, h=96, nc=3, jp2h_extra=b"", after_jp2h=b"", jp2c=None, before_jp2h=b"", second_jp2h=b""):
    ihdr = box(b"ihdr", struct.pack(">IIHBBBB", h, w, nc, 7, 7, 0, 0))
    colr = box(b"colr", bytes([1, 0, 0]) + struct.pack(">I", 16))
    head = box(b"jP  ", b"\r\n\x87\n") + box(b"ftyp", b"jp2 \x00\x00\x00\x00jp2 ")
    return (head + before_jp2h + box(b"jp2h", ihdr + colr + jp2h_extra) + second_jp2h + after_jp2h
            + (box(b"jp2c", cs) if jp2c is None else jp2c))


def no_openjpeg(real):
    def f(*a, **k):
        raise AssertionError("OpenJPEG was called on a file the limit must refuse")
    return f


def refused(data, prefers=("cpu", "gpu", "auto")):
    _openjpeg.require_reference()               # its probe decodes run (and are cached) before OpenJPEG is barred
    with patched(_openjpeg, "decode", no_openjpeg):
        for p in prefers:
            try:
                ej.decode(data, prefer=p)
            except ej.DecodeError as e:
                assert "EJ2K_MAX_IMAGE_BYTES" in str(e), (p, str(e))
            else:
                raise AssertionError(f"prefer={p}: not refused")
        out = ej.decode_batch([data], prefer="cpu", cpu_workers=1)
        assert isinstance(out[0], ej.DecodeError) and "EJ2K_MAX_IMAGE_BYTES" in str(out[0]), out[0]


def same_as_openjpeg(data):
    """decode() on every side gives OpenJPEG's values (compared as int64, whatever the output type)."""
    ref = _openjpeg.decode(data)
    for p in ("cpu", "gpu", "auto"):
        img = ej.decode(data, prefer=p)
        assert len(img.components) == len(ref.comps), p
        for a, b in zip(img.components, ref.comps):
            assert a.shape == b.shape and np.array_equal(a.astype(np.int64), b.astype(np.int64)), p
    return ej.decode(data, prefer="cpu")


def test_tiles_times_components():
    cs = siz_only(255, 257, 1, 1, [(7, 1, 1)] * 1000)             # 65,535 tiles of 1,000 components
    need = ej._image_bytes(cs, "narrow")
    assert need >= 65535 * 1000 * _alloc.SIZES["opj_tccp_t"], need
    assert need > ej._max_image_bytes(), need
    refused(cs, prefers=("cpu",))


def test_palette_255_channels():
    cs = siz_only(8192, 8192, 8192, 8192, [(7, 1, 1)])
    plain = ej._image_bytes(jp2(cs, 8192, 8192, 1), "narrow")
    data = jp2(cs, 8192, 8192, 1, jp2h_extra=pclr([7] * 255, [[0] * 255]) + cmap(255))
    need = ej._image_bytes(data, "narrow")
    assert need >= plain + 255 * 8192 * 8192 * 4, (need, plain)
    assert need > ej._max_image_bytes(), need
    refused(data)


def test_lenient_jp2c_and_jp2h():
    big = huge_header(RGB)
    cs_at = len(jp2(RGB)) - len(RGB)
    shapes = {
        "jp2c length past the end": lambda cs: jp2(cs, jp2c=struct.pack(">I", 8 + len(cs) + 1000) + b"jp2c" + cs),
        "jp2c of length 8, the codestream after it": lambda cs: jp2(cs, jp2c=box(b"jp2c", b"") + cs),
        "a second jp2h": lambda cs: jp2(cs, second_jp2h=box(b"jp2h", box(b"ihdr", struct.pack(
            ">IIHBBBB", 96, 160, 3, 7, 7, 0, 0)))),
    }
    for name, make in shapes.items():
        no_input = lambda d: {k: v for k, v in ej._guard(d).parts.items() if k not in ("input", "tier1")}  # noqa: E731  (both count the file's bytes)
        assert no_input(make(big)) == no_input(big), name
        refused(make(big))
        img = same_as_openjpeg(make(RGB))                         # OpenJPEG reads these; decode() equals it
        assert img.path == "cpu", name
    assert cs_at > 0


def test_palette_outside_jp2h():
    cs = siz_only(8192, 8192, 8192, 8192, [(7, 1, 1)])
    pal = pclr([7] * 255, [[0] * 255]) + cmap(255)
    after = jp2(cs, 8192, 8192, 1, after_jp2h=pal)                 # OpenJPEG reads it (with a warning)
    before = jp2(cs, 8192, 8192, 1, before_jp2h=pal)               # OpenJPEG ignores the pclr, then fails on cmap
    plain = ej._image_bytes(jp2(cs, 8192, 8192, 1), "narrow")
    assert ej._image_bytes(after, "narrow") >= plain + 255 * 8192 * 8192 * 4
    assert ej._guard(after).parts["palette"] == 255 * 8192 * 8192 * 4
    # before jp2h: OpenJPEG ignores the pclr, which sets its header bit, then reads the cmap with no palette and
    # fails ("Need to read a PCLR box before the CMAP box"): the limit's walk reads nothing (None)
    assert ej._guard(before) is None
    small = jp2(RGB, before_jp2h=pclr([7] * 3, [[0] * 3]) + cmap(3))
    try:
        _openjpeg.decode(small)
    except _openjpeg.OpenJPEGError as e:
        assert "PCLR box before the CMAP" in str(e), str(e)
    else:
        raise AssertionError("OpenJPEG decoded a cmap read before any pclr")
    refused(after)


def test_codeblock_records():
    """4 x 4 code-blocks on a 20000 x 20000 image: OpenJPEG's code-block records take about 30 bytes a sample, several
    times the image buffers. A limit above the image and output but below the records refuses the file."""
    cs = siz_only(20000, 20000, 20000, 20000, [(7, 1, 1)], cod(0, 0, 5))
    e = ej._guard(cs, "narrow")
    assert e.parts["tile"] >= 20 * 20000 * 20000, e.parts
    plain = ej._guard(siz_only(20000, 20000, 20000, 20000, [(7, 1, 1)], cod(4, 4, 5)), "narrow")
    assert e.need > 6 * plain.need, (e.need, plain.need)
    saved = ej.MAX_IMAGE_BYTES
    try:
        ej.MAX_IMAGE_BYTES = 4 * 2**30                             # above image + output (2 GB), below the records
        refused(cs, prefers=("cpu",))
    finally:
        ej.MAX_IMAGE_BYTES = saved


def test_precincts_and_tile_parts():
    """2 x 2 precincts count, and a COD in a tile-part header counts as one in the main header."""
    base = siz_only(4000, 3000, 4000, 3000, [(7, 1, 1)], cod(4, 4, 5))
    prec = siz_only(4000, 3000, 4000, 3000, [(7, 1, 1)], cod(4, 4, 5, [0x11] * 6))
    assert ej._guard(prec).parts["tile"] > 4 * ej._guard(base).parts["tile"]
    tp_cod = cod(0, 0, 5)
    tile_part = b"\xff\x90" + struct.pack(">HHIBB", 10, 0, 12 + len(tp_cod) + 2, 0, 1) + tp_cod + b"\xff\x93"
    with_tp = base[:-2] + tile_part + b"\xff\xd9"
    assert ej._guard(with_tp).parts["tile"] > 8 * ej._guard(base).parts["tile"]


def test_tiles_threads_mct():
    """Several tiles add the tile buffer; more OpenJPEG threads add wavelet row buffers; MCT, MCC and MCO segments
    add their per-tile copies."""
    one = ej._guard(siz_only(4000, 3000, 4000, 3000, [(7, 1, 1)], cod(4, 4, 5)))
    many = ej._guard(siz_only(4000, 3000, 1000, 1000, [(7, 1, 1)], cod(4, 4, 5)))
    buf = 4 * 1001 * 1001                                           # the largest tile's buffer (one tile: none)
    assert buf < many.parts["tile"] and many.parts["tile"] - buf < one.parts["tile"]
    assert many.parts["params"] > 12 * one.parts["params"] // 2
    t1 = ej._guard(siz_only(4000, 3000, 4000, 3000, [(7, 1, 1)], cod(4, 4, 5)), threads=1)
    t10 = ej._guard(siz_only(4000, 3000, 4000, 3000, [(7, 1, 1)], cod(4, 4, 5)), threads=10)
    assert t10.parts["wavelet"] == t1.parts["wavelet"] * 11 // 2
    mct = b"\xff\x74" + struct.pack(">H", 1002) + bytes(1000)
    with_mct = ej._guard(siz_only(4000, 3000, 1000, 1000, [(7, 1, 1)] * 3, cod(4, 4, 5) + mct))
    plain = ej._guard(siz_only(4000, 3000, 1000, 1000, [(7, 1, 1)] * 3, cod(4, 4, 5)))
    assert with_mct.parts["params"] - plain.parts["params"] == 13 * (3 * 3 * 4 + 17 * 1002 + 1024)


def test_unknown_marker_before_siz():
    """In a codestream, OpenJPEG skips an unknown marker after SOC two bytes at a time until a known one: the limit
    reads the SIZ it reaches, in a JP2 file (a raw codestream must start SOC SIZ for this library and its reference
    call to take it, as for exact-gpu-jpeg2000)."""
    junk = b"\xff\x30\x12\x34\x56\x78"                       # an unknown marker, then words below FF00
    big = huge_header(RGB)
    refused(jp2(big[:2] + junk + big[2:]))
    data = jp2(RGB[:2] + junk + RGB[2:])
    img = same_as_openjpeg(data)
    assert img.path == "cpu"
    assert ej._guard(jp2(b"\xff\x4f" + junk + cod(4, 4, 5) + siz_seg(64, 64, 64, 64, [(7, 1, 1)]))) is None
    # a second unknown FFxx before SIZ: OpenJPEG fails ("not compliant with its position"); the limit reads nothing
    two = jp2(RGB[:2] + b"\xff\x30\x12\x34\xff\x31" + RGB[2:])
    assert ej._guard(two) is None
    try:
        _openjpeg.decode(two)
    except _openjpeg.OpenJPEGError as e:
        assert "not compliant" in str(e), str(e)
    else:
        raise AssertionError("OpenJPEG decoded a second unknown marker before SIZ")


def test_xl_box_abort():
    """An XL box whose length has its high word set: OpenJPEG's box walk ends there without an error and, once jp2h has
    been read, it reads the codestream right after the 16 byte header (found by the third audit: the limit's walk
    gave up there, so such a file reached OpenJPEG unchecked). The limit reads the codestream where OpenJPEG does: a
    huge one is refused, a normal one decodes like OpenJPEG."""
    def xl_abort(cs):
        j = jp2(cs)
        at = j.index(b"jp2c") - 4
        return j[:at] + struct.pack(">I", 1) + b"free" + struct.pack(">II", 1, 0) + cs
    small = xl_abort(RGB)
    assert ej._guard(small) is not None
    img = same_as_openjpeg(small)
    assert img.path == "cpu"
    big = xl_abort(siz_only(60000, 60000, 60000, 60000, [(7, 1, 1)]))
    assert ej._guard(big).need > 14 * 10**9
    refused(big)


def test_subboxes_before_jp2h():
    """OpenJPEG's JP2_STATE_UNKNOWN is 0x7fffffff, so an unknown box (or a first misplaced sub-box, which it ignores)
    sets its header bit, and every later jp2h sub-box is read even before jp2h (found by the fourth audit). A palette
    placed so: the limit counts its planes, a signed channel makes the output int32, and decode() on every side
    equals OpenJPEG (the GPU path declines the file)."""
    free = box(b"free", b"x" * 4)
    signed = pclr([0x87], [[(i * 5) & 255] for i in range(256)]) + cmap(1)
    data = jp2(RGB, before_jp2h=free + signed)
    ref = _openjpeg.decode(data)
    assert len(ref.comps) == 1 and ref.info[0]["sgnd"] == 1          # OpenJPEG applied the palette
    g = ej._guard(data)
    assert g.parts["palette"] > 0 and g.wide
    img = same_as_openjpeg(data)
    assert img.components[0].dtype == np.int32
    # the first misplaced sub-box alone (no unknown box before it) is ignored, the next one is read
    data2 = jp2(RGB, before_jp2h=box(b"colr", bytes([1, 0, 0]) + struct.pack(">I", 16)) + signed)
    assert len(_openjpeg.decode(data2).comps) == 1 and ej._guard(data2).parts["palette"] > 0
    same_as_openjpeg(data2)
    # 255 channels before jp2h on an 8192 x 8192 image: counted, refused
    cs = siz_only(8192, 8192, 8192, 8192, [(7, 1, 1)])
    big = jp2(cs, 8192, 8192, 1, before_jp2h=free + pclr([7] * 255, [[0] * 255]) + cmap(255))
    assert ej._guard(big).parts["palette"] == 255 * 8192 * 8192 * 4
    refused(big)
    # with no unknown box and no earlier misplaced one, OpenJPEG ignores a sub-box before jp2h; the layout is not
    # canonical, so the limit counts the palette anyway (conservative), and the GPU path declines the file
    alone = jp2(cs, 8192, 8192, 1, before_jp2h=pclr([7] * 255, [[0] * 255]))
    assert ej._guard(alone).parts["palette"] == 255 * 8192 * 8192 * 4


def test_canonical_layouts():
    """The canonical JP2 layout (_codestream.jp2_canonical) the GPU path takes and the limit models exactly: boxes
    OpenJPEG has no handler for anywhere after ftyp, one jp2h then one jp2c, colr repeated, XL lengths with the high
    word 0. Anything else declines on the GPU path and gets the conservative limit (the largest palette anywhere,
    int32 if any palette could leave its narrow type)."""
    from exact_jpeg2000_metal import _codestream as csp
    colr = box(b"colr", bytes([1, 0, 0]) + struct.pack(">I", 16))
    xl_asoc = struct.pack(">IIII", 1, int.from_bytes(b"asoc", "big"), 0, 16 + 8) + bytes(8)
    for ok in (jp2(RGB), jp2(RGB, jp2h_extra=colr), jp2(RGB, before_jp2h=box(b"rreq", b"x")),
               jp2(RGB, after_jp2h=xl_asoc + box(b"XML ", b"<a/>"))):
        assert csp.jp2_canonical(ok)
        same_as_openjpeg(ok)
    signed = pclr([0x87], [[(i * 5) & 255] for i in range(256)]) + cmap(1)
    for odd in (jp2(RGB, after_jp2h=cmap(1)), jp2(RGB, second_jp2h=box(b"jp2h", box(b"ihdr", struct.pack(
                ">IIHBBBB", 96, 160, 3, 7, 7, 0, 0)))), jp2(RGB, jp2h_extra=cdef_box() + cdef_box()),
                jp2(RGB, before_jp2h=box(b"free", b"x") + signed)):
        assert not csp.jp2_canonical(odd)
    # a non-canonical file with a signed palette that OpenJPEG never applies (a lone pclr before jp2h): the limit
    # still widens to int32; the values are OpenJPEG's
    odd = jp2(RGB, before_jp2h=pclr([0x87], [[(i * 5) & 255] for i in range(256)]))
    assert not csp.jp2_canonical(odd) and ej._guard(odd).wide
    img = same_as_openjpeg(odd)
    assert all(c.dtype == np.int32 for c in img.components)


def test_boxes_after_the_codestream():
    """OpenJPEG walks the boxes again from right after EOC (opj_jp2_end_decompress) and fails the decode on a bad
    one, after the samples are made. The GPU path takes a file only when what follows EOC is regular
    (_codestream.jp2_tail_regular), so it never returns an image OpenJPEG refuses (audit 5)."""
    from exact_jpeg2000_metal import _codestream as csp
    tails = [jp2(RGB),                                                    # a second file
             box(b"ftyp", b"jp2 \x00\x00\x00\x00jp2 "), box(b"colr", b"\x01\x00"), cmap(1),
             struct.pack(">I", 5) + b"free", struct.pack(">I", 1) + b"free" + struct.pack(">II", 0, 0),
             struct.pack(">I", 9999) + b"pclr" + bytes(8)]
    for tail in tails:
        for d in (jp2(RGB) + tail, jp2(RGB, jp2c=box(b"jp2c", RGB + tail)),
                  jp2(RGB, jp2c=struct.pack(">I", 0) + b"jp2c" + RGB + tail)):
            jp, cs = csp.parse(d)
            assert not jp.canonical, tail[:8]
            try:
                _openjpeg.decode(d)
            except _openjpeg.OpenJPEGError:
                pass
            else:
                raise AssertionError(f"OpenJPEG decodes {tail[:8]!r}")
            for p in ("gpu", "auto", "cpu"):
                try:
                    ej.decode(d, prefer=p)
                except ej.DecodeError:
                    pass
                else:
                    raise AssertionError(f"prefer={p}: an image for a file OpenJPEG refuses")
    # regular tails stay on the GPU path; an unknown box past the end (OpenJPEG warns) is not taken, conservatively
    for d, regular in ((jp2(RGB) + box(b"xml ", b"<a/>"), True), (jp2(RGB) + bytes(7), True),
                       (jp2(RGB, jp2c=box(b"jp2c", RGB + box(b"xml ", b"<a/>"))), True),
                       (jp2(RGB) + struct.pack(">I", 9999) + b"free" + bytes(8), False)):
        assert csp.parse(d)[0].canonical is regular
        same_as_openjpeg(d)


def test_psot0_with_bytes_after_jp2c():
    """A last tile-part with Psot 0 runs, in OpenJPEG, to the end of the file, not of the jp2c box: with anything
    after the box it finds no EOC and leaves the tiles waiting for EOC (TNsot 0) undecoded. Such a file is canonical
    only when the jp2c box ends the file (audit 6)."""
    from exact_jpeg2000_metal import _codestream as csp
    cs = bytearray(BASE[4])                                   # 6 tiles, one tile-part each
    sots = [i for i in range(len(cs) - 3) if cs[i:i + 4] == b"\xff\x90\x00\x0a"]  # FF90 cannot occur in packet data
    assert len(sots) == 6
    for i in sots:
        cs[i + 11] = 0                                        # TNsot 0: OpenJPEG decodes the tile at EOC
    cs[sots[-1] + 6:sots[-1] + 10] = bytes(4)                 # the last Psot 0
    cs = bytes(cs)
    c = csp.parse_codestream(cs)
    w, h = c.xsiz - c.x0, c.ysiz - c.y0
    whole = jp2(cs, w=w, h=h, nc=c.ncomp)
    assert csp.parse(whole)[0].canonical
    ref = same_as_openjpeg(whole)
    for tail in (b"\0", box(b"xml ", b"<a/>")):
        d = whole + tail
        assert not csp.parse(d)[0].canonical
        img = same_as_openjpeg(d)                             # OpenJPEG's values, whatever they are
        assert not all(np.array_equal(a, b) for a, b in zip(img.components, ref.components))  # tiles left undecoded


def tlm_split(tnsot0=True):
    """BASE[4] (6 tiles) with a TLM listing one tile-part per tile, then tile 0's tile-part split in two."""
    cs = bytearray(BASE[4])
    sots = [i for i in range(len(cs) - 3) if cs[i:i + 4] == b"\xff\x90\x00\x0a"]
    psot0 = struct.unpack_from(">I", cs, sots[0] + 6)[0]
    tlm = b"".join(struct.pack(">HI", struct.unpack_from(">H", cs, i + 4)[0], struct.unpack_from(">I", cs, i + 6)[0])
                   for i in sots)
    seg = b"\xff\x55" + struct.pack(">H", 4 + len(tlm)) + bytes([0, 0x60]) + tlm
    sod = cs.index(b"\xff\x93", sots[0]) + 2
    data = bytes(cs[sod:sots[0] + psot0])
    cut = len(data) // 2
    hdr = bytes(cs[sots[0] + 12:sod])                     # SOT segment fields replaced below; header markers kept
    n = 0 if tnsot0 else 2
    p0 = b"\xff\x90" + struct.pack(">HHIBB", 10, 0, 12 + len(hdr) + cut, 0, n) + hdr + data[:cut]
    p1 = b"\xff\x90" + struct.pack(">HHIBB", 10, 0, 14 + len(data) - cut, 1, n) + b"\xff\x93" + data[cut:]
    return bytes(cs[:sots[0]]) + seg + p0 + p1 + bytes(cs[sots[0] + psot0:])


def test_openjpeg_overflow_refused():
    """OpenJPEG 2.5.4 sizes a tile's tile-part index from a valid TLM and writes past it for a tile-part with TNsot 0
    beyond the TLM's count (opj_j2k_read_sod; AddressSanitizer: heap-buffer-overflow; audit 7). Every public call
    refuses such a file without running OpenJPEG; with TNsot 2 (the TLM is then invalid) it decodes as OpenJPEG."""
    from exact_jpeg2000_metal import _alloc
    bad = tlm_split()
    assert _alloc.openjpeg_overflow(bad)
    _openjpeg.require_reference()
    with patched(_openjpeg, "decode", no_openjpeg):
        for p in ("cpu", "gpu", "auto"):
            try:
                ej.decode(bad, prefer=p)
            except ej.DecodeError as e:
                assert "outside a buffer" in str(e), (p, str(e))
            else:
                raise AssertionError(f"prefer={p}: not refused")
        out = ej.decode_batch([BASE[0], bad, BASE[0]], prefer="gpu", cpu_workers=1)
        assert isinstance(out[1], ej.DecodeError) and "outside a buffer" in str(out[1])
        assert isinstance(out[0], ej.Image) and isinstance(out[2], ej.Image)
    ok = tlm_split(tnsot0=False)
    assert _alloc.openjpeg_overflow(ok) is None
    same_as_openjpeg(ok)


def test_huge_tile_count_with_a_tlm():
    """A 1 x 1 tile grid of a huge image plus a TLM (audit 8): the overflow check stops at OpenJPEG's own limit of
    65535 tiles instead of building a list per tile, and every public call refuses the file with DecodeError (the
    memory limit), a batch included."""
    from exact_jpeg2000_metal import _alloc
    seed = bytearray(BASE[1])                              # one tile
    lsiz = struct.unpack_from(">H", seed, 4)[0]
    for x1, y1 in ((0xFFFFFFFF, 0xFFFFFFFF), (1 << 30, 1 << 30)):
        d = bytearray(seed)
        struct.pack_into(">8I", d, 8, x1, y1, 0, 0, 1, 1, 0, 0)
        d = bytes(d[:4 + lsiz]) + b"\xff\x55\x00\x0a\x00\x60" + struct.pack(">HI", 0, 100) + bytes(d[4 + lsiz:4 + lsiz + 60])
        assert _alloc.openjpeg_overflow(d) is None
        refused(d)
        out = ej.decode_batch([d, BASE[1]], prefer="cpu", cpu_workers=1)
        assert isinstance(out[0], ej.DecodeError) and isinstance(out[1], ej.Image)


def test_termall_segment_records():
    """With TERMALL or BYPASS OpenJPEG keeps up to one segment record per coding pass (opj_t2_init_seg grows them
    10 at a time) and a data chunk per segment (opj_t2_read_packet_data grows that array to 127): the estimate counts
    110 records and the 127-entry chunk array per code-block whatever the QCD says, since OpenJPEG takes the pass
    count from the packet headers (audits 8 and 9: measured 0.708, then 0.662, of the estimate before)."""
    from exact_jpeg2000_metal import _alloc
    st = _alloc._Style()
    assert st.seg_records() == 10 and st.chunk_bytes() == 0
    for style in (0x04, 0x01, 0x05):
        st.cbsty = style
        assert st.seg_records() == 110 and st.chunk_bytes() == 127 * 16 + _alloc.HEAP
    st.cbsty = 0x40                                       # another style bit alone: unchanged
    assert st.seg_records() == 10 and st.chunk_bytes() == 0


def test_bad_dtype_and_many_components():
    """dtype must be "narrow" or "int32" (audit 9: anything else was taken as narrow). A file with 16,384 components
    is declined by the GPU path before its tables are built (audit 9: 1.7 GiB and 15 s in the header pass)."""
    from exact_jpeg2000_metal import _codestream as csp, _host
    for call in (lambda: ej.decode(RGB, dtype="bogus", prefer="cpu"), lambda: ej.decode_batch([RGB], dtype="bogus")):
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError("dtype not checked")
    comps = [(7, 1, 1)] * 16384
    d = siz_only(64, 64, 64, 64, comps, extra=cod(4, 4, 1)) 
    try:
        jp, cs = csp.parse(d)
    except csp.CodestreamError:
        return                                            # refused even earlier
    t = __import__("time").perf_counter()
    try:
        _host.support_check(jp, cs)
    except csp.Unsupported as e:
        assert "16,384 tile-components" in str(e) or "512 components" in str(e)
    else:
        raise AssertionError("not declined")
    assert __import__("time").perf_counter() - t < 1.0


def test_palette_scan_is_linear():
    """The non-canonical palette scan (_codestream.jp2_palette_anywhere) reads at most 255 cmap entries per tag: a
    file full of cmap tags no longer stalls the memory limit (audit 5: 2 s at 66 KB, unbounded). It also reads a
    pclr with an XL header."""
    from exact_jpeg2000_metal import _codestream as csp
    colr = box(b"colr", bytes([1, 0, 0]) + struct.pack(">I", 16))
    d = jp2(RGB, after_jp2h=colr + box(b"free", (b"\xff\xff\xff\xffcmap") * 32768))      # 256 KiB of tags
    assert not csp.jp2_canonical(d)
    t = time.perf_counter()
    g = ej._guard(d)
    assert time.perf_counter() - t < 0.5 and g is not None and not g.wide
    same_as_openjpeg(d)
    body = struct.pack(">HB", 4, 3) + bytes([0x87, 0x87, 0x87]) + bytes(12)
    xl = struct.pack(">I", 1) + b"pclr" + struct.pack(">II", 0, 16 + len(body)) + body
    assert csp.jp2_palette_anywhere(xl + bytes(8), len(xl)) == (3, True)


def test_declines_openjpeg_decodes():
    """Layouts OpenJPEG decodes that the header parse used to label as failing in OpenJPEG: a box ignored before ftyp
    sets JP2_STATE_UNKNOWN, which includes the ftyp bit, and an XL length on a jp2h sub-box. They decline now
    (decode() gives OpenJPEG's values on every side)."""
    from exact_jpeg2000_metal import _codestream as csp
    sig = box(b"jP  ", b"\r\n\x87\n")
    colr = box(b"colr", bytes([1, 0, 0]) + struct.pack(">I", 16))
    ihdr = box(b"ihdr", struct.pack(">IIHBBBB", 96, 160, 3, 7, 7, 0, 0))
    xlcolr = struct.pack(">I", 1) + b"colr" + struct.pack(">II", 0, 16 + 7) + bytes([1, 0, 0]) + struct.pack(">I", 16)
    ftyp = box(b"ftyp", b"jp2 \x00\x00\x00\x00jp2 ")
    for d in (sig + colr + box(b"jp2h", ihdr + colr) + box(b"jp2c", RGB),
              sig + colr + box(b"free", b"") + box(b"jp2h", ihdr + colr) + box(b"jp2c", RGB),
              sig + ftyp + box(b"jp2h", ihdr + xlcolr) + box(b"jp2c", RGB)):
        try:
            csp.parse(d)
        except csp.Unsupported:
            pass
        else:
            raise AssertionError("not declined")
        same_as_openjpeg(d)


def cdef_box():
    return box(b"cdef", struct.pack(">HHHH", 1, 0, 0, 1))


def test_silent_box_refusals():
    """OpenJPEG's JP2 box readers that fail without a message (pclr entries past the end of the box, a second cdef):
    the limit's walk predicts each refusal, so fuzzing does not count the silence as a missed allocation."""
    from exact_jpeg2000_metal import _codestream as csp
    short = jp2(RGB, jp2h_extra=pclr([7], [[i] for i in range(256)])[:-10] + cmap(1))
    short = short.replace(struct.pack(">I", 8 + 3 + 1 + 256) + b"pclr", struct.pack(">I", 8 + 3 + 1 + 246) + b"pclr")
    cdef = box(b"cdef", struct.pack(">HHHH", 1, 0, 0, 1))
    twice = jp2(RGB, jp2h_extra=cdef + cdef)
    for data in (short, twice):
        assert csp.jp2_for_guard(data) is None
        try:
            _openjpeg.decode(data)
        except _openjpeg.OpenJPEGError as e:
            assert _openjpeg.SILENT in str(e), str(e)
        else:
            raise AssertionError("OpenJPEG decoded a box layout its box readers refuse")
    once = jp2(RGB, jp2h_extra=cdef)                                     # one cdef: read, and decoded
    assert csp.jp2_for_guard(once) is not None


def test_batch_holds_the_sum():
    """Two files that fit the limit one at a time but not together: both decoded, never both in OpenJPEG at once;
    with room for both, the same call runs them together (so the test can see an overlap)."""
    g = ej._guard(RGB, "narrow").need
    want = h(ej.decode(RGB, prefer="cpu"))
    saved = ej.MAX_IMAGE_BYTES
    for limit, may_overlap in ((int(1.5 * g), False), (3 * g, True)):
        live = {"now": 0, "max": 0}
        lock = threading.Lock()

        def wrap(real):
            def f(data, dtype, threads, why, guard=False):
                with lock:
                    live["now"] += 1
                    live["max"] = max(live["max"], live["now"])
                try:
                    time.sleep(0.3)
                    return real(data, dtype, threads, why, guard=guard)
                finally:
                    with lock:
                        live["now"] -= 1
            return f
        try:
            ej.MAX_IMAGE_BYTES = limit
            with patched(ej, "_cpu", wrap):
                out = ej.decode_batch([RGB, bytes(RGB)], prefer="cpu", cpu_workers=2)
        finally:
            ej.MAX_IMAGE_BYTES = saved
        assert all(isinstance(o, ej.Image) and h(o) == want for o in out), out
        assert live["max"] == (2 if may_overlap else 1), (limit, live)


def test_signed_palette_channel():
    """A signed 8-bit palette channel whose entries are all 0xFF: OpenJPEG gives 255, so decode() gives 255 as
    int32 (int8 would wrap it to -1), on every side; an unsigned palette keeps its narrow type."""
    data = jp2(RGB, jp2h_extra=pclr([0x87], [[0xFF]] * 256) + cmap(1))
    ref = _openjpeg.decode(data)
    assert ref.info[0]["sgnd"] == 1 and int(ref.comps[0].max()) == 255
    img = same_as_openjpeg(data)
    assert img.components[0].dtype == np.int32 and int(img.components[0].max()) == 255
    assert ej.decode(data, dtype="int32", prefer="cpu").components[0].dtype == np.int32
    plain = jp2(RGB, jp2h_extra=pclr([0x07], [[i] for i in range(256)]) + cmap(1))
    img = same_as_openjpeg(plain)
    assert img.components[0].dtype == np.uint8


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
