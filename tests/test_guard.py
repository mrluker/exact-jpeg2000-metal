"""The memory limit (__init__._guard) on crafted headers, and the palette rule of the "narrow" output.

- Headers whose image buffers are small but whose other OpenJPEG allocations are not: 65,535 tiles of 1,000
  components (about 71 GB of per-tile structures from a header of 3 KB), and a JP2 palette of 255 channels (one
  full-size plane per channel). Both are refused before OpenJPEG is called.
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
from exact_jpeg2000_metal import _openjpeg  # noqa: E402
from test_batch import BASE  # noqa: E402
from test_failures import huge_header, patched  # noqa: E402
from test_pool import h  # noqa: E402

RGB = BASE[0]                                   # 3 components, 8-bit, 160 x 96


def box(t, body):
    return struct.pack(">I", 8 + len(body)) + t + body


def siz_only(xsiz, ysiz, tw, th, comps):
    """A main header with SOC, SIZ (comps: (Ssiz, XRsiz, YRsiz) each) and EOC: enough for the limit to read."""
    body = struct.pack(">HIIIIIIIIH", 0, xsiz, ysiz, 0, 0, tw, th, 0, 0, len(comps))
    body += b"".join(bytes(c) for c in comps)
    return b"\xff\x4f\xff\x51" + struct.pack(">H", 2 + len(body)) + body + b"\xff\xd9"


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
    assert need >= 65535 * 1000 * ej.OPJ_TCCP_BYTES, need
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
        assert ej._image_bytes(make(big), "narrow") == ej._image_bytes(big, "narrow"), name
        refused(make(big))
        img = same_as_openjpeg(make(RGB))                         # OpenJPEG reads these; decode() equals it
        assert img.path == "cpu", name
    assert cs_at > 0


def test_palette_outside_jp2h():
    cs = siz_only(8192, 8192, 8192, 8192, [(7, 1, 1)])
    pal = pclr([7] * 255, [[0] * 255]) + cmap(255)
    after = jp2(cs, 8192, 8192, 1, after_jp2h=pal)                 # OpenJPEG reads it (with a warning)
    before = jp2(cs, 8192, 8192, 1, before_jp2h=pal)               # OpenJPEG skips it
    plain = ej._image_bytes(jp2(cs, 8192, 8192, 1), "narrow")
    assert ej._image_bytes(after, "narrow") >= plain + 255 * 8192 * 8192 * 4
    assert ej._image_bytes(before, "narrow") == plain
    refused(after)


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
