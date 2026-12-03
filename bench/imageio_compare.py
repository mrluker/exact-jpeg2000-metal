"""Apple ImageIO's JPEG 2000 decoder against OpenJPEG 2.5.4: how many files it decodes to the same samples.

python -I bench/imageio_compare.py exact --lib <libopenjp2 2.5.4, -ffp-contract=off> --out <json> [--sets a,b]
python -I bench/imageio_compare.py depth --lib <...> --out <json> [--sets a,b]

exact: ImageIO with default options (mode "default" below). depth: every gate file deeper than 8 bits through each
way of asking for its samples (ej2k_imageio.m): default options; kCGImageSourceShouldAllowFloat;
kCGImageSourceDecodeRequest = kCGImageSourceDecodeToHDR; the default image drawn into a 16-bit-per-component
CGBitmapContext in its own colour space; Core Image (no colour spaces, float working format) rendered to 16-bit RGBA.
For each: the bits per component returned and whether the values carry more than 8 bits.

ImageIO is called through bench/imageio/ej2k_imageio.m (built on first use into bench/imageio/build, not part of the
package). With default options: CGImageSourceCreateWithData, CGImageSourceCreateImageAtIndex(0), and the image's own
pixel bytes (CGDataProviderCopyData: no colour conversion and no redraw by this script). ImageIO is an outside decoder with its
own output form, so each file falls in one class:
- "identical": every channel equals OpenJPEG's component, sample for sample;
- "identical_rescaled": equal after a change of form that keeps every sample's value: signed samples offset by
  2^(prec-1), and/or OpenJPEG's samples widened from their precision to ImageIO's 8 or 16 bits, by a shift
  (v << (bits - prec)) or by scaling (round or floor of v * (2^bits - 1) / (2^prec - 1));
- "reduced": ImageIO returns fewer bits than the file holds (e.g. 12-bit samples as 8 bits), and its samples equal
  OpenJPEG's narrowed one of the ways above (a plain or rounded shift, or scaling, with the offset for signed
  samples): precision lost in the output form, and no other difference seen at that precision;
- "colour_converted": OpenJPEG's library reports sYCC, e-sYCC or CMYK and leaves the samples as coded, and ImageIO
  returns them converted (e.g. to RGB), so they cannot be compared sample for sample;
- "different": the same layout, but some samples differ under every form above (recorded: the share of samples
  that differ and the largest difference, after the closest form);
- "layout": no channel-for-channel comparison is possible (ImageIO returns another number of channels or another
  size, e.g. subsampled chroma upsampled, a palette expanded, YCC converted to RGB, or premultiplied alpha);
- "imageio_failed": ImageIO returns no image (OpenJPEG decodes it);
- "both_reject" / "imageio_only": OpenJPEG rejects the file, and ImageIO does too / decodes it anyway.
Timing: bench/bench.py (one file at a time) and bench/batch_bench.py (many at once) time ImageIO with this
module's imageio_decode, from the file's bytes in memory to its pixels copied out (CGDataProviderCopyData), which is
how a program gets at them.
"""
import argparse
import collections
import ctypes
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

import corpus  # noqa: E402
from exact_jpeg2000_metal import _openjpeg  # noqa: E402

P = time.perf_counter
SRC = os.path.join(HERE, "imageio", "ej2k_imageio.m")
LIB = os.path.join(HERE, "imageio", "build", "libej2k_imageio.dylib")
FORMS = ("raw", "shift", "rshift", "scale", "fscale", "offset", "offset_shift", "offset_rshift", "offset_scale",
         "offset_fscale")
ALPHA = {0: "none", 1: "premultiplied_last", 2: "premultiplied_first", 3: "last", 4: "first", 5: "skip_last",
         6: "skip_first", 7: "only"}


class Info(ctypes.Structure):
    _fields_ = [(k, ctypes.c_int32) for k in ("width", "height", "bits_per_component", "bits_per_pixel",
                                              "bytes_per_row", "alpha_info", "byte_order", "is_float",
                                              "color_model", "color_components", "images", "status")]


_lib = None


def lib():
    global _lib
    if _lib is None:
        if not os.path.exists(LIB) or os.path.getmtime(LIB) < os.path.getmtime(SRC):
            os.makedirs(os.path.dirname(LIB), exist_ok=True)
            subprocess.run(["clang", "-O2", "-fobjc-arc", "-dynamiclib", "-fvisibility=hidden",
                            "-mmacosx-version-min=14.0", "-framework", "Foundation", "-framework", "ImageIO",
                            "-framework", "CoreGraphics", "-framework", "CoreImage", "-o", LIB, SRC], check=True)
        _lib = ctypes.CDLL(LIB)
        _lib.ejio_decode_mode.restype = ctypes.c_void_p
        _lib.ejio_decode_mode.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int, ctypes.POINTER(Info)]
        _lib.ejio_bytes.restype = ctypes.c_void_p
        _lib.ejio_bytes.argtypes = [ctypes.c_void_p]
        _lib.ejio_length.restype = ctypes.c_size_t
        _lib.ejio_length.argtypes = [ctypes.c_void_p]
        _lib.ejio_release.argtypes = [ctypes.c_void_p]
    return _lib


MODES = {"default": 0, "float": 1, "hdr": 2, "redraw16": 3, "coreimage": 4}


def imageio_decode(data, mode="default"):
    """(info dict, pixel bytes) or (info dict, None) when ImageIO returns no image. mode: MODES (ej2k_imageio.m)."""
    L = lib()
    inf = Info()
    h = L.ejio_decode_mode(data, len(data), MODES[mode], ctypes.byref(inf))
    d = {k: getattr(inf, k) for k, _ in Info._fields_}
    if not h:
        return d, None
    try:
        px = ctypes.string_at(L.ejio_bytes(h), L.ejio_length(h))
    finally:
        L.ejio_release(h)
    return d, px


def channels(d, px, little):
    """ImageIO's pixels as a list of (h, w) int64 arrays, alpha included, skipped bytes dropped; plus alpha kind."""
    bpc, bpp = d["bits_per_component"], d["bits_per_pixel"]
    if d["is_float"] or bpc not in (8, 16) or bpp % bpc:
        return None
    dt = np.uint8 if bpc == 8 else np.dtype("<u2" if little else ">u2")
    n = bpp // bpc
    w, h, row = d["width"], d["height"], d["bytes_per_row"]
    a = np.frombuffer(px, np.uint8)[: h * row].reshape(h, row)[:, : w * bpp // 8].copy()
    a = a.view(dt).reshape(h, w, n).astype(np.int64)
    kind = ALPHA.get(d["alpha_info"], "?")
    chans = [a[:, :, k] for k in range(n)]
    if d["color_model"] == -2:                # Core Image's RGBA16: gray in R, RGB in R, G, B, alpha last
        return chans, "coreimage"
    if kind in ("skip_last", "skip_first"):
        chans = chans[:-1] if kind == "skip_last" else chans[1:]
    elif kind in ("first", "premultiplied_first"):
        chans = chans[1:] + chans[:1]                       # alpha last, as OpenJPEG's components usually are
    return chans, kind


def classify(ref, d, px, flip=False):
    """(class, detail) of one file both decoders returned an image for."""
    comps = ref.comps
    detail = {"imageio": {k: d[k] for k in ("width", "height", "bits_per_component", "bits_per_pixel",
                                            "alpha_info", "byte_order", "color_model", "color_components")},
              "openjpeg": {"components": len(comps), "sizes": sorted({c.shape for c in comps}),
                           "prec": sorted({i["prec"] for i in ref.info}),
                           "signed": any(i["sgnd"] for i in ref.info), "color_space": ref.color_space}}
    detail["openjpeg"]["sizes"] = [list(s) for s in detail["openjpeg"]["sizes"]]
    best = None
    # byte order: CoreGraphics' default for 16-bit components is big-endian; a little-endian flag says otherwise
    orders = [d["byte_order"] == 4096] if d["byte_order"] in (4096, 12288) else [False, True]
    for little in orders:
        got = channels(d, px, little)
        if got is None:
            return "layout", dict(detail, why="float or unusual component size")
        chans, kind = got
        if kind == "coreimage":
            opaque = all(int(chans[3].min()) == 65535 for _ in [0])
            chans = chans[:1] if len(comps) == 1 else chans[:3] if len(comps) == 3 and opaque else chans
            kind = "none"
            if flip:
                chans = [c[::-1] for c in chans]
        if len(chans) != len(comps) or any(c.shape != ch.shape for c, ch in zip(comps, chans)):
            return "layout", dict(detail, why=f"{len(chans)} channels of {chans[0].shape if chans else None}, "
                                              f"alpha {kind}")
        if kind.startswith("premultiplied"):
            return "layout", dict(detail, why="premultiplied alpha")
        bits = d["bits_per_component"]
        for form in FORMS:
            ok, ndiff, maxd, total = True, 0, 0, 0
            for c, inf, ch in zip(comps, ref.info, chans):
                v = c.astype(np.int64)
                p = inf["prec"]
                if "offset" in form:
                    if not inf["sgnd"]:
                        ok = False
                        break
                    v = v + (1 << (p - 1))
                if form.endswith("shift") or form.endswith("scale"):
                    if p == bits or (form.endswith("rshift") and p < bits):
                        ok = False
                        break
                    m, q = (1 << bits) - 1, (1 << p) - 1
                    if form.endswith("rshift"):       # down, rounded: (v + 2^(p-bits-1)) >> (p - bits), clamped
                        v = np.minimum((v + (1 << (p - bits - 1))) >> (p - bits), m)
                    elif form.endswith("shift"):      # up: v << (bits - p); down: v >> (p - bits)
                        v = v << (bits - p) if p < bits else v >> (p - bits)
                    elif form.endswith("fscale"):     # floor(v * (2^bits - 1) / (2^p - 1))
                        v = v * m // q
                    else:                             # round(v * (2^bits - 1) / (2^p - 1))
                        v = (v * m * 2 + q) // (2 * q)
                diff = np.abs(v - ch)
                ndiff += int(np.count_nonzero(diff))
                maxd = max(maxd, int(diff.max()) if diff.size else 0)
                total += diff.size
            if not ok:
                continue
            if ndiff == 0:
                if form == "raw":
                    cls = "identical"
                elif any(i["prec"] > bits for i in ref.info) and form != "offset":
                    cls = "reduced"
                else:
                    cls = "identical_rescaled"
                return cls, dict(detail, form=form, little_endian=little)
            cand = (ndiff, maxd, form, little, total)
            if best is None or cand < best:
                best = cand
    ndiff, maxd, form, little, total = best
    if ref.color_space in (3, 4, 5):          # OPJ_CLRSPC_SYCC, _EYCC, _CMYK: OpenJPEG's library leaves them as coded
        return "colour_converted", dict(detail, why=f"OpenJPEG colour space {ref.color_space}; ImageIO returns "
                                                    f"colour model {d['color_model']}", samples_differing=ndiff,
                                        max_abs_diff=maxd)
    return "different", dict(detail, closest_form=form, little_endian=little, samples_differing=ndiff,
                             share_differing=round(ndiff / max(total, 1), 6), max_abs_diff=maxd)


def exact(a):
    _openjpeg.load(a.lib)
    sets = [s for s in a.sets.split(",") if s]
    rows, counts = [], collections.Counter()
    by_set = collections.defaultdict(collections.Counter)
    t0 = P()
    for st, path in corpus.files(sets):
        data = open(path, "rb").read()
        try:
            ref = _openjpeg.decode(data)
        except _openjpeg.OpenJPEGError:
            ref = None
        d, px = imageio_decode(data)
        if ref is None:
            cls, detail = ("both_reject" if px is None else "imageio_only"), {"imageio_status": d["status"]}
        elif px is None:
            cls, detail = "imageio_failed", {"imageio_status": d["status"]}
        else:
            cls, detail = classify(ref, d, px)
        counts[cls] += 1
        by_set[st][cls] += 1
        rows.append({"set": st, "file": os.path.relpath(path, corpus.ROOT), "class": cls, **detail})
    res = {"files": len(rows), "classes": dict(counts), "by_set": {k: dict(v) for k, v in by_set.items()},
           "seconds": round(P() - t0, 1), "rows": rows}
    write(a.out, res)
    print(f"{len(rows)} files: {dict(counts)}")
    for k, v in by_set.items():
        print(f"  {k}: {dict(v)}")


def depth(a):
    """Every gate file deeper than 8 bits, through each way of asking ImageIO for its samples (MODES): the bits per
    component returned, and whether they carry more than 8 bits (a 16-bit result whose every value is a multiple
    of 257 is 8-bit data widened, v * 257)."""
    _openjpeg.load(a.lib)
    rows = []
    summary = {m: collections.Counter() for m in MODES}
    t0 = P()
    for st, path in corpus.files([s for s in a.sets.split(",") if s]):
        data = open(path, "rb").read()
        try:
            ref = _openjpeg.decode(data)
        except _openjpeg.OpenJPEGError:
            continue
        prec = max(i["prec"] for i in ref.info)
        if prec <= 8:
            continue
        row = {"set": st, "file": os.path.relpath(path, corpus.ROOT), "prec": prec, "modes": {}}
        for m in MODES:
            d, px = imageio_decode(data, m)
            if px is None:
                row["modes"][m] = {"status": d["status"]}
                summary[m]["no image"] += 1
                continue
            r = {"bits": d["bits_per_component"], "float": bool(d["is_float"])}
            got = channels(d, px, d["byte_order"] == 4096 or d["bits_per_component"] == 8)
            if got is not None and not d["is_float"]:
                v = np.concatenate([c.ravel() for c in got[0]])
                r["more_than_8_bits"] = bool(d["bits_per_component"] > 8 and (v % 257).any())
                r["class"] = classify(ref, d, px)[0]
            else:
                r["more_than_8_bits"] = None
            row["modes"][m] = r
            summary[m]["more than 8 bits" if r["more_than_8_bits"] else
                       "8 bits or fewer" if r["more_than_8_bits"] is False else "float: not checked"] += 1
        rows.append(row)
    res = {"files": len(rows), "modes": {m: dict(c) for m, c in summary.items()},
           "macos": __import__("platform").mac_ver()[0], "seconds": round(P() - t0, 1), "rows": rows}
    write(a.out, res)
    print(f"{len(rows)} files deeper than 8 bits; per mode: {res['modes']}")


def write(path, res):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(res, fh, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("exact", "depth"))
    ap.add_argument("--lib", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", default="")
    a = ap.parse_args()
    {"exact": exact, "depth": depth}[a.mode](a)


if __name__ == "__main__":
    main()
