"""The README's charts, drawn from one results folder (bench/reproduce.py writes one) to the project's chart rules
(bench/barchart.py).

python3 bench/charts.py --results <folder> --out <dir>

Writes <dir>/*.png and <dir>/values.json: per chart its PNG's SHA-256 and its bars. tools/doc_numbers.py recomputes
the bars from the release folder (bars() below) and fails when docs/images holds a chart that does not match.
Speed charts use the openly licensed sets only (the WG04 samples, licence not stated, are in tables); the exactness
chart's second group covers every gate file, whatever its licence, and says so.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tools"))

import barchart  # noqa: E402
import doc_numbers as dn  # noqa: E402


def specs(folder):
    """[(png name, title, subtitle, better, axis label, groups, notes)], from the folder's results."""
    dn.use_results(folder)
    run = json.load(open(os.path.join(folder, "run.json")))
    chip = run.get("chip") or run.get("machine", {}).get("chip") or "Apple silicon"
    t = dn.threads()
    mac = run.get("device", {}).get("environment", {}).get("macos_version", "?")
    io = f"Apple ImageIO (macOS {mac})"
    out = []
    # exactness: decode() is identical on every file OpenJPEG decodes (the decode() gate, api_auto.json); ImageIO's
    # classes come from imageio_exact.json, over the same files
    gi = dn.io_decoded(dn.imageio_classes())
    go = dn.io_decoded(dn.imageio_classes(dn.OPEN_EXACT_SETS))
    api = json.load(open(os.path.join(folder, "validate", "api_auto.json")))["counts"]
    assert api["identical"] == len(gi), "the decode() gate and the ImageIO run cover different files"
    out.append(("exactness.png", "Files decoded to OpenJPEG 2.5.4's exact samples",
                f"OpenJPEG 2.5.4 built with -ffp-contract=off is the reference; {chip}",
                "higher", "files identical, sample for sample",
                [(f"the {len(go):,} open gate files (photo sets, Sentinel-2)", [
                    ("ours", "exact-jpeg2000-metal, decode()", float(len(go))),
                    ("imageio", io, float(dn.io_identical(go)))]),
                 (f"all {len(gi):,} gate files OpenJPEG decodes (any licence)", [
                    ("ours", "exact-jpeg2000-metal, decode()", float(api["identical"])),
                    ("imageio", io, float(dn.io_identical(gi)))])],
                ["ImageIO with default options: identical, or identical after a change of form that keeps every value",
                 "(bench/imageio_compare.py). Open lossy files: ImageIO differs from OpenJPEG by 1 or 2 levels;",
                 "the standard does not require lossy decoders to match each other exactly.",
                 "decode(): every file of the decode() gate (bench/api_gate.py) is identical."]))
    # one image at a time: the 39 MP photo
    groups = []
    for coding, s in (("lossless", "ladder-L-rgb8"), ("lossy", "ladder-Y-rgb8")):
        r = dn.biggest(s)
        groups.append((f"{coding}, {round(r['mp'])} MP photo", [
            ("ours", "exact-jpeg2000-metal, decode()", dn.r1(r["api_ms"])),
            ("opj_all", f"OpenJPEG 2.5.4, {t} threads", dn.r1(r["opj_all_ms"])),
            ("imageio", io, dn.r1(r["imageio_ms"])),
            ("opj_1", "OpenJPEG 2.5.4, 1 thread", dn.r1(r["opj_1_ms"]))]))
    out.append(("decode-time.png", "Decode time, one image at a time", f"RGB 8-bit; {chip}; ImageIO with default options", "lower",
                "milliseconds per image", groups, []))
    # many images at once
    b = dn.batch_rows()
    c = json.load(open(os.path.join(folder, "batch.json")))["cpu_count"]
    for png, folder_, title in (("batch-sentinel2.png", "sentinel2", "Sentinel-2: 5 bands of one product"),
                                ("batch-photos.png", "generated/batchset/L-rgb8/4MP", "64 photos of 4 MP, lossless"),
                                ("batch-ct.png", "medical-series/ct-lidc0001/L", "CT series: 133 slices, lossless")):
        ms = b[folder_]["ms"]
        out.append((png, title, f"every file of the set at once; {chip}; ImageIO with default options", "lower", "milliseconds for the whole set",
                    [("", [("ours", "exact-jpeg2000-metal, decode_batch", dn.r1(ms["batch"])),
                           ("opj_all", f"OpenJPEG 2.5.4, {c} files at once", dn.r1(ms["cpu_all_cores"])),
                           ("imageio", f"{io}, {c} files at once", dn.r1(ms["imageio_all_cores"]))])],
                    []))
    return out


def bars(folder):
    return {s[0]: [[g, name, v] for g, bs in s[5] for _, name, v in bs] for s in specs(folder)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    folder = os.path.abspath(a.results)
    vals = {"release": os.path.basename(folder), "charts": {}}
    for png, title, sub, better, axis, groups, notes in specs(folder):
        fmt = (lambda v: f"{v:,.0f}") if png == "exactness.png" else barchart.fmt
        vals["charts"][png] = barchart.hbar(os.path.join(a.out, png), title, sub, better, axis, groups, notes,
                                            value_fmt=fmt)
        print("wrote", png)
    with open(os.path.join(a.out, "values.json"), "w") as fh:
        json.dump(vals, fh, indent=1)


if __name__ == "__main__":
    main()
