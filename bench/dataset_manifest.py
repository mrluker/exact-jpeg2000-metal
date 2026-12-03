"""Every data file the tests and benchmarks read, with where it comes from, its licence and its SHA-256.

python bench/dataset_manifest.py --out bench/datasets.json [--data <data root>] [--downloads <downloads dir>]

One entry per file: dataset, path (relative to the data root, or to the downloads folder for the satellite downloads),
bytes, SHA-256, kind ("downloaded" from a public URL, "extracted" from a downloaded archive or file, or "made" by a
script of this repository from downloaded inputs), the source URL or the maker and its input, and the licence tag of
DATASETS (docs/DATASETS.md explains each). "headline" says whether the file may count in headline claims: only files
of openly licensed sources do.
"""
import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import corpus                                          # noqa: E402

OPJ_DATA = "openjpeg-data/openjpeg-data-39524bd3a601d90ed8e0177559400d23945f96a9"
OPJ_DATA_URL = "https://github.com/uclouvain/openjpeg-data/archive/39524bd3a601d90ed8e0177559400d23945f96a9.zip"
WG04_URL = "ftp://medical.nema.org/MEDICAL/Dicom/DataSets/WG04/compsamples_j2k.tar"
GCS = "https://storage.googleapis.com/gcp-public-data-sentinel-2/"
TCIA = "https://services.cancerimagingarchive.net/nbia-api/services/v1/getImage?SeriesInstanceUID="
IC = "https://imagecompression.info/test_images/"

# dataset -> (licence tag, headline?)
DATASETS = {
    "generated": ("imagecompression-info", True),       # crops and encodes of the imagecompression.info photos
    "sentinel2": ("copernicus", True),
    "medical-series": ("tcia-cc-by", True),
    "wg04": ("unstated", False),                        # NEMA DICOM WG04 samples: public download, no licence stated
    "conformance": ("itu-t803", False),                 # ITU-T T.803 suite via openjpeg-data (terms being checked)
    "nonregression": ("unstated", False),               # OpenJPEG's non-regression files (bug reports)
    "heritage-loc": ("loc-free-to-use", True),         # Library of Congress "Maps of Cities" Free to Use set
    "heritage-ia": ("ia-not-in-copyright-us", True),   # Internet Archive book, public domain in the US (pre-1929)
}
IA_BOOK = "https://archive.org/download/specimensofborde00ameriala/specimensofborde00ameriala_jp2.zip"
S2_PRODUCTS = {
    "sentinel2-T33UWP-20230711": "tiles/33/U/WP/S2B_MSIL1C_20230711T094549_N0509_R079_T33UWP_20230711T115143.SAFE/"
                                 "GRANULE/L1C_T33UWP_A033138_20230711T094803/IMG_DATA/",
    "sentinel2-T33UWP-20230711-L1C-rest": "tiles/33/U/WP/S2B_MSIL1C_20230711T094549_N0509_R079_T33UWP_20230711T115143."
                                          "SAFE/GRANULE/L1C_T33UWP_A033138_20230711T094803/IMG_DATA/",
    "sentinel2-T31TCJ-20240713-L1C": "tiles/31/T/CJ/S2B_MSIL1C_20240713T104619_N0510_R051_T31TCJ_20240713T125331.SAFE/"
                                     "GRANULE/L1C_T31TCJ_A038401_20240713T105851/IMG_DATA/",
    "sentinel2-T33UWP-20230711-L2A": "L2/tiles/33/U/WP/S2B_MSIL2A_20230711T094549_N0509_R079_T33UWP_20230711T124025.SAFE/"
                                     "GRANULE/L2A_T33UWP_A033138_20230711T094803/IMG_DATA/",
}
TCIA_SERIES = {"ct-lidc0001": "1.3.6.1.4.1.14519.5.2.1.6279.6001.179049373636438705059720603192",
               "mr-upenn-perf": "1.3.6.1.4.1.14519.5.2.1.202685500194820733902722321770171989719",
               "mr-upenn-t2": "1.3.6.1.4.1.14519.5.2.1.179890292978753819584197741746287159209"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def entry(dataset, rel, path, kind, source):
    lic, head = DATASETS[dataset]
    return dict(dataset=dataset, path=rel, bytes=os.path.getsize(path), sha256=sha(path), kind=kind, source=source,
                licence=lic, headline=head)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=corpus.ROOT)
    ap.add_argument("--downloads", default=os.environ.get("EJ2K_DOWNLOADS") or os.path.join(os.path.dirname(HERE), "downloads"))
    a = ap.parse_args()
    D = a.data
    out = []
    gen_manifest = {m["file"]: m for m in json.load(open(os.path.join(D, "generated", "manifest.json")))}
    for setname, p in corpus.files():
        rel = os.path.relpath(p, D).replace("\\", "/")
        if setname == "generated":
            sub = rel[len("generated/"):]
            m = gen_manifest.get(sub)
            if m:
                src = f"bench/make_generated.py: {m['group']} {m.get('setting', '')} from {m['source']} ({IC})"
            elif sub.startswith("sizes/"):
                src = f"bench/make_sizes.py from big_building ({IC}rgb8bit.zip)"
            elif sub.startswith("bpp/"):
                src = f"bench/make_bpp.py from big_building ({IC}rgb8bit.zip)"
            elif sub.startswith("batchset/"):
                src = f"bench/make_batchset.py from the 14 photos ({IC}rgb8bit.zip)"
            else:
                src = f"bench/make_generated.py ({IC})"
            out.append(entry("generated", rel, p, "made", src))
        elif setname == "medical":
            out.append(entry("wg04", rel, p, "extracted", f"tools/dicom_j2k.py from {WG04_URL}"))
        elif setname == "satellite":
            out.append(entry("sentinel2", rel, p, "downloaded",
                             GCS + S2_PRODUCTS["sentinel2-T33UWP-20230711"] + os.path.basename(p)))
        elif setname in ("conformance", "nonregression"):
            out.append(entry(setname, rel, p, "extracted",
                             f"{OPJ_DATA_URL} : {rel[len(OPJ_DATA) + 1:] if rel.startswith(OPJ_DATA) else rel}"))
    for folder, pre in S2_PRODUCTS.items():
        d = os.path.join(a.downloads, folder)
        if folder == "sentinel2-T33UWP-20230711" or not os.path.isdir(d):
            continue                                          # the first is the corpus's satellite set, above
        for root, _, fs in os.walk(d):
            for f in sorted(fs):
                if f.endswith(".jp2"):
                    p = os.path.join(root, f)
                    rel = os.path.relpath(p, a.downloads).replace("\\", "/")
                    sub = os.path.relpath(root, d).replace("\\", "/")
                    url = GCS + pre + ("" if sub == "." else sub + "/") + f
                    out.append(entry("sentinel2", "downloads/" + rel, p, "downloaded", url))
    loc = os.path.join(a.downloads, "loc-maps-of-cities")
    if os.path.isdir(loc):
        rows = open(os.path.join(loc, "manifest.tsv"), encoding="utf-8").read().splitlines()[2:]
        for row in rows:
            f, _n, _sha, _chk, item, url, rights = row.split("	")
            out.append(entry("heritage-loc", f"downloads/loc-maps-of-cities/{f}", os.path.join(loc, f), "downloaded",
                             f"{url} (item {item}; rights: {rights})"))
    book = os.path.join(D, "heritage", "ia-specimensofborde00ameriala")
    if os.path.isdir(book):
        for f in sorted(os.listdir(book)):
            out.append(entry("heritage-ia", f"heritage/ia-specimensofborde00ameriala/{f}", os.path.join(book, f),
                             "extracted", f"{IA_BOOK} : {f}"))
    ms = os.path.join(D, "medical-series")
    if os.path.isdir(ms):
        for name, uid in TCIA_SERIES.items():
            for kind in ("L", "Y"):
                d = os.path.join(ms, name, kind)
                for f in sorted(os.listdir(d)):
                    p = os.path.join(d, f)
                    out.append(entry("medical-series", f"medical-series/{name}/{kind}/{f}", p, "made",
                                     f"bench/make_medical.py {'lossless' if kind == 'L' else 'lossy -I -r 10'} "
                                     f"from {TCIA}{uid}"))
    summary = {}
    for e in out:
        s = summary.setdefault(e["dataset"], {"files": 0, "bytes": 0, "licence": e["licence"], "headline": e["headline"]})
        s["files"] += 1
        s["bytes"] += e["bytes"]
    json.dump({"summary": summary, "files": out}, open(a.out, "w"), indent=0)
    for k, v in summary.items():
        print(f"{k:16s} {v['files']:6d} files {v['bytes']:>14,} bytes  licence {v['licence']:22s} headline {v['headline']}")


if __name__ == "__main__":
    main()
