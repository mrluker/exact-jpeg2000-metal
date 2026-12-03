# Datasets

Every image the tests and benchmarks read, where it comes from, its licence, and how to get exactly the same bytes.
No image is stored in this repository. The data sets, their sources and the scripts that fetch and make them are
exact-gpu-jpeg2000's (MIT, the same author), copied here unchanged: `bench/fetch_datasets.py`, `bench/sources.json`
and `bench/datasets.json` (every file with its size, SHA-256, source and licence), and the `bench/make_*.py` scripts.
The texts below are that repository's, cut to the sets this one uses. A path those files mention that is not in
this repository (`docs/getting-started.md`, for one) is exact-gpu-jpeg2000's.

Headline claims (README, `docs/CLAIMS.md`) use only public sets whose stated terms allow use and redistribution:
the photo sets made from the imagecompression.info photographs (their terms allow free redistribution but not sale),
Sentinel-2 (Copernicus, free and open) and the TCIA series (CC BY). Sets whose licence is not stated (the DICOM WG04
samples) are tested and reported in tables of their own, never in a headline speed number; the conformance and
non-regression files are used for the gates only. The correctness counts (the gates) cover all 1,148 gate files,
whatever their licence.

## What each result reads

| result | files | sets |
|---|---|---|
| the gate, the `decode()` and `decode_batch` gates, ImageIO's exactness (`bench/gate.py`, `api_gate.py`, `batch_gate.py`, `imageio_compare.py`) | 1,148 | photo sets (`generated/`, 893 files), 5 Sentinel-2 bands, 40 WG04 samples, 57 conformance and 153 non-regression files |
| one image at a time (`bench/bench.py`, `bench/bench_files.tsv`) | 117 | 77 open (the 14 photographs in three codings, 18 crops of one photograph, 12 rates of one crop, 5 Sentinel-2 bands) and the 40 WG04 samples, reported apart |
| many at once (`bench/batch_bench.py`) | 13 folders | `generated/batchset/` (64 photos per size), the three TCIA series lossless and lossy, the 5 Sentinel-2 bands |
| fuzzing (`bench/fuzz.py`) | 84 seeds | small encodes made by `bench/make_generated.py --seeds-only` |

The 77 open benchmark files are OpenJPEG's own encodes (apart from the Sentinel-2 bands, made by ESA's encoder):
they test sizes, depths and rates more than other encoders or coding options; the gate corpus does that.

## Photo sets (`generated/`)

**Source.** The 8-bit RGB and 16-bit gray test photographs of imagecompression.info:
`https://imagecompression.info/test_images/rgb8bit.zip` and `.../gray16bit.zip`: fourteen images of 3.4 to 39 MP,
each in both sets.

**Terms (not an open licence: free redistribution, no sale).** The page grants "full redistribution and publication rights" on four conditions: the origin of the
pictures must not be misrepresented; altered versions must be plainly marked as such; the material must not be sold;
the notice must be kept with any distribution. Every file in `generated/` is an altered version (a crop and a JPEG 2000
encode) and is marked as such here. This repository does not redistribute them; the make script builds them from the
original archives.

**Attribution.** Test images from imagecompression.info (Rawzor); photographs by Pete Fraser, Tony Story, Wayne J.
Cosshall, David Coffin, Bruce Lindbloom, rawsamples.ch and raw.fotosite.pl. Crops and JPEG 2000 encodes made by
exact-gpu-jpeg2000's scripts (altered versions).

**Groups.**

| group | files | made by | what |
|---|---|---|---|
| `sizes/` | 18 | `bench/make_sizes.py` | centre crops of big_building at 0.06 to 16 MP, lossless and lossy (rate 20) |
| `bpp/` | 12 | `bench/make_bpp.py` | one 4 MP crop at 11 lossy rates and lossless |
| `ladder/` | 42 | `bench/make_generated.py` | every photo at full size: 8-bit RGB lossless and lossy, 16-bit gray lossless |
| `matrix/` | 267 | `bench/make_generated.py` | one coding feature per setting (tiles, precincts, progressions, layers, code-block styles, ROI, bit depths, subsampling...), on crops of three photos |
| `tiny/` | 42 | `bench/make_generated.py` | 1x1 to 257x255 images in six settings |
| `batchset/` | 512 | `bench/make_batchset.py` | 64 different crops of the photos at each of 0.06, 0.25, 1 and 4 MP, lossless and lossy |

All are encoded by OpenJPEG 2.5.4's `opj_compress` (built from the release source, `bench/sources.json`
`openjpeg-2.5.4`) with the arguments each script records; crops are at fixed positions (no randomness). `generated/manifest.json` records the
source photo, crop and encoder arguments of every matrix, tiny and ladder file.

## Sentinel-2 (`sentinel2/` and the downloads folder)

**Source.** Google Cloud's public copy of the Copernicus Sentinel-2 archive, `gcp-public-data-sentinel-2`, fetched
over HTTPS without an account; each file is checked against the size and MD5 the bucket lists, then by SHA-256.

| product | files | bytes |
|---|---|---|
| L1C T33UWP 2023-07-11, all 13 bands and TCI | 14 | 372,359,786 |
| L1C T31TCJ 2024-07-13, all 13 bands and TCI, processing baseline 05.10 | 14 | 721,971,033 |
| L2A T33UWP 2023-07-11, every band at 10, 20 and 60 m with AOT, WVP, SCL and TCI | 36 | 593,175,781 |

Five of the T33UWP L1C bands (B01, B02, B05, B08, TCI) are also part of the general benchmark and gate corpus.

**Licence and attribution.** Copernicus Sentinel data are free and open for any lawful use. Attribution:
"Contains modified Copernicus Sentinel data 2023" (T33UWP) and "... 2024" (T31TCJ); for results computed from the
unmodified files, "Copernicus Sentinel data 2023 / 2024, processed by ESA".

## Medical series (`medical-series/`)

**Source.** Three series from The Cancer Imaging Archive, fetched through its public NBIA API (no account, no data
use agreement), as uncompressed DICOM:

| series | slices | samples | collection, licence |
|---|---|---|---|
| CT, LIDC-IDRI-0001 (chest) | 133 | 512 x 512, signed 16-bit | LIDC-IDRI, CC BY 3.0, doi:10.7937/K9/TCIA.2015.LO9QL9SX |
| MR, UPENN-GBM-00001 perfusion (ep2d_perf) | 900 | 128 x 128, unsigned 12-bit | UPENN-GBM, CC BY 4.0, doi:10.7937/TCIA.709X-DN49 |
| MR, UPENN-GBM-00001 T2 SAG SPACE | 192 | 320 x 256, unsigned 16-bit | UPENN-GBM, CC BY 4.0, doi:10.7937/TCIA.709X-DN49 |

**Made here.** `bench/make_medical.py` reads each slice's pixel data (no DICOM library: a small reader for
uncompressed little-endian files) and encodes it with OpenJPEG 2.5.4's `opj_compress`, once lossless (defaults,
5/3) and once lossy (`-I -r 10`, 9/7), at the precision and signedness of the series (16 bits when a sample lies
outside BitsStored; samples are never clipped). Slices are numbered in InstanceNumber order. 2,450 files.

**Attribution.** As each collection's TCIA page asks (read 2026-12-01), the data citation with its DOI, and the
collection's publication:

- **LIDC-IDRI** (licence CC BY 3.0, https://creativecommons.org/licenses/by/3.0/). Data: Armato III, S. G.,
  McLennan, G., Bidaut, L., et al. (2015). Data From LIDC-IDRI [Data set]. The Cancer Imaging Archive.
  https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX. Publication: Armato SG 3rd, McLennan G, Bidaut L, et al. The Lung
  Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): a completed reference database of
  lung nodules on CT scans. Medical Physics 38: 915-931 (2011). https://doi.org/10.1118/1.3528204. The collection
  page also asks publications to acknowledge the National Cancer Institute and the Foundation for the National
  Institutes of Health for the free LIDC/IDRI database (its wording is on the page).
- **UPENN-GBM** (licence CC BY 4.0, https://creativecommons.org/licenses/by/4.0/). Data: Bakas, S., Sako, C., Akbari,
  H., et al. (2021). Multi-parametric magnetic resonance imaging (mpMRI) scans for de novo Glioblastoma (GBM) patients
  from the University of Pennsylvania Health System (UPENN-GBM) (Version 2) [Data set]. The Cancer Imaging Archive.
  https://doi.org/10.7937/TCIA.709X-DN49. Publication: Bakas, S., Sako, C., Akbari, H., et al. The University of
  Pennsylvania glioblastoma (UPenn-GBM) cohort: advanced MRI, clinical, genomics, & radiomics. Scientific Data 9
  (2022). https://doi.org/10.1038/s41597-022-01560-7.
- Both pages refer to TCIA's Data Usage Policy and Restrictions
  (https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/); neither needs a data use agreement.
  The archive itself: Clark K. et al., "The Cancer Imaging Archive (TCIA): Maintaining and Operating a Public
  Information Repository", Journal of Digital Imaging 26(6), 2013.

## DICOM WG04 compression samples (`nema-j2k/`): own table, not in headline claims

**Source.** `ftp://medical.nema.org/MEDICAL/Dicom/DataSets/WG04/compsamples_j2k.tar` (DICOM Working Group 4 sample
images, 2004: CT, MR, mammography, radiography, ultrasound, nuclear medicine, secondary capture, visible light, angiography;
each lossless and lossy JPEG 2000). `tools/dicom_j2k.py` extracts the codestream of each file; 40 codestreams.

**Licence.** None stated. The README describes the set as samples "to test and demonstrate implementation"; neither it
nor anything else found gives terms of use. The files are public and anyone can fetch them, so the results are
reproducible, but they are reported in their own table and do not count in headline claims.

## Conformance and non-regression files (openjpeg-data): gates only

**Source.** `https://github.com/uclouvain/openjpeg-data`, commit 39524bd3a601d90ed8e0177559400d23945f96a9:
`input/conformance` (57 files: the ITU-T T.803 | ISO/IEC 15444-4 conformance codestreams) and `input/nonregression`
(153 files collected from OpenJPEG bug reports).

**Licence.** The repository has no licence file. The conformance codestreams are published by ITU as a free download
(`https://www.itu.int/wftp3/Public/t/testsignal/SpeImage/T803/`); ITU's site terms allow personal, educational and
non-commercial use and require written permission to redistribute. The non-regression files have no stated terms.
Both are used for exactness gates and reported as such; neither counts in headline claims.

## Heritage sets: fetched, not used by any result here

`bench/fetch_datasets.py` also fetches two sets exact-gpu-jpeg2000 uses, so that the data folder is the same for
both repositories: `heritage-loc`, 48 maps from the Library of Congress "Maps of Cities" collection (free to use and
reuse unless a rights advisory says otherwise), and `heritage-ia`, 356 page images of an Internet Archive book
published before 1929 (not in copyright in the US). No gate, benchmark or claim in this repository reads them.

## Getting the data and reproducing the results

```bash
python3 bench/fetch_datasets.py --list                                   # what each set needs; downloads nothing
python3 bench/fetch_datasets.py --sets all --opj <opj_compress 2.5.4>    # fetch, check, make: about 3.8 GB
```

Every download is checked against its listed size and SHA-256 (a file that does not match is kept as `<name>.bad`
and the run fails); the TCIA zips, which the NBIA API builds on request, pass when every DICOM file in them has the
listed SHA-256. The photo sets and the medical series are then made with `opj_compress`, and every file is checked
against `bench/datasets.json`. The lossless encodes are integer arithmetic; the 9/7 encodes are floating point, so
an `opj_compress` that fuses multiply-adds (Apple clang's default build does) gives other bytes for them. Build it
with `-ffp-contract=off`, as `bench/reproduce.py` does, and the bytes match the list: on the development Mac every
one of the files fetched and made this way matched `bench/datasets.json`.

`python3 bench/reproduce.py --pc-results <exact-gpu-jpeg2000>/bench/results/release20_20261201` builds the reference
OpenJPEG, fetches and checks the data, and runs every gate, the fuzzing and every benchmark, then compares each claim
with its published value (the stages are listed in the script). Counts of identical files must come out equal; times
depend on the machine.

## Checking a copy

`bench/datasets.json` has one entry per file: `dataset`, `path`, `bytes`, `sha256`, `kind` (downloaded, extracted,
made), `source` (URL, or the script and its input), `licence` and `headline`. A file made on another platform must
have the same SHA-256 as listed; OpenJPEG's 9/7 encoder computes in floating point, so a different compiler may give
different bytes for the lossy encodes, and the check says so when it happens.
