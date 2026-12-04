# The reference: which OpenJPEG build, and what Metal must do to match it

Measured on an Apple M4 (4 performance and 6 efficiency cores, 16 GB), macOS 26.5.2 (build 25F84),
Apple clang version 21.0.0 (clang-2100.1.1.101), 2026-12-02. Data: `bench/results/20261202_step1/`.

## The reference samples

**The reference is OpenJPEG 2.5.4 built without floating-point contraction and without `-ffast-math`:**
`-ffp-contract=off` with Clang, or MSVC for x86-64 (which does not fuse). This is the build whose samples
exact-gpu-jpeg2000 matches on the PC.

OpenJPEG 2.5.4 was built from its release tag twice with the same compiler, by `tools/openjpeg/build.sh` (no
CMake; the flags of CMake's Release build on AppleClang, which does not add `-ffast-math`):

| build | flags | fused multiply-add instructions in libopenjp2 | gate files identical to the PC reference |
|---|---|---|---|
| strict | `-O3 -DNDEBUG -ffp-contract=off` | 0 | 1,148 of 1,148 |
| default | `-O3 -DNDEBUG` | 92 | 674 of 1,148 |

The 474 files that differ under the default build are lossy: 472 have a 9/7 component, and the other two are files
the PC library's parser does not read (an HTJ2K lossy file and a JP2 file whose codestream box runs past its end).
No file changed between success and failure. Clang's default for ARM is `-ffp-contract=on`, which fuses a multiply
and an add written in one expression; OpenJPEG's 9/7 lifting (`w + ((l + r) * c)`) and its ICT are written that
way. So **a Mac OpenJPEG built with the compiler's defaults gives other lossy samples than OpenJPEG on x86-64**.
Homebrew's build was not checked.

**`-ffast-math`.** OpenJPEG's `CMakeLists.txt` ("Compiler specific flags") adds `-ffast-math` to the Release
configuration when the compiler is GCC (`CMAKE_COMPILER_IS_GNUCC`); a Clang build does not get it, and
`tools/openjpeg/build.sh` never adds it. exact-gpu-jpeg2000 measured a GCC Release build on Linux decoding lossy gate
files differently from the reference, which its own probe did not catch. Checked here (2026-12-04, Apple clang 21,
the same file list, not kept in `bench/results`):
- `-ffast-math -ffp-contract=off`: every gate file OpenJPEG decodes came out as the reference's, and this
  package's probe (`_openjpeg.reference_check()`, three lossy files) accepts it;
- `-ffast-math` alone (contraction on): as many gate files differ as with the default build, and the probe refuses
  it (all three probes differ).
So on Apple clang the part of `-ffast-math` that changes samples is contraction, which the probe catches. A GCC
`-ffast-math` build could not be built or checked here; it may pass the probe. Use the bundled build.

The fusion does not make OpenJPEG faster here: on the 117 benchmark files the strict build took 16,905.5 ms in all
on 10 threads and 79,093.7 ms on one; the default build 17,437.6 and 78,417.3 ms (timed builds, see below).

The strict build's `opj_compress` also made the generated data sets: all 4,061 files of
`exact-gpu-jpeg2000/bench/datasets.json` (893 generated, 2,450 medical slices and the downloaded sets) came out with
the listed SHA-256, the 9/7 encodes included. So the strict Clang build and the PC's MSVC build encode alike too.

Reproduce: `tools/openjpeg/build.sh <openjpeg-2.5.4 source> <out> -ffp-contract=off` (and without the flag for the
default build), then exact-gpu-jpeg2000's `bench/ref_survey.py --no-features` with each library, then
`bench/openjpeg_builds.py`.

## Where OpenJPEG spends its time

`tools/openjpeg/make_timed.py` copies the source and puts clock reads at OpenJPEG's own stage markers in
`opj_tcd_decode_tile` (no arithmetic changes; the timed build is never the reference). `tools/openjpeg/opj_stage.c`
decodes each file from memory, one warm-up and five timed runs, and reports medians. On exact-gpu-jpeg2000's 117
benchmark files (`bench/stage_summary.py`):

| threads | total | Tier-1 | inverse wavelet | DC shift | Tier-2 | colour | headers | other |
|---|---|---|---|---|---|---|---|---|
| 10 | 16,905.5 ms | 74.1% | 19.2% | 3.5% | 0.9% | 0.8% | 0.1% | 1.5% |
| 1 | 79,093.7 ms | 90.4% | 8.2% | 0.7% | 0.2% | 0.2% | 0.0% | 0.3% |

On lossy files with 10 threads the DC shift (one thread in OpenJPEG) takes 18 to 27% of the time.

## What Metal does to float arithmetic (Apple M4)

A probe of 2^20 random cases, and the self-check (`src/exact_jpeg2000_metal/_selfcheck.py`, 65,536 cases of
OpenJPEG's own 9/7, ICT, dequantisation and rounding expressions, compared bit for bit with NumPy float32):

| compile setting | result |
|---|---|
| `MTLMathModeSafe` and `#pragma METAL fp contract(off)` | identical in every case: **this is how every kernel is built** |
| `MTLMathModeSafe` alone | `a * b + c` fused: every differing probe case equals the fused result |
| default or relaxed math mode | operations reordered (and the self-check's division differs) |

- Results in the denormal range are flushed to zero in every mode (OpenJPEG on the CPU keeps them). The 9/7 path
  will decline a file whose values could reach that range.
- Integer to float conversion and `rint` (ties to even) are exact.
- Threadgroup memory is 32 KB (the CUDA library used up to 48 KB per block); there is no 64-bit atomic add.

The self-check runs again whenever the macOS build, the GPU, or the versions of the Metal framework and compilers
change; a failure sends every lossy decode to OpenJPEG.
