# exact-jpeg2000-metal

**A JPEG 2000 decoder for Apple GPUs (Metal) whose output is identical to OpenJPEG's.** Every decoded sample,
lossless (5/3) and lossy (9/7), equals what OpenJPEG 2.5.4 returns, bit for bit. A file the GPU path cannot
reproduce exactly is decoded by OpenJPEG itself, so the result is the same whichever route ran. It is the Metal
port of [exact-gpu-jpeg2000](https://github.com/mrluker/exact-gpu-jpeg2000) (NVIDIA, CUDA), and it agrees with that
library file by file on the whole gate corpus.

Every number here was measured on one Mac: an Apple M4 (4 performance and 6 efficiency cores, 16 GB) on the macOS
version `run.json` records. How each number is measured and which result file it comes from:
[`docs/CLAIMS.md`](docs/CLAIMS.md). Every tagged number in this file is checked against its result file by
`tools/doc_numbers.py`.

## The reference, exactly

**The reference is OpenJPEG 2.5.4 built without floating-point contraction (`-ffp-contract=off`).** That is the
build whose samples exact-gpu-jpeg2000 matches on the PC (MSVC for x86-64 does not fuse either). It matters on a
Mac: Apple clang's default for ARM fuses a multiply and an add written in one expression, and OpenJPEG's 9/7 and
colour transform are written that way. Built with the compiler's defaults, OpenJPEG 2.5.4 has
<!--claim:fma-instructions#1-->92 fused multiply-add instructions (the reference build has
<!--claim:fma-instructions#2-->0) and decodes <!--claim:default-build-differs#1-->474 of the
<!--claim:default-build-differs#2-->1148 gate files differently, all of them lossy. Homebrew's build was not checked.
Details: [`docs/reference-build.md`](docs/reference-build.md).

So the package carries its own OpenJPEG: `tools/build_native.sh` fetches the 2.5.4 release source (size and SHA-256
checked against `bench/sources.json`), builds it with `-ffp-contract=off` and puts `libopenjp2.7.dylib` next to the
package. OpenJPEG is BSD-2-licensed; its licence and notices are in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)
and `licenses/`.

**The CPU route refuses an OpenJPEG that does not decode like the reference.** Before its first decode it decodes
three small 9/7 probe files whose samples differ under a fusing build; if any differs, `decode()` raises an error
that says what was found and how to build the reference. `device_report()["openjpeg_reference"]` shows the library's
version and whether it passed. Setting `EJ2K_ALLOW_NONREFERENCE_OPENJPEG=1` lets another OpenJPEG through, **and
gives up the promise that the samples equal the reference's**: files the CPU decodes then come out as that build
decodes them. `EJ2K_OPENJPEG=<path to libopenjp2.7.dylib>` names another library.

## Correctness

On the gate corpus of <!--claim:gate-files-->1148 files (the photo sets, Sentinel-2, the DICOM WG04 samples, the
ITU-T conformance files and OpenJPEG's non-regression files), the GPU path decodes
<!--claim:gate-counts#1-->1012 identically to OpenJPEG, declines <!--claim:gate-counts#2-->78 (they go to OpenJPEG),
and rejects <!--claim:gate-counts#3-->58 that OpenJPEG rejects too. The same counts come out in all
<!--claim:gate-modes-same-->6 gate modes (the Tier-1 kernel the rule picks, two Tier-1 kernels forced, the other
wavelet, one-thread Tier-2, poisoned buffers), and every file's outcome matches exact-gpu-jpeg2000's published gate (<!--claim:gate-vs-pc#1-->1148 of
<!--claim:gate-vs-pc#2-->1148). These correctness counts cover the whole gate corpus, whatever each set's licence;
the speed headlines use the open sets only.

`decode()`, the call you would use, returns OpenJPEG's samples on <!--claim:api-identical#1-->1065 files and rejects
the other <!--claim:api-identical#2-->83, every one of which OpenJPEG rejects too. Also:

- `decode_batch()`: <!--claim:batch-gate#1-->12628 results checked (batches of 1, 7, 64 and the whole corpus, three
  orders, two threads at once, poisoned buffers), <!--claim:batch-gate#2-->0 failures;
- fuzzing: <!--claim:fuzz#1-->80000 mutated files, <!--claim:fuzz#2-->0 findings (no difference from OpenJPEG, crash
  or hang), through the GPU path with each Tier-1 kernel, through `decode()`, and through `decode_batch()` with
  poisoned buffers;
- <!--claim:concurrency#1-->900 decodes by 4 threads at once, <!--claim:concurrency#2-->0 failures.

Apple GPUs flush denormal floats to zero, which OpenJPEG on the CPU does not. The GPU path therefore declines a file
whose 9/7 or colour-transform values could fall below 2^-90, and OpenJPEG decodes it. That decline fired on
<!--claim:tiny-declines#1-->0 gate files and <!--claim:tiny-declines#2-->0 fuzzed files; it is tested on synthetic
files made to trigger it (`tests/test_tiny.py`).

## Speed, one image at a time

<!-- main-table:start -->
Release `release1_20261202`; ms per image, one at a time, RGB 8-bit, public data; this library as `decode()` is called (the route it picks, its own overhead included); Apple ImageIO with default options, macOS 26.5.2; fastest in bold. Identical: every sample equals OpenJPEG 2.5.4's (`-ffp-contract=off`).

| image | coding | this library | OpenJPEG, 10 threads | Apple ImageIO | OpenJPEG, 1 thread | identical: this library / ImageIO |
|---|---|---|---|---|---|---|
| photo crop, 1 MP | lossless | 21.8 | **21.2** | 189 | 146 | yes / yes |
| photo crop, 4 MP | lossless | 83.9 | **82.7** | 765 | 596 | yes / yes |
| photo crop, 16 MP | lossless | **198** | 336 | 2,835 | 2,299 | yes / yes |
| photo, 39 MP | lossless | **460** | 800 | 6,419 | 5,390 | yes / yes |
| photo crop, 1 MP | lossy | 7.9 | **7.52** | 28.3 | 22.4 | yes / no |
| photo crop, 4 MP | lossy | 28.9 | **27.7** | 111 | 89.9 | yes / no |
| photo crop, 16 MP | lossy | **87.3** | 111 | 450 | 373 | yes / no |
| photo, 39 MP | lossy | **192** | 275 | 1,096 | 962 | yes / no |
<!-- main-table:end -->

On the <!--claim:bench-open-->77 open benchmark files, `decode()` is faster than OpenJPEG on all
<!--claim:threads-->10 cores on <!--claim:won-opj-open-->25/77, exactly the
files it sends to the GPU (the large photos, the most compressed ones and the Sentinel-2 bands). It sends the others
to OpenJPEG, and on them it costs a little more than OpenJPEG alone, the time it takes to read the file's code-blocks
and decide; so the median file takes <!--claim:median-vs-opj-open-->1.024 times OpenJPEG's time, and the worst
<!--claim:worst-vs-opj-open-->1.133 times (a very small lossy file). The crossover table that picks the side was fitted on
<!--claim:held-out-open#1-->39 of these files (bench/crossover_study.py fits on half its timing set); on the other
<!--claim:held-out-open#2-->38, `decode()` is faster on <!--claim:held-out-open#3-->12/38, in a median
<!--claim:held-out-open#4-->1.023 of OpenJPEG's time. Against Apple ImageIO, `decode()` is faster on
<!--claim:won-imageio-open-->77/77 of the open files ImageIO decodes, in a median
<!--claim:median-vs-imageio-open-->0.136 of its time.

These are warm times: medians of 7 decodes after at least 0.2 s of warm-up, the way a program that decodes many
files sees them. A program that decodes one file now and then finds the machine idle and its clocks down; decoded
once after 1 s idle, `decode()` takes a median <!--claim:median-idle-vs-opj-open-->1.007 of OpenJPEG's time on the open
files, and the 39 MP lossless photo <!--claim:idle-39mp-lossless#1-->498.1 ms against
<!--claim:idle-39mp-lossless#2-->832.8 ms.

![decode time](docs/images/decode-time.png)

### Where it loses

On a file it sends to OpenJPEG, `decode()` is a few percent slower than OpenJPEG alone: it reads the file's
code-blocks first to pick the side. That costs most, in proportion, on the smallest files. The crossover table also
gets some files wrong: the 8 MP lossless crop goes to the CPU although the GPU path is faster on it.

<details><summary>Every benchmark file where another decoder is faster than <code>decode()</code></summary>

<!-- losses-table:start -->
Release `release1_20261202`: of the 117 benchmark files, 90 have a decoder faster than `decode()` (52 of the 77 open files, 38 of the 40 WG04 samples). ms, one image at a time.

| file | data | decode() | route taken | GPU path | fastest other | its time | decode() slower by |
|---|---|---|---|---|---|---|---|
| bpp-lossless/lossless | open | 84.5 | CPU | 88.9 | OpenJPEG, 10 threads | 82.5 | 2.4% |
| bpp-lossy/r12 | open | 33.7 | CPU | 43.4 | OpenJPEG, 10 threads | 32.0 | 5.4% |
| bpp-lossy/r16 | open | 30.7 | CPU | 35.3 | OpenJPEG, 10 threads | 29.6 | 3.7% |
| bpp-lossy/r2 | open | 76.0 | CPU | 75.8 | OpenJPEG, 10 threads | 72.2 | 5.4% |
| bpp-lossy/r24 | open | 28.0 | CPU | 28.2 | OpenJPEG, 10 threads | 26.6 | 5.0% |
| bpp-lossy/r3 | open | 68.9 | CPU | 69.2 | OpenJPEG, 10 threads | 66.0 | 4.3% |
| bpp-lossy/r4 | open | 56.6 | CPU | 61.7 | OpenJPEG, 10 threads | 53.7 | 5.4% |
| bpp-lossy/r6 | open | 45.2 | CPU | 72.0 | OpenJPEG, 10 threads | 42.5 | 6.3% |
| bpp-lossy/r8 | open | 39.4 | CPU | 58.4 | OpenJPEG, 10 threads | 37.7 | 4.6% |
| ladder-L-gray16/artificial | open | 53.0 | CPU | 95.5 | OpenJPEG, 10 threads | 51.8 | 2.1% |
| ladder-L-gray16/cathedral | open | 93.4 | CPU | 92.6 | OpenJPEG, 10 threads | 92.4 | 1.1% |
| ladder-L-gray16/fireworks | open | 94.0 | CPU | 127 | OpenJPEG, 10 threads | 92.9 | 1.2% |
| ladder-L-gray16/flower_foveon | open | 46.6 | CPU | 77.3 | OpenJPEG, 10 threads | 45.9 | 1.4% |
| ladder-L-gray16/hdr | open | 92.1 | CPU | 91.2 | OpenJPEG, 10 threads | 90.8 | 1.5% |
| ladder-L-gray16/leaves_iso_1600 | open | 101 | CPU | 95.6 | OpenJPEG, 10 threads | 99.3 | 1.6% |
| ladder-L-gray16/leaves_iso_200 | open | 98.1 | CPU | 95.8 | OpenJPEG, 10 threads | 97.1 | 1.1% |
| ladder-L-gray16/nightshot_iso_100 | open | 102 | CPU | 129 | OpenJPEG, 10 threads | 101 | 1.2% |
| ladder-L-gray16/nightshot_iso_1600 | open | 117 | CPU | 143 | OpenJPEG, 10 threads | 116 | 1.2% |
| ladder-L-rgb8/artificial | open | 67.2 | CPU | 104 | OpenJPEG, 10 threads | 65.0 | 3.5% |
| ladder-L-rgb8/cathedral | open | 116 | CPU | 111 | OpenJPEG, 10 threads | 114 | 1.8% |
| ladder-L-rgb8/fireworks | open | 81.0 | CPU | 112 | OpenJPEG, 10 threads | 78.1 | 3.8% |
| ladder-L-rgb8/flower_foveon | open | 41.6 | CPU | 50.5 | OpenJPEG, 10 threads | 40.1 | 3.7% |
| ladder-L-rgb8/hdr | open | 103 | CPU | 98.6 | OpenJPEG, 10 threads | 101 | 2.2% |
| ladder-L-rgb8/leaves_iso_200 | open | 119 | CPU | 117 | OpenJPEG, 10 threads | 116 | 2.8% |
| ladder-L-rgb8/nightshot_iso_100 | open | 100 | CPU | 107 | OpenJPEG, 10 threads | 97.5 | 2.9% |
| ladder-Y-rgb8/artificial | open | 49.3 | CPU | 64.2 | OpenJPEG, 10 threads | 46.0 | 7.0% |
| ladder-Y-rgb8/bridge | open | 78.4 | CPU | 71.3 | OpenJPEG, 10 threads | 75.3 | 4.1% |
| ladder-Y-rgb8/cathedral | open | 42.7 | CPU | 61.0 | OpenJPEG, 10 threads | 40.6 | 5.2% |
| ladder-Y-rgb8/deer | open | 75.1 | CPU | 67.6 | OpenJPEG, 10 threads | 71.5 | 5.1% |
| ladder-Y-rgb8/fireworks | open | 53.4 | CPU | 68.4 | OpenJPEG, 10 threads | 50.6 | 5.5% |
| ladder-Y-rgb8/flower_foveon | open | 25.1 | CPU | 31.5 | OpenJPEG, 10 threads | 23.8 | 5.5% |
| ladder-Y-rgb8/hdr | open | 47.4 | CPU | 54.0 | OpenJPEG, 10 threads | 44.0 | 7.8% |
| ladder-Y-rgb8/leaves_iso_1600 | open | 42.7 | CPU | 55.8 | OpenJPEG, 10 threads | 41.0 | 4.1% |
| ladder-Y-rgb8/leaves_iso_200 | open | 43.6 | CPU | 56.1 | OpenJPEG, 10 threads | 41.1 | 6.0% |
| ladder-Y-rgb8/nightshot_iso_100 | open | 53.0 | CPU | 65.2 | OpenJPEG, 10 threads | 50.9 | 4.2% |
| ladder-Y-rgb8/nightshot_iso_1600 | open | 51.1 | CPU | 55.4 | OpenJPEG, 10 threads | 48.8 | 4.7% |
| sizes/0.0625MP | open | 2.81 | CPU | 12.3 | OpenJPEG, 10 threads | 2.67 | 5.5% |
| sizes/0.125MP | open | 4.13 | CPU | 13.2 | OpenJPEG, 10 threads | 3.91 | 5.7% |
| sizes/0.25MP | open | 6.38 | CPU | 16.6 | OpenJPEG, 10 threads | 6.15 | 3.7% |
| sizes/0.5MP | open | 11.4 | CPU | 25.8 | OpenJPEG, 10 threads | 11.1 | 2.6% |
| sizes/1MP | open | 21.8 | CPU | 45.0 | OpenJPEG, 10 threads | 21.2 | 2.8% |
| sizes/2MP | open | 43.3 | CPU | 53.0 | OpenJPEG, 10 threads | 42.4 | 2.2% |
| sizes/4MP | open | 83.9 | CPU | 88.9 | OpenJPEG, 10 threads | 82.7 | 1.4% |
| sizes/8MP | open | 160 | CPU | 121 | OpenJPEG, 10 threads | 156 | 2.4% |
| sizes-lossy/0.0625MP | open | 1.33 | CPU | 6.26 | OpenJPEG, 1 thread | 1.09 | 21.3% |
| sizes-lossy/0.125MP | open | 1.87 | CPU | 6.15 | OpenJPEG, 10 threads | 1.65 | 13.3% |
| sizes-lossy/0.25MP | open | 2.67 | CPU | 8.17 | OpenJPEG, 10 threads | 2.44 | 9.6% |
| sizes-lossy/0.5MP | open | 4.51 | CPU | 10.9 | OpenJPEG, 10 threads | 4.23 | 6.7% |
| sizes-lossy/1MP | open | 7.9 | CPU | 12.9 | OpenJPEG, 10 threads | 7.52 | 5.1% |
| sizes-lossy/2MP | open | 14.8 | CPU | 17.9 | OpenJPEG, 10 threads | 14.0 | 5.7% |
| sizes-lossy/4MP | open | 28.9 | CPU | 31.2 | OpenJPEG, 10 threads | 27.7 | 4.5% |
| sizes-lossy/8MP | open | 57.1 | CPU | 59.9 | OpenJPEG, 10 threads | 54.6 | 4.7% |
| medical/CT1_J2KR | WG04 | 3.2 | CPU | 18.6 | OpenJPEG, 10 threads | 3.0 | 6.5% |
| medical/CT2_J2KR | WG04 | 2.62 | CPU | 16.3 | OpenJPEG, 10 threads | 2.44 | 7.3% |
| medical/MG1_J2KR | WG04 | 158 | GPU | 158 | OpenJPEG, 10 threads | 148 | 6.9% |
| medical/MR1_J2KR | WG04 | 3.68 | CPU | 20.1 | OpenJPEG, 10 threads | 3.59 | 2.4% |
| medical/MR2_J2KR | WG04 | 9.03 | CPU | 25.2 | OpenJPEG, 10 threads | 8.76 | 3.1% |
| medical/MR3_J2KR | WG04 | 2.4 | CPU | 17.0 | OpenJPEG, 10 threads | 2.21 | 8.4% |
| medical/MR4_J2KR | WG04 | 2.47 | CPU | 13.9 | OpenJPEG, 10 threads | 2.26 | 9.1% |
| medical/NM1_J2KR | WG04 | 2.12 | CPU | 11.7 | OpenJPEG, 10 threads | 1.91 | 11.0% |
| medical/RG1_J2KR | WG04 | 46.7 | CPU | 75.3 | OpenJPEG, 10 threads | 46.0 | 1.6% |
| medical/RG2_J2KR | WG04 | 22.7 | CPU | 46.2 | OpenJPEG, 10 threads | 21.9 | 3.4% |
| medical/RG3_J2KR | WG04 | 12.8 | CPU | 31.1 | OpenJPEG, 10 threads | 12.3 | 4.3% |
| medical/SC1_J2KR | WG04 | 44.3 | CPU | 77.0 | OpenJPEG, 10 threads | 43.4 | 2.1% |
| medical/US1_J2KR | WG04 | 4.3 | CPU | 14.0 | OpenJPEG, 10 threads | 4.14 | 3.9% |
| medical/VL1_J2KR | WG04 | 5.99 | CPU | 17.4 | OpenJPEG, 10 threads | 5.8 | 3.3% |
| medical/VL2_J2KR | WG04 | 6.27 | CPU | 17.9 | OpenJPEG, 10 threads | 6.06 | 3.4% |
| medical/VL3_J2KR | WG04 | 6.33 | CPU | 17.4 | OpenJPEG, 10 threads | 6.09 | 3.8% |
| medical/VL4_J2KR | WG04 | 79.4 | CPU | 79.6 | OpenJPEG, 10 threads | 77.9 | 1.9% |
| medical/VL6_J2KR | WG04 | 9.69 | CPU | 22.9 | OpenJPEG, 10 threads | 9.39 | 3.2% |
| medical/XA1_J2KR | WG04 | 7.17 | CPU | 19.5 | OpenJPEG, 10 threads | 6.98 | 2.8% |
| medical-lossy/CT1_J2KI | WG04 | 1.08 | CPU | 6.47 | OpenJPEG, 10 threads | 0.95 | 13.6% |
| medical-lossy/CT2_J2KI | WG04 | 1.01 | CPU | 4.88 | OpenJPEG, 10 threads | 0.86 | 17.5% |
| medical-lossy/MG1_J2KI | WG04 | 52.8 | CPU | 92.6 | OpenJPEG, 10 threads | 52.1 | 1.3% |
| medical-lossy/MR1_J2KI | WG04 | 1.04 | CPU | 6.04 | OpenJPEG, 10 threads | 0.9 | 15.5% |
| medical-lossy/MR2_J2KI | WG04 | 3.63 | CPU | 11.2 | OpenJPEG, 10 threads | 3.34 | 8.5% |
| medical-lossy/MR3_J2KI | WG04 | 0.99 | CPU | 5.26 | OpenJPEG, 10 threads | 0.84 | 17.5% |
| medical-lossy/MR4_J2KI | WG04 | 1.1 | CPU | 8.96 | OpenJPEG, 10 threads | 0.96 | 14.6% |
| medical-lossy/NM1_J2KI | WG04 | 1.03 | CPU | 1.75 | OpenJPEG, 1 thread | 0.73 | 41.5% |
| medical-lossy/RG1_J2KI | WG04 | 13.6 | CPU | 26.8 | OpenJPEG, 10 threads | 13.3 | 2.2% |
| medical-lossy/RG2_J2KI | WG04 | 14.5 | CPU | 27.6 | OpenJPEG, 10 threads | 13.4 | 7.8% |
| medical-lossy/RG3_J2KI | WG04 | 7.87 | CPU | 22.5 | OpenJPEG, 10 threads | 7.33 | 7.4% |
| medical-lossy/SC1_J2KI | WG04 | 20.8 | CPU | 47.1 | OpenJPEG, 10 threads | 20.2 | 3.2% |
| medical-lossy/US1_J2KI | WG04 | 3.3 | CPU | 12.4 | OpenJPEG, 10 threads | 3.1 | 6.3% |
| medical-lossy/VL1_J2KI | WG04 | 3.78 | CPU | 11.5 | OpenJPEG, 10 threads | 3.52 | 7.2% |
| medical-lossy/VL2_J2KI | WG04 | 3.81 | CPU | 11.9 | OpenJPEG, 10 threads | 3.63 | 5.2% |
| medical-lossy/VL3_J2KI | WG04 | 3.8 | CPU | 11.9 | OpenJPEG, 10 threads | 3.58 | 6.1% |
| medical-lossy/VL4_J2KI | WG04 | 31.4 | CPU | 36.0 | OpenJPEG, 10 threads | 30.1 | 4.4% |
| medical-lossy/VL5_J2KI | WG04 | 68.5 | CPU | 65.5 | OpenJPEG, 10 threads | 65.6 | 4.3% |
| medical-lossy/XA1_J2KI | WG04 | 3.62 | CPU | 14.2 | OpenJPEG, 10 threads | 3.37 | 7.6% |
<!-- losses-table:end -->

</details>

The DICOM WG04 samples are public, but their licence is not stated, so they are reported in full and never counted
in a headline speed number; `decode()` is faster than OpenJPEG on all cores on <!--claim:won-opj-wg04-->2/40 of them.

## Speed, many images at once

`decode_batch()` shares a set of files between the GPU and OpenJPEG on the CPU cores. Five Sentinel-2 bands of one
product decode in <!--claim:s2-five#1-->1922.4 ms, against <!--claim:s2-five#2-->7283.6 ms for OpenJPEG decoding one file per
core and <!--claim:s2-five#3-->9623.3 ms for ImageIO the same way; 64 lossless 4 MP photos in
<!--claim:batch-l4mp#1-->2513.6 ms against <!--claim:batch-l4mp#2-->4246.7 ms and <!--claim:batch-l4mp#3-->6172.4 ms. A CT series of
133 small lossless slices decodes at <!--claim:series-ct-lossless#1-->438.1 slices per second, against
<!--claim:series-ct-lossless#2-->436.2 for OpenJPEG and <!--claim:series-ct-lossless#3-->347.1 for ImageIO: small slices are
faster on the CPU, and `decode_batch()` sends nearly all of them there. Over all the batch folders,
`decode_batch()` takes at most <!--claim:batch-worst-vs-opj-->1.039 times OpenJPEG's time.

<!-- batch-table:start -->
Release `release1_20261202`; ms for every file of the folder, from bytes in memory to samples in memory; fastest in bold. `decode_batch` and OpenJPEG: every sample checked against OpenJPEG's. Apple ImageIO with default options, macOS 26.5.2, one file per thread on 10 threads.

| files | count | decode_batch | OpenJPEG, 10 at once | Apple ImageIO, 10 at once | GPU alone, one by one | files on the GPU |
|---|---|---|---|---|---|---|
| medical-series/ct-lidc0001/L | 133 | **304** | 305 | 383 | 2,433 | 14 |
| medical-series/ct-lidc0001/Y | 133 | 116 | **116** | 145 | 1,750 | 0 |
| medical-series/mr-upenn-t2/L | 192 | 80.0 | **77.0** | 96.9 | 2,191 | 0 |
| medical-series/mr-upenn-t2/Y | 192 | 54.2 | **53.6** | 64.1 | 1,564 | 0 |
| medical-series/mr-upenn-perf/L | 900 | **175** | 180 | 190 | 12,919 | 0 |
| medical-series/mr-upenn-perf/Y | 900 | 112 | 115 | **59.3** | 4,348 | 0 |
| generated/batchset/L-rgb8/0.25MP | 64 | **223** | 238 | 345 | 837 | 9 |
| generated/batchset/L-rgb8/1MP | 64 | **759** | 1,018 | 1,391 | 2,441 | 18 |
| generated/batchset/L-rgb8/4MP | 64 | **2,514** | 4,247 | 6,172 | 4,792 | 28 |
| generated/batchset/Y-rgb8/0.25MP | 64 | **57.1** | 58.0 | 76.9 | 526 | 0 |
| generated/batchset/Y-rgb8/1MP | 64 | **220** | 234 | 309 | 851 | 9 |
| generated/batchset/Y-rgb8/4MP | 64 | **837** | 997 | 1,271 | 2,216 | 18 |
| sentinel2 | 5 | 1,922 | 7,284 | 9,623 | **1,916** | 4 |
<!-- batch-table:end -->

![Sentinel-2](docs/images/batch-sentinel2.png)

![photos](docs/images/batch-photos.png)

![CT series](docs/images/batch-ct.png)

## Apple ImageIO

macOS decodes JPEG 2000 itself (ImageIO, through `CGImageSource`). With default options its samples are a valid
decode, but not OpenJPEG's on most lossy files: on the open gate files (photo sets and Sentinel-2) it returns
OpenJPEG's samples on <!--claim:imageio-open#1-->414 of the <!--claim:imageio-open#2-->898 that OpenJPEG decodes, and
on <!--claim:imageio-all#1-->466 of <!--claim:imageio-all#2-->1065 over the whole gate corpus. Lossless 8-bit gray and RGB
photo files come out identical. On <!--claim:imageio-different-open-->418 open lossy files ImageIO differs from OpenJPEG by 1 or
2 levels (at most <!--claim:imageio-max-diff-open-->2); the standard does not require lossy decoders to match
each other exactly. <!--claim:imageio-reduced-open-->36 open files deeper than 8 bits come back at 8 bits.

We tried every way we found to get more than 8 bits out of ImageIO: the default options, `ShouldAllowFloat`, the HDR
decode request, a redraw into a 16-bit context and Core Image rendering to 16-bit RGBA. On the
<!--claim:imageio-depth#1-->106 gate files deeper than 8 bits, through all <!--claim:imageio-depth#2-->5 ways,
<!--claim:imageio-depth#3-->0 files came back with more than 8 bits of data (16-bit results were 8-bit values
widened). So every ImageIO figure here is "with default options". ImageIO is part of macOS and may change with OS
updates; `run.json` records the macOS version and ImageIO's framework version.

<!-- imageio-table:start -->
Release `release1_20261202`: Apple ImageIO, macOS 26.5.2, with default options (CGImageSource, its own pixel bytes) against OpenJPEG 2.5.4 on the 1148 gate files; classes as `bench/imageio_compare.py` defines them.

| set | files | identical | identical rescaled | reduced | different | colour converted | layout | imageio failed | imageio only | both reject |
|---|---|---|---|---|---|---|---|---|---|---|
| photo sets (open) | 893 | 413 | 0 | 32 | 418 | 0 | 24 | 6 | 0 | 0 |
| Sentinel-2 (open) | 5 | 1 | 0 | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| DICOM WG04 | 40 | 7 | 0 | 13 | 20 | 0 | 0 | 0 | 0 | 0 |
| ITU-T T.803 conformance | 57 | 29 | 2 | 4 | 5 | 1 | 11 | 5 | 0 | 0 |
| OpenJPEG non-regression | 153 | 13 | 1 | 5 | 14 | 3 | 13 | 21 | 2 | 81 |
<!-- imageio-table:end -->

![exactness](docs/images/exactness.png)

## Install and use

Requirements: macOS on Apple silicon (measured on macOS 26.5.2; the code allows macOS 14 or later), Python 3.10 or later, NumPy, and the Xcode Command Line Tools
(to build the native helpers and OpenJPEG).

```sh
git clone https://github.com/mrluker/exact-jpeg2000-metal
cd exact-jpeg2000-metal
tools/build_native.sh          # the Metal bridge, the Tier-2 helper, and OpenJPEG 2.5.4 with -ffp-contract=off
pip install .
```

```python
import exact_jpeg2000_metal as ej

img = ej.decode(open("photo.jp2", "rb").read())
img.components          # one NumPy array (height, width) per component
img.path                # "gpu", or "cpu" (OpenJPEG), and img.why says why
imgs = ej.decode_batch([open(p, "rb").read() for p in paths])     # one Image (or DecodeError) per file, in order
ej.device_report()      # the GPU, the self-check, and the OpenJPEG library's reference check
```

`decode(data, dtype="narrow", prefer="auto", threads=None)`: `prefer="gpu"` takes the GPU whenever its path
reproduces the file, `prefer="cpu"` always OpenJPEG; `dtype="int32"` returns 32-bit samples. A lossy file goes to
the GPU only after `self_check()` has passed on this GPU and macOS build (the result is cached).

## Limits

- Decoding only; encoding is planned, byte-identical to `opj_compress`.
- Apple silicon and macOS only; measured on an M4. Other Apple GPUs have not been run.
- Small images are faster on the CPU, and `decode()` sends them there: on them it is OpenJPEG plus a little
  overhead (see [Where it loses](#where-it-loses)).
- The GPU path declines some files: JP2 colour boxes it leaves to OpenJPEG (channel definitions, palettes), rarely
  used codestream features (progression order changes, packed packet headers), damaged or truncated files, and the
  denormal case above. OpenJPEG decodes those.
- OpenJPEG allocates a whole image before decoding it, so a file whose header claims an image larger than the Mac's
  memory would end the calling process. `decode()` and `decode_batch()` refuse such a file with `DecodeError`
  before OpenJPEG is called: one whose OpenJPEG image buffers (4 bytes per sample, as the header states them) plus
  the largest output component in its output type exceed the Mac's physical memory. `EJ2K_MAX_IMAGE_BYTES` changes
  the limit. Components are copied out and freed one at a time, so the peak is OpenJPEG's image plus one output
  component. A file just under the limit can still swap or be refused where plain OpenJPEG would succeed, because
  we need room for our output copy. Below the limit, `decode()` returns what OpenJPEG returns.

## Reproduce

```sh
python3 bench/reproduce.py --pc-results <exact-gpu-jpeg2000>/bench/results/release20_20261201
```

builds everything, fetches every data set from its original source (SHA-256 checked, `docs/DATASETS.md`), runs every
gate, the fuzzing and every benchmark, draws the charts and prints each claim beside the published value. The
results of this release are in `bench/results/release1_20261202/`.

MIT licence (`LICENSE`). OpenJPEG (BSD-2) and the parts ported from it: [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
