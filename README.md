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

**The reference is OpenJPEG 2.5.4 built without floating-point contraction (`-ffp-contract=off`) and without
`-ffast-math`.** That is the
build whose samples exact-gpu-jpeg2000 matches on the PC (MSVC for x86-64 does not fuse either). It matters on a
Mac: Apple clang's default for ARM fuses a multiply and an add written in one expression, and OpenJPEG's 9/7 and
colour transform are written that way. Built with the compiler's defaults, OpenJPEG 2.5.4 has
<!--claim:fma-instructions#1-->92 fused multiply-add instructions (the reference build has
<!--claim:fma-instructions#2-->0) and decodes <!--claim:default-build-differs#1-->474 of the
<!--claim:default-build-differs#2-->1148 gate files differently, all of them lossy. Homebrew's build was not checked.
OpenJPEG's own CMake build adds `-ffast-math` to Release builds when the compiler is GCC (its `CMakeLists.txt`,
"Compiler specific flags"); Clang builds, Apple's included, do not get it. exact-gpu-jpeg2000 found such a GCC
build on Linux decoding lossy gate files differently from the reference.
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
- fuzzing: <!--claim:fuzz#1-->110000 mutated files in <!--claim:fuzz-runs-->11 runs, <!--claim:fuzz#2-->0 findings (no
  difference from OpenJPEG, crash, hang, or an internal error escaping a public call), through the GPU path with each
  Tier-1 kernel, through `decode()`, through `decode_batch()` with poisoned buffers, and through `decode()` on
  <!--claim:fuzz-jp2#2-->10 JP2 seeds (<!--claim:fuzz-jp2#1-->10000 cases: JP2 boxes and palettes, among them a signed
  palette channel, made from the codestream seeds). In <!--claim:fuzz-both-refuse-->181 of them the public call refused
  the file for the memory limit (below), and the reference could not be run on it either, so they were not
  compared;
- structural fuzzing: <!--claim:struct-fuzz#1-->10000 files with structural edits (data after the codestream's end
  and after the jp2c box, a last tile-part of Psot 0, changed tile-part counts and indexes, EOC moved, tile-parts
  split, merged and swapped, truncation at marker boundaries, unknown markers, PPM, PPT, PLT and TLM; codestreams
  and JP2 files of 1, 4 and 6 or more tiles), each through `decode()` on every side and `decode_batch()`:
  <!--claim:struct-fuzz#2-->0 findings, <!--claim:struct-fuzz#3-->3699 of them decoded on the GPU (`bench/struct_fuzz.py`);
- <!--claim:concurrency#1-->900 decodes by 4 threads at once, <!--claim:concurrency#2-->0 failures.

Apple GPUs flush denormal floats to zero, which OpenJPEG on the CPU does not. The GPU path therefore declines a file
whose 9/7 or colour-transform values could fall below 2^-90, and OpenJPEG decodes it. That decline fired on
<!--claim:tiny-declines#1-->0 gate files and <!--claim:tiny-declines#2-->0 fuzzed files; it is tested on synthetic
files made to trigger it (`tests/test_tiny.py`).

## Speed, one image at a time

<!-- main-table:start -->
Release `release1_20261203e`; ms per image, one at a time, RGB 8-bit, public data; this library as `decode()` is called (the route it picks, its own overhead included); Apple ImageIO with default options, macOS 26.5.2; fastest in bold. Identical: every sample equals OpenJPEG 2.5.4's (`-ffp-contract=off`).

| image | coding | this library | OpenJPEG, 10 threads | Apple ImageIO | OpenJPEG, 1 thread | identical: this library / ImageIO |
|---|---|---|---|---|---|---|
| photo crop, 1 MP | lossless | 21.5 | **21.2** | 190 | 147 | yes / yes |
| photo crop, 4 MP | lossless | 82.7 | **82.1** | 767 | 598 | yes / yes |
| photo crop, 16 MP | lossless | **197** | 333 | 2,838 | 2,294 | yes / yes |
| photo, 39 MP | lossless | **460** | 796 | 6,437 | 5,473 | yes / yes |
| photo crop, 1 MP | lossy | 7.59 | **7.46** | 28.8 | 21.8 | yes / no |
| photo crop, 4 MP | lossy | 27.0 | **26.8** | 113 | 89.6 | yes / no |
| photo crop, 16 MP | lossy | **87.2** | 107 | 452 | 379 | yes / no |
| photo, 39 MP | lossy | **192** | 269 | 1,098 | 966 | yes / no |
<!-- main-table:end -->

Overall `decode()` is on par with OpenJPEG on all cores, and faster on the files it sends to the GPU: the median open
benchmark file takes <!--claim:median-vs-opj-open-->1.007 times OpenJPEG's time. On the
<!--claim:bench-open-->77 open benchmark files, `decode()` is faster than OpenJPEG on all
<!--claim:threads-->10 cores on <!--claim:won-opj-open-->25/77: the
<!--claim:won-opj-open-split#1-->25 it sends to the GPU (the large photos, the most compressed ones and the Sentinel-2
bands), and <!--claim:won-opj-open-split#2-->0 of the files it sends to OpenJPEG (there it is OpenJPEG timed against
itself, so any win is run to run noise). On the files it sends to OpenJPEG it costs, in general, a little more than
OpenJPEG alone, the time it takes to read the file's code-blocks and decide: at worst
<!--claim:worst-vs-opj-open-->1.127 times OpenJPEG's time (a very small lossy file). The crossover table that picks the side was fitted on
<!--claim:held-out-open#1-->39 of these files (bench/crossover_study.py fits on half its timing set); on the other
<!--claim:held-out-open#2-->38, `decode()` is faster on <!--claim:held-out-open#3-->12/38
(<!--claim:held-out-split#1-->12 on the GPU, <!--claim:held-out-split#2-->0 sent to OpenJPEG, where a win is noise),
in a median <!--claim:held-out-open#4-->1.007 of OpenJPEG's time. That half is not untouched: the table's cells were
designed looking at the held-out misses (`bench/crossover_study.py`, `cell`). Against Apple ImageIO, `decode()` is faster on
<!--claim:won-imageio-open-->77/77 of the open files ImageIO decodes, in a median
<!--claim:median-vs-imageio-open-->0.129 of its time.

These are warm times: medians of 7 decodes after at least 0.2 s of warm-up, the way a program that decodes many
files sees them. A program that decodes one file now and then finds the machine idle and its clocks down; decoded
once after 1 s idle, `decode()` takes a median <!--claim:median-idle-vs-opj-open-->0.992 of OpenJPEG's time on the open
files, and the 39 MP lossless photo <!--claim:idle-39mp-lossless#1-->491.6 ms against
<!--claim:idle-39mp-lossless#2-->824.1 ms.

![decode time](docs/images/decode-time.png)

### Where it loses

On a file it sends to OpenJPEG, `decode()` is usually a few percent slower than OpenJPEG alone: it reads the file's
code-blocks first to pick the side. That costs most, in proportion, on the smallest files. The crossover table also
gets some files wrong: the 8 MP lossless crop goes to the CPU although the GPU path is faster on it.

<details><summary>Every benchmark file where another decoder is faster than <code>decode()</code></summary>

<!-- losses-table:start -->
Release `release1_20261203e`: of the 117 benchmark files, 91 have a decoder faster than `decode()` (52 of the 77 open files, 39 of the 40 WG04 samples). ms, one image at a time.

| file | data | decode() | route taken | GPU path | fastest other | its time | decode() slower by |
|---|---|---|---|---|---|---|---|
| bpp-lossless/lossless | open | 82.9 | CPU | 88.9 | OpenJPEG, 10 threads | 82.2 | 0.8% |
| bpp-lossy/r12 | open | 31.6 | CPU | 43.4 | OpenJPEG, 10 threads | 31.2 | 1.2% |
| bpp-lossy/r16 | open | 28.8 | CPU | 35.4 | OpenJPEG, 10 threads | 28.4 | 1.4% |
| bpp-lossy/r2 | open | 72.8 | CPU | 75.8 | OpenJPEG, 10 threads | 72.0 | 1.0% |
| bpp-lossy/r24 | open | 25.9 | CPU | 28.2 | OpenJPEG, 10 threads | 25.6 | 1.1% |
| bpp-lossy/r3 | open | 66.5 | CPU | 69.2 | OpenJPEG, 10 threads | 66.0 | 0.8% |
| bpp-lossy/r4 | open | 54.1 | CPU | 61.6 | OpenJPEG, 10 threads | 53.6 | 1.0% |
| bpp-lossy/r6 | open | 42.8 | CPU | 72.0 | OpenJPEG, 10 threads | 42.2 | 1.5% |
| bpp-lossy/r8 | open | 37.1 | CPU | 58.4 | OpenJPEG, 10 threads | 36.8 | 1.0% |
| ladder-L-gray16/artificial | open | 52.5 | CPU | 95.4 | OpenJPEG, 10 threads | 52.2 | 0.7% |
| ladder-L-gray16/cathedral | open | 92.9 | CPU | 92.4 | OpenJPEG, 10 threads | 92.2 | 0.8% |
| ladder-L-gray16/fireworks | open | 93.0 | CPU | 127 | OpenJPEG, 10 threads | 92.4 | 0.7% |
| ladder-L-gray16/flower_foveon | open | 46.3 | CPU | 77.2 | OpenJPEG, 10 threads | 45.8 | 1.1% |
| ladder-L-gray16/hdr | open | 91.4 | CPU | 91.0 | OpenJPEG, 10 threads | 90.8 | 0.7% |
| ladder-L-gray16/leaves_iso_1600 | open | 100 | CPU | 95.4 | OpenJPEG, 10 threads | 99.3 | 0.8% |
| ladder-L-gray16/leaves_iso_200 | open | 97.6 | CPU | 95.8 | OpenJPEG, 10 threads | 96.8 | 0.8% |
| ladder-L-gray16/nightshot_iso_100 | open | 101 | CPU | 129 | OpenJPEG, 10 threads | 101 | 0.6% |
| ladder-L-gray16/nightshot_iso_1600 | open | 116 | CPU | 142 | OpenJPEG, 10 threads | 115 | 0.5% |
| ladder-L-rgb8/artificial | open | 66.1 | CPU | 104 | OpenJPEG, 10 threads | 65.4 | 1.1% |
| ladder-L-rgb8/cathedral | open | 115 | CPU | 111 | OpenJPEG, 10 threads | 114 | 0.2% |
| ladder-L-rgb8/fireworks | open | 78.9 | CPU | 112 | OpenJPEG, 10 threads | 77.8 | 1.4% |
| ladder-L-rgb8/flower_foveon | open | 40.6 | CPU | 50.4 | OpenJPEG, 10 threads | 40.0 | 1.4% |
| ladder-L-rgb8/hdr | open | 101 | CPU | 98.0 | OpenJPEG, 10 threads | 101 | 0.3% |
| ladder-L-rgb8/leaves_iso_200 | open | 117 | CPU | 116 | OpenJPEG, 10 threads | 116 | 0.8% |
| ladder-L-rgb8/nightshot_iso_100 | open | 98.2 | CPU | 107 | OpenJPEG, 10 threads | 97.4 | 0.8% |
| ladder-Y-rgb8/artificial | open | 46.0 | CPU | 64.1 | OpenJPEG, 10 threads | 45.5 | 1.3% |
| ladder-Y-rgb8/bridge | open | 73.7 | CPU | 74.0 | OpenJPEG, 10 threads | 73.6 | 0.2% |
| ladder-Y-rgb8/cathedral | open | 39.9 | CPU | 63.2 | OpenJPEG, 10 threads | 39.9 | 0.1% |
| ladder-Y-rgb8/deer | open | 70.0 | CPU | 69.3 | OpenJPEG, 10 threads | 69.4 | 0.8% |
| ladder-Y-rgb8/fireworks | open | 50.1 | CPU | 68.3 | OpenJPEG, 10 threads | 49.4 | 1.6% |
| ladder-Y-rgb8/flower_foveon | open | 23.5 | CPU | 32.2 | OpenJPEG, 10 threads | 23.5 | 0.0% |
| ladder-Y-rgb8/hdr | open | 44.6 | CPU | 58.1 | OpenJPEG, 10 threads | 44.0 | 1.2% |
| ladder-Y-rgb8/leaves_iso_1600 | open | 39.9 | CPU | 55.5 | OpenJPEG, 10 threads | 39.5 | 1.0% |
| ladder-Y-rgb8/leaves_iso_200 | open | 40.5 | CPU | 56.0 | OpenJPEG, 10 threads | 40.1 | 0.9% |
| ladder-Y-rgb8/nightshot_iso_100 | open | 49.5 | CPU | 65.1 | OpenJPEG, 10 threads | 49.2 | 0.7% |
| ladder-Y-rgb8/nightshot_iso_1600 | open | 47.7 | CPU | 55.3 | OpenJPEG, 10 threads | 47.1 | 1.4% |
| sizes/0.0625MP | open | 2.79 | CPU | 12.3 | OpenJPEG, 10 threads | 2.67 | 4.8% |
| sizes/0.125MP | open | 4.02 | CPU | 13.2 | OpenJPEG, 10 threads | 3.88 | 3.4% |
| sizes/0.25MP | open | 6.39 | CPU | 16.6 | OpenJPEG, 10 threads | 6.14 | 4.2% |
| sizes/0.5MP | open | 11.4 | CPU | 25.9 | OpenJPEG, 10 threads | 11.1 | 2.5% |
| sizes/1MP | open | 21.5 | CPU | 44.9 | OpenJPEG, 10 threads | 21.2 | 1.4% |
| sizes/2MP | open | 43.0 | CPU | 52.7 | OpenJPEG, 10 threads | 42.5 | 1.1% |
| sizes/4MP | open | 82.7 | CPU | 88.8 | OpenJPEG, 10 threads | 82.1 | 0.7% |
| sizes/8MP | open | 157 | CPU | 121 | OpenJPEG, 10 threads | 156 | 0.6% |
| sizes-lossy/0.0625MP | open | 1.37 | CPU | 6.29 | OpenJPEG, 1 thread | 1.12 | 22.5% |
| sizes-lossy/0.125MP | open | 1.95 | CPU | 6.14 | OpenJPEG, 10 threads | 1.77 | 9.8% |
| sizes-lossy/0.25MP | open | 2.72 | CPU | 8.1 | OpenJPEG, 10 threads | 2.59 | 4.9% |
| sizes-lossy/0.5MP | open | 4.57 | CPU | 10.3 | OpenJPEG, 10 threads | 4.29 | 6.5% |
| sizes-lossy/1MP | open | 7.59 | CPU | 12.8 | OpenJPEG, 10 threads | 7.46 | 1.8% |
| sizes-lossy/2MP | open | 14.0 | CPU | 17.7 | OpenJPEG, 10 threads | 13.7 | 2.3% |
| sizes-lossy/4MP | open | 27.0 | CPU | 31.1 | OpenJPEG, 10 threads | 26.8 | 0.8% |
| sizes-lossy/8MP | open | 52.8 | CPU | 59.9 | OpenJPEG, 10 threads | 52.5 | 0.6% |
| medical/CT1_J2KR | WG04 | 3.21 | CPU | 18.5 | OpenJPEG, 10 threads | 3.0 | 6.9% |
| medical/CT2_J2KR | WG04 | 2.63 | CPU | 16.2 | OpenJPEG, 10 threads | 2.44 | 7.7% |
| medical/MG1_J2KR | WG04 | 157 | GPU | 158 | OpenJPEG, 10 threads | 148 | 6.6% |
| medical/MR1_J2KR | WG04 | 3.71 | CPU | 20.1 | OpenJPEG, 10 threads | 3.56 | 4.3% |
| medical/MR2_J2KR | WG04 | 8.96 | CPU | 25.2 | OpenJPEG, 10 threads | 8.78 | 2.1% |
| medical/MR3_J2KR | WG04 | 2.43 | CPU | 17.0 | OpenJPEG, 10 threads | 2.23 | 8.9% |
| medical/MR4_J2KR | WG04 | 2.46 | CPU | 13.9 | OpenJPEG, 10 threads | 2.35 | 4.4% |
| medical/NM1_J2KR | WG04 | 2.12 | CPU | 11.7 | OpenJPEG, 10 threads | 1.96 | 8.4% |
| medical/RG1_J2KR | WG04 | 46.5 | CPU | 75.3 | OpenJPEG, 10 threads | 45.9 | 1.2% |
| medical/RG2_J2KR | WG04 | 22.3 | CPU | 46.1 | OpenJPEG, 10 threads | 22.0 | 1.4% |
| medical/RG3_J2KR | WG04 | 12.6 | CPU | 31.1 | OpenJPEG, 10 threads | 12.3 | 1.9% |
| medical/SC1_J2KR | WG04 | 43.6 | CPU | 76.9 | OpenJPEG, 10 threads | 43.4 | 0.5% |
| medical/US1_J2KR | WG04 | 4.39 | CPU | 14.0 | OpenJPEG, 10 threads | 4.17 | 5.4% |
| medical/VL1_J2KR | WG04 | 5.96 | CPU | 17.4 | OpenJPEG, 10 threads | 5.79 | 2.9% |
| medical/VL2_J2KR | WG04 | 6.38 | CPU | 17.6 | OpenJPEG, 10 threads | 6.09 | 4.8% |
| medical/VL3_J2KR | WG04 | 6.29 | CPU | 17.1 | OpenJPEG, 10 threads | 6.01 | 4.6% |
| medical/VL4_J2KR | WG04 | 78.1 | CPU | 79.7 | OpenJPEG, 10 threads | 77.8 | 0.4% |
| medical/VL6_J2KR | WG04 | 9.67 | CPU | 22.9 | OpenJPEG, 10 threads | 9.35 | 3.4% |
| medical/XA1_J2KR | WG04 | 7.13 | CPU | 19.5 | OpenJPEG, 10 threads | 6.95 | 2.5% |
| medical-lossy/CT1_J2KI | WG04 | 1.1 | CPU | 6.43 | OpenJPEG, 10 threads | 0.96 | 14.2% |
| medical-lossy/CT2_J2KI | WG04 | 1.04 | CPU | 4.85 | OpenJPEG, 10 threads | 0.91 | 15.4% |
| medical-lossy/MG1_J2KI | WG04 | 52.0 | CPU | 92.4 | OpenJPEG, 10 threads | 50.9 | 2.1% |
| medical-lossy/MR1_J2KI | WG04 | 1.04 | CPU | 6.05 | OpenJPEG, 10 threads | 0.96 | 8.2% |
| medical-lossy/MR2_J2KI | WG04 | 3.54 | CPU | 11.6 | OpenJPEG, 10 threads | 3.33 | 6.3% |
| medical-lossy/MR3_J2KI | WG04 | 1.01 | CPU | 5.28 | OpenJPEG, 10 threads | 0.87 | 17.2% |
| medical-lossy/MR4_J2KI | WG04 | 1.13 | CPU | 8.96 | OpenJPEG, 10 threads | 0.99 | 13.9% |
| medical-lossy/NM1_J2KI | WG04 | 1.09 | CPU | 1.74 | OpenJPEG, 1 thread | 0.73 | 47.8% |
| medical-lossy/RG1_J2KI | WG04 | 13.2 | CPU | 26.8 | OpenJPEG, 10 threads | 13.0 | 1.4% |
| medical-lossy/RG2_J2KI | WG04 | 13.7 | CPU | 27.6 | OpenJPEG, 10 threads | 13.4 | 2.4% |
| medical-lossy/RG3_J2KI | WG04 | 7.29 | CPU | 22.0 | OpenJPEG, 10 threads | 7.07 | 3.1% |
| medical-lossy/SC1_J2KI | WG04 | 20.4 | CPU | 47.0 | OpenJPEG, 10 threads | 20.0 | 1.9% |
| medical-lossy/US1_J2KI | WG04 | 3.4 | CPU | 12.4 | OpenJPEG, 10 threads | 3.24 | 5.1% |
| medical-lossy/VL1_J2KI | WG04 | 3.78 | CPU | 11.5 | OpenJPEG, 10 threads | 3.65 | 3.5% |
| medical-lossy/VL2_J2KI | WG04 | 3.88 | CPU | 11.9 | OpenJPEG, 10 threads | 3.68 | 5.6% |
| medical-lossy/VL3_J2KI | WG04 | 3.86 | CPU | 11.8 | OpenJPEG, 10 threads | 3.66 | 5.5% |
| medical-lossy/VL4_J2KI | WG04 | 29.2 | CPU | 36.0 | OpenJPEG, 10 threads | 29.1 | 0.3% |
| medical-lossy/VL5_J2KI | WG04 | 63.3 | CPU | 65.6 | OpenJPEG, 10 threads | 63.2 | 0.2% |
| medical-lossy/VL6_J2KI | WG04 | 3.72 | CPU | 14.0 | OpenJPEG, 10 threads | 3.58 | 3.9% |
| medical-lossy/XA1_J2KI | WG04 | 3.62 | CPU | 14.1 | OpenJPEG, 10 threads | 3.35 | 7.9% |
<!-- losses-table:end -->

</details>

The DICOM WG04 samples are public, but their licence is not stated, so they are reported in full and never counted
in a headline speed number; `decode()` is faster than OpenJPEG on all cores on <!--claim:won-opj-wg04-->1/40 of them.

## Speed, many images at once

`decode_batch()` shares a set of files between the GPU and OpenJPEG on the CPU cores. Five Sentinel-2 bands of one
product decode in <!--claim:s2-five#1-->1949.4 ms, against <!--claim:s2-five#2-->7256.7 ms for OpenJPEG decoding one file per
core and <!--claim:s2-five#3-->9663.4 ms for ImageIO the same way; 64 lossless 4 MP photos in
<!--claim:batch-l4mp#1-->2489.4 ms against <!--claim:batch-l4mp#2-->4237.3 ms and <!--claim:batch-l4mp#3-->6183.6 ms. A CT series of
133 small lossless slices decodes at <!--claim:series-ct-lossless#1-->438.9 slices per second, against
<!--claim:series-ct-lossless#2-->441.6 for OpenJPEG and <!--claim:series-ct-lossless#3-->348.4 for ImageIO: small slices are
faster on the CPU, and `decode_batch()` sends nearly all of them there. Over all the batch folders,
`decode_batch()` takes at most <!--claim:batch-worst-vs-opj-->1.044 times OpenJPEG's time.

<!-- batch-table:start -->
Release `release1_20261203e`; ms for every file of the folder, from bytes in memory to samples in memory; fastest in bold. `decode_batch` and OpenJPEG: every sample checked against OpenJPEG's. Apple ImageIO with default options, macOS 26.5.2, one file per thread on 10 threads.

| files | count | decode_batch | OpenJPEG, 10 at once | Apple ImageIO, 10 at once | GPU alone, one by one | files on the GPU |
|---|---|---|---|---|---|---|
| medical-series/ct-lidc0001/L | 133 | 303 | **301** | 382 | 2,433 | 14 |
| medical-series/ct-lidc0001/Y | 133 | 117 | **116** | 146 | 1,750 | 0 |
| medical-series/mr-upenn-t2/L | 192 | 82.2 | **78.7** | 96.8 | 2,197 | 0 |
| medical-series/mr-upenn-t2/Y | 192 | **55.1** | 56.2 | 64.0 | 1,608 | 0 |
| medical-series/mr-upenn-perf/L | 900 | 197 | 200 | **190** | 12,912 | 0 |
| medical-series/mr-upenn-perf/Y | 900 | 124 | 124 | **59.2** | 4,362 | 0 |
| generated/batchset/L-rgb8/0.25MP | 64 | **222** | 238 | 345 | 837 | 9 |
| generated/batchset/L-rgb8/1MP | 64 | **752** | 1,018 | 1,399 | 2,439 | 18 |
| generated/batchset/L-rgb8/4MP | 64 | **2,489** | 4,237 | 6,184 | 4,798 | 28 |
| generated/batchset/Y-rgb8/0.25MP | 64 | **55.9** | 57.7 | 75.6 | 552 | 0 |
| generated/batchset/Y-rgb8/1MP | 64 | **216** | 229 | 310 | 879 | 9 |
| generated/batchset/Y-rgb8/4MP | 64 | **806** | 958 | 1,261 | 2,228 | 18 |
| sentinel2 | 5 | 1,949 | 7,257 | 9,663 | **1,907** | 4 |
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
Release `release1_20261203e`: Apple ImageIO, macOS 26.5.2, with default options (CGImageSource, its own pixel bytes) against OpenJPEG 2.5.4 on the 1148 gate files; classes as `bench/imageio_compare.py` defines them.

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
reproduces the file, `prefer="cpu"` always OpenJPEG; `dtype="int32"` returns 32-bit samples. With `"narrow"`, JP2
files with a signed or direct-use palette (and odd JP2 layouts with such a palette box anywhere) come back as int32 in
every component (see [Limits](#limits)). A lossy file goes to
the GPU only after `self_check()` has passed on this GPU and macOS build (the result is cached). The samples,
component shapes, precisions and signs are the same on every route; `Image.warnings` is not: on the CPU route it
holds OpenJPEG's warnings, on the GPU route it is empty. A file that is not decoded raises `DecodeError` (also each
failed entry of `decode_batch()`); the only other exceptions are `ValueError` for a `prefer` or `dtype` that is not
one of the values above (raised before any work) and, when the OpenJPEG library itself is wrong, `NotReference` or
`OSError`.

## Limits

- Decoding only; encoding is planned, byte-identical to `opj_compress`.
- Apple silicon and macOS only; measured on an M4. Other Apple GPUs have not been run.
- Small images are faster on the CPU, and `decode()` sends them there: on them it is OpenJPEG plus a little
  overhead (see [Where it loses](#where-it-loses)).
- The GPU path declines some files: JP2 colour boxes it leaves to OpenJPEG (channel definitions, palettes), rarely
  used codestream features (progression order changes, packed packet headers), damaged or truncated files, and the
  denormal case above. OpenJPEG decodes those.
- The OpenJPEG library check (three probe decodes, `reference_check()`) refuses a build that fuses multiply-adds,
  `-ffast-math` with Apple clang included. A GCC `-ffast-math` build (CMake's Release type on Linux) was not tested
  here and may pass it while decoding some lossy files differently: use the bundled build.
- Files the GPU path does not take are decoded by OpenJPEG 2.5.4 inside your process, so they have OpenJPEG's
  robustness on damaged or hostile input. One class where OpenJPEG 2.5.4 writes outside a heap buffer is known and
  refused on every side with `DecodeError`, before OpenJPEG runs: a TLM marker that lists fewer tile-parts for a
  tile than the file has, with TNsot 0 (found by audit 7; confirmed with AddressSanitizer). The check is
  conservative: it also refuses some malformed files of that shape that OpenJPEG would decode or reject without
  overflowing (audit 8 found 119 among 63,000 generated files; no overflowing file was missed). Decode untrusted files
  in a separate process if a crash must not take yours down.
- OpenJPEG allocates a whole image before decoding it, and its code-block records, per-tile structures and wavelet
  buffers besides, so a header of a hundred bytes can claim more memory than the Mac has, which would end the
  calling process. `decode()` and `decode_batch()` refuse such a file with `DecodeError` before OpenJPEG is called.
  The limit is the Mac's physical memory (`EJ2K_MAX_IMAGE_BYTES` changes it), against an estimate of OpenJPEG's main
  allocations from the headers: the image buffers, a JP2 palette's planes, the per-tile structures, the code-block,
  precinct and tag tree records of the largest tile (4 x 4 code-blocks take about 30 bytes a sample), the tile and
  wavelet buffers, each OpenJPEG thread's Tier-1 state, the input copies, and our output copies of the components (`src/exact_jpeg2000_metal/_alloc.py`,
  with OpenJPEG 2.5.4's struct sizes checked when it is built; exact-gpu-jpeg2000's estimate, with this build's
  sizes). It is an estimate of the main allocations, not of every allocation (small per-code-block buffers and the like
  are left out). For code-blocks coded with TERMALL or BYPASS it counts OpenJPEG's per-pass segment records and
  data chunks at their worst, which can be about <!--claim:termall-overestimate#1-->10.3 times what a decode uses
  (`bench/guard_peak.py`'s RGB file with 4 x 4 code-blocks and TERMALL: <!--claim:termall-overestimate#2-->10.7 GiB
  estimated, <!--claim:termall-overestimate#3-->1.04 GiB measured), so such files are refused well before they would exhaust
  memory; raise `EJ2K_MAX_IMAGE_BYTES` to decode them. The estimate assumes at most 109 coding passes per
  code-block (Part 1, B.10.6): a malformed file whose packet headers claim more can make OpenJPEG allocate beyond
  it, by up to tens of bytes per byte of the file; such a file is not refused (decode untrusted files in a separate
  process, as above). `bench/guard_peak.py` checks it against
  the measured peak of 18 decodes made to stress it, at 1 and 10 threads; the measure is the process's physical
  footprint (`phys_footprint`), which counts the memory a process has touched, so it is weaker than a commit-charge
  measure (memory allocated and never touched is not in it). `decode_batch()` keeps the files OpenJPEG decodes at once within the limit
  together (a file waits until it fits). Because our copies are counted, a file is refused before OpenJPEG alone would
  run out: a one-component file returned as int32 when OpenJPEG's image is about half the limit, a 16-bit one at two
  thirds, an 8-bit one at four fifths, and less with small code-blocks. A file under the limit can still swap. A
  file whose headers the limit cannot read gets no estimate and is decoded by OpenJPEG unguarded; validation checks
  that no known decodable layout is in that class: of <!--claim:guard-readable#1-->1242 files (every gate file and
  fuzz seed), the limit cannot read <!--claim:guard-readable#2-->20, and OpenJPEG decodes
  <!--claim:guard-readable#3-->0 of those (`bench/guard_readable.py`), and fuzzing counts any such decode as a finding.
  Below the limit, `decode()` returns what OpenJPEG returns.
- "Equals OpenJPEG" means OpenJPEG at the thread count the route uses: all cores for `decode()`, one thread per file
  in `decode_batch()`. For some malformed inputs OpenJPEG's own result depends on its thread count:
  exact-gpu-jpeg2000 saw a malformed HTJ2K MEL segment that OpenJPEG rejects on 1 thread and decodes on 2 or more.
  This repository's fuzz corpus has no HTJ2K file, and its fuzzing compares every public decode with OpenJPEG on 1
  thread.
- `dtype="narrow"` gives each component the smallest type of its precision, with one exception: a JP2 file whose
  palette has a signed channel or a channel used directly (cmap type 0) comes out as int32, because OpenJPEG gives
  such channels values outside their stated type (a signed 8-bit palette entry 0xFF is 255). For a JP2 file whose
  box layout is not canonical (a jp2h sub-box outside jp2h, a second jp2h, a repeated pclr, cmap or cdef, anything
  but plain boxes after the codestream's end, and the like; such files always go to OpenJPEG), any palette box with such a channel anywhere before the codestream makes
  the output int32, whether or not OpenJPEG applies it: the values are OpenJPEG's either way.

## Reproduce

```sh
python3 bench/reproduce.py --pc-results <exact-gpu-jpeg2000>/bench/results/release20_20261201
```

builds everything, fetches every data set from its original source (SHA-256 checked, `docs/DATASETS.md`), runs every
gate, the fuzzing and every benchmark, draws the charts and prints each claim beside the published value. The
timed results of this release are in `bench/results/release1_20261203e/` and its validation results in
`bench/results/release1_20261204o/` (`docs/CLAIMS.md` says which run each comes from).

MIT licence (`LICENSE`). OpenJPEG (BSD-2) and the parts ported from it: [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
