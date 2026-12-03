# Claims

Every number the README states, with the result file it is computed from and how. `tools/doc_numbers.py` computes
each value again from that file and fails when this table, a tagged number in the docs, a generated table or a chart
disagrees with it. All results are from one release run (`bench/reproduce.py`), in `bench/results/release1_20261202/`
unless the row says otherwise. The machine and software it ran on are in that folder's `run.json`: an Apple M4
(4 performance and 6 efficiency cores, 16 GB), macOS, OpenJPEG 2.5.4 built with `-ffp-contract=off` (0 fused
multiply-add instructions, recorded in `run.json`).

Times are medians of several timed runs after a warm-up, from the file's bytes in memory to its samples in memory,
on a machine running nothing else. They depend on the machine; the counts of identical files do not.

## Correctness

| id | value | what | from |
|---|---|---|---|
| gate-files | ? | files in the gate corpus | `validate/gate_rule.json` |
| gate-counts | ? | GPU path: identical / declined (sent to OpenJPEG) / rejected (OpenJPEG rejects them too) | `validate/gate_rule.json` |
| gate-modes | ? | gate modes run (route rule, two Tier-1 kernels forced, the line-per-thread wavelet, one-thread Tier-2, poisoned buffers) | `validate/gate_*.json` |
| gate-modes-same | ? | modes with exactly the counts above | `validate/gate_*.json` |
| gate-vs-pc | ? | files whose outcome equals exact-gpu-jpeg2000's published gate, file by file: the route-rule mode / the lowest over all modes | `validate/pc_compare_*.json` |
| api-identical | ? | `decode()`: files identical to OpenJPEG / files rejected (OpenJPEG rejects every one of them) | `validate/api_auto.json` |
| api-paths | ? | `decode()`: files it decoded on the GPU / on the CPU (OpenJPEG) | `validate/api_auto.json` |
| batch-gate | ? | `decode_batch` results checked (batches of 1, 7, 64 and all, three orders, two threads at once, poisoned buffers) / failures | `validate/batch_gate.json` |
| fuzz | ? | fuzzed files (8 runs of 10,000) / findings (a difference, crash or hang) | `validate/fuzz/` |
| concurrency | ? | decodes by 4 threads at once / failures | `validate/concurrency.json` |
| tiny-declines | ? | files declined because a 9/7 or ICT value could fall below 2^-90 (Apple GPUs flush denormals to zero): gate files (most in any mode) / fuzzed files | `validate/` |

## The reference build

| id | value | what | from |
|---|---|---|---|
| default-build-differs | ? | gate files Apple clang's default build of OpenJPEG 2.5.4 decodes differently from the reference / gate files | `bench/results/20261202_step1/openjpeg_builds.json` |
| fma-instructions | ? | fused multiply-add instructions in libopenjp2: default build / `-ffp-contract=off` build | `bench/results/20261202_step1/openjpeg_builds.json` |

## One image at a time

| id | value | what | from |
|---|---|---|---|
| bench-open | ? | benchmark files from openly licensed sets | `bench.json` |
| bench-wg04 | ? | benchmark files from the DICOM WG04 samples (licence not stated; reported apart) | `bench.json` |
| threads | ? | OpenJPEG's thread count for "all cores" | `bench.json` |
| won-opj-open | ? | open files where `decode()` is faster than OpenJPEG on all cores | `bench.json` |
| won-imageio-open | ? | open files where `decode()` is faster than Apple ImageIO / open files ImageIO decodes | `bench.json` |
| median-vs-opj-open | ? | median over the open files of `decode()`'s time / OpenJPEG's on all cores | `bench.json` |
| median-vs-imageio-open | ? | median over the open files of `decode()`'s time / ImageIO's | `bench.json` |
| worst-vs-opj-open | ? | largest ratio of `decode()`'s time to OpenJPEG's on all cores, open files | `bench.json` |
| won-opj-wg04 | ? | WG04 files where `decode()` is faster than OpenJPEG on all cores | `bench.json` |
| photo-39mp-lossless | ? | the 39 MP photo, lossless, ms: `decode()` / OpenJPEG all cores / ImageIO / OpenJPEG 1 thread | `bench.json` |
| photo-39mp-lossy | ? | the same, lossy | `bench.json` |
| imageio-bench-open | ? | open benchmark files ImageIO decodes to OpenJPEG's samples (identical, or identical after a change of form that keeps every value) | `bench.json` |

## Many images at once

| id | value | what | from |
|---|---|---|---|
| s2-five | ? | five Sentinel-2 files, ms: `decode_batch` / OpenJPEG, one file per core / ImageIO, one file per core | `batch.json` |
| batch-L4mp | ? | 64 lossless 4 MP photos, ms: the same three | `batch.json` |
| series-ct-lossless | ? | CT series of 133 lossless slices, slices per second: the same three | `batch.json` |
| batch-worst-vs-opj | ? | largest ratio of `decode_batch`'s time to OpenJPEG's (one file per core) over the batch folders | `batch.json` |

## Apple ImageIO's samples

| id | value | what | from |
|---|---|---|---|
| imageio-open | ? | open gate files (photo sets, Sentinel-2) ImageIO decodes to OpenJPEG's samples / open gate files OpenJPEG decodes | `imageio_exact.json` |
| imageio-all | ? | the same over every gate file | `imageio_exact.json` |
| imageio-different-open | ? | open gate files where ImageIO's samples differ in value | `imageio_exact.json` |
| imageio-reduced-open | ? | open gate files ImageIO returns at 8 bits although they hold more | `imageio_exact.json` |
| imageio-max-diff-open | ? | the largest difference of a sample, ImageIO against OpenJPEG, open files | `imageio_exact.json` |
