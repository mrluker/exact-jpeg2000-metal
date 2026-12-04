# Claims

Every number the README states, with the result file it is computed from and how. `tools/doc_numbers.py` computes
each value again from that file and fails when this table, a tagged number in the docs, a generated table or a chart
disagrees with it. The results come from two runs of `bench/reproduce.py`, each on a clean working tree at its start
and its end (`run.json`: `commit_at_start`, `tree_clean_at_start`, `commit`, `tree_clean`; the built libraries, which
git does not track, by their SHA-256 in `native_sha256`):
- the timed results (`bench.json`, `batch.json`, `imageio_*.json`, the charts) from the full release run on commit
  `8d79297`, in `bench/results/release1_20261203e/`;
- the validation results (`validate/`) from a validate-only run on commit `9f39133`, in
  `bench/results/release1_20261204o/`, with `route_equality.json` and `header_cost.json` (each records its commits).
  An audit's CPU probes ran alongside part of that validate run; validation makes no speed claim, the header
  read measured under that load can only overstate its cost, and the guard peak measures memory.
Between the two commits `src/` changed only in the JP2 box walk, the memory limit (with its Tier-1 term), the GPU
path's last decline and the refusal of files OpenJPEG 2.5.4 would decode out of bounds (`git diff --stat 8d79297
9f39133 -- src`: `__init__.py` 33 lines, `_alloc.py` 150, `_codestream.py` 140, `_host.py` 13; no decode, kernel or
routing table code). The commit that adds these results changes three docstrings in `src/` and no code:
`tools/src_docstrings_only.py 9f39133` prints "src changes: docstrings only (1 files, AST-equal)" (every changed
module's syntax tree, docstrings removed, is identical to the validated commit's). Every benchmark and batch file plans the same route under both commits (route-equality below),
and the header read stays under 1 % of OpenJPEG's time (header-cost), so the timed results describe `9f39133`. Besides those docstrings, the commit that adds these results changes only documentation, results,
the documentation checker (`tools/doc_numbers.py`) and the docstring check (`tools/src_docstrings_only.py`). The machine and software it
ran on are in that folder's `run.json`: an Apple M4
(4 performance and 6 efficiency cores, 16 GB), macOS, OpenJPEG 2.5.4 built with `-ffp-contract=off` (0 fused
multiply-add instructions, recorded in `run.json`).

Times are medians of several timed runs after a warm-up, from the file's bytes in memory to its samples in memory,
on a machine running nothing else. They depend on the machine; the counts of identical files do not.

## Correctness

| id | value | what | from |
|---|---|---|---|
| gate-files | 1148 | files in the gate corpus | `validate/gate_rule.json` |
| gate-counts | 1012 / 78 / 58 | GPU path: identical / declined (sent to OpenJPEG) / rejected (OpenJPEG rejects them too) | `validate/gate_rule.json` |
| gate-modes | 6 | gate modes run (route rule, two Tier-1 kernels forced, the line-per-thread wavelet, one-thread Tier-2, poisoned buffers) | `validate/gate_*.json` |
| gate-modes-same | 6 | modes with exactly the counts above | `validate/gate_*.json` |
| gate-vs-pc | 1148 / 1148 | files whose outcome equals exact-gpu-jpeg2000's published gate, file by file: the route-rule mode / the lowest over all modes | `validate/pc_compare_*.json` |
| api-identical | 1065 / 83 | `decode()`: files identical to OpenJPEG / files rejected (OpenJPEG rejects every one of them) | `validate/api_auto.json` |
| api-paths | 123 / 942 | `decode()`: files it decoded on the GPU / on the CPU (OpenJPEG) | `validate/api_auto.json` |
| batch-gate | 12628 / 0 | `decode_batch` results checked (batches of 1, 7, 64 and all, three orders, two threads at once, poisoned buffers) / failures | `validate/batch_gate.json` |
| fuzz | 110000 / 0 | fuzzed files (runs of 10,000: the GPU path with each Tier-1 kernel, `decode()`, poisoned `decode_batch()`, `decode()` on JP2 seeds) / findings (a difference, crash, hang, a missing case, an internal error escaping a public call, or a CPU-route public decode whose headers the memory limit cannot read (GUARD-BYPASSED); a hang is a case past its time limit, 20 s, or 60 s in the three API modes where a declined file is decoded twice by OpenJPEG; seed 289 case 8768, 65,534 empty tiles, passed 20 s). A case `decode()` refuses for the memory limit, on which the reference cannot be run either, counts as "both refuse", reported per run, not a finding; `bench/fuzz_pins.py` pins one refused (seed 289 case 8542) and one decoded near the limit (case 8768, identical), and checks the CPU route's peak memory on the 120 MP Sentinel-2 TCI against a stated allowance | `validate/fuzz/` |
| guard-readable | 1242 / 20 / 0 | files checked (every gate file, the fuzz codestream seeds, the JP2 seeds) / files whose headers the memory limit cannot read / of those, files OpenJPEG decodes: must be 0 (`bench/guard_readable.py`; such a file would be decoded by OpenJPEG with no estimate) | `validate/guard_readable.json` |
| guard-components | 1159 / 1159 | of the files the memory limit reads (under the limit) and OpenJPEG decodes: those whose components, as the limit's JP2 box walk expects them (a palette's channels or the SIZ components), are the ones OpenJPEG returns / all of them (`bench/guard_readable.py`) | `validate/guard_readable.json` |
| route-equality | 2951 / 2951 | benchmark and batch-folder files whose planned route (`decode()`'s decision before any GPU work: decline and reason, self-check, crossover table) is the same under `8d79297` (the timed run) and `9f39133` (the validate run); each file once / all of them (`bench/route_equality.py`) | `route_equality.json` (validate run) |
| header-cost | 0.033 / 0.847 / 90 | the memory limit's header read as a share of OpenJPEG's decode time on all cores, in %: median / worst over the CPU-routed benchmark files / their count (fastest of 7 reads; `bench/header_cost.py`) | `header_cost.json` (validate run), `bench.json` |
| fuzz-runs | 11 | fuzz runs of 10,000 cases | `validate/fuzz/` |
| termall-overestimate | 10.3 / 10.7 / 1.04 | the memory limit's estimate over the measured peak for `bench/guard_peak.py`'s RGB file with 4 x 4 code-blocks and TERMALL, 1 thread / its estimate in GiB / measured in GiB (the TERMALL / BYPASS term counts OpenJPEG's segment records and data chunks at their worst) | `validate/guard_peak.json` |
| tlm-overflow | 1500 / 165 / 179 / 0 / 0 | generated files with a TLM (`bench/tlm_overflow_check.py`) / that overflow under OpenJPEG 2.5.4 built with AddressSanitizer (labels `bench/tlm_overflow_labels.json`) / flagged by the refusal check / overflowing but not flagged / flagged although OpenJPEG decodes them | `validate/tlm_overflow.json` |
| struct-fuzz | 10000 / 0 / 3699 | structurally edited files (`bench/struct_fuzz.py`: tails after EOC and after jp2c, Psot 0, TNsot / TPsot / tile index, EOC moved, tile-parts split, merged and swapped, empty SODs, truncation at marker boundaries, unknown markers, PPM / PPT / PLT / TLM; codestreams and JP2 files of 1, 4 and 6 or more tiles) / findings (any `decode()` side or `decode_batch()` differing from plain OpenJPEG, as for fuzz) / cases the GPU path decoded with `prefer="gpu"` | `validate/fuzz/struct.json` |
| fuzz-both-refuse | 181 | fuzzed cases `decode()` or `decode_batch()` refused for the memory limit where the reference cannot be run either (not compared) | `validate/fuzz/` |
| fuzz-jp2 | 10000 / 10 | fuzzed cases from JP2 seeds / JP2 seeds (`bench/make_jp2_seeds.py`: the codestream seeds in JP2 boxes, with palettes) | `validate/fuzz/fuzz_apijp2.json` |
| concurrency | 900 / 0 | decodes by 4 threads at once / failures | `validate/concurrency.json` |
| tiny-declines | 0 / 0 | files declined because a 9/7 or ICT value could fall below 2^-90 (Apple GPUs flush denormals to zero): gate files (most in any mode) / fuzzed files | `validate/` |

## The reference build

| id | value | what | from |
|---|---|---|---|
| default-build-differs | 474 / 1148 | gate files Apple clang's default build of OpenJPEG 2.5.4 decodes differently from the reference / gate files | `bench/results/20261202_step1/openjpeg_builds.json` |
| fma-instructions | 92 / 0 | fused multiply-add instructions in libopenjp2: default build / `-ffp-contract=off` build | `bench/results/20261202_step1/openjpeg_builds.json` |

## One image at a time

| id | value | what | from |
|---|---|---|---|
| bench-open | 77 | benchmark files from openly licensed sets | `bench.json` |
| bench-wg04 | 40 | benchmark files from the DICOM WG04 samples (licence not stated; reported apart) | `bench.json` |
| threads | 10 | OpenJPEG's thread count for "all cores" | `bench.json` |
| won-opj-open | 25/77 | open files where `decode()` is faster than OpenJPEG on all cores | `bench.json` |
| won-opj-open-split | 25 / 0 / none | of those: files `decode()` sent to the GPU / files it sent to OpenJPEG (OpenJPEG against itself, a difference within run to run noise) / the smallest time ratio among the latter ("none" when there is none) | `bench.json` |
| won-imageio-open | 77/77 | open files where `decode()` is faster than Apple ImageIO / open files ImageIO decodes | `bench.json` |
| median-vs-opj-open | 1.007 | median over the open files of `decode()`'s time / OpenJPEG's on all cores | `bench.json` |
| held-out-open | 39 / 38 / 12/38 / 1.007 | open benchmark files in the half the crossover table was fitted on / held out / held-out files where `decode()` is faster than OpenJPEG on all cores / `decode()`'s median ratio to OpenJPEG on them | `bench.json`, `bench/results/20261202_crossover/times.json` |
| held-out-split | 12 / 0 | held-out files where `decode()` is faster than OpenJPEG on all cores, sent to the GPU / sent to OpenJPEG (OpenJPEG against itself: run to run noise) | `bench.json`, `bench/results/20261202_crossover/times.json` |
| median-vs-imageio-open | 0.129 | median over the open files of `decode()`'s time / ImageIO's | `bench.json` |
| worst-vs-opj-open | 1.127 | largest ratio of `decode()`'s time to OpenJPEG's on all cores, open files | `bench.json` |
| median-idle-vs-opj-open | 0.992 | the same median, each decoded once after 1 s idle (median of 3 such), the way a program that decodes a file now and then sees it | `bench.json` |
| idle-39mp-lossless | 491.6 / 824.1 | the 39 MP photo, lossless, after 1 s idle, ms: `decode()` / OpenJPEG all cores | `bench.json` |
| won-opj-wg04 | 1/40 | WG04 files where `decode()` is faster than OpenJPEG on all cores | `bench.json` |
| photo-39mp-lossless | 459.6 / 796.1 / 6437.2 / 5472.7 | the 39 MP photo, lossless, ms: `decode()` / OpenJPEG all cores / ImageIO / OpenJPEG 1 thread | `bench.json` |
| photo-39mp-lossy | 191.8 / 269.1 / 1098.2 / 966.2 | the same, lossy | `bench.json` |
| imageio-bench-open | 25/77 | open benchmark files ImageIO decodes to OpenJPEG's samples (identical, or identical after a change of form that keeps every value) | `bench.json` |

## Many images at once

| id | value | what | from |
|---|---|---|---|
| s2-five | 1949.4 / 7256.7 / 9663.4 | five Sentinel-2 files, ms: `decode_batch` / OpenJPEG, one file per core / ImageIO, one file per core | `batch.json` |
| batch-l4mp | 2489.4 / 4237.3 / 6183.6 | 64 lossless 4 MP photos, ms: the same three | `batch.json` |
| series-ct-lossless | 438.9 / 441.6 / 348.4 | CT series of 133 lossless slices, slices per second: the same three | `batch.json` |
| batch-worst-vs-opj | 1.044 | largest ratio of `decode_batch`'s time to OpenJPEG's (one file per core) over the batch folders | `batch.json` |

## Apple ImageIO's samples

| id | value | what | from |
|---|---|---|---|
| imageio-open | 414 / 898 | open gate files (photo sets, Sentinel-2) ImageIO decodes to OpenJPEG's samples / open gate files OpenJPEG decodes | `imageio_exact.json` |
| imageio-all | 466 / 1065 | the same over every gate file | `imageio_exact.json` |
| imageio-different-open | 418 | open gate files where ImageIO's samples differ in value | `imageio_exact.json` |
| imageio-reduced-open | 36 | open gate files ImageIO returns at 8 bits although they hold more | `imageio_exact.json` |
| imageio-max-diff-open | 2 | the largest difference of a sample, ImageIO against OpenJPEG, open files | `imageio_exact.json` |
| imageio-depth | 106 / 5 / 0 | gate files deeper than 8 bits / ways of asking ImageIO for their samples (default options, float allowed, HDR decode request, redrawn into a 16-bit context, Core Image to 16-bit RGBA) / files any way returned with more than 8 bits of data (a 16-bit result whose every value is a multiple of 257 is 8-bit data widened) | `imageio_depth.json` |
