# Changelog

## 0.1.0

First public release: decoding.

- `decode()`: one JPEG 2000 file (JP2 or codestream) on the GPU (Metal) or with OpenJPEG on the CPU, whichever a
  fitted crossover table expects to be faster; every sample equals OpenJPEG 2.5.4's (built with
  `-ffp-contract=off`) either way. A file the GPU path cannot reproduce goes to OpenJPEG.
- `decode_batch()`: many files at once, shared between the GPU and OpenJPEG on the CPU cores.
- `self_check()`: the GPU float arithmetic check, cached per macOS build, GPU and Metal compiler.
- The CPU route refuses an OpenJPEG library that does not decode like the reference build (a build that fuses multiply-adds, as Apple clang does by default)
  unless `EJ2K_ALLOW_NONREFERENCE_OPENJPEG=1`.
- Gates, fuzzing, benchmarks against OpenJPEG and Apple ImageIO, and `bench/reproduce.py` to run them all again.
  Fuzzing covers the GPU path with each Tier-1 kernel, `decode()`, `decode_batch()` with poisoned buffers, and
  `decode()` on JP2 seeds with palettes (`bench/make_jp2_seeds.py`). An internal error escaping a public call is a
  finding, and so is OpenJPEG failing without a message, unless the memory limit's JP2 walk predicts that OpenJPEG's
  box walk refuses the file (some of its box readers fail silently: a truncated or second pclr, a second cdef), and
  so is a CPU-route decode of a file whose headers the memory limit cannot read (GUARD-BYPASSED).
  `bench/guard_readable.py` checks that OpenJPEG decodes none of the gate files and seeds the limit cannot read. The three API fuzz modes allow 60 s per case (the others 20 s): there a file the GPU path declines is
  decoded twice by OpenJPEG (the fallback, then the reference check); a 65,534-tile case (seed 289, case 8768) passed
  20 s with two workers. Any timeout fails validation; each run records its slowest case. `bench/validate.sh` keeps
  every step's exit status and `bench/reproduce.py` also requires each expected passing line.
- The CPU route copies OpenJPEG's components out one at a time, straight into the output type, and frees each one as
  it goes, instead of copying the whole image as int32 while OpenJPEG's was alive (on the 120 MP Sentinel-2 TCI:
  1,910 MB peak against 3,289 MB, and 1,408 MB for plain OpenJPEG). On macOS the freed buffers can stay in the
  process's footprint, so the peak can reach OpenJPEG's image plus every copy. Running out of memory during that
  copy is reported as such.
- A file whose OpenJPEG allocations, estimated from its headers, exceed the Mac's physical memory is refused with
  `DecodeError` before OpenJPEG is called: OpenJPEG 2.5.4 would allocate them and macOS would end the process (fuzz
  seed 289 case 8542, 192 GiB). The estimate (`_alloc.py`, exact-gpu-jpeg2000's with this build's sizes) is OpenJPEG's image
  buffers, a JP2 palette's planes, its per-tile structures, the code-block, precinct and tag tree records of the
  largest tile at the smallest code-block and precinct sizes of any COD or COC (main and tile-part headers), the
  tile and wavelet buffers (per OpenJPEG thread), the input copies and our output copies, with OpenJPEG's
  struct sizes checked when it is built. The codestream is found as OpenJPEG finds it: the JP2 boxes as it walks
  them (including a box header it cannot read, an XL length of 2^32 or more, after which it reads the codestream,
  and jp2h sub-boxes placed before jp2h after an unknown box, which it applies), and an unknown marker after SOC
  skipped as it skips it. `bench/guard_peak.py` checks the estimate against
  the measured peak of 18 decodes made to stress it, at 1 and 10 threads. `EJ2K_MAX_IMAGE_BYTES` changes the limit.
  `decode_batch()` keeps the files OpenJPEG decodes at once within the limit together; a file over it on its own
  gets its DecodeError and the rest decode. Below the limit `decode()` equals OpenJPEG: seed 289 case 8768 (decoded
  by OpenJPEG on a 16 GB Mac) is pinned as identical by `bench/fuzz_pins.py`. OpenJPEG failing without a message
  (in practice an allocation the limit missed) is reported as such, and fuzzing counts it as a finding.
- `dtype="narrow"`: a JP2 file whose palette has a signed channel or a direct-use channel comes out as int32, with
  OpenJPEG's values (it would otherwise wrap a signed channel's entries, which OpenJPEG reads unsigned).
- JP2 box layouts: the GPU path takes only a canonical layout (jP, ftyp, boxes OpenJPEG has no handler for, one jp2h
  with ihdr first, colr any number of times and bpcc, pclr, cmap, cdef, res at most once each, then jp2c; XL lengths
  with the high word 0). Any other layout goes to OpenJPEG, and the memory limit and the dtype rule treat it
  conservatively: the largest palette box anywhere before the codestream is counted, and any palette box there with
  a signed or direct-use channel makes the output int32. Four divergences between OpenJPEG's box walk and this
  package's were found by audits (an aborted XL box, misplaced sub-boxes after an unknown box, which OpenJPEG's
  JP2_STATE_UNKNOWN = 0x7fffffff makes it apply, silent box readers, jp2c lengths); each is modelled exactly, and
  this rule keeps a fifth from producing wrong samples. OpenJPEG also reads the boxes after the codestream's EOC
  once the image is decoded, and fails the decode on a malformed one: the GPU path takes a file only when what
  follows EOC is fewer than 8 bytes or regular boxes OpenJPEG has no handler for (audit 5), and, when the last
  tile-part has Psot 0 (which OpenJPEG reads to the end of the file, not of the jp2c box), only when the jp2c box
  ends the file (audit 6). The conservative palette
  scan reads at most 255 cmap entries per box (it was quadratic in the file size) and reads XL-headed pclr boxes. `bench/guard_readable.py` also checks that the components
  the limit's walk expects are the ones OpenJPEG returns on every gate file and seed it decodes.
- `run.json` records the SHA-256 of every built library and of the OpenJPEG library used, and the commit and tree
  state at the start of the run as well as at its end.

- `bench/route_equality.py` (every benchmark and batch file plans the same route under two commits, taken from git;
  the result records both commits and every file's routes) and
  `bench/header_cost.py` (the memory limit's header read against OpenJPEG's decode time): the evidence that lets a
  fix touching only the header walk, the memory limit, tests, harness or docs keep the timed results of the last
  full run, with a validate-only run on the fix (docs/CLAIMS.md names both runs).

- `bench/struct_fuzz.py`, a validate step: structural differential fuzzing (10,000 cases, seed 301) of the layouts
  where a header parser and OpenJPEG's walk can stop at different points: bytes and boxes after EOC and after the
  jp2c box, Psot 0, TNsot, TPsot and tile indexes, EOC dropped, duplicated or moved, tile-parts split, merged and
  swapped, empty SODs, truncation at marker boundaries, unknown markers, PPM, PPT, PLT and TLM, on 1-tile, 4-tile
  and 6-or-more-tile seeds, as codestreams and JP2 files. Each case goes through decode(prefer="gpu"), "auto",
  "cpu" and decode_batch with known-good neighbours, against plain OpenJPEG. On the code before audits 5 and 6 it
  finds both of their issues.

- Refused on every side with `DecodeError`, before OpenJPEG runs: files on which OpenJPEG 2.5.4 writes outside a
  heap buffer (a valid TLM listing fewer tile-parts for a tile than the file has, the extra tile-part with TNsot 0:
  `opj_j2k_read_sod` writes past the index `opj_j2k_build_tp_index_from_tlm` sized; AddressSanitizer:
  heap-buffer-overflow). `_alloc.openjpeg_overflow` models OpenJPEG's TLM reading and its tile-part walk; on the 1,500
  generated TLM files of `bench/tlm_overflow_check.py` it flagged all 165 that overflow under AddressSanitizer and
  refused none that OpenJPEG decodes. It is conservative: audit 8 generated 63,000 more such files, missed no
  overflow, and found 119 malformed files it refuses although OpenJPEG decodes or rejects them without overflowing.
  The fuzz harnesses never run OpenJPEG on such a file. 0 of the 4,183 gate, benchmark, batch and seed files are
  affected. `_cpu` takes the check from the memory limit's own header walk; `decode()` runs it before a GPU decode
  of a file with a TLM, and `decode_batch()` on its GPU thread for files with a TLM (none of the batch folders' files
  has one). Above 65,535 tiles it does not run (OpenJPEG refuses such a file at SIZ). `bench/tlm_overflow_check.py`
  regenerates the 1,500 files and checks the predicate against the AddressSanitizer labels recorded in
  `bench/tlm_overflow_labels.json` (with `tools/openjpeg/asan_driver.c` built under AddressSanitizer it records
  them again); it is a validate step.
- `bench/struct_fuzz.py` also builds that TLM class and Psot values other than exact and 0, and fails a run in which
  the GPU path decoded nothing.

- The memory limit's estimate counts each OpenJPEG thread's Tier-1 state, as exact-gpu-jpeg2000 does: threads x
  (2 x 4096 x 4 + 65536 + 100 x 160) + the file's bytes. Without it the validate run on 8671f28 measured one of the
  28 guard-peak decodes (a 9/7 gray file at 10 threads) at 0.999 of the estimate; earlier runs' lowest ratios were
  1.004 and 1.005.

- Memory limit (audits 8 and 9): with TERMALL or BYPASS code-blocks the estimate counts, per code-block, OpenJPEG's
  segment records at their worst (110: one per coding pass, `opj_t2_init_seg`) and its data-chunk array (127 x 16
  bytes, `opj_t2_read_packet_data`), whatever the QCD says: OpenJPEG takes the pass count from the packet headers.
  Before, a 4 x 4 code-block TERMALL file measured 0.708 of the estimate (audit 8) and a 16-bit 8 x 8 one 0.662
  (audit 9, with a bound from the QCD); audit 9's 74 measurements are now all within it (lowest ratio 1.181). It is
  deliberately high for such files (up to about 10x). It assumes at most 109 coding passes per code-block (Part 1,
  B.10.6): a malformed file whose packet headers claim more passes can make OpenJPEG allocate beyond the estimate,
  by up to tens of bytes per byte of the file (audit 10, from OpenJPEG's source: it does not check the count), and
  is not refused. `bench/guard_peak.py` adds a TERMALL style and two 16-bit
  TERMALL files (18 files). A huge tile grid with a TLM no longer makes the overflow
  check build a list per tile (it raised OverflowError or MemoryError instead of DecodeError, and lost a whole
  `decode_batch()`); `decode_batch()`'s CPU workers also turn any failure of the estimate into that file's
  DecodeError.

- The GPU path declines a file with more than 512 components or 16,384 tile-components before building its tables
  (audit 9: a 49 KB file with 16,384 components took 1.7 GiB and 15 s in that header pass; real files have at most
  257 and 5,772). `dtype` other than "narrow" or "int32" raises ValueError. The TLM model counts entries instead of
  listing them.

- The reference is stated as OpenJPEG 2.5.4 built without contraction AND without `-ffast-math`: OpenJPEG's CMake
  adds `-ffast-math` to GCC Release builds (not to Clang ones). With Apple clang, `-ffast-math -ffp-contract=off`
  decodes the gate files like the reference and the probe accepts it; `-ffast-math` alone is refused by the probe.
  A GCC `-ffast-math` build was not checked here and may pass the probe (README Limits).

## Planned for 0.2

- Probe cases that discriminate a GCC `-ffast-math` build (exact-gpu-jpeg2000 found one decoding lossy files
  differently that a seven-case probe accepted).

- Refuse, on every route, a file whose packet headers give a code-block more than 109 coding passes (the native
  Tier-2 reads them already for the GPU path): the memory limit then bounds malformed files too (audit 10).

- The memory limit for TERMALL / BYPASS files: bound the segment records and data chunks by the file's size (each
  needs packet header bits and data) instead of the worst case per code-block, which can be 10x high.
- The header walks: cap the marker segments walked (audit 9: 64 MiB of tiny marker segments take 2 to 12 s in pure
  Python; linear, not a hang).

- Label a cdef box with bytes after its entries as exact-gpu-jpeg2000 does once both agree on it: OpenJPEG accepts
  the extra bytes, both packages call it a header error now (issue397.jp2, which OpenJPEG refuses for another
  reason); decode() gives OpenJPEG's result either way. Likewise the header-error labels audit 6 found on files
  OpenJPEG decodes (bytes after the last tile-part without EOC, an empty or out-of-range trailing SOT, a jp2c box
  whose length is wrong): all go to OpenJPEG already.

- Decline files with more than 16,384 tiles straight to OpenJPEG (overridable), before the GPU planning: the largest
  tile count among the 1,012 files the GPU path decodes identically is 1,924. Measured on the 0.1.0 gate corpus.
- The fuzz harness: hash each decode once (the API modes hash about 9.7 GB twice on the slowest case).
- Fuzzing: compare a public decode with OpenJPEG at exactly the thread count the route used, recorded on the result
  (0.1.0 compares with OpenJPEG on 1 thread, which can only report more).
