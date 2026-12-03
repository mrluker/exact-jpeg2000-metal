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
  finding. The three API fuzz modes allow 60 s per case (the others 20 s): there a file the GPU path declines is
  decoded twice by OpenJPEG (the fallback, then the reference check); a 65,534-tile case (seed 289, case 8768) passed
  20 s with two workers. Any timeout fails validation; each run records its slowest case. `bench/validate.sh` keeps
  every step's exit status and `bench/reproduce.py` also requires each expected passing line.
- The CPU route copies OpenJPEG's components out one at a time, straight into the output type, and frees each one as
  it goes: the peak is OpenJPEG's image plus one output component (it was about twice the image). Running out of
  memory during that copy is reported as such.
- A file whose OpenJPEG allocations, estimated from its headers, exceed the Mac's physical memory is refused with
  `DecodeError` before OpenJPEG is called: OpenJPEG 2.5.4 would allocate them and macOS would end the process (fuzz
  seed 289 case 8542, 192 GiB). The estimate is OpenJPEG's image buffers (4 bytes per sample), its per-tile header
  structures (tiles times components; OpenJPEG's struct sizes, checked when it is built), a JP2 palette's expanded
  planes (the JP2 boxes found as OpenJPEG finds them), and the largest output component. `EJ2K_MAX_IMAGE_BYTES`
  changes the limit. `decode_batch()` keeps the files OpenJPEG decodes at once within the limit together; a file over
  it on its own gets its DecodeError and the rest decode. Below the limit `decode()` equals OpenJPEG: seed 289 case
  8768 (9 GiB, decoded by OpenJPEG on a 16 GB Mac) is pinned as identical by `bench/fuzz_pins.py`.
- `dtype="narrow"`: a JP2 file whose palette has a signed channel or a direct-use channel comes out as int32, with
  OpenJPEG's values (it would otherwise wrap a signed channel's entries, which OpenJPEG reads unsigned).
- `run.json` records the SHA-256 of every built library and of the OpenJPEG library used, and the commit and tree
  state at the start of the run as well as at its end.

## Planned for 0.2

- Decline files with more than 16,384 tiles straight to OpenJPEG (overridable), before the GPU planning: the largest
  tile count among the 1,012 files the GPU path decodes identically is 1,924. Measured on the 0.1.0 gate corpus.
- The fuzz harness: hash each decode once (the API modes hash about 9.7 GB twice on the slowest case).
