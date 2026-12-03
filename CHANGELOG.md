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
  Fuzzing covers the GPU path with each Tier-1 kernel, `decode()`, and `decode_batch()` with poisoned buffers. The
  two API fuzz modes allow 60 s per case (the others 20 s): there a file the GPU path declines is decoded twice by
  OpenJPEG (the fallback, then the reference check); a 65,534-tile case (seed 289, case 8768) passed 20 s with two
  workers. Any timeout fails validation; each run records its slowest case.
- The CPU route copies OpenJPEG's components out one at a time, straight into the output type, and frees each one as
  it goes: the peak is OpenJPEG's image plus one output component (it was about twice the image).
- A file whose header claims an image larger than the Mac's physical memory (OpenJPEG's image buffers, 4 bytes per
  sample, plus the largest output component) is refused with `DecodeError` before OpenJPEG is called: OpenJPEG 2.5.4 would allocate it and macOS would
  end the process (fuzz seed 289 case 8542, 192 GiB). `EJ2K_MAX_IMAGE_BYTES` changes the limit. In a batch the file
  gets its DecodeError and the rest decode. Below the limit `decode()` equals OpenJPEG: seed 289 case 8768 (9 GiB,
  decoded by OpenJPEG on a 16 GB Mac) is pinned as identical by `bench/fuzz_pins.py`.
