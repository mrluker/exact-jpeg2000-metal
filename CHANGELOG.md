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
