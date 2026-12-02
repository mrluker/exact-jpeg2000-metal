# exact-jpeg2000-metal

JPEG 2000 decoding on Apple GPUs (Metal) whose output is meant to be identical, sample for sample, to OpenJPEG 2.5.4
built without floating-point contraction (`-ffp-contract=off`, or MSVC / x86-64 without FMA). Anything the GPU path
cannot reproduce exactly will be decoded by OpenJPEG itself. A port of
[exact-gpu-jpeg2000](https://github.com/mrluker/exact-gpu-jpeg2000) (NVIDIA, CUDA) to Metal.

**Status: step 2 of the port, not usable yet.** What exists:

- the Metal bridge (`native/ej2km_metal.mm`, built by `tools/build_native.sh`), which compiles every kernel with one
  IEEE rounding per float add or multiply;
- the arithmetic self-check (`exact_jpeg2000_metal.self_check()`), cached per macOS build, GPU and Metal compiler;
- the host side: parsing, the support checks, the geometry and packet tables, and Tier-2 on the CPU (the PC
  library's code and its native helper, `_host.py`), checked code-block by code-block against OpenJPEG's own Tier-2
  on all 1,148 gate files (`bench/t2_gate.py`, `bench/results/20261202_step2/`);
- the reference build study and the OpenJPEG stage profile on an Apple M4 (`docs/reference-build.md`,
  `bench/results/20261202_step1/`).

No decoder yet, so no speed or exactness claims about this library.

Requirements: macOS 14 or later on Apple silicon, Python 3.10+, NumPy, the Xcode Command Line Tools.

```sh
tools/build_native.sh
python tests/test_selfcheck.py
```

MIT licence (`LICENSE`); OpenJPEG's notices for code ported from it are in `licenses/`.
