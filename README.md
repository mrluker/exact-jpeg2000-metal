# exact-jpeg2000-metal

JPEG 2000 decoding on Apple GPUs (Metal) whose output is meant to be identical, sample for sample, to OpenJPEG 2.5.4
built without floating-point contraction (`-ffp-contract=off`, or MSVC / x86-64 without FMA). Anything the GPU path
cannot reproduce exactly will be decoded by OpenJPEG itself. A port of
[exact-gpu-jpeg2000](https://github.com/mrluker/exact-gpu-jpeg2000) (NVIDIA, CUDA) to Metal.

**Status: step 4 of the port: whole decodes on the GPU pass the gate; no public API or speed claims yet.** What
exists:

- the Metal bridge (`native/ej2km_metal.mm`, built by `tools/build_native.sh`), which compiles every kernel with one
  IEEE rounding per float add or multiply;
- the arithmetic self-check (`exact_jpeg2000_metal.self_check()`), cached per macOS build, GPU and Metal compiler;
- the host side: parsing, the support checks, the geometry and packet tables, and Tier-2 on the CPU (the PC
  library's code and its native helper, `_host.py`), checked code-block by code-block against OpenJPEG's own Tier-2
  on all 1,148 gate files (`bench/t2_gate.py`, `bench/results/20261202_step2/`);
- Tier-1 on the GPU: five kernels (`shaders/t1.metal` around `shaders/t1_port.h`, generated from OpenJPEG's t1.c by
  `tools/gen_t1_metal.py`), each gated alone against OpenJPEG's own Tier-1 output (`bench/t1_gate.py`);
- the inverse wavelets, colour transforms, DC shift and output (`shaders/dwt.metal`, `_decode.py`): whole decodes
  identical to OpenJPEG on all 1,012 gate files that are not declined (`bench/gate.py`,
  `bench/results/20261202_step4/`);
- the reference build study and the OpenJPEG stage profile on an Apple M4 (`docs/reference-build.md`,
  `bench/results/20261202_step1/`).

No public API yet, and no speed claims: the decode is exact but not tuned.

Requirements: macOS 14 or later on Apple silicon, Python 3.10+, NumPy, the Xcode Command Line Tools.

```sh
tools/build_native.sh
python tests/test_selfcheck.py
```

MIT licence (`LICENSE`); OpenJPEG's notices for code ported from it are in `licenses/`.
