"""Reproduce every published result with one command: build OpenJPEG 2.5.4 (the reference) and the native helpers,
fetch and check the data, run every correctness gate, the fuzzing and every benchmark, draw the charts, and compare
each claim with the published value.

python3 bench/reproduce.py --pc-results <exact-gpu-jpeg2000/bench/results/release20_20261201> [--out <folder>]
                           [--lib <libopenjp2 2.5.4 built with -ffp-contract=off>] [--opj <its opj_compress>]
                           [--stages openjpeg,native,fetch,validate,bench,batch,imageio,info,charts,claims]

Stages (all by default, in this order; each logs to <out>/logs/<stage>.log; the run stops at the first failure):
  openjpeg  without --lib: bench/fetch_datasets.py --sets tools (OpenJPEG 2.5.4's source, SHA-256 checked), then
            tools/openjpeg/build.sh with -ffp-contract=off into <out>/../openjpeg-strict (libopenjp2.dylib and
            opj_compress). That build is the reference (docs/reference-build.md)
  native    tools/build_native.sh: the Metal bridge and the Tier-2 helper
  fetch     bench/fetch_datasets.py --sets all: every data set from its original source, SHA-256 checked, the
            generated sets and medical series made with opj_compress, every file checked against bench/datasets.json
  validate  bench/validate.sh: the gate in six modes against OpenJPEG and against exact-gpu-jpeg2000's published
            results (--pc-results: its survey.json and gate_native.json), the decode() and decode_batch gates, the
            unit tests, 8 fuzz runs of 10,000 cases, the concurrency gate -> <out>/validate/
  bench     bench/bench.py on the 117 benchmark files (bench/bench_files.tsv): one image at a time -> bench.json
  batch     bench/batch_bench.py on the batch folders (BATCH below): many images at once -> batch.json
  imageio   bench/imageio_compare.py exact: Apple ImageIO against OpenJPEG on all 1,148 gate files
            -> imageio_exact.json
  info      bench/run_info.py: the machine and software (no user or machine names) -> run.json
  charts    bench/charts.py: the charts from this run -> <out>/charts/ (docs/images holds the published ones)
  claims    tools/doc_numbers.py --results <out> --compare: every claim from this run beside the published value
The data root is $EJ2K_DATA (default: data/ next to bench/). Python: this interpreter (NumPy and Pillow needed).
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
STAGES = ("openjpeg", "native", "fetch", "validate", "bench", "batch", "imageio", "info", "charts", "claims")
BATCH = ["medical-series/ct-lidc0001/L", "medical-series/ct-lidc0001/Y", "medical-series/mr-upenn-t2/L",
         "medical-series/mr-upenn-t2/Y", "medical-series/mr-upenn-perf/L", "medical-series/mr-upenn-perf/Y",
         "generated/batchset/L-rgb8/0.25MP", "generated/batchset/L-rgb8/1MP", "generated/batchset/L-rgb8/4MP",
         "generated/batchset/Y-rgb8/0.25MP", "generated/batchset/Y-rgb8/1MP", "generated/batchset/Y-rgb8/4MP",
         "sentinel2"]


def run(stage, cmd, out, env=None):
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    log = os.path.join(out, "logs", f"{stage}.log")
    t0 = time.time()
    print(f"[{stage}] {' '.join(os.path.relpath(c, REPO) if os.path.isabs(c) and c.startswith(REPO) else c for c in cmd)}",
          flush=True)
    with open(log, "w") as fh:
        r = subprocess.run(cmd, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT, env=dict(os.environ, **(env or {})))
    tail = open(log).read().strip().splitlines()[-12:]
    for line in tail:
        print(f"  {line}")
    print(f"[{stage}] exit {r.returncode}, {time.time() - t0:.0f} s", flush=True)
    if r.returncode:
        sys.exit(f"stage {stage} failed (log: {log})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pc-results", required=True)
    ap.add_argument("--out", default=os.path.join(REPO, "bench", "results", "reproduce"))
    ap.add_argument("--lib")
    ap.add_argument("--opj")
    ap.add_argument("--stages", default=",".join(STAGES))
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    stages = a.stages.split(",")
    bad = [s for s in stages if s not in STAGES]
    if bad:
        sys.exit(f"unknown stages {bad}; choose from {STAGES}")
    py = sys.executable
    data = os.environ.get("EJ2K_DATA") or os.path.join(REPO, "data")
    env = {"EJ2K_DATA": data}
    lib, opj = a.lib, a.opj
    if not lib:
        build = os.path.join(os.path.dirname(out), "openjpeg-strict")
        lib = os.path.join(build, "bin", "libopenjp2.7.dylib")
        opj = opj or os.path.join(build, "bin", "opj_compress")
        if "openjpeg" in stages:
            run("openjpeg-fetch", [py, "-I", "bench/fetch_datasets.py", "--sets", "tools"], out, env)
            dl = os.environ.get("EJ2K_DOWNLOADS") or os.path.join(REPO, "downloads")
            src = os.path.join(os.path.dirname(out), "openjpeg-src")
            os.makedirs(src, exist_ok=True)
            run("openjpeg-unpack", ["tar", "-xzf", os.path.join(dl, "openjpeg-2.5.4", "openjpeg-2.5.4.tar.gz"),
                                    "-C", src, "--strip-components", "1"], out)
            run("openjpeg-build", ["tools/openjpeg/build.sh", src, build, "-ffp-contract=off"], out)
    env["EJ2K_OPENJPEG"] = lib
    if opj:
        env["EJ2K_OPJ_COMPRESS"] = opj
    if "native" in stages:
        run("native", ["tools/build_native.sh"], out)
    if "fetch" in stages:
        run("fetch", [py, "-I", "bench/fetch_datasets.py", "--sets", "all"], out, env)
    if "validate" in stages:
        run("validate", ["bench/validate.sh", lib, data, os.path.join(data, "fuzzseeds", "seeds"),
                         os.path.abspath(a.pc_results), os.path.join(out, "validate")], out, dict(env, PYTHON=py))
        log = open(os.path.join(out, "logs", "validate.log")).read()
        fails = [ln for ln in log.splitlines() if "FAILED" in ln or (ln.startswith("fuzz") and "findings: 0" not in ln)
                 or (ln.startswith("gate") and ", 0 differ" not in ln)
                 or (" different or failed" in ln and ": 0 different" not in ln)]
        if fails:
            sys.exit("validation failed:\n" + "\n".join(fails))
    if "bench" in stages:
        run("bench", [py, "-I", "bench/bench.py", "--lib", lib, "--files", "bench/bench_files.tsv",
                      "--out", os.path.join(out, "bench.json")], out, env)
    if "batch" in stages:
        run("batch", [py, "-I", "bench/batch_bench.py", "--lib", lib, "--out", os.path.join(out, "batch.json")] +
            [os.path.join(data, f) for f in BATCH], out, env)
    if "imageio" in stages:
        run("imageio", [py, "-I", "bench/imageio_compare.py", "exact", "--lib", lib,
                        "--out", os.path.join(out, "imageio_exact.json")], out, env)
    if "info" in stages:
        run("info", [py, "-I", "bench/run_info.py", os.path.join(out, "run.json")], out, env)
    if "charts" in stages:
        run("charts", [py, "-I", "bench/charts.py", "--results", out, "--out", os.path.join(out, "charts")], out, env)
    if "claims" in stages:
        run("claims", [py, "-I", "tools/doc_numbers.py", "--results", out, "--compare"], out, env)


if __name__ == "__main__":
    main()
