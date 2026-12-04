"""Reproduce every published result with one command: build OpenJPEG 2.5.4 (the reference) and the native helpers,
fetch and check the data, run every correctness gate, the fuzzing and every benchmark, draw the charts, and compare
each claim with the published value.

python3 bench/reproduce.py --pc-results <exact-gpu-jpeg2000/bench/results/release20_20261201> [--out <folder>]
                           [--lib <libopenjp2 2.5.4 built with -ffp-contract=off> --opj <its opj_compress>]
                           [--stages native,fetch,validate,bench,batch,imageio,info,charts,claims]

Stages (all by default, in this order; each logs to <out>/logs/<stage>.log; the run stops at the first failure):
  native    tools/build_native.sh: the Metal bridge, the Tier-2 helper and, without --lib, OpenJPEG 2.5.4 built
            with -ffp-contract=off (tools/fetch_openjpeg.py: the release source, size and SHA-256 checked), the
            reference every result is compared with (docs/reference-build.md); its opj_compress makes the data
  fetch     bench/fetch_datasets.py --sets all: every data set from its original source, SHA-256 checked, the
            generated sets and medical series made with opj_compress, every file checked against bench/datasets.json
  validate  bench/validate.sh: the gate in six modes against OpenJPEG and against exact-gpu-jpeg2000's published
            results (--pc-results: its survey.json and gate_native.json), the decode() and decode_batch gates, the
            unit tests, 11 fuzz runs of 10,000 cases, the fuzz pins, the memory limit's estimate against measured
            decodes (bench/guard_peak.py), the concurrency gate -> <out>/validate/;
            it fails on any failed step, and on any expected line missing (validation_failures)
  bench     bench/bench.py on the 117 benchmark files (bench/bench_files.tsv): one image at a time -> bench.json
  batch     bench/batch_bench.py on the batch folders (BATCH below): many images at once -> batch.json
  imageio   bench/imageio_compare.py exact: Apple ImageIO (default options) against OpenJPEG on all 1,148 gate
            files -> imageio_exact.json; then depth: every gate file deeper than 8 bits through each way of asking
            ImageIO for more bits -> imageio_depth.json
  info      bench/run_info.py: the machine and software (no user or machine names) -> run.json
  charts    bench/charts.py: the charts from this run -> <out>/charts/ (docs/images holds the published ones)
  claims    tools/doc_numbers.py --results <out> --compare: every claim from this run beside the published value
The data root is $EJ2K_DATA (default: data/ next to bench/). Python: this interpreter (NumPy and Pillow needed).
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
STAGES = ("native", "fetch", "validate", "bench", "batch", "imageio", "info", "charts", "claims")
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


GATES = ("rule", "wpb", "shared32", "dwtlines", "t2serial", "poison")
FUZZ = ("native", "t2serial", "t1wpb", "t1il", "dwtlines", "t1wpb8", "t1shared", "native2", "api", "apibatch", "apijp2")


def validation_failures(log):
    """Every reason validate.log shows a failure: bench/validate.sh exits 1 when a step fails (the run stops there),
    and each expected line must also be present exactly once and say what a pass says, so a step that crashed after
    printing something else, or a line that is missing, fails too."""
    import re
    lines = log.splitlines()
    fails = [ln for ln in lines if "FAILED" in ln or "MISMATCH" in ln or ln.startswith("  finding:")]
    want = [(f"gate {g}", re.compile(rf"gate {g}: \{{'identical': \d+.*\}} [\d.]+ s \| \d+ files agree with the PC "
                                     rf"gate, 0 differ$")) for g in GATES]
    want += [(f"api gate prefer={p}", re.compile(rf"api gate prefer={p}: \{{'identical': \d+(, 'rejected': \d+)?\}} "
                                                 rf"paths ")) for p in ("auto", "gpu")]
    want += [("batch gate", re.compile(r"batch gate \(poisoned pools\): \d+ results in \d+ modes .*: 0 different or "
                                       r"failed; poison True;"))]
    want += [(f"test {t}", re.compile(rf"test {re.escape(t)}: ok \([1-9]\d* tests\)$"))
             for t in sorted(os.listdir(os.path.join(REPO, "tests"))) if t.startswith("test_") and t.endswith(".py")]
    want += [(f"fuzz {f}", re.compile(rf"fuzz {f} \(seed \d+, t1 \w+\): findings: 0; cases 10000; ")) for f in FUZZ]
    want += [("fuzz pins", re.compile(r"fuzz pins: .*pins: ok\s*$")),
             ("guard readable", re.compile(r"guard readable: \d+ files .*; components as OpenJPEG returns them on "
                                           r"(\d+) of \1 decoded; \d+ the limit cannot read; of those OpenJPEG decodes: 0$")),
             ("struct fuzz", re.compile(r"struct fuzz \(seed 301\): findings: 0; cases 10000; decoded \d+, both refuse "
                                        r"\d+, unsafe refused \d+; GPU took [1-9]\d* \(gpu\) / \d+ \(auto\) / "
                                        r"[1-9]\d* \(batch\)")),
             ("tlm overflow", re.compile(r"tlm overflow: 1500 files with a TLM; overflow under AddressSanitizer "
                                         r"(\d+), flagged \d+, missed 0; flagged without an overflow \d+, of them "
                                         r"OpenJPEG decodes 0$")),
             ("guard peak", re.compile(r"guard peak: guard peak: (\d+) of \1 decodes within the estimate, lowest ratio [\d.]+: ok$")),
             ("concurrency", re.compile(r"concurrency: \d+ decodes .*: 0 different or failed, 0 inconsistent$")),
             ("validate", re.compile(r"validate: every step passed$"))]
    for name, rx in want:
        n = sum(1 for ln in lines if rx.match(ln))
        if n != 1:
            fails.append(f"{name}: {n} passing lines (want 1)")
    return fails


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
    # the commit and whether the tree is clean when the run starts (run.json records them again at the info stage)
    os.makedirs(out, exist_ok=True)
    git = lambda *a: subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True).stdout.strip()  # noqa
    with open(os.path.join(out, "start.json"), "w") as fh:
        json.dump({"commit": git("rev-parse", "HEAD"), "stages": stages,
                   "tree_clean": git("status", "--porcelain", "--", ".", ":(exclude)bench/results") == ""}, fh,
                  indent=1)
    data = os.environ.get("EJ2K_DATA") or os.path.join(REPO, "data")
    env = {"EJ2K_DATA": data}
    # without --lib: the reference build the native stage makes (tools/build_native.sh), and its opj_compress
    lib = a.lib or os.path.join(REPO, "src", "exact_jpeg2000_metal", "libopenjp2.7.dylib")
    opj = a.opj or (None if a.lib else os.path.join(REPO, "build", "openjpeg-strict", "bin", "opj_compress"))
    env["EJ2K_OPENJPEG"] = lib
    if opj:
        env["EJ2K_OPJ_COMPRESS"] = opj
    if "native" in stages:
        run("native", ["tools/build_native.sh"] + (["--no-openjpeg"] if a.lib else []), out, dict(env, PYTHON=py))
    if "fetch" in stages:
        run("fetch", [py, "-I", "bench/fetch_datasets.py", "--sets", "all"], out, env)
    if "validate" in stages:
        run("validate", ["bench/validate.sh", lib, data, os.path.join(data, "fuzzseeds", "seeds"),
                         os.path.abspath(a.pc_results), os.path.join(out, "validate")], out, dict(env, PYTHON=py))
        fails = validation_failures(open(os.path.join(out, "logs", "validate.log")).read())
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
        run("imageio-depth", [py, "-I", "bench/imageio_compare.py", "depth", "--lib", lib,
                              "--out", os.path.join(out, "imageio_depth.json")], out, env)
    if "info" in stages:
        run("info", [py, "-I", "bench/run_info.py", os.path.join(out, "run.json")], out, env)
    if "charts" in stages:
        run("charts", [py, "-I", "bench/charts.py", "--results", out, "--out", os.path.join(out, "charts")], out, env)
    if "claims" in stages:
        run("claims", [py, "-I", "tools/doc_numbers.py", "--results", out, "--compare"], out, env)


if __name__ == "__main__":
    main()
