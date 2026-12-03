"""Write run.json: the machine and software a set of results was measured on (no user or machine names).

python -I bench/run_info.py <out.json> [--note TEXT]
Records the chip, its performance and efficiency cores, memory, macOS version and build, the GPU and its Metal
family and limits, the Metal framework and compiler versions, the C compiler, this repository's commit, the
SHA-256 of every built library the package loads (not in git) and of the OpenJPEG library used, and the
arithmetic self-check (run fresh, not from the cache).
"""
import argparse
import json
import os
import platform
import subprocess
import sys

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import exact_jpeg2000_metal as ejm  # noqa: E402
from exact_jpeg2000_metal import _selfcheck  # noqa: E402


def sysctl(name):
    try:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args):
    try:
        return subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    cc = subprocess.run(["clang", "--version"], capture_output=True, text=True).stdout.splitlines()
    rep = {
        "chip": sysctl("machdep.cpu.brand_string"),
        "cpu_cores": int(sysctl("hw.ncpu") or 0),
        "performance_cores": int(sysctl("hw.perflevel0.physicalcpu") or 0),
        "efficiency_cores": int(sysctl("hw.perflevel1.physicalcpu") or 0),
        "memory_bytes": int(sysctl("hw.memsize") or 0),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "clang": cc[0] if cc else None,
        "device": ejm.device_report(),
        # Apple ImageIO, measured by bench.py, batch_bench.py and imageio_compare.py: it changes with macOS updates
        "imageio_framework": _selfcheck._plist(
            "/System/Library/Frameworks/ImageIO.framework/Versions/A/Resources/version.plist", "SourceVersion"),
        "self_check": _selfcheck.run(use_cache=False),
        "commit": git("rev-parse", "HEAD"),
        # clean apart from bench/results (the run being recorded writes there)
        "tree_clean": git("status", "--porcelain", "--", ".", ":(exclude)bench/results") == "",
        "note": a.note,
    }
    start = os.path.join(os.path.dirname(os.path.abspath(a.out)), "start.json")     # bench/reproduce.py's
    if os.path.exists(start):
        with open(start) as fh:
            st = json.load(fh)
        rep["commit_at_start"], rep["tree_clean_at_start"] = st.get("commit"), st.get("tree_clean")
    # no local paths: the OpenJPEG library is recorded by its version and by its fused multiply-add count (0 for
    # the reference build, -ffp-contract=off; bench/openjpeg_builds.py)
    dev = rep["device"]
    lib = dev.pop("openjpeg_path", None)
    if dev.get("openjpeg_why"):
        dev["openjpeg_why"] = dev["openjpeg_why"].split(":")[0]
    if lib:
        import openjpeg_builds
        rep["openjpeg_fma_instructions"] = openjpeg_builds.fma_count(lib)
        rep["openjpeg_library_sha256"] = sha256(lib)
    # the built libraries are not in git (tree_clean does not cover them): their SHA-256, as the package loads them
    pkg = os.path.join(REPO, "src", "exact_jpeg2000_metal")
    rep["native_sha256"] = {n: sha256(os.path.join(pkg, n)) for n in sorted(os.listdir(pkg)) if n.endswith(".dylib")}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(rep, fh, indent=1)
    print(f"wrote {a.out}: self-check ok = {rep['self_check'].get('ok')}")


if __name__ == "__main__":
    main()
