"""Route equality between two commits, without timing: for every benchmark file (bench/bench_files.tsv) and every file
of the batch folders (bench/reproduce.py BATCH), the route decode() plans (GPU, or CPU with its reason) must be the
same under both commits, file for file. Used when a fix touches only the header walk, the memory limit, tests,
harness or docs, so that the timed results of the last full run still describe the code (docs/CLAIMS.md names both
runs and this check).

python -I bench/route_equality.py --old <commit> [--new <commit>] --lib <libopenjp2> --out <json>
Each commit's src/ is taken from git (git archive, whatever the working tree holds), with the built libraries of this
checkout (native/ must be the same in both commits: checked), and imported in its own process. The planned route is
decode(prefer="auto")'s decision before any GPU work: _host.prepare and Tier-2 (a decline and its reason), the float
self-check for lossy files, the crossover table. The JSON records both full commit ids and every file's two routes;
the check fails on any difference, on no files, on no file routed to the GPU, or on the same commit twice.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

CHILD = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import exact_jpeg2000_metal as ej
from exact_jpeg2000_metal import _host, _metal, _openjpeg, _selfcheck
from exact_jpeg2000_metal._codestream import CodestreamError, Unsupported
_openjpeg.load(sys.argv[2])
out = {}
for path in json.load(open(sys.argv[3])):
    data = open(path, "rb").read()
    try:
        prep = _host.prepare(data)
        t2 = _host.tier2(prep)
    except (Unsupported, _host.GpuDeclined) as e:
        out[path] = f"cpu: declined: {e}"; continue
    except CodestreamError as e:
        out[path] = f"cpu: declined (header): {e}"; continue
    lossless = bool((prep.g.tc["transform"] == 1).all())
    if not lossless and not _selfcheck.run().get("ok"):
        out[path] = "cpu: self-check failed"; continue
    if ej._crossover(lossless, prep.samples, int(t2.passes.sum()), int(t2.ncb), len(data)) == "cpu":
        out[path] = "cpu: faster on the CPU (crossover table)"; continue
    out[path] = "gpu"
print(json.dumps(out))
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True, help="the commit of the timed run")
    ap.add_argument("--new", default="HEAD", help="the commit validated (default HEAD)")
    ap.add_argument("--lib", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=os.environ.get("EJ2K_DATA") or os.path.join(REPO, "data"))
    a = ap.parse_args()
    sys.path.insert(0, HERE)
    import reproduce
    files = []
    for line in open(os.path.join(HERE, "bench_files.tsv")):
        parts = line.rstrip("\n").split("\t")
        if len(parts) >= 2 and parts[1] and not line.startswith("#"):
            files.append(os.path.join(a.data, parts[1]))
    nbench = len(files)
    for d in reproduce.BATCH:
        root = os.path.join(a.data, d)
        files += sorted(os.path.join(root, f) for f in os.listdir(root)
                        if open(os.path.join(root, f), "rb").read(4) in (b"\xff\x4f\xff\x51", b"\x00\x00\x00\x0c"))
    git = lambda *c: subprocess.run(["git", "-C", REPO, *c], check=True, capture_output=True,       # noqa: E731
                                    text=True).stdout.strip()
    commits = {"old": git("rev-parse", a.old + "^{commit}"), "new": git("rev-parse", a.new + "^{commit}")}
    if commits["old"] == commits["new"]:
        print("route equality: FAILED (the same commit twice)")
        return 1
    if git("diff", "--name-only", commits["old"], commits["new"], "--", "native"):
        print("route equality: FAILED (native/ differs between the commits: the built libraries fit only one)")
        return 1
    files = list(dict.fromkeys(files))       # once each: five Sentinel-2 files are benchmark files and batch files
    tmp = tempfile.mkdtemp(prefix="route_equality_")
    try:
        lst = os.path.join(tmp, "files.json")
        with open(lst, "w") as fh:
            json.dump(files, fh)
        built = [f for f in os.listdir(os.path.join(REPO, "src", "exact_jpeg2000_metal")) if f.endswith(".dylib")]
        routes = {}
        for name, commit in commits.items():
            dst = os.path.join(tmp, name)
            os.makedirs(dst)
            arc = subprocess.run(["git", "-C", REPO, "archive", commit, "src"], check=True, capture_output=True).stdout
            subprocess.run(["tar", "-x", "-C", dst], input=arc, check=True)
            for f in built:
                shutil.copy2(os.path.join(REPO, "src", "exact_jpeg2000_metal", f),
                             os.path.join(dst, "src", "exact_jpeg2000_metal", f))
            r = subprocess.run([sys.executable, "-I", "-c", CHILD, os.path.join(dst, "src"), a.lib, lst],
                               capture_output=True, text=True)
            if r.returncode:
                print(r.stderr[-2000:])
                print(f"route equality: FAILED ({name} commit did not run)")
                return 1
            routes[name] = json.loads(r.stdout.strip().splitlines()[-1])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    rel = lambda p: os.path.relpath(p, a.data)                    # noqa: E731
    differ = [{"file": rel(p), "old": routes["old"][p], "new": routes["new"][p]} for p in files
              if routes["old"][p] != routes["new"][p]]
    gpu = sum(1 for p in files if routes["new"][p] == "gpu")
    with open(a.out, "w") as fh:
        json.dump({"old_commit": commits["old"], "new_commit": commits["new"], "files": len(files),
                   "benchmark_files": nbench, "batch_files_not_benchmarked": len(files) - nbench,
                   "equal": len(files) - len(differ), "gpu_routed": gpu, "differ": differ,
                   "routes": {rel(p): [routes["old"][p], routes["new"][p]] for p in files}}, fh, indent=0)
    for d in differ[:20]:
        print("  DIFFERENT ROUTE:", d)
    print(f"route equality: {len(files) - len(differ)} of {len(files)} files plan the same route under "
          f"{commits['old'][:7]} and {commits['new'][:7]} ({nbench} benchmark files, {len(files) - nbench} other batch files; "
          f"{gpu} to the GPU)")
    if not files or not nbench or not gpu:
        print("route equality: FAILED (nothing compared: no files, no benchmark files or none routed to the GPU)")
        return 1
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
