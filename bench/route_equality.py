"""Route equality between two commits, without timing: for every benchmark file (bench/bench_files.tsv) and every file
of the batch folders (bench/reproduce.py BATCH), the route decode() plans (GPU, or CPU with its reason) must be the
same under both commits, file for file. Used when a fix touches only the header walk, the memory limit, tests,
harness or docs, so that the timed results of the last full run still describe the code (docs/CLAIMS.md names both
runs and this check).

python -I bench/route_equality.py --old-src <old src dir> --new-src <new src dir> --lib <libopenjp2> --out <json>
The planned route is decode(prefer="auto")'s decision before any GPU work: _host.prepare and Tier-2 (a decline and
its reason), the float self-check for lossy files, the crossover table. Each commit is imported in its own process.
"""
import argparse
import json
import os
import subprocess
import sys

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
    ap.add_argument("--old-src", required=True)
    ap.add_argument("--new-src", required=True)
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
    lst = os.path.join(os.path.dirname(os.path.abspath(a.out)), ".route_files.json")
    with open(lst, "w") as fh:
        json.dump(files, fh)
    routes = {}
    for name, src in (("old", a.old_src), ("new", a.new_src)):
        r = subprocess.run([sys.executable, "-I", "-c", CHILD, src, a.lib, lst], capture_output=True, text=True)
        if r.returncode:
            print(r.stderr[-2000:])
            print(f"route equality: FAILED ({name} commit did not run)")
            return 1
        routes[name] = json.loads(r.stdout.strip().splitlines()[-1])
    os.remove(lst)
    rel = lambda p: os.path.relpath(p, a.data)                    # noqa: E731
    differ = [{"file": rel(p), "old": routes["old"][p], "new": routes["new"][p]} for p in files
              if routes["old"][p] != routes["new"][p]]
    gpu = sum(1 for p in files if routes["new"][p] == "gpu")
    with open(a.out, "w") as fh:
        json.dump({"files": len(files), "benchmark_files": nbench, "batch_files": len(files) - nbench,
                   "equal": len(files) - len(differ), "gpu_routed": gpu, "differ": differ}, fh, indent=1)
    for d in differ[:20]:
        print("  DIFFERENT ROUTE:", d)
    print(f"route equality: {len(files) - len(differ)} of {len(files)} files plan the same route under both commits "
          f"({nbench} benchmark files, {len(files) - nbench} batch files; {gpu} to the GPU)")
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
