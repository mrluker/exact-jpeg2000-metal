"""Which OpenJPEG 2.5.4 build is the reference on a Mac: compare builds' decodes with the PC library's reference.

python -I bench/openjpeg_builds.py --pc-survey <exact-gpu-jpeg2000 survey.json> --out <json>
       --build NAME=<libopenjp2.dylib>,<survey.json>,<flags> [--build ...] [--fetch-report <json>]

For each build: the number of fused multiply-add instructions in the library (objdump), and how many of the gate
files decode to the same samples as the PC reference (the SHA-256 of bench/ref_survey.py's identity hash, which
exact-gpu-jpeg2000 publishes for its 1,148 gate files). The surveys are made with that repository's
bench/ref_survey.py --no-features, one per build. The PC reference is OpenJPEG 2.5.4 built with MSVC for x86-64.
"""
import argparse
import json
import os
import re
import subprocess

FMA = re.compile(r"\b(fmla|fmls|fmadd|fmsub|fnmadd|fnmsub)\b")


def fma_count(lib):
    out = subprocess.run(["objdump", "-d", "--no-show-raw-insn", lib], capture_output=True, text=True, check=True)
    return sum(1 for line in out.stdout.splitlines() if FMA.search(line))


def clang_version():
    out = subprocess.run(["clang", "--version"], capture_output=True, text=True, check=True).stdout
    return out.splitlines()[0].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pc-survey", required=True)
    ap.add_argument("--build", action="append", required=True)
    ap.add_argument("--fetch-report")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pc = {f["file"]: f for f in json.load(open(a.pc_survey))["files"]}
    res = {"reference": "OpenJPEG 2.5.4 as built for exact-gpu-jpeg2000 (MSVC, x86-64, no FMA)",
           "compiler": clang_version(), "gate_files": len(pc), "builds": {}}
    for spec in a.build:
        name, rest = spec.split("=", 1)
        lib, survey, flags = rest.split(",", 2)
        mine = json.load(open(survey))["files"]
        same, diff, status = 0, [], 0
        for f in mine:
            p = pc[f["file"]]
            if bool(f.get("ok")) != bool(p.get("ok")):
                status += 1
            elif not f.get("ok") or f["sha256"] == p["sha256"]:
                same += 1
            else:
                feat = p.get("features", {})
                diff.append({"set": f["set"], "file": f["file"], "transform": feat.get("transform")})
        lossy = sum(1 for d in diff if d["transform"] and 0 in d["transform"])
        res["builds"][name] = {"flags": flags, "fma_instructions": fma_count(lib), "files": len(mine),
                               "identical": same, "different": len(diff), "different_with_97": lossy,
                               "ok_status_differs": status, "different_files": diff}
    if a.fetch_report:
        rep = json.load(open(a.fetch_report))["report"]
        res["datasets_made_with_first_build"] = {
            k: {"files": v["files"], "equal": v["ok"], "different": len(v["different"]),
                "different_lossy": len(v["different_lossy"]), "missing": len(v["missing"])} for k, v in rep.items()}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    for k, b in res["builds"].items():
        print(f"{k}: {b['fma_instructions']} FMA instructions; {b['identical']} of {b['files']} identical, "
              f"{b['different']} different ({b['different_with_97']} with a 9/7 component), "
              f"{b['ok_status_differs']} with another success/failure")


if __name__ == "__main__":
    main()
