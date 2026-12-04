"""Every number we claim, recomputed from the result it comes from.

python3 tools/doc_numbers.py            check docs/CLAIMS.md, the README and docs/*.md against the results
python3 tools/doc_numbers.py --print    print each claim's value as computed
python3 tools/doc_numbers.py --write    rewrite the value column of CLAIMS.md and the generated tables from the results
python3 tools/doc_numbers.py --results <folder> --compare
                                        every claim computed from one folder (bench/reproduce.py writes one), beside
                                        the published value; exit 1 if a count of identical files differs

Each claim has an id. docs/CLAIMS.md gives it in a table row that starts `| <id> | <value> |`; this script computes the
value from the JSON the claim reads (CLAIMS below: one function per id) and fails when the two differ. In README.md and
docs/*.md a number may be tagged `<!--claim:<id>-->`, placed right before it: the number that follows must equal the
claim's value; `<!--claim:<id>#n-->` checks element n of a claim of several values ("a / b / c"). In README.md every
measured number (a value with a unit, or a decimal) must be tagged, sit in a generated table (between
`<!-- <name>-table:start -->` and `<!-- <name>-table:end -->`, which this script writes and checks whole), lie inside
`<!--historical:...-->` ... `<!--/historical-->` (a measurement of an earlier step, named there), or be listed in
NOT_CLAIMS (not a measurement). Charts: docs/images/values.json (bench/charts.py) must list every chart in
docs/images with its SHA-256, and each recorded bar must equal the value computed here.
"""
import glob
import hashlib
import json
import os
import re
import statistics
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RES = os.path.join(ROOT, "bench", "results")
CURRENT = "release1_20261203e"           # the release folder of the timed results (the full run)
# the validation results: a validate-only run on a later commit whose fix touches only the header walk, the memory
# limit, tests, harness or docs (route_equality.json shows that every benchmark and batch file plans the same route)
VALIDATE_RUN = "release1_20261204o"
VALIDATE_FILES = ("validate", "route_equality.json", "header_cost.json")
BUILDS = os.path.join(ROOT, "bench", "results", "20261202_step1")   # the reference-build study (openjpeg_builds.py)
WG04_SETS = ("medical", "medical-lossy")  # NEMA WG04 samples: licence not stated (docs/DATASETS.md)
OPEN_EXACT_SETS = ("generated", "satellite")   # imageio_exact.json: the openly licensed gate sets


def path(*p):
    return os.path.join(RES, VALIDATE_RUN if p and p[0] in VALIDATE_FILES else CURRENT, *p)


def load(*p):
    with open(path(*p)) as fh:
        return json.load(fh)


# ---------------------------------------------------------------- the results, as the claims read them

def bench_rows(part="all"):
    fs = load("bench.json")["files"]
    if part == "open":
        fs = [f for f in fs if f["set"] not in WG04_SETS]
    elif part == "wg04":
        fs = [f for f in fs if f["set"] in WG04_SETS]
    return fs


def batch_rows():
    return {r["folder"]: r for r in load("batch.json")["folders"]}


def threads():
    return load("bench.json")["threads"]


def r1(v):
    return round(float(v), 1)


def sig(v):
    """Three significant figures, as the tables print times."""
    v = float(v)
    if v >= 100:
        return round(v)
    if v >= 10:
        return round(v, 1)
    return round(v, 2)


def biggest(setname):
    """The benchmark row of the largest image of a set (the 39 MP photo of the ladder sets)."""
    return max((f for f in bench_rows() if f["set"] == setname), key=lambda f: f["mp"])


def gate_counts(mode="rule"):
    c = load("validate", f"gate_{mode}.json")["counts"]
    return c.get("identical", 0), c.get("declined", 0), c.get("rejected", 0)


def gate_modes():
    return sorted(os.path.basename(p)[5:-5] for p in glob.glob(path("validate", "gate_*.json")))


def ratio_median(rows, a, b):
    return round(statistics.median(r[a] / r[b] for r in rows), 3)


def tiny_text():
    return "below 2^-90"


def tiny_gate():
    n = 0
    for m in gate_modes():
        n = max(n, sum(1 for f in load("validate", f"gate_{m}.json")["files"]
                       if tiny_text() in (f.get("reason") or "")))
    return n


def tiny_fuzz():
    n = 0
    for p in glob.glob(path("validate", "fuzz", "fuzz_*.json")):
        d = json.load(open(p))
        # tiny_declines: counted from each decline's full reason (the "declines" keys are cut to 72 characters)
        n += d["tiny_declines"] if "tiny_declines" in d else \
            sum(v for k, v in d.get("declines", {}).items() if tiny_text() in k)
    return n


def imageio_classes(sets=None):
    rows = load("imageio_exact.json")["rows"]
    if sets:
        rows = [r for r in rows if r["set"] in sets]
    return rows


def io_identical(rows):
    """ImageIO's samples equal OpenJPEG's: identical, or identical after a change of form that keeps every value."""
    return sum(1 for r in rows if r["class"] in ("identical", "identical_rescaled"))


def io_decoded(rows):
    """Files OpenJPEG decodes (ImageIO's result, whatever it is, compared with them)."""
    return [r for r in rows if r["class"] not in ("both_reject", "imageio_only")]


def per_second(folder, way):
    r = batch_rows()[folder]
    return round(r["files"] / (r["ms"][way] / 1e3), 1)


def won(rows, other):
    return sum(1 for r in rows if other in r and r["api_ms"] < r[other])


def won_split_open():
    """The open files decode() wins against OpenJPEG on all cores, by the side it took: (wins on the GPU, wins on the
    CPU, the smallest ratio of decode()'s time to OpenJPEG's among the CPU wins). A CPU win is OpenJPEG against
    itself plus decode()'s planning, so it is within run to run noise."""
    rows = [r for r in bench_rows("open") if r["api_ms"] < r["opj_all_ms"]]
    cpu = [r["api_ms"] / r["opj_all_ms"] for r in rows if r["api_path"] == "cpu"]
    return (sum(1 for r in rows if r["api_path"] == "gpu"), len(cpu), f"{min(cpu):.3f}" if cpu else "none")


def held_out_split():
    """The held-out files decode() wins against OpenJPEG on all cores, by the side it took: (on the GPU, on the CPU,
    where it is OpenJPEG against itself: run to run noise)."""
    timed = {r["file"] for r in json.load(open(os.path.join(ROOT, "bench", "results", "20261202_crossover",
                                                            "times.json")))["files"]}
    half = lambda f: int(hashlib.sha256(f.encode()).hexdigest(), 16) % 2      # noqa: E731
    held = [r for r in bench_rows("open") if not (r["file"] in timed and half(r["file"]) == 0)]
    wins = [r for r in held if r["api_ms"] < r["opj_all_ms"]]
    return sum(1 for r in wins if r["api_path"] == "gpu"), sum(1 for r in wins if r["api_path"] == "cpu")


def fuzz_runs():
    return [json.load(open(p)) for p in sorted(glob.glob(path("validate", "fuzz", "fuzz_*.json")))]


def held_out_open():
    """The open benchmark files split as bench/crossover_study.py splits its timing set (a hash of the path): the
    crossover table was fitted on half 0 (bench/results/20261202_crossover/times.json, which holds every benchmark
    file). (files in the fitting half, files held out, held-out files decode() wins against OpenJPEG on all cores,
    decode()'s median ratio to OpenJPEG on the held-out files)."""
    timed = {r["file"] for r in json.load(open(os.path.join(ROOT, "bench", "results", "20261202_crossover",
                                                            "times.json")))["files"]}
    rows = bench_rows("open")
    half = lambda f: int(hashlib.sha256(f.encode()).hexdigest(), 16) % 2      # noqa: E731
    fit = [r for r in rows if r["file"] in timed and half(r["file"]) == 0]
    held = [r for r in rows if r not in fit]
    return len(fit), len(held), f"{won(held, 'opj_all_ms')}/{len(held)}", ratio_median(held, "api_ms", "opj_all_ms")


# ---------------------------------------------------------------- the claims

def _photo(setname):
    r = biggest(setname)
    return (r1(r["api_ms"]), r1(r["opj_all_ms"]), r1(r["imageio_ms"]), r1(r["opj_1_ms"]))


CLAIMS = {
    # correctness
    "gate-files": lambda: sum(gate_counts()),
    "gate-counts": lambda: gate_counts(),
    "gate-modes": lambda: len(gate_modes()),
    "gate-modes-same": lambda: sum(1 for m in gate_modes() if gate_counts(m) == gate_counts()),
    "gate-vs-pc": lambda: tuple(load("validate", f"pc_compare_{m}.json")["agree"] for m in ("rule",)) +
    (min(load("validate", f"pc_compare_{m}.json")["agree"] for m in gate_modes()),),
    "api-identical": lambda: (load("validate", "api_auto.json")["counts"].get("identical", 0),
                              load("validate", "api_auto.json")["counts"].get("rejected", 0)),
    "api-paths": lambda: (load("validate", "api_auto.json")["paths"].get("gpu", 0),
                          load("validate", "api_auto.json")["paths"].get("cpu", 0)),
    "batch-gate": lambda: (load("validate", "batch_gate.json")["results_checked"],
                           load("validate", "batch_gate.json")["failures"]),
    "fuzz": lambda: (sum(json.load(open(p))["cases"] for p in glob.glob(path("validate", "fuzz", "fuzz_*.json"))),
                     sum(len(json.load(open(p))["findings"])
                         for p in glob.glob(path("validate", "fuzz", "fuzz_*.json")))),
    "fuzz-runs": lambda: len(fuzz_runs()),
    "termall-overestimate": lambda: (lambda r: (f"{r['estimate'] / r['measured']:.1f}", f"{r['estimate'] / 2**30:.1f}",
                                                f"{r['measured'] / 2**30:.2f}"))(
        next(r for r in load("validate", "guard_peak.json")["rows"] if r["file"] == "rgb-cb4-termall" and r["threads"] == 1)),
    "tlm-overflow": lambda: (load("validate", "tlm_overflow.json")["files"], load("validate", "tlm_overflow.json")["overflow"],
                             load("validate", "tlm_overflow.json")["flagged"], load("validate", "tlm_overflow.json")["missed"],
                             load("validate", "tlm_overflow.json")["flagged_and_decoded"]),
    "struct-fuzz": lambda: (load("validate", "fuzz", "struct.json")["cases"],
                            len(load("validate", "fuzz", "struct.json")["findings"]),
                            load("validate", "fuzz", "struct.json")["gpu_decoded"]["gpu"]),
    "fuzz-both-refuse": lambda: sum(d["counts"].get("both_refuse", 0) for d in fuzz_runs()),
    "fuzz-jp2": lambda: (sum(d["cases"] for d in fuzz_runs() if any(x.endswith(".jp2") for x in d["seeds"])),
                         len({x for d in fuzz_runs() for x in d["seeds"] if x.endswith(".jp2")})),
    "guard-readable": lambda: (load("validate", "guard_readable.json")["files"],
                               load("validate", "guard_readable.json")["unread"],
                               load("validate", "guard_readable.json")["unread_decoded"]),
    "guard-components": lambda: (load("validate", "guard_readable.json")["components_checked"]
                                 - load("validate", "guard_readable.json")["components_misread"],
                                 load("validate", "guard_readable.json")["components_checked"]),
    "route-equality": lambda: (load("route_equality.json")["equal"], load("route_equality.json")["files"]),
    "header-cost": lambda: (f"{100 * load('header_cost.json')['median_share_cpu']:.3f}",
                            f"{100 * load('header_cost.json')['worst_share_cpu']:.3f}",
                            load("header_cost.json")["cpu_routed"]),
    "concurrency": lambda: (load("validate", "concurrency.json")["decodes"],
                            load("validate", "concurrency.json")["failures"]),
    "tiny-declines": lambda: (tiny_gate(), tiny_fuzz()),
    # the reference build
    "default-build-differs": lambda: (json.load(open(os.path.join(BUILDS, "openjpeg_builds.json")))
                                      ["builds"]["default"]["different"],
                                      json.load(open(os.path.join(BUILDS, "openjpeg_builds.json")))
                                      ["gate_files"]),
    "fma-instructions": lambda: tuple(json.load(open(os.path.join(BUILDS, "openjpeg_builds.json")))
                                      ["builds"][b]["fma_instructions"] for b in ("default", "strict")),
    # one image at a time (bench.json)
    "bench-open": lambda: len(bench_rows("open")),
    "bench-wg04": lambda: len(bench_rows("wg04")),
    "won-opj-open": lambda: f"{won(bench_rows('open'), 'opj_all_ms')}/{len(bench_rows('open'))}",
    "won-opj-open-split": won_split_open,
    "won-imageio-open": lambda: f"{won(bench_rows('open'), 'imageio_ms')}/"
                                f"{sum(1 for r in bench_rows('open') if 'imageio_ms' in r)}",
    "median-vs-opj-open": lambda: ratio_median(bench_rows("open"), "api_ms", "opj_all_ms"),
    "held-out-open": held_out_open,
    "held-out-split": held_out_split,
    "median-vs-imageio-open": lambda: ratio_median([r for r in bench_rows("open") if "imageio_ms" in r],
                                                   "api_ms", "imageio_ms"),
    "worst-vs-opj-open": lambda: round(max(r["api_ms"] / r["opj_all_ms"] for r in bench_rows("open")), 3),
    "median-idle-vs-opj-open": lambda: ratio_median(bench_rows("open"), "api_idle_ms", "opj_all_idle_ms"),
    "idle-39mp-lossless": lambda: (r1(biggest("ladder-L-rgb8")["api_idle_ms"]),
                                   r1(biggest("ladder-L-rgb8")["opj_all_idle_ms"])),
    "won-opj-wg04": lambda: f"{won(bench_rows('wg04'), 'opj_all_ms')}/{len(bench_rows('wg04'))}",
    "photo-39mp-lossless": lambda: _photo("ladder-L-rgb8"),
    "photo-39mp-lossy": lambda: _photo("ladder-Y-rgb8"),
    "threads": threads,
    # many images at once (batch.json)
    "s2-five": lambda: tuple(r1(batch_rows()["sentinel2"]["ms"][w])
                             for w in ("batch", "cpu_all_cores", "imageio_all_cores")),
    "batch-l4mp": lambda: tuple(r1(batch_rows()["generated/batchset/L-rgb8/4MP"]["ms"][w])
                                for w in ("batch", "cpu_all_cores", "imageio_all_cores")),
    "series-ct-lossless": lambda: tuple(per_second("medical-series/ct-lidc0001/L", w)
                                        for w in ("batch", "cpu_all_cores", "imageio_all_cores")),
    "batch-worst-vs-opj": lambda: round(max(r["ms"]["batch"] / r["ms"]["cpu_all_cores"]
                                            for r in batch_rows().values()), 3),
    # Apple ImageIO's samples (imageio_exact.json)
    "imageio-open": lambda: (io_identical(io_decoded(imageio_classes(OPEN_EXACT_SETS))),
                             len(io_decoded(imageio_classes(OPEN_EXACT_SETS)))),
    "imageio-all": lambda: (io_identical(io_decoded(imageio_classes())), len(io_decoded(imageio_classes()))),
    "imageio-different-open": lambda: sum(1 for r in imageio_classes(OPEN_EXACT_SETS) if r["class"] == "different"),
    "imageio-reduced-open": lambda: sum(1 for r in imageio_classes(OPEN_EXACT_SETS) if r["class"] == "reduced"),
    "imageio-max-diff-open": lambda: max(r.get("max_abs_diff", 0) for r in imageio_classes(OPEN_EXACT_SETS)
                                         if r["class"] == "different"),
    "imageio-bench-open": lambda: f"{sum(1 for r in bench_rows('open') if r.get('imageio_class') in ('identical', 'identical_rescaled'))}"
                                  f"/{len(bench_rows('open'))}",
    "imageio-depth": lambda: (load("imageio_depth.json")["files"], len(load("imageio_depth.json")["modes"]),
                              sum(1 for r in load("imageio_depth.json")["rows"]
                                  if any(m.get("more_than_8_bits") for m in r["modes"].values()))),
}
COUNTS = ("gate-counts", "api-identical", "imageio-open", "imageio-all")   # must not change between machines


def fmt(v):
    if isinstance(v, tuple):
        return " / ".join(fmt(x) for x in v)
    return f"{v:g}" if isinstance(v, float) else str(v)


def use_results(folder):
    global RES, CURRENT
    folder = os.path.abspath(folder)
    RES, CURRENT = os.path.dirname(folder), os.path.basename(folder)


# ---------------------------------------------------------------- generated tables

def table_main():
    """The 39 MP photos and the crops of one photograph, both codings."""
    rows = bench_rows()
    pick = []
    for coding, ladder, sizes in (("lossless", "ladder-L-rgb8", "sizes"), ("lossy", "ladder-Y-rgb8", "sizes-lossy")):
        for mp in (1, 4, 16):
            r = [x for x in rows if x["set"] == sizes and x["file"].endswith(f"/{mp}MP.j2k")]
            if r:
                pick.append((f"photo crop, {mp} MP", coding, r[0]))
        pick.append((f"photo, {round(biggest(ladder)['mp'])} MP", coding, biggest(ladder)))
    t = threads()
    out = [f"Release `{CURRENT}`; ms per image, one at a time, RGB 8-bit, public data; this library as `decode()` is "
           f"called (the route it picks, its own overhead included); Apple ImageIO with default options, macOS {macos()}; "
           f"fastest in bold. Identical: every sample equals OpenJPEG 2.5.4's (`-ffp-contract=off`).", "",
           f"| image | coding | this library | OpenJPEG, {t} threads | Apple ImageIO | OpenJPEG, 1 thread | "
           f"identical: this library / ImageIO |", "|---|---|---|---|---|---|---|"]
    for name, coding, r in pick:
        vals = [r["api_ms"], r["opj_all_ms"], r.get("imageio_ms"), r["opj_1_ms"]]
        best = min(v for v in vals if v is not None)
        cells = [("**" + tf(v) + "**" if v == best else tf(v)) if v is not None else "failed" for v in vals]
        io = "yes" if r.get("imageio_class") in ("identical", "identical_rescaled") else "no"
        out.append(f"| {name} | {coding} | " + " | ".join(cells) + f" | yes / {io} |")
    return "\n".join(out)


def macos():
    return load("run.json").get("device", {}).get("environment", {}).get("macos_version", "?")


def tf(v):
    s = sig(v)
    return f"{s:,}" if isinstance(s, int) else f"{s}"


def table_losses():
    """Every benchmark file where another decoder is faster than decode()."""
    t = threads()
    names = {"opj_all_ms": f"OpenJPEG, {t} threads", "opj_1_ms": "OpenJPEG, 1 thread", "imageio_ms": "Apple ImageIO"}
    rows = []
    for r in bench_rows():
        others = [(r[k], n) for k, n in names.items() if k in r]
        v, n = min(others)
        if v < r["api_ms"]:
            rows.append((r, v, n))
    n_open = sum(1 for r, _, _ in rows if r["set"] not in WG04_SETS)
    out = [f"Release `{CURRENT}`: of the {len(bench_rows())} benchmark files, {len(rows)} have a decoder faster than "
           f"`decode()` ({n_open} of the {len(bench_rows('open'))} open files, {len(rows) - n_open} of the "
           f"{len(bench_rows('wg04'))} WG04 samples). ms, one image at a time.", "",
           "| file | data | decode() | route taken | GPU path | fastest other | its time | decode() slower by |",
           "|---|---|---|---|---|---|---|---|"]
    for r, v, n in sorted(rows, key=lambda x: (x[0]["set"] in WG04_SETS, x[0]["set"], x[0]["file"])):
        name = f"{r['set']}/{os.path.splitext(os.path.basename(r['file']))[0]}"
        gpu = tf(r["gpu_ms"]) if r.get("gpu_ms") else "declined"
        slow = 100 * (r["api_ms"] / v - 1)
        out.append(f"| {name} | {'WG04' if r['set'] in WG04_SETS else 'open'} | {tf(r['api_ms'])} | "
                   f"{r['api_path'].upper()} | {gpu} | {n} | {tf(v)} | {slow:.1f}% |")
    return "\n".join(out)


def table_batch():
    t = load("batch.json")["cpu_count"]
    out = [f"Release `{CURRENT}`; ms for every file of the folder, from bytes in memory to samples in memory; fastest "
           f"in bold. `decode_batch` and OpenJPEG: every sample checked against OpenJPEG's. Apple ImageIO with default "
           f"options, macOS {macos()}, one file per thread on {t} threads.", "",
           f"| files | count | decode_batch | OpenJPEG, {t} at once | Apple ImageIO, {t} at once | "
           f"GPU alone, one by one | files on the GPU |", "|---|---|---|---|---|---|---|"]
    for f, r in batch_rows().items():
        ms = r["ms"]
        vals = [ms["batch"], ms["cpu_all_cores"], ms.get("imageio_all_cores"), ms["gpu_alone"]]
        best = min(v for v in vals if v is not None)
        cells = [("**" + tf(v) + "**" if v == best else tf(v)) if v is not None else "-" for v in vals]
        out.append(f"| {f} | {r['files']} | " + " | ".join(cells) + f" | {r['batch_sides']['gpu']} |")
    return "\n".join(out)


def table_imageio():
    rows = load("imageio_exact.json")["rows"]
    classes = ("identical", "identical_rescaled", "reduced", "different", "colour_converted", "layout",
               "imageio_failed", "imageio_only", "both_reject")
    sets = ("generated", "satellite", "medical", "conformance", "nonregression")
    label = {"generated": "photo sets (open)", "satellite": "Sentinel-2 (open)", "medical": "DICOM WG04",
             "conformance": "ITU-T T.803 conformance", "nonregression": "OpenJPEG non-regression"}
    out = [f"Release `{CURRENT}`: Apple ImageIO, macOS {macos()}, with default options (CGImageSource, its own pixel "
           f"bytes) against OpenJPEG 2.5.4 on the "
           f"{len(rows)} gate files; classes as `bench/imageio_compare.py` defines them.", "",
           "| set | files | " + " | ".join(c.replace("_", " ") for c in classes) + " |",
           "|---|---|" + "---|" * len(classes)]
    for s in sets:
        rs = [r for r in rows if r["set"] == s]
        out.append(f"| {label[s]} | {len(rs)} | " + " | ".join(str(sum(1 for r in rs if r['class'] == c))
                                                            for c in classes) + " |")
    return "\n".join(out)


TABLES = {"main": table_main, "losses": table_losses, "batch": table_batch, "imageio": table_imageio}


def apply_tables(doc, check):
    p = os.path.join(ROOT, doc)
    text = open(p, encoding="utf-8").read()
    bad = []
    new = text
    for name, fn in TABLES.items():
        start, end = f"<!-- {name}-table:start -->", f"<!-- {name}-table:end -->"
        # the markers may be empty (start, newline, end) before the first --write
        m = re.search(re.escape(start) + r"(\n.*?\n|\n)" + re.escape(end), new, re.S)
        if not m:
            continue
        want = "\n" + fn() + "\n"
        if m.group(1) != want:
            if check:
                bad.append(f"{doc}: the {name} table is not {CURRENT}'s (python3 tools/doc_numbers.py --write)")
            new = new[:m.start(1)] + want + new[m.end(1):]
    if not check and new != text:
        open(p, "w", encoding="utf-8").write(new)
    return bad


# ---------------------------------------------------------------- tags and untagged numbers

TAG = re.compile(r"<!--claim:([a-z0-9-]+)(?:#(\d+))?-->\s*\**([0-9][0-9,./]*[0-9]|[0-9])?")
MEASURE = re.compile(r"(?<![\w.#/:^-])(\d[\d,]*(?:\.\d+)?)\s?(ms|s|GB|MB|MP|%|x|times|files per second|"
                     r"slices per second|slices/s)(?![\w/])|(?<![\w.#/:^-])(\d+\.\d+)(?![\w.])")
NOT_CLAIMS = {
    "2.5.4": "OpenJPEG's version", "0.1.0": "this version", "3.10": "Python's version", "4.0": "CC BY 4.0",
    "3.0": "CC BY 3.0", "16 GB": "the Mac's memory (run.json)", "0.5 ms": "the batch model's GPU floor (a parameter)",
    "0.2 s": "bench.py's warm-up (a parameter)", "1 s": "bench.py's idle wait (a parameter)",
    "4 x": "a code-block size, 4 x 4 (a description)", "4 MP": "a test file's size (a description)", "39 MP": "a test file's size (a description)", "8 MP": "a test file's size (a description)",
}


def DOCS():
    return ["README.md"] + sorted(os.path.relpath(p, ROOT) for p in glob.glob(os.path.join(ROOT, "docs", "*.md")))


def _blank(m):
    return re.sub(r"[^\n]", " ", m.group(0))


def untagged(doc, text):
    if doc != "README.md":
        return []
    t = re.sub(r"<!--historical:.*?<!--/historical-->", _blank, text, flags=re.S)
    t = re.sub(r"```.*?```", _blank, t, flags=re.S)
    t = re.sub(r"<!-- ([a-z0-9]+)-table:start -->.*?<!-- \1-table:end -->", _blank, t, flags=re.S)
    t = re.sub(r"`[^`]*`|\]\([^)]*\)|!\[[^]]*\]", _blank, t)
    out = []
    for m in MEASURE.finditer(t):
        num = m.group(1) or m.group(3)
        before = t[max(0, m.start() - 100):m.start()]
        if re.search(r"<!--claim:[a-z0-9-]+(?:#\d+)?-->\s*\**$", before):
            continue
        if num in NOT_CLAIMS or m.group(0).strip() in NOT_CLAIMS:
            continue
        line = t.count("\n", 0, m.start()) + 1
        out.append(f"{doc}:{line}: untagged measured number {m.group(0).strip()!r}")
    return out


def charts_check():
    vp = os.path.join(ROOT, "docs", "images", "values.json")
    if not os.path.exists(vp):
        return ["docs/images/values.json is missing (python3 bench/charts.py --results <release> --out docs/images)"]
    vals = json.load(open(vp))
    bad = []
    pngs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(ROOT, "docs", "images", "*.png")))
    if vals.get("release") != CURRENT:
        bad.append(f"docs/images: charts of {vals.get('release')}, not {CURRENT}")
    for p in pngs:
        if p not in vals["charts"]:
            bad.append(f"docs/images/{p} is not in values.json")
        elif hashlib.sha256(open(os.path.join(ROOT, "docs", "images", p), "rb").read()).hexdigest() != \
                vals["charts"][p]["sha256"]:
            bad.append(f"docs/images/{p}: not the chart values.json records")
    sys.path.insert(0, os.path.join(ROOT, "bench"))
    import charts
    want = charts.bars(os.path.join(RES, CURRENT))
    for name, rec in vals["charts"].items():
        if want.get(name) != rec["bars"]:
            bad.append(f"docs/images/{name}: its bars are not what {CURRENT} gives")
    return bad


def main():
    if "--results" in sys.argv:
        use_results(sys.argv[sys.argv.index("--results") + 1])
    computed = {}
    for k, f in CLAIMS.items():
        try:
            computed[k] = fmt(f())
        except (OSError, KeyError, ValueError, StopIteration) as e:
            computed[k] = f"not measured ({type(e).__name__}: {str(e)[:80]})"
    text = open(os.path.join(ROOT, "docs", "CLAIMS.md"), encoding="utf-8").read()
    rows = dict(re.findall(r"^\| `?([a-z0-9-]+)`? \| ([^|]+?) \|", text, re.M))
    rows.pop("id", None)
    if "--print" in sys.argv:
        for k, v in computed.items():
            print(f"{k}: {v}")
        return 0
    if "--compare" in sys.argv:
        print(f"| claim | published (docs/CLAIMS.md) | this run ({CURRENT}) |\n|---|---|---|")
        bad = 0
        for k, v in computed.items():
            pub = rows.get(k, "?").strip()
            flag = ""
            if k in COUNTS and v != pub:
                flag, bad = " **differs**", bad + 1
            print(f"| {k} | {pub} | {v}{flag} |")
        print(f"\n{len(computed)} claims; counts of identical files that differ: {bad}. Times depend on the machine; "
              f"docs/CLAIMS.md says what each was measured on.")
        return 1 if bad else 0
    if "--write" in sys.argv:
        p = os.path.join(ROOT, "docs", "CLAIMS.md")
        for k, v in computed.items():
            text = re.sub(rf"^(\| `?{re.escape(k)}`? \| )[^|]+?( \|)", lambda m: m.group(1) + v + m.group(2), text,
                          flags=re.M)
        open(p, "w", encoding="utf-8").write(text)
        for doc in DOCS():
            apply_tables(doc, check=False)
        rows = dict(re.findall(r"^\| `?([a-z0-9-]+)`? \| ([^|]+?) \|", text, re.M))
        rows.pop("id", None)
    bad = []
    for k, v in computed.items():
        if k not in rows:
            bad.append(f"CLAIMS.md has no row for {k} (computed {v})")
        elif rows[k].strip() != v:
            bad.append(f"CLAIMS.md {k}: '{rows[k].strip()}' but the result gives '{v}'")
    for k in rows:
        if k not in computed:
            bad.append(f"CLAIMS.md row {k} has no computation in doc_numbers.py")
    tagged = 0
    for doc in DOCS():
        p = os.path.join(ROOT, doc)
        text = open(p, encoding="utf-8").read()
        if not doc.endswith("CLAIMS.md"):
            for m in TAG.finditer(text):
                k, el, num = m.group(1), m.group(2), m.group(3)
                tagged += 1
                if k not in computed:
                    bad.append(f"{doc}: tag {k} is not a claim")
                    continue
                if num is None:
                    bad.append(f"{doc}: tag {k} is not followed by a number")
                    continue
                parts = [x.strip().replace(",", "") for x in computed[k].split(" / ")]
                n = num.replace(",", "")
                if el is None and len(parts) > 1:
                    bad.append(f"{doc}: tag {k} needs #n, the element it checks ({computed[k]})")
                elif el is not None and not 1 <= int(el) <= len(parts):
                    bad.append(f"{doc}: tag {k}#{el}: the claim has {len(parts)} elements ({computed[k]})")
                elif parts[int(el) - 1 if el else 0] != n:
                    bad.append(f"{doc}: {k}{'#' + el if el else ''} says {num}, the result gives {computed[k]}")
            bad += untagged(doc, text)
        bad += apply_tables(doc, check=True)
        # a path inside exact-gpu-jpeg2000 (written <exact-gpu-jpeg2000>/bench/results/...) is not one of ours
        for ref in set(re.findall(r"(?<!exact-gpu-jpeg2000/)(?<!exact-gpu-jpeg2000>/)"
                                  r"bench/results/[A-Za-z0-9_./*-]*[A-Za-z0-9_*/]", text)):
            if not glob.glob(os.path.join(ROOT, ref.rstrip("/"))):
                bad.append(f"{doc}: links {ref}, which is not in the tree")
    bad += charts_check()
    for b in bad:
        print("MISMATCH", b)
    print(f"{len(computed)} claims checked against their results; {tagged} tagged numbers in the docs; "
          f"{len(bad)} mismatches")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
