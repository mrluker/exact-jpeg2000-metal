"""Fetch the test and benchmark data from the original sources, check every byte, and make the derived files.

python bench/fetch_datasets.py [--sets open|gates|all|<name>,<name>] [--data DIR] [--downloads DIR]
                               [--opj <opj_compress>] [--list] [--check] [--reuse DIR ...] [--remake]

Steps, for the chosen sets (default "open": the openly licensed sets the headline claims use):
1. download: each archive of bench/sources.json and each file bench/datasets.json lists as "downloaded", into the
   downloads folder, unless a file with the right size and SHA-256 is already there. Every download is checked
   against the SHA-256 listed (and the size); a file that does not match is kept as <name>.bad and the run fails.
   The TCIA zips are built by the NBIA API on request: a new zip may differ as a file, so it passes when every
   DICOM file in it has the SHA-256 listed. --reuse DIR looks for a file of the same name and size under DIR first
   (a copy you already have), and checks it the same way.
2. unpack: the photos (rgb8bit, gray16bit), the openjpeg-data members, the WG04 codestreams (tools/dicom_j2k.py),
   the book's page images, and the five Sentinel-2 bands of the general set, into the data root.
3. make: the generated sets (bench/make_generated.py, make_sizes.py, make_bpp.py, make_batchset.py) and the medical
   series (bench/make_medical.py), with OpenJPEG 2.5.4's opj_compress (--opj), when a file of theirs is missing or
   differs (--remake: always).
4. check: every file of the chosen sets against bench/datasets.json: size and SHA-256. Lossy (9/7) encodes are made
   in floating point, so an opj_compress built by another compiler may give other bytes for them; the check
   counts those apart, and they decode the same way in the tests (the tests compare with OpenJPEG on whatever bytes
   they read), but the published numbers were measured on the listed bytes.

--list prints what each set needs and what is missing, and downloads nothing. --check skips steps 1-3.
The data root is $EJ2K_DATA (default: data/ next to bench/), the downloads folder $EJ2K_DOWNLOADS (default:
downloads/ next to bench/). Exit status 1 when a file is missing or differs.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OPEN = ["generated", "sentinel2", "medical-series", "heritage-loc", "heritage-ia"]
GATES = ["conformance", "nonregression", "wg04"]
AGENT = "exact-gpu-jpeg2000-fetch/1.0"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def ok_file(path, size, digest):
    return os.path.isfile(path) and os.path.getsize(path) == size and sha256(path) == digest


def is_97(path):
    """True when the main header's COD marker gives the 9/7 (irreversible) wavelet: the bytes a compiler's floating
    point can change."""
    with open(path, "rb") as f:
        head = f.read(1 << 16)
    i = head.find(b"\xff\x52", head.find(b"\xff\x4f"))
    return i >= 0 and i + 13 < len(head) and head[i + 13] == 0


def mb(n):
    return f"{n / 1e6:,.1f} MB"


class Fetcher:
    def __init__(self, a):
        self.a = a
        self.data, self.dl = a.data, a.downloads
        self.datasets = json.load(open(os.path.join(HERE, "datasets.json"), encoding="utf-8"))["files"]
        self.sources = json.load(open(os.path.join(HERE, "sources.json"), encoding="utf-8"))["sources"]
        self.reuse = None
        self.problems = []

    # -- where things are
    def path_of(self, e):
        p = e["path"]
        if p.startswith("downloads/"):
            return os.path.join(self.dl, *p[len("downloads/"):].split("/"))
        return os.path.join(self.data, *p.split("/"))

    def entries(self, sets):
        return [e for e in self.datasets if e["dataset"] in sets]

    def wanted_sources(self, sets):
        return [s for s in self.sources if set(s["sets"]) & set(sets)]

    def downloads_of(self, sets):
        """(url, path, bytes, sha256) of every file the chosen sets download as it is."""
        out = []
        for e in self.entries(sets):
            if e["kind"] == "downloaded":
                out.append((e["source"].split(" ")[0], self.path_of(e), e["bytes"], e["sha256"]))
        for s in self.wanted_sources(sets):
            out.append((s["url"], os.path.join(self.dl, *s["file"].split("/")), s["bytes"], s["sha256"]))
        return out

    # -- step 1
    def find_reuse(self, name, size):
        if self.reuse is None:
            self.reuse = {}
            for d in self.a.reuse:
                for root, _, files in os.walk(d):
                    for f in files:
                        p = os.path.join(root, f)
                        self.reuse.setdefault((f, os.path.getsize(p)), p)
        return self.reuse.get((name, size))

    def tcia_members_ok(self, path, src):
        try:
            with zipfile.ZipFile(path) as z:
                have = {n: hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist() if n.lower().endswith(".dcm")}
        except (zipfile.BadZipFile, OSError):
            return False
        return have == src["members"]

    def accept(self, path, size, digest):
        """True when the file at path is the listed one (for a TCIA zip: when its DICOM members are)."""
        if ok_file(path, size, digest):
            return True
        src = next((s for s in self.sources if s["sha256"] == digest and "members" in s), None)
        if src and os.path.isfile(path) and self.tcia_members_ok(path, src):
            print(f"  {os.path.basename(path)}: the zip differs from the listed one, every DICOM member matches")
            return True
        return False

    def download(self, url, path, size, digest):
        if self.accept(path, size, digest):
            return True
        os.makedirs(os.path.dirname(path), exist_ok=True)
        r = self.find_reuse(os.path.basename(path), size) if self.a.reuse else None
        if r and sha256(r) == digest:
            print(f"  copy {os.path.basename(path)} from {r}")
            shutil.copyfile(r, path)
            return True
        part = path + ".part"
        for attempt in range(3):
            try:
                print(f"  get {url} ({mb(size)})", flush=True)
                req = urllib.request.Request(url, headers={"User-Agent": AGENT})
                h = hashlib.sha256()
                n = 0
                with urllib.request.urlopen(req, timeout=120) as resp, open(part, "wb") as f:
                    for b in iter(lambda: resp.read(1 << 20), b""):
                        f.write(b)
                        h.update(b)
                        n += len(b)
                break
            except OSError as e:
                print(f"  attempt {attempt + 1} failed: {e}")
                time.sleep(5 * (attempt + 1))
        else:
            self.problems.append(f"download failed: {url}")
            return False
        os.replace(part, path)
        if self.accept(path, size, digest):
            return True
        os.replace(path, path + ".bad")
        self.problems.append(f"{url}: {n:,} bytes, SHA-256 {h.hexdigest()}; listed {size:,} bytes, {digest} "
                             f"(kept as {path}.bad)")
        return False

    # -- step 2
    def unpack(self, sets):
        for s in self.wanted_sources(sets):
            u = s.get("unpack")
            src = os.path.join(self.dl, *s["file"].split("/"))
            if not u or not os.path.isfile(src):
                continue
            if u["kind"] == "zip":
                to = os.path.join(self.data, u["to"])
                os.makedirs(to, exist_ok=True)
                with zipfile.ZipFile(src) as z:
                    for info in z.infolist():
                        name = os.path.basename(info.filename)
                        if name.endswith(u["suffix"]):
                            dst = os.path.join(to, name)
                            if not (os.path.isfile(dst) and os.path.getsize(dst) == info.file_size):
                                with z.open(info) as fi, open(dst, "wb") as fo:
                                    shutil.copyfileobj(fi, fo, 1 << 20)
                print(f"  {s['id']}: {u['suffix']} files in {to}")
            elif u["kind"] == "datasets":
                self.unpack_listed(s, src, sets)
            elif u["kind"] == "wg04":
                want = [e for e in self.entries(sets) if e["dataset"] == "wg04"]
                if all(ok_file(self.path_of(e), e["bytes"], e["sha256"]) for e in want):
                    continue
                with tempfile.TemporaryDirectory() as tmp:
                    with tarfile.open(src) as t:
                        safe_extract(t, tmp)
                    subprocess.run([sys.executable, "-I", os.path.join(REPO, "tools", "dicom_j2k.py"), tmp,
                                    os.path.join(self.data, u["to"])], check=True)
        for e in self.entries(sets):                  # the general set's Sentinel-2 bands are also downloads
            if e["dataset"] == "sentinel2" and not e["path"].startswith("downloads/"):
                p = self.path_of(e)
                if not ok_file(p, e["bytes"], e["sha256"]):
                    self.download(e["source"].split(" ")[0], p, e["bytes"], e["sha256"])

    def unpack_listed(self, s, src, sets):
        prefix = s["url"] + " : "
        want = [e for e in self.entries(sets) if e["source"].startswith(prefix)]
        todo = [e for e in want if not ok_file(self.path_of(e), e["bytes"], e["sha256"])]
        if not todo:
            return
        with zipfile.ZipFile(src) as z:
            by_tail = {}
            for n in z.namelist():
                by_tail[n.split("/", 1)[1] if "/" in n else n] = n
            for e in todo:
                member = e["source"][len(prefix):]
                dst = self.path_of(e)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with z.open(by_tail[member]) as fi, open(dst, "wb") as fo:
                    shutil.copyfileobj(fi, fo, 1 << 20)
        print(f"  {s['id']}: {len(todo)} of {len(want)} files extracted")

    # -- step 3
    def make(self, sets):
        opj = self.a.opj
        py = [sys.executable, "-I"]
        for ds in ("generated", "medical-series"):
            if ds not in sets:
                continue
            want = [e for e in self.entries([ds]) if e["kind"] == "made"]
            if not self.a.remake and all(ok_file(self.path_of(e), e["bytes"], e["sha256"]) for e in want):
                print(f"  {ds}: all {len(want)} made files present and equal to the list")
                continue
            if not opj or not os.path.isfile(opj):
                self.problems.append(f"{ds}: files to make, but no opj_compress (--opj, or $EJ2K_OPJ_COMPRESS)")
                continue
            if ds == "generated":
                g = os.path.join(self.data, "generated")
                common = ["--opj", opj, "--rgb8", os.path.join(self.data, "rgb8bit")]
                for script, extra in (("make_generated.py", ["--gray16", os.path.join(self.data, "gray16bit")]),
                                      ("make_sizes.py", []), ("make_bpp.py", []), ("make_batchset.py", [])):
                    print(f"  {script}", flush=True)
                    subprocess.run(py + [os.path.join(HERE, script)] + common + extra + ["--out", g], check=True)
            else:
                series = [f"{s['series']}={os.path.join(self.dl, *s['file'].split('/'))}"
                          for s in self.sources if "series" in s]
                print("  make_medical.py", flush=True)
                subprocess.run(py + [os.path.join(HERE, "make_medical.py"), "--opj", opj, "--out",
                                     os.path.join(self.data, "medical-series")] + series, check=True)

    # -- step 4
    def check(self, sets):
        report = {}
        for ds in sets:
            r = report.setdefault(ds, dict(files=0, ok=0, missing=[], different=[], different_lossy=[]))
            for e in self.entries([ds]):
                r["files"] += 1
                p = self.path_of(e)
                if not os.path.isfile(p):
                    r["missing"].append(e["path"])
                elif ok_file(p, e["bytes"], e["sha256"]):
                    r["ok"] += 1
                elif e["kind"] == "made" and is_97(p):
                    r["different_lossy"].append(e["path"])
                else:
                    r["different"].append(e["path"])
        for ds, r in report.items():
            line = f"{ds:15s} {r['ok']:5d} of {r['files']:5d} files equal to bench/datasets.json"
            for k in ("missing", "different", "different_lossy"):
                if r[k]:
                    line += f"; {len(r[k])} {k.replace('_', ' ')} (first: {r[k][0]})"
            print(line)
        return report


def safe_extract(t, dest):
    """tarfile's "data" filter where Python has it (3.12; 3.8 to 3.11 from their 2023 security releases); else every
    member is checked by hand: regular files and folders only, inside dest."""
    if hasattr(tarfile, "data_filter"):
        t.extractall(dest, filter="data")
        return
    root = os.path.realpath(dest)
    for m in t.getmembers():
        target = os.path.realpath(os.path.join(dest, m.name))
        if not (m.isfile() or m.isdir()) or os.path.commonpath([root, target]) != root:
            raise SystemExit(f"unsafe member in the archive: {m.name}")
    t.extractall(dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sets", default="open", help="open, gates, all, or dataset names separated by commas")
    ap.add_argument("--data", default=os.environ.get("EJ2K_DATA") or os.path.join(REPO, "data"))
    ap.add_argument("--downloads", default=os.environ.get("EJ2K_DOWNLOADS") or os.path.join(REPO, "downloads"))
    ap.add_argument("--opj", default=os.environ.get("EJ2K_OPJ_COMPRESS", ""), help="OpenJPEG 2.5.4's opj_compress")
    ap.add_argument("--list", action="store_true", help="print what is needed and missing; download nothing")
    ap.add_argument("--check", action="store_true", help="only check the files already there")
    ap.add_argument("--reuse", action="append", default=[], help="a folder holding copies to use before downloading")
    ap.add_argument("--remake", action="store_true", help="make the derived files even when they match")
    ap.add_argument("--report", help="write the check's counts and file lists as JSON")
    ap.add_argument("--allow-lossy-differences", action="store_true",
                    help="a lossy file made here whose bytes differ from the list (another compiler's float rounding "
                         "in the 9/7 encode) is a warning, named in the report, not a failure")
    a = ap.parse_args()
    names = {"open": OPEN, "gates": GATES, "all": OPEN + GATES}
    sets = names.get(a.sets) or [s for s in a.sets.split(",") if s]
    f = Fetcher(a)
    unknown = set(sets) - {e["dataset"] for e in f.datasets}
    if unknown:
        raise SystemExit(f"unknown sets: {sorted(unknown)}; known: {sorted({e['dataset'] for e in f.datasets})}")
    print(f"sets: {', '.join(sets)}; data root {a.data}; downloads {a.downloads}")
    if a.list:
        total = need = 0
        for url, path, size, digest in f.downloads_of(sets):
            total += size
            if not (os.path.isfile(path) and os.path.getsize(path) == size):
                need += size
        print(f"downloads: {mb(total)} in all, {mb(need)} not yet in {a.downloads} (sizes only, not hashed)")
        for s in f.wanted_sources(sets):
            print(f"  {s['id']:32s} {mb(s['bytes']):>12s}  {s['url']}")
        for ds in sets:
            es = f.entries([ds])
            print(f"  {ds:32s} {len(es):5d} files, {mb(sum(e['bytes'] for e in es)):>12s} "
                  f"({', '.join(sorted({e['kind'] for e in es}))})")
        return 0
    if not a.check:
        print("1. download")
        for url, path, size, digest in f.downloads_of(sets):
            f.download(url, path, size, digest)
        print("2. unpack")
        f.unpack(sets)
        print("3. make")
        f.make(sets)
    print("4. check")
    rep = f.check(sets)
    if a.report:
        json.dump(dict(sets=sets, report=rep, problems=f.problems), open(a.report, "w", encoding="utf-8"), indent=1)
    for p in f.problems:
        print("PROBLEM", p)
    lossy = [p for r in rep.values() for p in r["different_lossy"]]
    if lossy:
        print(f"{'WARNING' if a.allow_lossy_differences else 'PROBLEM'}: {len(lossy)} lossy files made here differ "
              f"from the list (counted apart; {'allowed by --allow-lossy-differences' if a.allow_lossy_differences else 'rerun with --allow-lossy-differences to go on with them'})")
    bad = f.problems or any(r["missing"] or r["different"] for r in rep.values()) or (
        lossy and not a.allow_lossy_differences)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
