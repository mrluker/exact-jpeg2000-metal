"""Fetch OpenJPEG 2.5.4's release source (the archive bench/sources.json lists as "openjpeg-2.5.4"), check its size
and SHA-256, and unpack it.

python3 tools/fetch_openjpeg.py <dest dir>
The archive is kept in the downloads folder ($EJ2K_DOWNLOADS, default downloads/ next to bench/) and fetched only
when no copy with the listed size and SHA-256 is there. Exit status 1 on a mismatch.
"""
import hashlib
import json
import os
import sys
import tarfile
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    dest = sys.argv[1]
    src = next(s for s in json.load(open(os.path.join(REPO, "bench", "sources.json")))["sources"]
               if s["id"] == "openjpeg-2.5.4")
    dl = os.environ.get("EJ2K_DOWNLOADS") or os.path.join(REPO, "downloads")
    path = os.path.join(dl, src["file"])

    def good():
        if not os.path.exists(path) or os.path.getsize(path) != src["bytes"]:
            return False
        return hashlib.sha256(open(path, "rb").read()).hexdigest() == src["sha256"]
    if not good():
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"fetching {src['url']}")
        urllib.request.urlretrieve(src["url"], path + ".part")
        os.replace(path + ".part", path)
        if not good():
            os.replace(path, path + ".bad")
            sys.exit(f"{src['url']}: size or SHA-256 differs from bench/sources.json (kept as {path}.bad)")
    with tarfile.open(path) as t:
        top = t.getnames()[0].split("/")[0]
        if hasattr(tarfile, "data_filter"):         # Python 3.12, and 3.10.12 / 3.11.4 on: refuse unsafe members
            t.extractall(dest, filter="data")
        else:                                       # older: the archive's SHA-256 is checked above; still refuse
            for m in t.getmembers():                # absolute paths, "..", links and devices
                if m.name.startswith("/") or ".." in m.name.split("/") or not (m.isfile() or m.isdir()):
                    sys.exit(f"{path}: unexpected member {m.name!r}")
            t.extractall(dest)
    print(os.path.join(dest, top))


if __name__ == "__main__":
    main()
