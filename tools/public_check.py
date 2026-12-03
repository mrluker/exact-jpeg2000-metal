"""Is the tracked tree fit to publish? Fails on any tracked raw log file, any built binary (a library, object or
executable, by name or by its first bytes), and on any tracked text that holds a local
path or a name of the machine it was made on: Windows drive paths (a drive letter, a colon and a slash), user folders
(Users or home after a slash), and the user and machine names given by --names or $EJ2K_PRIVATE_NAMES
(comma-separated; the machine's own user and computer names are always added). Binary files are checked too; in a
PNG, every chunk but the compressed pixels (IDAT, where chance bytes can look like a drive path) is checked, with the
compressed text chunks (zTXt, iTXt) read uncompressed.

python tools/public_check.py [--names a,b] [--list]
"""
import argparse
import os
import re
import struct
import subprocess
import sys
import zlib

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
PATTERNS = [
    ("drive path", re.compile(rb"(?<![A-Za-z0-9])[A-Za-z]:[\\/]{1,2}[A-Za-z0-9_.$~-]")),
    ("user folder", re.compile(rb"(?i)[\\/](?:Users|home)[\\/][A-Za-z0-9_.-]+")),
]
LOG_SUFFIXES = (".log",)
# built binaries never go in the repository (tools/build_native.sh makes them): by name, and by content (Mach-O, ELF,
# PE and ar archives, whatever the name)
BINARY_SUFFIXES = (".dylib", ".so", ".o", ".a", ".dll", ".exe", ".metallib", ".pyd")
BINARY_MAGIC = (b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"\x7fELF", b"MZ", b"!<arch>\n")


def tracked():
    """The files git tracks; outside a git repository (a downloaded archive), every file under the folder except
    caches (__pycache__, .git)."""
    try:
        out = subprocess.run(["git", "-c", f"safe.directory={ROOT}", "-C", ROOT, "ls-files", "-z"],
                             capture_output=True, check=True).stdout
        files = [p for p in out.decode("utf-8").split("\0") if p]
        if files:
            return files
    except (OSError, subprocess.CalledProcessError):
        pass
    files = []
    for root, dirs, fs in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in ("__pycache__", ".git")]
        files += [os.path.relpath(os.path.join(root, f), ROOT).replace(os.sep, "/") for f in fs]
    return sorted(files)


def png_checked_bytes(data):
    """A PNG's bytes to check: every chunk but IDAT, with zTXt and compressed iTXt text uncompressed. Anything that
    does not parse as a PNG is checked whole."""
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return data
    out, p = [], 8
    try:
        while p + 8 <= len(data):
            n, kind = struct.unpack(">I4s", data[p:p + 8])
            body = data[p + 8:p + 8 + n]
            if len(body) != n:
                return data
            if kind != b"IDAT":
                out.append(body)
                if kind == b"zTXt":
                    out.append(zlib.decompress(body[body.index(b"\0") + 2:]))
                elif kind == b"iTXt":
                    k = body.index(b"\0")
                    if body[k + 1] == 1:
                        rest = body[k + 3:]
                        rest = rest[rest.index(b"\0") + 1:]          # language tag
                        rest = rest[rest.index(b"\0") + 1:]          # translated keyword
                        out.append(zlib.decompress(rest))
            p += 12 + n
    except (ValueError, IndexError, zlib.error):
        return data
    return b"\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", default=os.environ.get("EJ2K_PRIVATE_NAMES", ""))
    ap.add_argument("--list", action="store_true", help="print every hit, not only the first per file")
    a = ap.parse_args()
    names = {n.strip() for n in a.names.split(",") if n.strip()}
    for v in ("USERNAME", "USER", "COMPUTERNAME", "HOSTNAME"):
        if os.environ.get(v):
            names.add(os.environ[v])
    pats = PATTERNS + [(f"name '{n}'", re.compile(re.escape(n.encode()), re.I)) for n in sorted(names)]
    bad_files, logs, bins, hits = [], [], [], 0
    files = tracked()
    for rel in files:
        if rel.lower().endswith(LOG_SUFFIXES):
            logs.append(rel)
            continue
        try:
            data = open(os.path.join(ROOT, rel), "rb").read()
        except OSError:
            continue
        if rel.lower().endswith(BINARY_SUFFIXES) or data.startswith(BINARY_MAGIC):
            bins.append(rel)
        if rel.lower().endswith(".png"):
            data = png_checked_bytes(data)
        found = []
        for what, rx in pats:
            for m in rx.finditer(data):
                found.append((what, m.group(0)[:60].decode("utf-8", "replace")))
                if not a.list:
                    break
        if found:
            bad_files.append(rel)
            hits += len(found)
            for what, s in (found if a.list else found[:1]):
                print(f"PRIVATE {rel}: {what}: {s!r}")
    for rel in logs:
        print(f"LOG {rel}")
    for rel in bins:
        print(f"BINARY {rel}")
    print(f"{len(files)} tracked files; {len(logs)} raw log files; {len(bins)} built binaries; {len(bad_files)} files "
          f"with local paths or names")
    return 1 if logs or bins or bad_files else 0


if __name__ == "__main__":
    sys.exit(main())
