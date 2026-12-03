"""No file OpenJPEG decodes may have headers the memory limit cannot read: the limit (__init__._guard) has no estimate
for such a file, so OpenJPEG would decode it unchecked. Over every gate file (bench/corpus.py, the files of
bench/gate.py), the fuzz codestream seeds and the JP2 seeds (bench/make_jp2_seeds.py), each file the limit cannot read
is given to OpenJPEG (1 thread); the count of those OpenJPEG decodes must be 0.

python -I bench/guard_readable.py --lib <libopenjp2> --seeds <codestream seeds dir> --jp2-seeds <JP2 seeds dir>
                                  [--out <json>]
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

import corpus  # noqa: E402
import exact_jpeg2000_metal as ej  # noqa: E402
from exact_jpeg2000_metal import _openjpeg  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--jp2-seeds", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    _openjpeg.load(a.lib)
    groups = {"gate": [p for _s, p in corpus.files()],
              "codestream seeds": sorted(os.path.join(a.seeds, f) for f in os.listdir(a.seeds) if f.endswith(".j2k")),
              "JP2 seeds": sorted(os.path.join(a.jp2_seeds, f) for f in os.listdir(a.jp2_seeds) if f.endswith(".jp2"))}
    total, unread, decoded = 0, [], []
    for name, paths in groups.items():
        for p in paths:
            total += 1
            data = open(p, "rb").read()
            if ej._guard(data) is not None:
                continue
            unread.append(p)
            try:
                _openjpeg.decode(data)
                decoded.append(f"{name}: {os.path.basename(p)}")
            except _openjpeg.OpenJPEGError:
                pass
    for d in decoded:
        print("  DECODED WITHOUT AN ESTIMATE:", d)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump({"files": total, "groups": {k: len(v) for k, v in groups.items()}, "unread": len(unread),
                       "unread_decoded": len(decoded), "decoded": decoded}, fh, indent=1)
    print(f"guard readable: {total} files ({', '.join(f'{len(v)} {k}' for k, v in groups.items())}); "
          f"{len(unread)} the limit cannot read; of those OpenJPEG decodes: {len(decoded)}")
    return 1 if decoded else 0


if __name__ == "__main__":
    sys.exit(main())
