"""No file OpenJPEG decodes may have headers the memory limit cannot read: the limit (__init__._guard) has no estimate
for such a file, so OpenJPEG would decode it unchecked. Over every gate file (bench/corpus.py, the files of
bench/gate.py), the fuzz codestream seeds and the JP2 seeds (bench/make_jp2_seeds.py), each file the limit cannot read
is given to OpenJPEG (1 thread); the count of those OpenJPEG decodes must be 0. And for every file it does read (under
the limit) and OpenJPEG decodes, the components its walk expects (a palette's channels when OpenJPEG applies one,
else the SIZ components) must be the components OpenJPEG returns: a walk that reads the boxes differently from
OpenJPEG shows here even when it does produce an estimate.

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
    empty = [k for k, v in groups.items() if not v]
    if empty:                                  # nothing checked must not pass
        print(f"guard readable: FAILED, no files in: {', '.join(empty)}")
        return 1
    from exact_jpeg2000_metal import _alloc
    total, unread, decoded, misread, checked = 0, [], [], [], 0
    limit = ej._max_image_bytes()
    for name, paths in groups.items():
        for p in paths:
            total += 1
            data = open(p, "rb").read()
            g = ej._guard(data)
            if g is None:
                unread.append(p)
                try:
                    _openjpeg.decode(data)
                    decoded.append(f"{name}: {os.path.basename(p)}")
                except _openjpeg.OpenJPEGError:
                    pass
                continue
            # read, and under the limit: the components the limit's walk expects (a palette OpenJPEG applies: its
            # channels; else the SIZ components) must be the components OpenJPEG returns
            if g.need > limit:
                continue
            try:
                ref = _openjpeg.decode(data)
            except _openjpeg.OpenJPEGError:
                continue
            checked += 1
            o, pal = _alloc._codestream_at(data)
            siz = _alloc._walk(data, o)[0]
            want = len(pal.prec) if pal is not None else int.from_bytes(data[siz + 38:siz + 40], "big")
            if len(ref.comps) != want:
                misread.append(f"{name}: {os.path.basename(p)} (walk {want}, OpenJPEG {len(ref.comps)})")
    for d in decoded:
        print("  DECODED WITHOUT AN ESTIMATE:", d)
    for d in misread:
        print("  COMPONENTS MISREAD:", d)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump({"files": total, "groups": {k: len(v) for k, v in groups.items()}, "unread": len(unread),
                       "unread_decoded": len(decoded), "decoded": decoded, "components_checked": checked,
                       "components_misread": len(misread), "misread": misread}, fh, indent=1)
    print(f"guard readable: {total} files ({', '.join(f'{len(v)} {k}' for k, v in groups.items())}); "
          f"components as OpenJPEG returns them on {checked - len(misread)} of {checked} decoded; "
          f"{len(unread)} the limit cannot read; of those OpenJPEG decodes: {len(decoded)}")
    return 1 if decoded or misread else 0


if __name__ == "__main__":
    sys.exit(main())
