"""Tier-2 gate: this library's host side (parse, tables, the native Tier-2 helper and the gather) against OpenJPEG's
own Tier-2, code-block by code-block, on every file of the corpus.

python -I bench/t2_gate.py --dump-lib <libopenjp2 built from tools/openjpeg/make_t2dump.py> --out <json>
       [--sets a,b] [--limit N]

Per file: OpenJPEG decodes it with $OPJ_T2DUMP set, which records each code-block's numbps, segments (length,
coding passes) and data bytes after Tier-2 (tools/openjpeg/make_t2dump.py); this library runs prepare() and
tier2(). A file passes when both have the same code-blocks in the same order, and per code-block the same numbps,
the same segments (OpenJPEG's first real_num_segs segments: len and real_num_passes) and the same bytes (the
gathered data without the FF FF after each segment). A file this library declines is counted apart with its reason
(it goes to OpenJPEG); a file whose header this library rejects (CodestreamError) is "rejected", and OpenJPEG must
fail on it too (exact-gpu-jpeg2000's gate counts both kinds as declined).
"""
import argparse
import collections
import json
import os
import struct
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

import corpus  # noqa: E402
from exact_jpeg2000_metal import _host, _openjpeg  # noqa: E402
from exact_jpeg2000_metal._codestream import CodestreamError, Unsupported  # noqa: E402


def read_dump(path):
    """List of code-block records in the dump's order."""
    out = []
    with open(path, "rb") as fh:
        b = fh.read()
    p = 0
    while p < len(b):
        tile, comp, res, band, prc, cblk, numbps, numsegs, real, nchunks = struct.unpack_from("<10I", b, p)
        p += 40
        segs = [struct.unpack_from("<3I", b, p + 12 * i) for i in range(numsegs)]
        p += 12 * numsegs
        (total,) = struct.unpack_from("<I", b, p)
        p += 4
        data = b[p:p + total]
        p += total
        out.append(dict(pos=(tile, comp, res, band, prc, cblk), numbps=numbps, numsegs=numsegs, real=real,
                        segs=segs, data=data))
    # OpenJPEG decodes a tile when its last tile-part has been read, so with interleaved tile-parts the dump's
    # tiles are not in tile order; the geometry's code-blocks are (stable sort: the order within a tile stays)
    out.sort(key=lambda r: r["pos"][0])
    return out


def ours_records(t2):
    seg_len = t2.seg_len.reshape(t2.ncb, t2.segcap)
    seg_passes = t2.seg_passes.reshape(t2.ncb, t2.segcap)
    for i in range(t2.ncb):
        n = int(t2.numsegs[i])
        lens = [int(x) for x in seg_len[i, :n]]
        passes = [int(x) for x in seg_passes[i, :n]]
        p = int(t2.cb_dst[i])
        parts = []
        for L in lens:
            parts.append(t2.gathered[p:p + L].tobytes())
            p += L + 2
        yield int(t2.numbps[i]), lens, passes, b"".join(parts)


def compare(opj, t2):
    """None when equal, else a short description of the first difference."""
    if len(opj) != t2.ncb:
        return f"{len(opj)} code-blocks in OpenJPEG, {t2.ncb} here"
    for i, (rec, (nbps, lens, passes, data)) in enumerate(zip(opj, ours_records(t2))):
        segs = rec["segs"][:rec["real"]]
        olens = [s[0] for s in segs]
        opasses = [s[2] for s in segs]
        # a code-block with no data: OpenJPEG keeps its numbps from the band only if a packet included it
        if rec["real"] == 0 and not lens:
            continue
        if rec["numbps"] != nbps:
            return f"code-block {i} {rec['pos']}: numbps {rec['numbps']} vs {nbps}"
        if olens != lens or opasses != passes:
            return f"code-block {i} {rec['pos']}: segments {list(zip(olens, opasses))} vs {list(zip(lens, passes))}"
        if rec["data"] != data:
            return f"code-block {i} {rec['pos']}: data differs ({len(rec['data'])} vs {len(data)} bytes)"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-lib", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", default="")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    _openjpeg.load(a.dump_lib)
    sets = [s for s in a.sets.split(",") if s]
    res = {"files": []}
    counts = collections.Counter()
    t_all = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        dump = os.path.join(tmp, "t2.bin")
        os.environ["OPJ_T2DUMP"] = dump
        for n, (setname, path) in enumerate(corpus.files(sets)):
            if a.limit and n >= a.limit:
                break
            data = open(path, "rb").read()
            rec = {"set": setname, "file": os.path.relpath(path, corpus.ROOT).replace(os.sep, "/")}
            if os.path.exists(dump):
                os.remove(dump)
            try:
                _openjpeg.decode(data)
                opj_ok = True
            except Exception as e:                        # noqa: BLE001  (OpenJPEG rejects the file)
                opj_ok = False
                rec["opj_error"] = str(e)[:200]
            try:
                prep = _host.prepare(data)
                t2 = _host.tier2(prep)
            except (Unsupported, _host.GpuDeclined) as e:
                rec.update(status="declined", reason=f"{type(e).__name__}: {e}")
            except CodestreamError as e:
                # OpenJPEG must reject it too; the PC gate counts these as declined (they go to OpenJPEG, which
                # raises its own error)
                rec.update(status="rejected" if not opj_ok else "MISMATCH", reason=f"{type(e).__name__}: {e}")
            else:
                if not opj_ok:
                    rec.update(status="MISMATCH", reason="OpenJPEG rejects a file this library accepts")
                else:
                    opj = read_dump(dump) if os.path.exists(dump) else []
                    why = compare(opj, t2)
                    rec.update(status="MISMATCH" if why else "identical", codeblocks=t2.ncb)
                    if why:
                        rec["reason"] = why
            counts[rec["status"]] += 1
            res["files"].append(rec)
            print(f"{rec['status']:9s} {setname:14s} {rec['file'][-60:]}" +
                  (f"  ({rec.get('reason', '')[:90]})" if rec["status"] != "identical" else ""), flush=True)
    res["counts"] = dict(counts)
    res["seconds"] = round(time.perf_counter() - t_all, 1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(dict(counts), f"{res['seconds']} s")
    return 1 if counts["MISMATCH"] else 0


if __name__ == "__main__":
    sys.exit(main())
