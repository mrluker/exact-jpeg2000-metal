"""Tier-1 gate: this library's Tier-1 on the GPU against OpenJPEG's own Tier-1 output, tile component by tile
component, bit for bit, on every file of the corpus.

python -I bench/t1_gate.py --dump-lib <libopenjp2 built from tools/openjpeg/make_t2dump.py> --out <json>
       [--route wpb] [--sets a,b] [--limit N]

Per file: OpenJPEG decodes it with $OPJ_T1DUMP set, which records each tile component's buffer after Tier-1
(coefficients in its subband layout; the dequantised floats' bits for the 9/7); this library runs prepare(),
tier2() and the Tier-1 kernel of the chosen route into its tile component buffers. A file passes when every tile
component is equal. A file this library declines (here or by a kernel error bit) is counted apart with its reason.
Also recorded per file: the code-blocks, the coding passes and the kernel's GPU time.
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
from exact_jpeg2000_metal import _host, _openjpeg, _t1  # noqa: E402
from exact_jpeg2000_metal._codestream import CodestreamError, Unsupported  # noqa: E402


def read_t1_dump(path):
    """{(tile, comp): int32 array (h, w)}"""
    out = {}
    with open(path, "rb") as fh:
        b = fh.read()
    p = 0
    while p < len(b):
        tile, comp, w, h = struct.unpack_from("<4I", b, p)
        p += 16
        a = np.frombuffer(b, dtype="<i4", count=w * h, offset=p).reshape(h, w)
        p += 4 * w * h
        out[(tile, comp)] = a
    return out


def compare(prep, buf, ref):
    g = prep.g
    out = buf.array(np.int32, max(int(g.out_size), 1))
    ntc = len(g.tc["tile"])
    if len(ref) != ntc:
        return f"{len(ref)} tile components in OpenJPEG's dump, {ntc} here"
    for i in range(ntc):
        key = (int(g.tc["tile"][i]), int(g.tc["comp"][i]))
        w, h = int(g.tc["x1"][i] - g.tc["x0"][i]), int(g.tc["y1"][i] - g.tc["y0"][i])
        r = ref.get(key)
        if r is None or r.shape != (h, w):
            return f"tile component {key}: shape {None if r is None else r.shape} vs {(h, w)}"
        off = int(g.tc["offset"][i])
        mine = out[off:off + w * h].reshape(h, w)
        if not np.array_equal(mine, r):
            n = int(np.count_nonzero(mine != r))
            y, x = np.argwhere(mine != r)[0]
            return (f"tile component {key}: {n} of {w * h} values differ, first at ({y}, {x}): "
                    f"{int(mine[y, x])} vs OpenJPEG {int(r[y, x])}")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-lib", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--route", default="wpb")
    ap.add_argument("--sets", default="")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    _openjpeg.load(a.dump_lib)
    sets = [s for s in a.sets.split(",") if s]
    res = {"route": a.route, "files": []}
    counts = collections.Counter()
    t_all = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        dump = os.path.join(tmp, "t1.bin")
        os.environ["OPJ_T1DUMP"] = dump
        os.environ.pop("OPJ_T2DUMP", None)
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
                buf, err, ms = _t1.decode(prep, t2, a.route)
                if err & ~_host.NONFATAL:
                    names = [_host.ERR_NAMES[b] for b in range(32)
                             if err & (1 << b) and b in _host.ERR_NAMES and (1 << b) != _host.NONFATAL]
                    raise _host.GpuDeclined("; ".join(names))
            except (Unsupported, _host.GpuDeclined) as e:
                rec.update(status="declined", reason=f"{type(e).__name__}: {e}")
            except CodestreamError as e:
                rec.update(status="rejected" if not opj_ok else "MISMATCH", reason=f"{type(e).__name__}: {e}")
            else:
                if not opj_ok:
                    rec.update(status="MISMATCH", reason="OpenJPEG rejects a file this library accepts")
                else:
                    why = compare(prep, buf, read_t1_dump(dump) if os.path.exists(dump) else {})
                    rec.update(status="MISMATCH" if why else "identical", codeblocks=t2.ncb,
                               passes=int(t2.passes.sum()), gpu_ms=round(ms, 3))
                    if why:
                        rec["reason"] = why
            counts[rec["status"]] += 1
            res["files"].append(rec)
            print(f"{rec['status']:9s} {setname:14s} {rec['file'][-60:]}" +
                  (f"  ({rec.get('reason', '')[:110]})" if rec["status"] != "identical"
                   else f"  {rec['codeblocks']} cb {rec['gpu_ms']:.2f} ms"), flush=True)
    res["counts"] = dict(counts)
    res["seconds"] = round(time.perf_counter() - t_all, 1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(dict(counts), f"{res['seconds']} s")
    return 1 if counts["MISMATCH"] else 0


if __name__ == "__main__":
    sys.exit(main())
