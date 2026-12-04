"""Structural differential fuzzing: build, on purpose, the file structures where a header parser and OpenJPEG's own
walk can stop or accept at different points (the class audits 5 and 6 found), and compare every public call with
plain OpenJPEG.

python -I bench/struct_fuzz.py --seeds <dir> --lib <libopenjp2> --out <json> [--cases 10000] [--seed 301]
                               [--workers 2] [--timeout 60] [--keep DIR]

Seeds: every codestream in --seeds and the package's self-check codestreams (_selfcheck_data: 1 to 9 tiles), picked
by tile class (1 tile, 2 to 5, 6 or more) with equal weight, then wrapped as a JP2 (jP, ftyp, jp2h with ihdr and
colr, jp2c) for half of the cases. Each case applies 1 to 3 structural edits, deterministic in (--seed, case); the
edits that move where the codestream ends (Psot 0, TNsot 0, a tail) are also drawn independently, so they combine:
- after the codestream: bytes or boxes after the jp2c box, inside the jp2c box after EOC, after EOC with jp2c LBox 0
  (a raw codestream: after EOC): random bytes, an xml box, a bad colr, ftyp, cmap, an LBox 5 box, an XL box with
  low word 0, a pclr past the end, a second jp2c, a second copy of the file, an unknown box past the end, SOT or EOC
  bytes;
- the last tile-part's Psot set to 0, or a tile-part's Psot set to 12, 13, 14, exact - 2 .. exact + 2, header
  only, or swallowing the next tile-part;
- a TLM listing fewer tile-parts for a tile than it has (a tile-part split, TNsot 0): the class on which OpenJPEG
  2.5.4 writes outside a buffer (audit 7), which every public call must refuse without running OpenJPEG;
- TNsot, TPsot or the tile index of a tile-part changed; TNsot 0 on every tile-part;
- EOC dropped, duplicated or moved before a tile-part;
- a tile-part split in two (renumbered or not), two merged, two swapped; a tile-part with an SOD and no data added;
- the file truncated at a marker boundary;
- an unknown marker (with or without a length) in the main or a tile-part header;
- a PPM, PPT, PLT or TLM segment added, or an existing segment duplicated.
Every case is decoded by decode(prefer="gpu"), decode(prefer="auto"), decode(prefer="cpu") and decode_batch([a
known-good file, the case, the known-good file], prefer="gpu"), and by plain OpenJPEG (the reference library at
--lib, the call bench/fuzz.py makes). Each public result must be OpenJPEG's: the same image box, component shapes,
precisions, signs and samples (bench/refhash.py), or a DecodeError where OpenJPEG refuses (or where OpenJPEG would
exceed the memory limit: "both refuse"). Findings, as in bench/fuzz.py --api: a different image, an image where
OpenJPEG refuses, a refusal where OpenJPEG decodes, an internal exception escaping, OPENJPEG-SILENT, a decode the
memory limit could not bound (GUARD-BYPASSED), a known-good neighbour changed, a hang past --timeout, a worker that
dies. A file OpenJPEG would decode out of bounds (_alloc.openjpeg_overflow) is not given to OpenJPEG: every
public call must refuse it ("unsafe"). The known-good file is also checked every 200 cases. Exit status 1 on any
finding, a missing case, or a run in which the GPU path decoded no case (in decode(prefer="gpu") or the batch).
"""
import argparse
import base64
import hashlib
import json
import multiprocessing as mp
import os
import random
import struct
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

SOT, SOD, EOC = b"\xff\x90", b"\xff\x93", b"\xff\xd9"
JP2_SIG = b"\x00\x00\x00\x0cjP  \r\n\x87\n"


def u16(b, o):
    return struct.unpack_from(">H", b, o)[0]


def box(t, body):
    return struct.pack(">I", 8 + len(body)) + t + body


# ------------------------------------------------------------------------------------------------- the structure
def split_cs(cs):
    """A codestream as (main header segments, tile-parts, rest after the last tile-part). Seeds are well formed."""
    o, segs = 2, []
    while u16(cs, o) != 0xFF90:
        n = u16(cs, o + 2)
        segs.append(cs[o:o + 2 + n])
        o += 2 + n
    parts = []
    while o + 12 <= len(cs) and u16(cs, o) == 0xFF90:
        isot, psot, tpsot, tnsot = struct.unpack_from(">HIBB", cs, o + 4)
        end = len(cs) - 2 if psot == 0 else o + psot
        q, hdr = o + 12, []
        while u16(cs, q) != 0xFF93:
            n = u16(cs, q + 2)
            hdr.append(cs[q:q + 2 + n])
            q += 2 + n
        parts.append({"isot": isot, "tpsot": tpsot, "tnsot": tnsot, "hdr": hdr, "data": cs[q + 2:end], "psot": None})
        o = end
    return segs, parts, cs[o:]


def part_bytes(p):
    body = b"".join(p["hdr"]) + SOD + p["data"]
    psot = p["psot"]
    if psot is None:
        psot = 12 + len(body)
    elif isinstance(psot, tuple):              # ("delta", d): the exact length plus d; ("hdr",): up to SOD only
        psot = 12 + len(body) + psot[1] if psot[0] == "delta" else 12 + len(body) - len(p["data"])
    psot = max(psot, 0)
    return SOT + struct.pack(">HHIBB", 10, p["isot"], psot & 0xFFFFFFFF, p["tpsot"] & 255, p["tnsot"] & 255) + body


def join_cs(segs, items):
    """items: ("part", dict) or ("raw", bytes). Also the marker boundaries (for truncation)."""
    out, cuts = bytearray(b"\xff\x4f"), []
    for s in segs:
        cuts.append(len(out))
        out += s
    for kind, v in items:
        cuts.append(len(out))
        if kind == "part":
            b = part_bytes(v)
            cuts.append(len(out) + 12 + sum(len(h) for h in v["hdr"]))      # the SOD
            out += b
        else:
            out += v
    cuts.append(len(out))
    return bytes(out), cuts


def jp2_head(segs):
    siz = next(s for s in segs if s[:2] == b"\xff\x51")
    xs, ys, x0, y0 = struct.unpack_from(">IIII", siz, 6)
    nc = u16(siz, 38)
    bpc = siz[40] & 0x7F if len({siz[40 + 3 * i] for i in range(nc)}) == 1 else 255
    if siz[40] & 0x80 and bpc != 255:
        bpc |= 0x80
    ihdr = box(b"ihdr", struct.pack(">IIHBBBB", ys - y0, xs - x0, nc, bpc, 7, 0, 0))
    colr = box(b"colr", bytes([1, 0, 0]) + struct.pack(">I", 16 if nc >= 3 else 17))
    return box(b"jP  ", b"\r\n\x87\n") + box(b"ftyp", b"jp2 \x00\x00\x00\x00jp2 ") + box(b"jp2h", ihdr + colr)


def tail(rng, whole):
    k = rng.randrange(14)
    if k == 0:
        return bytes(rng.randrange(256) for _ in range(rng.randint(1, 16))), "bytes"
    if k == 1:
        return box(b"xml ", b"<a/>"), "xml"
    if k == 2:
        return box(b"colr", b"\x01\x00"), "badcolr"
    if k == 3:
        return box(b"ftyp", b"jp2 \x00\x00\x00\x00jp2 "), "ftyp"
    if k == 4:
        return box(b"cmap", struct.pack(">HBB", 0, 1, 0)), "cmap"
    if k == 5:
        return struct.pack(">I", 5) + b"free", "lbox5"
    if k == 6:
        return struct.pack(">I", 1) + b"free" + struct.pack(">II", 0, 0), "xl0"
    if k == 7:
        return struct.pack(">I", 9999) + b"pclr" + bytes(8), "pclr-past-end"
    if k == 8:
        return whole, "second-copy"
    if k == 9:
        return struct.pack(">I", 99999) + b"free" + bytes(8), "unknown-past-end"
    if k == 10:
        return SOT + struct.pack(">HHIBB", 10, 0, 0, 0, 1), "sot"
    if k == 11:
        return EOC, "eoc"
    if k == 12:
        return bytes(rng.randint(1, 7)), "short"
    return box(b"free", bytes(rng.randrange(256) for _ in range(rng.randint(0, 24)))), "free"


def unknown_marker(rng):
    if rng.random() < 0.3:
        return bytes([0xFF, rng.randrange(0x30, 0x40)]), "nolen"           # reserved markers without a length
    m = rng.choice([0x56, 0x6A, 0x7F, 0x8F, 0x6B, 0x41])
    body = bytes(rng.randrange(256) for _ in range(rng.randint(0, 12)))
    return bytes([0xFF, m]) + struct.pack(">H", 2 + len(body)) + body, f"{m:02X}"


EDITS = ["psot0", "psot-val", "tlm-short", "tnsot", "tnsot0-all", "tpsot", "isot", "eoc-drop", "eoc-dup", "eoc-move", "split", "merge", "swap", "empty-sod",
         "truncate", "unknown-main", "unknown-tph", "ppm", "ppt", "plt", "tlm", "dup-seg"]
TAILS = ["tail-after-jp2c", "tail-in-jp2c", "tail-lbox0"]


def make_case(seed_cs, rng):
    segs, parts, rest = split_cs(seed_cs)
    items = [["part", p] for p in parts] + [["raw", rest]]
    is_jp2 = rng.random() < 0.5
    edits, tails, truncate = [], [], False
    # 1 to 3 edits; the ones that move where a codestream ends (Psot 0, TNsot 0, a tail) are drawn on their own as
    # well, so that they meet in one case often (audit 6's case needs all three)
    chosen = [e for e, pr in (("psot0", 0.25), ("tnsot0-all", 0.25)) if rng.random() < pr]
    if rng.random() < 0.5:
        chosen.append(rng.choice(TAILS))
    want = rng.randint(max(1, len(chosen)), 3)
    while len(chosen) < want:
        chosen.append(rng.choice(EDITS + TAILS * 2))
    rng.shuffle(chosen)
    for e in chosen:
        ps = [it[1] for it in items if it[0] == "part"]
        if e in TAILS:
            tails.append(e)
            continue                                   # recorded with its kind when the tail is built
        elif e == "psot0" and ps:
            ps[-1]["psot"] = 0
        elif e == "tnsot" and ps:
            p = rng.choice(ps)
            cnt = sum(q["isot"] == p["isot"] for q in ps)
            p["tnsot"] = rng.choice([0, cnt, cnt + 1, max(cnt - 1, 0), 255])
        elif e == "psot-val" and ps:
            p = rng.choice(ps)
            nxt = [q for q in ps if q is not p]
            p["psot"] = rng.choice([12, 13, 14, ("delta", -2), ("delta", -1), ("delta", 1), ("delta", 2), ("hdr",),
                                    ("delta", len(part_bytes(nxt[0])) if nxt else 7)])
        elif e == "tlm-short" and ps:
            # a TLM (ST 2, SP 1) with the tile-parts as they are, then one tile-part split in two: its tile has one
            # more tile-part than the TLM lists; TNsot 0 on that tile (mostly), as the overflow needs
            tlm = b"".join(struct.pack(">HI", q["isot"], len(part_bytes(q))) for q in ps)
            segs.insert(rng.randint(1, len(segs)), b"\xff\x55" + struct.pack(">H", 4 + len(tlm)) + bytes([0, 0x60]) + tlm)
            k = rng.choice([i for i, it in enumerate(items) if it[0] == "part"])
            p = items[k][1]
            cut = rng.randint(0, len(p["data"]))
            items.insert(k + 1, ["part", dict(p, hdr=[], data=p["data"][cut:], psot=None)])
            p["data"] = p["data"][:cut]
            same = [it[1] for it in items if it[0] == "part" and it[1]["isot"] == p["isot"]]
            zero = rng.random() < 0.8
            for i, r in enumerate(same):
                r["tpsot"], r["tnsot"] = i, 0 if zero else len(same)
        elif e == "tnsot0-all" and ps:           # TNsot 0 everywhere (unknown part counts: decoded at EOC)
            for p in ps:
                p["tnsot"] = 0
        elif e == "tpsot" and ps:
            p = rng.choice(ps)
            p["tpsot"] = rng.choice([0, p["tpsot"] + 1, max(p["tpsot"] - 1, 0), 255])
        elif e == "isot" and ps:
            p = rng.choice(ps)
            p["isot"] = rng.choice([rng.randrange(len(ps)), len({q["isot"] for q in ps}), 65535])
        elif e == "eoc-drop":
            items[-1][1] = items[-1][1].replace(EOC, b"", 1)
        elif e == "eoc-dup":
            items[-1][1] = EOC + items[-1][1]
        elif e == "eoc-move" and ps:
            k = rng.randrange(len(items) - 1)
            items.insert(k, ["raw", EOC])
            if rng.random() < 0.5:
                items[-1][1] = items[-1][1].replace(EOC, b"", 1)
        elif e == "split" and ps:
            k = rng.choice([i for i, it in enumerate(items) if it[0] == "part"])
            p = items[k][1]
            cut = rng.randint(0, len(p["data"]))
            q = dict(p, hdr=[], data=p["data"][cut:], tpsot=p["tpsot"] + 1, psot=None)
            p["data"] = p["data"][:cut]
            items.insert(k + 1, ["part", q])
            if rng.random() < 0.6:                    # renumber the tile's parts consistently
                same = [it[1] for it in items if it[0] == "part" and it[1]["isot"] == p["isot"]]
                for i, r in enumerate(same):
                    r["tpsot"], r["tnsot"] = i, len(same)
        elif e == "merge" and len(ps) >= 2:
            idx = [i for i, it in enumerate(items) if it[0] == "part"]
            j = rng.randrange(len(idx) - 1)
            a, b = items[idx[j]][1], items[idx[j + 1]][1]
            a["data"] += b["data"]
            del items[idx[j + 1]]
        elif e == "swap" and len(ps) >= 2:
            idx = [i for i, it in enumerate(items) if it[0] == "part"]
            i, j = rng.sample(idx, 2)
            items[i], items[j] = items[j], items[i]
        elif e == "empty-sod" and ps:
            p = rng.choice(ps)
            k = rng.randint(0, len(items) - 1)
            items.insert(k, ["part", {"isot": p["isot"], "tpsot": rng.choice([0, p["tpsot"] + 1]),
                                      "tnsot": rng.choice([0, p["tnsot"]]), "hdr": [], "data": b"", "psot": None}])
        elif e == "truncate":
            truncate = True
        elif e == "unknown-main":
            m, _ = unknown_marker(rng)
            segs.insert(rng.randint(1, len(segs)), m)
        elif e == "unknown-tph" and ps:
            m, _ = unknown_marker(rng)
            p = rng.choice(ps)
            p["hdr"].insert(rng.randint(0, len(p["hdr"])), m)
        elif e == "ppm":
            body = b"\x00" + bytes(rng.randrange(256) for _ in range(rng.randint(0, 20)))
            segs.insert(rng.randint(1, len(segs)), b"\xff\x60" + struct.pack(">H", 2 + len(body)) + body)
        elif e == "ppt" and ps:
            body = b"\x00" + bytes(rng.randrange(256) for _ in range(rng.randint(0, 20)))
            rng.choice(ps)["hdr"].append(b"\xff\x61" + struct.pack(">H", 2 + len(body)) + body)
        elif e == "plt" and ps:
            body = b"\x00" + bytes(rng.randrange(128) for _ in range(rng.randint(0, 20)))
            rng.choice(ps)["hdr"].append(b"\xff\x58" + struct.pack(">H", 2 + len(body)) + body)
        elif e == "tlm":
            lens = [len(part_bytes(p)) for p in ps]
            if rng.random() < 0.5 and lens:
                lens[rng.randrange(len(lens))] += rng.choice([-1, 1, 1000])
            body = bytes([0, 0x60]) + b"".join(struct.pack(">HI", p["isot"], max(n, 0))
                                               for p, n in zip(ps, lens))       # ST=2, SP=1
            segs.insert(rng.randint(1, len(segs)), b"\xff\x55" + struct.pack(">H", 2 + len(body)) + body)
        elif e == "dup-seg":
            pool = [("main", i) for i in range(1, len(segs))] + [("tph", (p, i)) for p in ps
                                                                    for i in range(len(p["hdr"]))]
            if pool:
                where, v = rng.choice(pool)
                if where == "main":
                    segs.insert(v + 1, segs[v])
                else:
                    p, i = v
                    p["hdr"].insert(i + 1, p["hdr"][i])
        else:
            continue
        edits.append(e)
    cs, cuts = join_cs(segs, [tuple(it) for it in items])
    if not is_jp2:
        data = cs
        for t in tails:
            tb, tk = tail(rng, data)
            data += tb
            edits.append(f"tail-raw:{tk}")
    else:
        head = jp2_head(segs)
        inside, after, lbox0 = b"", b"", False
        for t in tails:
            tb, tk = tail(rng, head + box(b"jp2c", cs))
            edits.append(f"{t}:{tk}")
            if t == "tail-after-jp2c":
                after += tb
            elif t == "tail-in-jp2c":
                inside += tb
            else:
                lbox0, inside = True, inside + tb
        jp2c = (struct.pack(">I", 0) + b"jp2c" + cs + inside) if lbox0 else box(b"jp2c", cs + inside)
        data = head + jp2c + after
        cuts = [len(head) + 8 + c for c in cuts]
    if truncate:
        data = data[:rng.choice(cuts)] if cuts else data
    return data, is_jp2, edits


# ------------------------------------------------------------------------------------------------------ worker
def worker(conn, seeds, rng_seed, lib):
    import refhash
    import exact_jpeg2000_metal as ej
    from exact_jpeg2000_metal import _openjpeg, _codestream as csp, _selfcheck_data
    _openjpeg.load(lib)
    classes = {}
    for name, cs in seeds:
        nt = len(split_cs(cs)[1]) and len({p["isot"] for p in split_cs(cs)[1]})
        classes.setdefault("1" if nt == 1 else "2-5" if nt <= 5 else "6+", []).append((name, cs))
    keys = sorted(classes)
    good = next(cs for name, cs in seeds if name.endswith(".j2k"))
    good_hash = refhash.ref_hash(_openjpeg.decode(good))

    def api_hash(img):
        return refhash.image_hash((img.x0, img.y0, img.x1, img.y1), img.components, img.info)

    def header_refused(data):
        return data[:12] == JP2_SIG and csp.jp2_for_guard(data) is None

    def bypassed(img, data, threads):
        if img.path != "cpu":
            return False
        need = ej._image_bytes(data, "narrow", threads=threads)
        return need is None or need > ej._max_image_bytes()

    def reference(data):
        if ej._unsafe(data):                           # OpenJPEG would write out of bounds: never run it here
            return ("unsafe", ej._unsafe(data))
        need = ej._image_bytes(data)
        if need is not None and need > ej._max_image_bytes():
            return ("too-large", None)
        try:
            return ("image", refhash.ref_hash(_openjpeg.decode(data)))
        except _openjpeg.OpenJPEGError as e:
            return ("refused", str(e)[:160])

    def judge(label, res, ref, data, threads, problems):
        """res: ("image", hash, img) or ("rejected", message) or ("escaped", traceback)."""
        if res[0] == "escaped":
            problems.append(f"{label}: API-INTERNAL-ERROR-ESCAPED {res[1][-300:]}")
        elif ref[0] == "unsafe":                       # every public call must refuse it, with that reason
            if res[0] == "image" or "outside a buffer" not in res[1]:
                problems.append(f"{label}: UNSAFE-NOT-REFUSED ({res[0]})")
        elif res[0] == "image":
            if ref[0] == "image" and res[1] != ref[1]:
                problems.append(f"{label}: DIFFERENT")
            elif ref[0] == "refused":
                problems.append(f"{label}: DECODED-REF-FAILED ({ref[1]})")
            elif ref[0] == "too-large":
                problems.append(f"{label}: DECODED-REF-TOO-LARGE")
            if bypassed(res[2], data, threads):
                problems.append(f"{label}: GUARD-BYPASSED")
        else:
            if _openjpeg.SILENT in res[1] and not header_refused(data):
                problems.append(f"{label}: OPENJPEG-SILENT")
            elif ref[0] == "image":
                problems.append(f"{label}: REJECTED-REF-DECODED ({res[1][:160]})")

    def public(call):
        try:
            img = call()
            return ("image", api_hash(img), img)
        except ej.DecodeError as e:
            return ("rejected", str(e))
        except Exception:                              # noqa: BLE001
            return ("escaped", traceback.format_exc())

    try:                                               # compile the kernels before any case is timed
        ej.decode(good, prefer="gpu")
        conn.send(("ready", None, None))
    except Exception as e:                             # noqa: BLE001
        conn.send(("ready", None, f"{type(e).__name__}: {e}"))
        return
    done = 0
    while True:
        idx = conn.recv()
        if idx is None:
            return
        rng = random.Random(rng_seed * 1_000_003 + idx)
        cls = keys[rng.randrange(len(keys))]
        name, cs = classes[cls][rng.randrange(len(classes[cls]))]
        t0 = time.time()
        rec = {"case": idx, "seed": name, "tiles": cls}
        try:
            data, is_jp2, edits = make_case(cs, rng)
        except Exception:                              # noqa: BLE001
            rec.update(status="BUILD-FAILED", detail=traceback.format_exc()[-400:])
            conn.send(("done", idx, rec))
            continue
        rec.update(jp2=is_jp2, edits=edits, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()[:16])
        conn.send(("stage", idx, "ref"))
        ref = reference(data)
        problems, paths = [], {}
        nthreads = os.cpu_count() or 1
        for p in ("gpu", "auto", "cpu"):
            conn.send(("stage", idx, p))
            res = public(lambda: ej.decode(data, prefer=p))
            if res[0] == "image":
                paths[p] = res[2].path
            judge(f"decode(prefer={p})", res, ref, data, nthreads, problems)
        conn.send(("stage", idx, "batch"))
        try:
            out = ej.decode_batch([good, data, good], prefer="gpu", cpu_workers=1)
            if not all(isinstance(o, ej.Image) and api_hash(o) == good_hash for o in (out[0], out[2])):
                problems.append("decode_batch: known-good neighbour WRONG")
            mid = out[1]
            res = ("rejected", str(mid)) if isinstance(mid, ej.DecodeError) else ("image", api_hash(mid), mid)
            if res[0] == "image":
                paths["batch"] = mid.path
        except Exception:                              # noqa: BLE001
            res = ("escaped", traceback.format_exc())
        judge("decode_batch", res, ref, data, 1, problems)
        done += 1
        if done % 200 == 0:
            g = ej.decode(good, prefer="gpu")
            if api_hash(g) != good_hash:
                problems.append("known-good file WRONG after this case")
        rec.update(reference=ref[0], paths=paths, seconds=round(time.time() - t0, 3))
        if ref[0] == "refused":
            rec["reference_error"] = ref[1]
        rec["status"] = "FINDING" if problems else {"image": "decoded", "unsafe": "unsafe"}.get(ref[0], "both_refuse")
        if problems:
            rec["problems"] = problems
            rec["data_b64"] = base64.b64encode(data).decode() if len(data) <= 200_000 else None
        conn.send(("done", idx, rec))


# -------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--lib", required=True, help="the reference libopenjp2 2.5.4 (-ffp-contract=off)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", type=int, default=10000)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--seed", type=int, default=301)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--warm-timeout", type=float, default=900.0)
    ap.add_argument("--keep", default="", help="folder to save the bytes of every finding")
    a = ap.parse_args()
    from exact_jpeg2000_metal import _selfcheck_data
    seeds = [(f, open(os.path.join(a.seeds, f), "rb").read()) for f in sorted(os.listdir(a.seeds))
             if f.endswith((".j2k", ".j2c"))]
    seeds += [(f"selfcheck-{n}", base64.b64decode(b)) for n, _c, _s, b in _selfcheck_data.CASES]
    seeds = [(n, b) for n, b in seeds if b[:4] == b"\xff\x4f\xff\x51"]
    ctx = mp.get_context("spawn")
    todo = list(range(a.start, a.start + a.cases))
    results, findings, counts, edits_seen = {}, [], {}, {}
    gpu_taken = {"gpu": 0, "auto": 0, "batch": 0}
    tiles_seen, slowest = {}, [0.0]

    def start_worker():
        pc, cc = ctx.Pipe()
        p = ctx.Process(target=worker, args=(cc, seeds, a.seed, a.lib), daemon=True)
        p.start()
        if not pc.poll(a.warm_timeout):
            p.kill()
            raise SystemExit("a struct-fuzz worker was not ready in time")
        _, _, err = pc.recv()
        if err:
            p.kill()
            raise SystemExit(f"a struct-fuzz worker failed on the known-good file: {err}")
        return {"p": p, "conn": pc, "case": None, "since": None, "stage": None}

    ws = [start_worker() for _ in range(a.workers)]
    t0, last = time.time(), 0
    while todo or any(w["case"] is not None for w in ws):
        for k, w in enumerate(ws):
            if w["case"] is None and todo:
                w["case"], w["since"], w["stage"] = todo.pop(0), time.time(), "sent"
                w["conn"].send(w["case"])
            if w["case"] is None:
                continue
            dead = not w["p"].is_alive()
            timed_out = time.time() - w["since"] > a.timeout
            if w["conn"].poll(0.01):
                try:
                    kind, idx, payload = w["conn"].recv()
                except EOFError:
                    dead = True
                else:
                    if kind == "stage":
                        w["stage"] = payload
                        continue
                    results[idx] = payload
                    st = payload["status"]
                    counts[st] = counts.get(st, 0) + 1
                    slowest[0] = max(slowest[0], payload.get("seconds", 0.0))
                    tiles_seen[payload.get("tiles")] = tiles_seen.get(payload.get("tiles"), 0) + 1
                    for e in payload.get("edits", []):
                        e = e.split(":")[0]
                        edits_seen[e] = edits_seen.get(e, 0) + 1
                    for p, path in payload.get("paths", {}).items():
                        if path == "gpu" and p in gpu_taken:
                            gpu_taken[p] += 1
                    if st not in ("decoded", "both_refuse", "unsafe"):
                        findings.append(payload)
                    w["case"] = None
                    continue
            if dead or timed_out:
                rec = {"case": w["case"], "status": "HANG" if timed_out and not dead else "WORKER-DIED",
                       "stage": w["stage"], "seconds": round(time.time() - w["since"], 1)}
                results[w["case"]] = rec
                counts[rec["status"]] = counts.get(rec["status"], 0) + 1
                findings.append(rec)
                try:
                    w["p"].kill()
                except Exception:                      # noqa: BLE001
                    pass
                ws[k] = start_worker()
        if time.time() - last > 15:
            last = time.time()
            print(f"{len(results)}/{a.cases} cases, {time.time() - t0:.0f} s: {counts}", flush=True)
    for w in ws:
        try:
            w["conn"].send(None)
        except Exception:                              # noqa: BLE001
            pass
    if a.keep:
        os.makedirs(a.keep, exist_ok=True)
        for f in findings:
            if f.get("data_b64"):
                with open(os.path.join(a.keep, f"case{f['case']}.bin"), "wb") as fh:
                    fh.write(base64.b64decode(f["data_b64"]))
    summary = {"cases": a.cases, "start": a.start, "seed": a.seed, "timeout": a.timeout,
               "slowest_case_seconds": round(slowest[0], 3), "seconds": round(time.time() - t0, 1),
               "seeds": [n for n, _ in seeds], "tile_classes": tiles_seen, "counts": counts,
               "gpu_decoded": gpu_taken, "edits": dict(sorted(edits_seen.items())), "findings": findings}
    with open(a.out, "w") as fh:
        json.dump(summary, fh, indent=1)
    print(f"struct fuzz (seed {a.seed}): findings: {len(findings)}; cases {len(results)}; "
          f"decoded {counts.get('decoded', 0)}, both refuse {counts.get('both_refuse', 0)}, unsafe refused "
          f"{counts.get('unsafe', 0)}; GPU took "
          f"{gpu_taken['gpu']} (gpu) / {gpu_taken['auto']} (auto) / {gpu_taken['batch']} (batch); "
          f"slowest {summary['slowest_case_seconds']} s of {a.timeout} s")
    for f in findings[:20]:
        print(" ", {k: v for k, v in f.items() if k not in ("data_b64",)})
    return 1 if findings or len(results) != a.cases or not gpu_taken["gpu"] or not gpu_taken["batch"] else 0


if __name__ == "__main__":
    sys.exit(main())
