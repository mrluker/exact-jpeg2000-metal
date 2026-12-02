"""Tile, component, resolution, band, precinct and code-block geometry, as OpenJPEG 2.5.4 computes it.

Ported from OpenJPEG 2.5.4 (tcd.c, j2k.c, opj_intmath.h), BSD 2-clause: see licenses/OpenJPEG-LICENSE.txt and
licenses/OpenJPEG-file-notices.txt.

Mirrors opj_tcd_init_tile (tcd.c) for whole-image decoding (no reduce, no window), in the same order, with
the same integer helpers (ceil-div by powers of two on signed values, floor-div, clamps). Everything is
returned as flat NumPy arrays so that the GPU kernels can index them:

- one row per tile component ("tc"): tile, comp, x0, y0, x1, y1, numres, data offset in the output
  buffer, stride;
- one row per resolution ("res"): x0..y1 per tile component and resolution;
- one row per band ("band") with its precinct grid;
- one row per precinct ("prc") with its code-block grid (cw, ch) and the index of its first code-block;
- one row per code-block ("cb"): its rectangle, where its samples go in the tile component's buffer
  (OpenJPEG's subband layout before the inverse DWT), its band number (orientation), numbps of its band.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._codestream import Codestream, Unsupported


def ceildiv(a, b):
    return -(-a // b)


def ceildivpow2(a, n):
    # opj_int_ceildivpow2: (a + (1 << n) - 1) >> n, on int64 (arithmetic shift)
    return (a + (1 << n) - 1) >> n


def floordivpow2(a, n):
    return a >> n


@dataclass
class Geometry:
    tc: dict          # arrays per tile component
    res: dict         # arrays per (tile component, resolution)
    band: dict
    prc: dict
    cb: dict
    out_size: int     # total int32 samples over all tile components
    steps: list       # per tile component: list of (expn, mant) per band, OpenJPEG order


def _band_steps(q, nbands):
    """Step sizes per band as OpenJPEG fills tccp->stepsizes (j2k.c opj_j2k_read_SQcd_SQcc)."""
    if q.style == 1:
        e0, m0 = q.steps[0]
        return [(max(e0 - (b - 1) // 3, 0) if b > 0 else e0, m0) for b in range(nbands)]
    if len(q.steps) < nbands:
        raise Unsupported(f"{len(q.steps)} quantization steps for {nbands} bands")
    return list(q.steps[:nbands])


def build_slow(cs: Codestream) -> Geometry:
    """The reference version: one tile, component, resolution and band at a time (kept as the test oracle)."""
    ntx, nty = cs.ntiles_x, cs.ntiles_y
    tc_rows, res_rows, band_rows = [], [], []
    prc_parts = []
    nprc_total = 0
    cb_parts = []
    steps_all = []
    out = 0
    ncb = 0
    for t in range(ntx * nty):
        tcod = cs.tiles.get(t)
        if tcod is None:
            raise Unsupported(f"tile {t} has no tile-part")
        p, q = t % ntx, t // ntx
        tx0 = cs.tx0 + p * cs.tw_size
        ty0 = cs.ty0 + q * cs.th_size
        X0, Y0 = max(tx0, cs.x0), max(ty0, cs.y0)
        X1, Y1 = min(tx0 + cs.tw_size, cs.xsiz), min(ty0 + cs.th_size, cs.ysiz)
        for c in range(cs.ncomp):
            st = tcod.comps[c]
            qnt = tcod.quants[c]
            numres = st.numres
            x0, y0 = ceildiv(X0, cs.dx[c]), ceildiv(Y0, cs.dy[c])
            x1, y1 = ceildiv(X1, cs.dx[c]), ceildiv(Y1, cs.dy[c])
            tci = len(tc_rows)
            w, h = x1 - x0, y1 - y0
            tc_rows.append((t, c, x0, y0, x1, y1, numres, out, w, st.transform, st.cblk_style, tcod.roishift[c]))
            out += w * h
            nbands = 3 * (numres - 1) + 1
            steps = _band_steps(qnt, nbands)
            steps_all.append(steps)
            si = 0
            rects = []
            for r in range(numres):
                lv = numres - 1 - r
                rx0, ry0 = ceildivpow2(x0, lv), ceildivpow2(y0, lv)
                rx1, ry1 = ceildivpow2(x1, lv), ceildivpow2(y1, lv)
                rects.append((rx0, ry0, rx1, ry1))
                pdx, pdy = st.precincts[r]
                tlx = floordivpow2(rx0, pdx) << pdx
                tly = floordivpow2(ry0, pdy) << pdy
                brx = ceildivpow2(rx1, pdx) << pdx
                bry = ceildivpow2(ry1, pdy) << pdy
                pw = 0 if rx0 == rx1 else (brx - tlx) >> pdx
                ph = 0 if ry0 == ry1 else (bry - tly) >> pdy
                if r == 0:
                    cbgx, cbgy, cbgw, cbgh, nb = tlx, tly, pdx, pdy, 1
                else:
                    cbgx, cbgy, cbgw, cbgh, nb = ceildivpow2(tlx, 1), ceildivpow2(tly, 1), pdx - 1, pdy - 1, 3
                cbw = min(st.cblkw_exp, cbgw)
                cbh = min(st.cblkh_exp, cbgh)
                res_rows.append((tci, r, rx0, ry0, rx1, ry1, pw, ph, len(band_rows)))
                for bi in range(nb):
                    if r == 0:
                        bandno = 0
                        bx0, by0, bx1, by1 = rx0, ry0, rx1, ry1
                    else:
                        bandno = bi + 1
                        xb, yb = bandno & 1, bandno >> 1
                        bx0 = ceildivpow2(x0 - (xb << lv), lv + 1)
                        by0 = ceildivpow2(y0 - (yb << lv), lv + 1)
                        bx1 = ceildivpow2(x1 - (xb << lv), lv + 1)
                        by1 = ceildivpow2(y1 - (yb << lv), lv + 1)
                    expn, mant = steps[si]
                    si += 1
                    numbps = expn + qnt.guard_bits - 1
                    # where the band's samples sit in the tile component's buffer (t1.c, clbl_decode_processor)
                    offx = offy = 0
                    if r > 0:
                        prx0, pry0, prx1, pry1 = rects[r - 1]
                        if bandno & 1:
                            offx = prx1 - prx0
                        if bandno & 2:
                            offy = pry1 - pry0
                    empty = bx0 == bx1 or by0 == by1
                    band_rows.append((tci, r, bandno, bx0, by0, bx1, by1, numbps, expn, mant, offx, offy,
                                      nprc_total, int(empty)))
                    nprc = pw * ph
                    if nprc == 0:
                        continue
                    k = np.arange(nprc, dtype=np.int64)
                    cgx = cbgx + (k % pw) * (1 << cbgw)
                    cgy = cbgy + (k // pw) * (1 << cbgh)
                    px0 = np.maximum(cgx, bx0)
                    py0 = np.maximum(cgy, by0)
                    px1 = np.minimum(cgx + (1 << cbgw), bx1)
                    py1 = np.minimum(cgy + (1 << cbgh), by1)
                    tcx = (px0 >> cbw) << cbw
                    tcy = (py0 >> cbh) << cbh
                    bcx = ((px1 + (1 << cbw) - 1) >> cbw) << cbw
                    bcy = ((py1 + (1 << cbh) - 1) >> cbh) << cbh
                    cw = (bcx - tcx) >> cbw
                    ch = (bcy - tcy) >> cbh
                    # OpenJPEG makes code-blocks for empty precincts too (cw/ch from the clamped rectangle)
                    cw = np.maximum(cw, 0)
                    ch = np.maximum(ch, 0)
                    n = cw * ch
                    first = ncb + np.concatenate([[0], np.cumsum(n)[:-1]]).astype(np.int64)
                    bandi = len(band_rows) - 1
                    prc_parts.append(np.stack([np.full(nprc, bandi), k, px0, py0, px1, py1, cw, ch, first], axis=1))
                    prc_base = nprc_total
                    nprc_total += nprc
                    tot = int(n.sum())
                    if tot:
                        pj = np.repeat(np.arange(nprc), n)
                        loc = np.arange(tot) - np.repeat(first - ncb, n)
                        cwj = cw[pj]
                        cbx0 = tcx[pj] + (loc % cwj) * (1 << cbw)
                        cby0 = tcy[pj] + (loc // cwj) * (1 << cbh)
                        cx0 = np.maximum(cbx0, px0[pj])
                        cy0 = np.maximum(cby0, py0[pj])
                        cx1 = np.minimum(cbx0 + (1 << cbw), px1[pj])
                        cy1 = np.minimum(cby0 + (1 << cbh), py1[pj])
                        cb_parts.append(np.stack([
                            np.full(tot, tci), np.full(tot, bandi), prc_base + pj, cx0, cy0, cx1, cy1,
                            np.full(tot, bandno), np.full(tot, numbps),
                            cx0 - bx0 + offx, cy0 - by0 + offy], axis=1))
                        ncb += tot
    cols_cb = ["tc", "band", "prc", "x0", "y0", "x1", "y1", "bandno", "numbps", "ox", "oy"]
    cb = np.concatenate(cb_parts) if cb_parts else np.zeros((0, len(cols_cb)), np.int64)

    def todict(rows, cols):
        a = np.array(rows, dtype=np.int64).reshape(-1, len(cols))
        return {k: a[:, i] for i, k in enumerate(cols)}

    return Geometry(
        tc=todict(tc_rows, ["tile", "comp", "x0", "y0", "x1", "y1", "numres", "offset", "w", "transform",
                            "cblk_style", "roishift"]),
        res=todict(res_rows, ["tc", "r", "x0", "y0", "x1", "y1", "pw", "ph", "band0"]),
        band=todict(band_rows, ["tc", "r", "bandno", "x0", "y0", "x1", "y1", "numbps", "expn", "mant", "offx", "offy",
                                "prc0", "empty"]),
        prc=todict(np.concatenate(prc_parts) if prc_parts else np.zeros((0, 9), np.int64),
                   ["band", "k", "x0", "y0", "x1", "y1", "cw", "ch", "cb0"]),
        cb={k: cb[:, i] for i, k in enumerate(cols_cb)},
        out_size=out, steps=steps_all)


def _rep(a, n):
    return np.repeat(a, n)


def _local_index(n):
    """For counts n: 0..n[i]-1 for each i, concatenated."""
    tot = int(n.sum())
    first = np.concatenate([[0], np.cumsum(n)[:-1]]).astype(np.int64)
    return np.arange(tot, dtype=np.int64) - np.repeat(first, n)


def build(cs: Codestream) -> Geometry:
    """The same tables as build_slow, vectorised over all tiles that share their coding parameters."""
    ntx, nty = cs.ntiles_x, cs.ntiles_y
    ntiles = ntx * nty
    nc = cs.ncomp
    for t in range(ntiles):
        if t not in cs.tiles:
            raise Unsupported(f"tile {t} has no tile-part")
    tiles = np.arange(ntiles, dtype=np.int64)
    p, q = tiles % ntx, tiles // ntx
    tx0 = cs.tx0 + p * cs.tw_size
    ty0 = cs.ty0 + q * cs.th_size
    TX0, TY0 = np.maximum(tx0, cs.x0), np.maximum(ty0, cs.y0)
    TX1, TY1 = np.minimum(tx0 + cs.tw_size, cs.xsiz), np.minimum(ty0 + cs.th_size, cs.ysiz)

    def sig(tc):
        return tuple((st.numres, st.cblkw_exp, st.cblkh_exp, st.cblk_style, st.transform, tuple(st.precincts),
                      qn.style, qn.guard_bits, tuple(qn.steps), tc.roishift[c])
                     for c, (st, qn) in enumerate(zip(tc.comps, tc.quants)))
    groups = {}
    for t in range(ntiles):
        groups.setdefault(sig(cs.tiles[t]), []).append(t)

    TC, RES, BAND, PRC, CB = [], [], [], [], []      # lists of column dicts (arrays)
    steps_by_tc = {}
    for gtiles in groups.values():
        T = np.array(gtiles, dtype=np.int64)
        tcod = cs.tiles[gtiles[0]]
        for c in range(nc):
            st, qnt = tcod.comps[c], tcod.quants[c]
            numres = st.numres
            dx, dy = cs.dx[c], cs.dy[c]
            x0 = -(-TX0[T] // dx); y0 = -(-TY0[T] // dy)
            x1 = -(-TX1[T] // dx); y1 = -(-TY1[T] // dy)
            tci = T * nc + c
            nT = len(T)
            TC.append(dict(key=tci, tile=T, comp=np.full(nT, c), x0=x0, y0=y0, x1=x1, y1=y1, numres=np.full(nT, numres),
                           w=x1 - x0, transform=np.full(nT, st.transform), cblk_style=np.full(nT, st.cblk_style),
                           roishift=np.full(nT, tcod.roishift[c])))
            steps = _band_steps(qnt, 3 * (numres - 1) + 1)
            for t in gtiles:
                steps_by_tc[t * nc + c] = steps
            si = 0
            prev = None
            for r in range(numres):
                lv = numres - 1 - r
                rx0, ry0 = ceildivpow2(x0, lv), ceildivpow2(y0, lv)
                rx1, ry1 = ceildivpow2(x1, lv), ceildivpow2(y1, lv)
                pdx, pdy = st.precincts[r]
                tlx = (rx0 >> pdx) << pdx
                tly = (ry0 >> pdy) << pdy
                brx = ceildivpow2(rx1, pdx) << pdx
                bry = ceildivpow2(ry1, pdy) << pdy
                pw = np.where(rx0 == rx1, 0, (brx - tlx) >> pdx)
                ph = np.where(ry0 == ry1, 0, (bry - tly) >> pdy)
                if r == 0:
                    cbgx, cbgy, cbgw, cbgh, nb = tlx, tly, pdx, pdy, 1
                else:
                    cbgx, cbgy, cbgw, cbgh, nb = ceildivpow2(tlx, 1), ceildivpow2(tly, 1), pdx - 1, pdy - 1, 3
                cbw = min(st.cblkw_exp, cbgw)
                cbh = min(st.cblkh_exp, cbgh)
                RES.append(dict(key=tci * 64 + r, tc=tci, r=np.full(nT, r), x0=rx0, y0=ry0, x1=rx1, y1=ry1, pw=pw, ph=ph))
                for bi in range(nb):
                    if r == 0:
                        bandno = 0
                        bx0, by0, bx1, by1 = rx0, ry0, rx1, ry1
                    else:
                        bandno = bi + 1
                        xb, yb = bandno & 1, bandno >> 1
                        bx0 = ceildivpow2(x0 - (xb << lv), lv + 1)
                        by0 = ceildivpow2(y0 - (yb << lv), lv + 1)
                        bx1 = ceildivpow2(x1 - (xb << lv), lv + 1)
                        by1 = ceildivpow2(y1 - (yb << lv), lv + 1)
                    expn, mant = steps[si]
                    si += 1
                    numbps = expn + qnt.guard_bits - 1
                    offx = np.zeros(nT, np.int64)
                    offy = np.zeros(nT, np.int64)
                    if r > 0:
                        if bandno & 1:
                            offx = prev[2] - prev[0]
                        if bandno & 2:
                            offy = prev[3] - prev[1]
                    empty = ((bx0 == bx1) | (by0 == by1)).astype(np.int64)
                    bkey = (tci * 64 + r) * 4 + bandno
                    BAND.append(dict(key=bkey, tc=tci, r=np.full(nT, r), bandno=np.full(nT, bandno), x0=bx0, y0=by0,
                                     x1=bx1, y1=by1, numbps=np.full(nT, numbps), expn=np.full(nT, expn),
                                     mant=np.full(nT, mant), offx=offx, offy=offy, empty=empty))
                    nprc = pw * ph
                    if nprc.sum() == 0:
                        continue
                    j = np.repeat(np.arange(nT), nprc)          # tile position of each precinct
                    k = _local_index(nprc)
                    pwj = pw[j]
                    cgx = cbgx[j] + (k % pwj) * (1 << cbgw)
                    cgy = cbgy[j] + (k // pwj) * (1 << cbgh)
                    px0 = np.maximum(cgx, bx0[j]); py0 = np.maximum(cgy, by0[j])
                    px1 = np.minimum(cgx + (1 << cbgw), bx1[j]); py1 = np.minimum(cgy + (1 << cbgh), by1[j])
                    tcx = (px0 >> cbw) << cbw
                    tcy = (py0 >> cbh) << cbh
                    bcx = ((px1 + (1 << cbw) - 1) >> cbw) << cbw
                    bcy = ((py1 + (1 << cbh) - 1) >> cbh) << cbh
                    cw = np.maximum((bcx - tcx) >> cbw, 0)
                    ch = np.maximum((bcy - tcy) >> cbh, 0)
                    PRC.append(dict(bkey=bkey[j], k=k, x0=px0, y0=py0, x1=px1, y1=py1, cw=cw, ch=ch))
                    n = cw * ch
                    if n.sum() == 0:
                        continue
                    pj = np.repeat(np.arange(len(k)), n)
                    loc = _local_index(n)
                    cwj = cw[pj]
                    cbx0 = tcx[pj] + (loc % cwj) * (1 << cbw)
                    cby0 = tcy[pj] + (loc // cwj) * (1 << cbh)
                    cx0 = np.maximum(cbx0, px0[pj]); cy0 = np.maximum(cby0, py0[pj])
                    cx1 = np.minimum(cbx0 + (1 << cbw), px1[pj]); cy1 = np.minimum(cby0 + (1 << cbh), py1[pj])
                    tj = j[pj]
                    CB.append(dict(bkey=bkey[tj], k=k[pj], loc=loc, tc=tci[tj], x0=cx0, y0=cy0, x1=cx1, y1=cy1,
                                   bandno=np.full(len(loc), bandno), numbps=np.full(len(loc), numbps),
                                   ox=cx0 - bx0[tj] + offx[tj], oy=cy0 - by0[tj] + offy[tj]))
                prev = (rx0, ry0, rx1, ry1)

    def cat(parts, cols):
        if not parts:
            return {k: np.zeros(0, np.int64) for k in cols}
        return {k: np.concatenate([d[k] for d in parts]).astype(np.int64) for k in cols}

    tc = cat(TC, ["key", "tile", "comp", "x0", "y0", "x1", "y1", "numres", "w", "transform", "cblk_style", "roishift"])
    o = np.argsort(tc["key"], kind="stable")
    tc = {k: v[o] for k, v in tc.items()}
    sizes = (tc["x1"] - tc["x0"]) * (tc["y1"] - tc["y0"])
    tc["offset"] = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64) if len(sizes) else sizes
    out_size = int(sizes.sum())
    tcpos = np.empty(nc * ntiles, np.int64)
    tcpos[tc["key"]] = np.arange(len(tc["key"]))

    res = cat(RES, ["key", "tc", "r", "x0", "y0", "x1", "y1", "pw", "ph"])
    o = np.argsort(res["key"], kind="stable")
    res = {k: v[o] for k, v in res.items()}
    res["tc"] = tcpos[res["tc"]]

    band = cat(BAND, ["key", "tc", "r", "bandno", "x0", "y0", "x1", "y1", "numbps", "expn", "mant", "offx", "offy",
                      "empty"])
    o = np.argsort(band["key"], kind="stable")
    band = {k: v[o] for k, v in band.items()}
    band["tc"] = tcpos[band["tc"]]
    # res.band0: first band of each resolution
    res["band0"] = np.searchsorted(band["key"] // 4, res["key"])

    prc = cat(PRC, ["bkey", "k", "x0", "y0", "x1", "y1", "cw", "ch"])
    o = np.lexsort((prc["k"], prc["bkey"]))
    prc = {k: v[o] for k, v in prc.items()}
    prc["band"] = np.searchsorted(band["key"], prc["bkey"])
    band["prc0"] = np.searchsorted(prc["band"], np.arange(len(band["key"])))
    n = prc["cw"] * prc["ch"]
    prc["cb0"] = np.concatenate([[0], np.cumsum(n)[:-1]]).astype(np.int64) if len(n) else n

    cb = cat(CB, ["bkey", "k", "loc", "tc", "x0", "y0", "x1", "y1", "bandno", "numbps", "ox", "oy"])
    o = np.lexsort((cb["loc"], cb["k"], cb["bkey"]))
    cb = {k: v[o] for k, v in cb.items()}
    cb_band = np.searchsorted(band["key"], cb["bkey"])
    cb_prc = band["prc0"][cb_band] + cb["k"]
    cbd = dict(tc=tcpos[cb["tc"]], band=cb_band, prc=cb_prc, x0=cb["x0"], y0=cb["y0"], x1=cb["x1"], y1=cb["y1"],
               bandno=cb["bandno"], numbps=cb["numbps"], ox=cb["ox"], oy=cb["oy"])
    for d in (tc, res, band):
        d.pop("key")
    prc.pop("bkey")
    tc = {k: tc[k] for k in ["tile", "comp", "x0", "y0", "x1", "y1", "numres", "offset", "w", "transform", "cblk_style",
                             "roishift"]}
    prc = {k: prc[k] for k in ["band", "k", "x0", "y0", "x1", "y1", "cw", "ch", "cb0"]}
    steps_all = [steps_by_tc[int(t) * nc + int(c)] for t, c in zip(tc["tile"], tc["comp"])]
    return Geometry(tc=tc, res=res, band=band, prc=prc, cb=cbd, out_size=out_size, steps=steps_all)
