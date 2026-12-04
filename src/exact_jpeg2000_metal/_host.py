"""The host side of a decode: parse one file, check what the GPU path reproduces, build its tables, and run
Tier-2 and the gather on the CPU (the native helper). No GPU work here.

Taken from exact-gpu-jpeg2000's _decoder.py (support_check, the layout tables and their cache, prepare, the size
limits, and the native Tier-2 part of the decode) without its CuPy parts. Its rules follow OpenJPEG 2.5.4 (tcd.c,
t2.c, j2k.c), BSD 2-clause: see licenses/OpenJPEG-LICENSE.txt and licenses/OpenJPEG-file-notices.txt.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

from . import _codestream as csp
from . import _env, _geometry, _native, _packets
from ._codestream import CodestreamError, Unsupported


ERR_NAMES = {
    0: "SOP marker missing where the COD says there is one (OpenJPEG warns)",
    1: "EPH marker missing (OpenJPEG fails)",
    2: "packet header reads past the tile data",
    3: "code-block segment runs past the tile data (OpenJPEG fails in its default strict mode)",
    4: "code-block length field over 32 bits (OpenJPEG fails)",
    5: "more coding segments in a code-block than this version handles",
    6: "more data chunks than allocated",
    7: "zero-bitplane count beyond the band's bit depth",
    8: "ROI shift plus bit-planes of 31 or more (OpenJPEG fails the tile)",
    9: "packet data ends before the tile data ends (unused bytes; not an error)",
    10: "empty packet header with data (OpenJPEG fails)",
    11: "PTERM check failure (OpenJPEG warns)",
    12: "tag tree deeper than 31 levels",
    13: "a value outside the int32 range where OpenJPEG's own builds or platforms differ (a 5/3 lifting sum, or "
        "a 9/7 sample of exactly 2^31)",
}
# Metal only: a 9/7 or ICT float value (the dequantised coefficients included) not zero and below 2^-90
ERR_NAMES[14] = ("a 9/7 or ICT value below 2^-90 in magnitude (Apple GPUs flush denormal results to zero; OpenJPEG "
                 "on the CPU keeps them)")
NONFATAL = 1 << 9


def support_check(jp, cs):
    """Everything the GPU path does not reproduce: raise Unsupported with the reason."""
    if jp is not None:
        if jp.pclr or jp.cmap:
            raise Unsupported("JP2 palette (pclr/cmap): OpenJPEG expands it")
        if jp.cdef is not None:
            raise Unsupported("JP2 channel definition (cdef)")
        if jp.ihdr is not None:
            h, w, nc = jp.ihdr[:3]
            if (w, h, nc) != (cs.xsiz - cs.x0, cs.ysiz - cs.y0, cs.ncomp):
                raise Unsupported("JP2 header and codestream disagree on the size")
    if cs.has_ppm:
        raise Unsupported("packed packet headers (PPM)")
    if cs.rsiz & 0x4000 or cs.rsiz & 0x8000:
        raise Unsupported("Part 2 / Part 15 capabilities in Rsiz")
    if any(p > 31 for p in cs.prec):
        raise Unsupported("component precision over 31 bits")
    if not cs.has_eoc:
        raise Unsupported("no EOC marker (truncated file?)")
    ntiles = cs.ntiles_x * cs.ntiles_y
    if len(cs.tiles) != ntiles:
        raise Unsupported(f"{ntiles - len(cs.tiles)} tiles without data")
    parts = {}
    for tp in cs.parts:
        parts.setdefault(tp.tile, []).append(tp)
        if tp.ppt:
            raise Unsupported("packed packet headers (PPT)")
    for t, tc in cs.tiles.items():
        tpl = parts[t]
        if any(tp.num_parts not in (0, len(tpl)) for tp in tpl):
            raise Unsupported("tile-part count differs from TNsot")
        if tc.poc:
            raise Unsupported("progression order change (POC)")
        for c, st in enumerate(tc.comps):
            if st.cblk_style & 0xC0:
                raise Unsupported("HTJ2K code-blocks")
            q = tc.quants[c]
            if q.style != 1 and len(q.steps) < 3 * (st.numres - 1) + 1:
                raise Unsupported("fewer quantization exponents than bands")
            if st.numres > 33:
                raise Unsupported("more than 32 decomposition levels")
        if tc.mct:
            if cs.ncomp < 3:
                raise Unsupported("MCT with fewer than 3 components (OpenJPEG warns)")
            if len({(cs.dx[i], cs.dy[i]) for i in range(3)}) != 1:
                raise Unsupported("MCT on components of different sizes (OpenJPEG warns and skips it)")
            if len({tc.comps[i].transform for i in range(3)}) != 1:
                raise Unsupported("MCT over components with different wavelets")
            if len({tc.comps[i].numres for i in range(3)}) != 1:
                raise Unsupported("MCT over components with different resolution counts (OpenJPEG fails the tile)")
    # last, so every reason above stays first: the GPU path takes only a canonical JP2 box layout (_codestream.
    # jp2_canonical); nothing is decoded before this point
    if jp is not None and not jp.canonical:
        raise Unsupported("JP2 box layout not canonical (OpenJPEG decodes it)")
    # last too, after every reason above (so a file declined for another reason keeps it, as exact-gpu-jpeg2000 gives
    # it), and still before any table is built: the GPU path's tables cost about 100 KB per component and 10 KB per
    # tile-component (audit 9: 16,384 components took 1.7 GiB and 15 s); real files have at most 257 components and
    # 5,772 tile-components
    if cs.ncomp > 512 or cs.ncomp * cs.ntiles_x * cs.ntiles_y > 16384:
        raise Unsupported("more than 512 components or 16,384 tile-components")


def _tgt_nodes(cw, ch):
    n = np.zeros_like(cw)
    w, h = cw.copy(), ch.copy()
    live = (w * h) > 0
    while live.any():
        n += np.where(live, w * h, 0)
        live = live & ((w * h) > 1)
        w, h = (w + 1) // 2, (h + 1) // 2
    return n


@dataclass
class Prep:
    """Everything the GPU pipeline needs for one image: host tables only."""
    n_images: int
    tile_off: np.ndarray          # int64, into host_tiledata
    tile_len: np.ndarray
    tile_pk0: np.ndarray
    tile_npk: np.ndarray
    tile_tc0: np.ndarray
    tile_sop: np.ndarray
    tile_eph: np.ndarray
    tile_mct: np.ndarray
    pk: np.ndarray                # (n, 4) int32: component (within the tile), resolution, precinct, layer
    host_tiledata: np.ndarray     # uint8
    g: object                     # Geometry (tc, res, band, prc, cb dicts) with indices global to this Prep
    tc_res0: np.ndarray
    prc_node0: np.ndarray
    nnodes: int
    halfstep: np.ndarray          # float32 per code-block
    comp: dict                    # per (global) component: x0, y0, w, h, dc, vmin, vmax, prec, sgnd, dx, dy, image
    max_layers: int
    maxmb: int
    samples: int
    image_ncomp: list             # components per image (to split the outputs)
    image_box: list               # (x0, y0, x1, y1) per image
    has_tlm: bool = False         # a TLM marker: decode() checks _alloc.openjpeg_overflow before the GPU decodes


_layout_cache = {}
_layout_lock = threading.Lock()
LAYOUT_CACHE_SIZE = 64
LAYOUT_CACHE_MB = _env.num("EJ2K_LAYOUT_CACHE_MB", 512, int, 0)    # host tables (memory is shared with the GPU)


def _layout_bytes(lay):
    """Bytes a cached layout holds in its arrays (a declined layout, cached as its exception, holds none)."""
    if not isinstance(lay, dict):
        return 0
    n = 0
    seen = set()

    def add(v):
        nonlocal n
        if id(v) in seen:
            return
        seen.add(id(v))
        if hasattr(v, "nbytes"):
            n += int(v.nbytes)
        elif isinstance(v, (list, tuple)):
            for x in v:
                add(x)
        elif isinstance(v, dict):
            for x in list(v.values()):
                add(x)
    for v in list(lay.values()):
        add(v)
    g = lay.get("g")
    if g is not None:
        for part in ("tc", "res", "band", "prc", "cb"):
            add(getattr(g, part, None))
        add(g.__dict__.get("_hostcache"))
    return n


def clear_caches():
    with _layout_lock:
        _layout_cache.clear()


def _layout_key(cs):
    """Everything the geometry, packet order, step sizes and component tables depend on; not the coded data."""
    siz = (cs.xsiz, cs.ysiz, cs.x0, cs.y0, cs.tw_size, cs.th_size, cs.tx0, cs.ty0, cs.ncomp, tuple(cs.prec),
           tuple(cs.sgnd), tuple(cs.dx), tuple(cs.dy))
    tiles = []
    for t in range(cs.ntiles_x * cs.ntiles_y):
        tc = cs.tiles[t]
        tiles.append((tc.progression, tc.layers, tc.mct, tc.sop, tc.eph, tuple(tc.roishift), tuple(tc.poc),
                      tuple((st.numres, st.cblkw_exp, st.cblkh_exp, st.cblk_style, st.transform, tuple(st.precincts))
                            for st in tc.comps),
                      tuple((q.style, q.guard_bits, tuple(q.steps)) for q in tc.quants)))
    return siz, tuple(tiles)


def _layout(cs):
    """(geometry, packet orders, ...) for this layout, built once and kept for later files with the same layout
    (a batch of images of one size and one coding setting builds it once). The arrays are never modified."""
    key = _layout_key(cs)
    with _layout_lock:
        hit = _layout_cache.get(key)
        if hit is not None:
            _layout_cache[key] = _layout_cache.pop(key)          # most recently used last
            return hit
    lay = _build_layout(cs)
    with _layout_lock:
        _layout_cache[key] = lay
        while len(_layout_cache) > LAYOUT_CACHE_SIZE:
            _layout_cache.pop(next(iter(_layout_cache)))
        while len(_layout_cache) > 1 and sum(_layout_bytes(v) for v in _layout_cache.values()) > LAYOUT_CACHE_MB << 20:
            _layout_cache.pop(next(iter(_layout_cache)))     # least recently used first, never the new one
    return lay


def prepare(data: bytes) -> Prep:
    """Parse one file and build its tables (host only). Raises Unsupported / CodestreamError to decline."""
    data = bytes(data)
    jp, cs = csp.parse(data)
    support_check(jp, cs)
    lay = _layout(cs)
    if isinstance(lay, Exception):              # a new object each time: raising the cached one again would grow its
        raise type(lay)(*lay.args)              # traceback, which holds every declined file's frames and bytes
    g = lay["g"]
    ntiles = cs.ntiles_x * cs.ntiles_y
    parts = {}
    for tp in cs.parts:
        parts.setdefault(tp.tile, []).append(tp)
    # tile data: a tile with one tile-part is read in place from the codestream; the parts of a tile with several
    # are joined after it (OpenJPEG concatenates a tile's parts before Tier-2)
    tile_off, tile_len, extra = [], [], []
    extra_len = 0
    cs_len = len(cs.data)
    for t in range(ntiles):
        tps = parts[t]
        if len(tps) == 1:
            tile_off.append(tps[0].data_start)
            tile_len.append(tps[0].data_end - tps[0].data_start)
        else:
            body = b"".join(bytes(cs.data[tp.data_start:tp.data_end]) for tp in tps)
            tile_off.append(cs_len + extra_len)
            tile_len.append(len(body))
            extra.append(body)
            extra_len += len(body)
    if extra:
        host_tiledata = np.concatenate([np.frombuffer(cs.data, dtype=np.uint8),
                                        np.frombuffer(b"".join(extra), dtype=np.uint8)])
    else:
        host_tiledata = np.frombuffer(cs.data, dtype=np.uint8)
    return Prep(
        n_images=1, tile_off=np.array(tile_off, np.int64), tile_len=np.array(tile_len, np.int64),
        tile_pk0=lay["tile_pk0"], tile_npk=lay["tile_npk"], tile_tc0=lay["tile_tc0"], tile_sop=lay["tile_sop"],
        tile_eph=lay["tile_eph"], tile_mct=lay["tile_mct"], pk=lay["pk"], host_tiledata=host_tiledata, g=g,
        tc_res0=lay["tc_res0"], prc_node0=lay["prc_node0"], nnodes=lay["nnodes"], halfstep=lay["halfstep"],
        comp=lay["comp"], max_layers=lay["max_layers"], maxmb=lay["maxmb"], samples=lay["samples"],
        image_ncomp=[cs.ncomp], image_box=[(cs.x0, cs.y0, cs.xsiz, cs.ysiz)], has_tlm="TLM" in cs.markers)


# Size limits, checked from the header before any table is built (_count_bound counts exactly what _geometry.build
# would make). Above them a file goes to OpenJPEG: its tables would take gigabytes of host memory and seconds of
# Python. The largest benchmark file has 1.42 million code-blocks (a Sentinel-2 true-colour image).
CODEBLOCKS_MAX = _env.num("EJ2K_CODEBLOCKS_MAX", 1 << 23, int, 1, 1 << 25)
PACKETS_MAX = _env.num("EJ2K_PACKETS_MAX", 1 << 22, int, 1, 1 << 24)
POS_PACKETS_MAX = _env.num("EJ2K_POS_PACKETS_MAX", 1 << 21, int, 1)
POS_WALK_MAX = _env.num("EJ2K_POS_WALK_MAX", 1 << 22, int, 1)   # visit() calls of the Python position walk


def _cdp2(a, n):
    return -(-a >> n)                       # ceil(a / 2^n), as opj_int_ceildivpow2


def _cb_along(cg, ge, ce, pw, b0, b1):
    """Code-blocks along one axis, summed over the pw precincts of one band, as _geometry.build makes them: precinct
    i spans [cg + i * 2^ge, + 2^ge), its part of the band [b0, b1) is cut into 2^ce cells (an empty but unaligned part
    still gets one, as in OpenJPEG). Only the two edge precincts can differ from 2^(ge - ce): O(1)."""
    if pw <= 0:
        return 0
    P, C = 1 << ge, 1 << ce

    def one(i):
        c0 = cg + i * P
        p0, p1 = max(c0, b0), min(c0 + P, b1)
        return max(_cdp2(p1, ce) - (p0 >> ce), 0)
    i0 = max(0, (b0 - cg) // P)
    i1 = min(pw - 1, -(-(b1 - cg) // P) - 1)
    if i1 < i0:
        return 0
    if i1 == i0:
        return one(i0)
    return one(i0) + one(i1) + (i1 - i0 - 1) * (P // C)


def _axis_counts(t0, t1, numres, cbexp, pexps):
    """One tile component along one axis ([t0, t1) in the component's samples): per resolution, (precincts along the
    axis, {band kind: code-blocks along the axis}); kind 0 is low-pass along this axis, 1 high-pass."""
    out = []
    for r in range(numres):
        lv = numres - 1 - r
        r0, r1 = _cdp2(t0, lv), _cdp2(t1, lv)
        pd = pexps[r]
        tl = (r0 >> pd) << pd
        pw = 0 if r0 == r1 else ((_cdp2(r1, pd) << pd) - tl) >> pd
        if r == 0:
            cg, ge = tl, pd
            kinds = {0: (r0, r1)}
        else:
            cg, ge = _cdp2(tl, 1), max(pd - 1, 0)
            kinds = {k: (_cdp2(t0 - (k << lv), lv + 1), _cdp2(t1 - (k << lv), lv + 1)) for k in (0, 1)}
        ce = min(cbexp, ge)
        out.append((pw, {k: _cb_along(cg, ge, ce, pw, b0, b1) for k, (b0, b1) in kinds.items()}))
    return out


def _count_bound(cs):
    """The code-blocks and packets of a codestream, counted from its header's scalars only (no per-precinct table),
    exactly as _geometry.build would make them: both counts are sums of products of an x part and a y part, so the
    tiles that share a component's coding are summed per tile column and per tile row. Returns (code-blocks, packets,
    packets of the tiles in a position-driven progression: RPCL, PCRL, CPRL)."""
    ntx, nty = cs.ntiles_x, cs.ntiles_y
    groups = {}
    for t, tc in cs.tiles.items():
        for c, st in enumerate(tc.comps):
            prec = tuple(tuple(st.precincts[r]) if r < len(st.precincts) else (15, 15) for r in range(st.numres))
            key = (c, st.numres, st.cblkw_exp, st.cblkh_exp, prec, tc.layers, tc.progression in (2, 3, 4))
            groups.setdefault(key, []).append(t)
    ncb = npk = npos = 0
    for (c, numres, cbw, cbh, prec, layers, pos), tiles in groups.items():
        xs, ys = {}, {}

        def ax(p):
            if p not in xs:
                lo = max(cs.tx0 + p * cs.tw_size, cs.x0)
                hi = min(cs.tx0 + (p + 1) * cs.tw_size, cs.xsiz)
                xs[p] = _axis_counts(-(-lo // cs.dx[c]), -(-hi // cs.dx[c]), numres, cbw, [e[0] for e in prec])
            return xs[p]

        def ay(q):
            if q not in ys:
                lo = max(cs.ty0 + q * cs.th_size, cs.y0)
                hi = min(cs.ty0 + (q + 1) * cs.th_size, cs.ysiz)
                ys[q] = _axis_counts(-(-lo // cs.dy[c]), -(-hi // cs.dy[c]), numres, cbh, [e[1] for e in prec])
            return ys[q]

        def tile_counts(X, Y):
            cb = prc = 0
            for r in range(numres):
                (pwx, cx), (phy, cy) = X[r], Y[r]
                prc += pwx * phy
                cb += cx[0] * cy[0] if r == 0 else cx[1] * cy[0] + cx[0] * cy[1] + cx[1] * cy[1]
            return cb, prc
        if len(tiles) == ntx * nty:                    # every tile: the sums over columns and rows multiply
            sx = [ax(p) for p in range(ntx)]
            sy = [ay(q) for q in range(nty)]
            cb = prc = 0
            for r in range(numres):
                pw = sum(X[r][0] for X in sx)
                ph = sum(Y[r][0] for Y in sy)
                prc += pw * ph
                kx = [sum(X[r][1].get(k, 0) for X in sx) for k in (0, 1)]
                ky = [sum(Y[r][1].get(k, 0) for Y in sy) for k in (0, 1)]
                cb += kx[0] * ky[0] if r == 0 else kx[1] * ky[0] + kx[0] * ky[1] + kx[1] * ky[1]
        else:
            cb = prc = 0
            for t in tiles:
                a, b = tile_counts(ax(t % ntx), ay(t // ntx))
                cb += a
                prc += b
        ncb += cb
        npk += prc * layers
        if pos:
            npos += prc * layers
    return ncb, npk, npos


def _build_layout(cs):
    try:
        return _build_layout_raise(cs)
    except (Unsupported, CodestreamError) as e:
        return e.with_traceback(None)              # cached too (without its frames): the same layout declines alike


def _build_layout_raise(cs):
    samples = sum((ceil(cs.xsiz, cs.dx[c]) - ceil(cs.x0, cs.dx[c])) * (ceil(cs.ysiz, cs.dy[c]) - ceil(cs.y0, cs.dy[c]))
                  for c in range(cs.ncomp))
    if samples > (1 << 31):
        raise Unsupported("more than 2^31 samples")
    ncb_max, npk_max, npk_pos = _count_bound(cs)
    if ncb_max > CODEBLOCKS_MAX:
        raise Unsupported(f"{ncb_max:,} code-blocks, more than {CODEBLOCKS_MAX:,}")
    if npk_max > PACKETS_MAX:
        raise Unsupported(f"{npk_max:,} packets, more than {PACKETS_MAX:,}")
    if npk_pos > POS_PACKETS_MAX:
        raise Unsupported(f"more than {POS_PACKETS_MAX:,} packets in a position-driven progression (up to "
                          f"{npk_pos:,}; its order is built in Python)")
    walk = _packets.walk_visits(cs)
    if walk > POS_WALK_MAX:
        raise Unsupported(f"a position-driven progression whose packet order takes {walk:,} steps to build (more "
                          f"than {POS_WALK_MAX:,}; it is built in Python)")
    g = _geometry.build(cs)
    if len(g.cb["tc"]) > CODEBLOCKS_MAX:                # (the count above is exact; kept as a guard)
        raise Unsupported(f"more than {CODEBLOCKS_MAX:,} code-blocks")
    if ((g.tc["x1"] - g.tc["x0"]) <= 0).any() or ((g.tc["y1"] - g.tc["y0"]) <= 0).any():
        # found by fuzzing: OpenJPEG fails to decode a tile whose component area is empty
        raise Unsupported("a tile component with no samples (OpenJPEG fails on such tiles)")
    g.tc["cidx"] = g.tc["comp"].copy()
    ntiles = cs.ntiles_x * cs.ntiles_y
    ntc = len(g.tc["tile"])
    nprc = len(g.prc["band"])
    prc_per_res = (g.res["pw"].astype(np.int64) * g.res["ph"].astype(np.int64))
    tile_of_res = g.tc["tile"][g.res["tc"]]
    layers_t = np.array([cs.tiles[t].layers for t in range(ntiles)], np.int64)
    if int((prc_per_res * layers_t[tile_of_res]).sum()) > PACKETS_MAX:
        raise Unsupported(f"more than {PACKETS_MAX:,} packets")
    max_prec_t = np.zeros(ntiles, np.int64)
    np.maximum.at(max_prec_t, tile_of_res, prc_per_res)
    max_res = max(cc.numres for tcod in cs.tiles.values() for cc in tcod.comps)
    if int(((layers_t + 1) * max_res * cs.ncomp * max_prec_t).max()) > 0xFFFFFFFF:
        raise CodestreamError("packet iterator too large (OpenJPEG fails, pi.c)")
    # rows of each tile and tile component, found once (packet_order would otherwise search per tile)
    g.tile_tcs = np.split(np.argsort(g.tc["tile"], kind="stable"),
                          np.cumsum(np.bincount(g.tc["tile"], minlength=ntiles))[:-1])
    g.tc_res = np.split(np.argsort(g.res["tc"], kind="stable"),
                        np.cumsum(np.bincount(g.res["tc"], minlength=len(g.tc["tile"])))[:-1])
    pk_list, tile_pk0, tile_npk = [], [], []
    npk = 0
    for t in range(ntiles):
        order = _packets.packet_order(cs, g, t)
        pk_list.append(order)
        tile_pk0.append(npk)
        tile_npk.append(len(order))
        npk += len(order)
    pk = np.concatenate(pk_list).astype(np.int32) if npk else np.zeros((0, 4), np.int32)
    node_n = _tgt_nodes(g.prc["cw"], g.prc["ch"])
    prc_node0 = np.concatenate([[0], np.cumsum(node_n)[:-1]]).astype(np.int64) if nprc else np.zeros(0, np.int64)
    nc = cs.ncomp
    cx0 = [ceil(cs.x0, cs.dx[c]) for c in range(nc)]
    cy0 = [ceil(cs.y0, cs.dy[c]) for c in range(nc)]
    comp = dict(
        x0=np.array(cx0, np.int64), y0=np.array(cy0, np.int64),
        w=np.array([ceil(cs.xsiz, cs.dx[c]) - cx0[c] for c in range(nc)], np.int64),
        h=np.array([ceil(cs.ysiz, cs.dy[c]) - cy0[c] for c in range(nc)], np.int64),
        dc=np.array([0 if cs.sgnd[c] else (1 << (cs.prec[c] - 1)) for c in range(nc)], np.int64),
        vmin=np.array([-(1 << (cs.prec[c] - 1)) if cs.sgnd[c] else 0 for c in range(nc)], np.int64),
        vmax=np.array([((1 << (cs.prec[c] - 1)) - 1) if cs.sgnd[c] else ((1 << cs.prec[c]) - 1) for c in range(nc)],
                      np.int64),
        prec=np.array(cs.prec, np.int64), sgnd=np.array(cs.sgnd, np.int64),
        dx=np.array(cs.dx, np.int64), dy=np.array(cs.dy, np.int64), image=np.zeros(nc, np.int64))
    return dict(
        g=g, tile_pk0=np.array(tile_pk0, np.int64), tile_npk=np.array(tile_npk, np.int64),
        tile_tc0=np.searchsorted(g.tc["tile"], np.arange(ntiles)).astype(np.int64),
        tile_sop=np.array([int(cs.tiles[t].sop) for t in range(ntiles)], np.int64),
        tile_eph=np.array([int(cs.tiles[t].eph) for t in range(ntiles)], np.int64),
        tile_mct=np.array([int(cs.tiles[t].mct) for t in range(ntiles)], np.int64),
        pk=pk, tc_res0=np.searchsorted(g.res["tc"], np.arange(ntc)).astype(np.int64), prc_node0=prc_node0,
        nnodes=int(node_n.sum()) + 1, halfstep=halfstep_cb(g, cs), comp=comp,
        max_layers=max(t.layers for t in cs.tiles.values()),
        maxmb=int(g.band["numbps"].max()) + 2 if len(g.band["numbps"]) else 2, samples=int(samples))


def ceil(a, b):
    return -(-a // b)


def _geo(g, key, make):
    """A host table (or value) derived from the geometry only, kept on the geometry object like _dev's."""
    cache = g.__dict__.setdefault("_hostcache", {})
    v = cache.get(key)
    if v is None:
        v = make()
        cache[key] = v
    return v


def halfstep_cb(g, cs):
    """Per code-block 0.5f * band->stepsize, computed as OpenJPEG does (tcd.c opj_tcd_init_tile, decoder, 9/7):
    stepsize = (float)((1.0 + mant / 2048.0) * pow(2.0, Rb - expn)) with Rb = prec (log2_gain is 0 for the 9/7
    decoder, BUG_WEIRD_TWO_INVK), then 0.5f * stepsize in float (t1.c)."""
    comp = g.tc["comp"][g.band["tc"]]
    prec = np.array(cs.prec, dtype=np.int64)[comp]
    step = ((1.0 + g.band["mant"].astype(np.float64) / 2048.0) *
            np.ldexp(1.0, (prec - g.band["expn"]).astype(np.int64))).astype(np.float32)
    half = np.float32(0.5) * step
    return half[g.cb["band"]]


class GpuDeclined(Exception):
    """Tier-2 found something the GPU path does not reproduce (error bits named in the message)."""


@dataclass
class Tier2:
    """Tier-2's result per code-block, in the geometry's code-block order (OpenJPEG's opj_tcd_init_tile order):
    numbps, segments (lengths and coding passes, segcap slots per code-block), and the gathered data: each
    code-block's segments one after another, each followed by FF FF, at cb_dst."""
    ncb: int
    segcap: int
    numbps: np.ndarray        # uint32 (ncb)
    numsegs: np.ndarray       # int32 (ncb)
    seg_len: np.ndarray       # uint32 (ncb * segcap)
    seg_passes: np.ndarray    # int32 (ncb * segcap)
    cb_bytes: np.ndarray      # int64 (ncb): gathered bytes
    cb_dst: np.ndarray        # int64 (ncb)
    passes: np.ndarray        # int64 (ncb): coding passes
    gathered: np.ndarray      # uint8 (total + 16; the last 16 are FF)
    err: int                  # the error bits (NONFATAL may be set)


def tier2(prep: Prep, out=None) -> Tier2:
    """Tier-2 and the gather on the CPU (the native helper ej2k_t2). Raises GpuDeclined when an error bit other than
    NONFATAL is set. out: an optional function n -> uint8 array of n bytes for the gathered data (a Metal buffer's
    view, so the GPU reads it in place)."""
    if _native.load() is None:
        raise GpuDeclined("the native Tier-2 helper (libej2k_t2.dylib) is not built")
    g = prep.g
    ntiles = len(prep.tile_off)
    ncb = len(g.cb["tc"])
    styles = g.tc["cblk_style"]
    if (styles & 0x05).any():                 # TERMALL or BYPASS: many segments per code-block
        segcap = 3 * prep.maxmb + 2
    else:
        segcap = 2
    if ncb * segcap >= 1 << 31:                # the segment tables are indexed in int32 (cb_seg0)
        raise Unsupported(f"{ncb:,} code-blocks x {segcap} segments: segment tables beyond 2^31 entries")
    # every chunk (one segment piece of one code-block in one packet) costs at least 3 bits of its packet header,
    # so the tile data bounds their number; more than allocated sets E_CHUNKCAP and declines the file
    chunkcap = min(ncb * (prep.max_layers + (segcap if segcap > 2 else 1)),
                   ncb + 3 * int(prep.tile_len.sum())) + 4096
    res_nb = np.where(g.res["r"] == 0, 1, 3).astype(np.int32)
    nnodes = prep.nnodes
    host_tiledata = prep.host_tiledata
    npk = len(prep.pk)
    pkflat = np.ascontiguousarray(prep.pk.reshape(-1) if npk else np.zeros(4, np.int32), dtype=np.int32)
    tables = [np.ascontiguousarray(a, dtype=dt) for a, dt in (
        (prep.tile_off, np.int64), (prep.tile_len, np.int64), (host_tiledata, np.uint8), (prep.tile_pk0, np.int32),
        (prep.tile_npk, np.int32), (pkflat, np.int32), (prep.tile_tc0, np.int32), (prep.tile_sop, np.int32),
        (prep.tile_eph, np.int32), (prep.tc_res0, np.int32), (styles, np.int32), (g.res["band0"], np.int32),
        (res_nb, np.int32), (g.band["prc0"], np.int32), (g.band["empty"], np.int32), (g.band["numbps"], np.int32),
        (g.prc["cw"], np.int32), (g.prc["ch"], np.int32), (g.prc["cb0"], np.int32), (prep.prc_node0, np.int64))]
    st = dict(
        tgt=[np.zeros(nnodes, dtype=np.int32) for _ in range(4)],
        cb_numbps=np.zeros(ncb, dtype=np.uint32), cb_numlenbits=np.zeros(ncb, dtype=np.int32),
        cb_numsegs=np.zeros(ncb, dtype=np.int32), cb_numnew=np.zeros(ncb, dtype=np.int32),
        seg_len=np.zeros(ncb * segcap, dtype=np.uint32), seg_passes=np.zeros(ncb * segcap, dtype=np.int32),
        seg_max=np.zeros(ncb * segcap, dtype=np.int32), seg_new=np.zeros(ncb * segcap, dtype=np.int32),
        seg_newlen=np.zeros(ncb * segcap, dtype=np.uint32), chunk_count=np.zeros(1, dtype=np.uint64),
        chunk_off=np.zeros(chunkcap, dtype=np.int64), chunk_len=np.zeros(chunkcap, dtype=np.uint32),
        chunk_next=np.full(chunkcap, -1, dtype=np.int64), cb_head=np.full(ncb, -1, dtype=np.int64),
        cb_tail=np.full(ncb, -1, dtype=np.int64), err=np.zeros(1, dtype=np.uint32))
    order = (tables + st["tgt"] + [segcap] + [st[k] for k in (
        "cb_numbps", "cb_numlenbits", "cb_numsegs", "cb_numnew", "seg_len", "seg_passes", "seg_max", "seg_new",
        "seg_newlen")] + [chunkcap] + [st[k] for k in (
        "chunk_count", "chunk_off", "chunk_len", "chunk_next", "cb_head", "cb_tail", "err")])
    ints = {i: (v if i != 34 else (v, 64)) for i, v in enumerate(order) if isinstance(v, int)}
    _native.t2_decode(ntiles, order, ints)
    e = int(st["err"][0])
    if e & ~NONFATAL:
        names = [ERR_NAMES[b] for b in range(32) if e & (1 << b) and b in ERR_NAMES and (1 << b) != NONFATAL]
        raise GpuDeclined("; ".join(names))
    cbb, dst, passes, total = _native.cb_sizes(ncb, segcap, st["cb_numsegs"], st["seg_len"], st["seg_passes"])
    gath = out(total + 16) if out is not None else np.empty(total + 16, np.uint8)
    gath[-16:] = 0xFF                                  # every other byte is written by the gather
    _native.gather(ncb, st["cb_head"], st["chunk_next"], st["chunk_off"], st["chunk_len"], host_tiledata,
                   st["cb_numsegs"], segcap, st["seg_len"], dst, gath)
    return Tier2(ncb=ncb, segcap=segcap, numbps=st["cb_numbps"], numsegs=st["cb_numsegs"], seg_len=st["seg_len"],
                 seg_passes=st["seg_passes"], cb_bytes=cbb, cb_dst=dst, passes=passes, gathered=gath, err=e)
