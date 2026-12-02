"""Packet order within a tile, as OpenJPEG 2.5.4's packet iterator (pi.c) produces it when decoding.

Only the case without POC markers (one progression for the whole tile, opj_pi_update_decode_not_poc):
POC is declined by the caller. The five iterators are ported from pi.c (opj_pi_next_lrcp, _rlcp, _rpcl,
_pcrl, _cprl) including their "include" bookkeeping, so that a packet the position scan meets twice is
emitted once, at its first visit, exactly as OpenJPEG does.

Returns an int64 array of shape (n, 4): component, resolution, precinct, layer, in decoding order.

Ported from OpenJPEG 2.5.4 (pi.c), BSD 2-clause: see licenses/OpenJPEG-LICENSE.txt and
licenses/OpenJPEG-file-notices.txt.
"""
from __future__ import annotations

import numpy as np

from ._codestream import Unsupported


def _ceildiv(a, b):
    return -(-a // b)


def _mindxdy(dxs, dys, numres, precincts, comps):
    """The smallest precinct step on the reference grid over the given components (pi.c's dx / dy), or 0."""
    dx = dy = 0
    for c in comps:
        for r in range(numres[c]):
            pdx, pdy = precincts[c][r]
            e = pdx + numres[c] - 1 - r
            if e < 32 and dxs[c] <= 0xFFFFFFFF // (1 << e):
                v = dxs[c] * (1 << e)
                dx = v if not dx else min(dx, v)
            e = pdy + numres[c] - 1 - r
            if e < 32 and dys[c] <= 0xFFFFFFFF // (1 << e):
                v = dys[c] * (1 << e)
                dy = v if not dy else min(dy, v)
    return dx, dy


def _scan_count(lo, hi, step):
    """Values packet_order's scan() yields from lo up to hi in steps aligned to step: lo, then each multiple of step
    below hi."""
    return 0 if hi <= lo else 1 + (hi - 1) // step - lo // step


def walk_visits(cs, memo=None) -> int:
    """How many times packet_order would call visit() for the tiles in a position-driven progression (RPCL, PCRL,
    CPRL), from the header's scalars only: positions on the grid times components times resolutions, exactly as the
    loops below run them. The walk is Python, so the caller declines a file above a limit before building anything.
    memo caches the per-coding step sizes (tiles usually share one coding)."""
    memo = {} if memo is None else memo
    nc = cs.ncomp
    dxs, dys = list(cs.dx), list(cs.dy)
    total = 0
    for t, tcod in cs.tiles.items():
        prog = tcod.progression
        if prog not in (2, 3, 4) or tcod.poc:
            continue
        p, q = t % cs.ntiles_x, t // cs.ntiles_x
        tx0 = max(cs.tx0 + p * cs.tw_size, cs.x0)
        ty0 = max(cs.ty0 + q * cs.th_size, cs.y0)
        tx1 = min(cs.tx0 + (p + 1) * cs.tw_size, cs.xsiz)
        ty1 = min(cs.ty0 + (q + 1) * cs.th_size, cs.ysiz)
        numres = [tcod.comps[c].numres for c in range(nc)]
        precincts = [[tuple(tcod.comps[c].precincts[r]) if r < len(tcod.comps[c].precincts) else (15, 15)
                      for r in range(numres[c])] for c in range(nc)]
        key = (prog, tuple(numres), tuple(map(tuple, precincts)))
        if key not in memo:
            if prog in (2, 3):
                memo[key] = [_mindxdy(dxs, dys, numres, precincts, range(nc))]
            else:
                memo[key] = [_mindxdy(dxs, dys, numres, precincts, [c]) for c in range(nc)]
        steps = memo[key]
        max_res = max(numres)

        def positions(dx, dy):
            return _scan_count(tx0, tx1, dx) * _scan_count(ty0, ty1, dy) if dx and dy else 0
        if prog == 2:                                  # r, then positions, then every component
            total += max_res * positions(*steps[0]) * nc
        elif prog == 3:                                # positions, then components and their resolutions
            total += positions(*steps[0]) * sum(min(max_res, n) for n in numres)
        else:                                          # per component: positions, then its resolutions
            for c in range(nc):
                if not (steps[c][0] and steps[c][1]):
                    break                              # (packet_order stops here too)
                total += positions(*steps[c]) * min(max_res, numres[c])
    return total


def packet_order(cs, geom, tile: int) -> np.ndarray:
    tcod = cs.tiles[tile]
    if tcod.poc:
        raise Unsupported("POC (progression order change) marker")
    ntx = cs.ntiles_x
    p, q = tile % ntx, tile // ntx
    tx0 = max(cs.tx0 + p * cs.tw_size, cs.x0)
    ty0 = max(cs.ty0 + q * cs.th_size, cs.y0)
    tx1 = min(cs.tx0 + (p + 1) * cs.tw_size, cs.xsiz)
    ty1 = min(cs.ty0 + (q + 1) * cs.th_size, cs.ysiz)
    nc = cs.ncomp
    layers = tcod.layers
    numres = [tcod.comps[c].numres for c in range(nc)]
    max_res = max(numres)
    # pw, ph per (comp, res) from the geometry (rows of geom.res for this tile, in comp-major order)
    tc_idx = geom.tile_tcs[tile] if hasattr(geom, "tile_tcs") else np.nonzero(geom.tc["tile"] == tile)[0]
    pwph = {}
    for c, tci in enumerate(tc_idx):
        rows = geom.tc_res[tci] if hasattr(geom, "tc_res") else np.nonzero(geom.res["tc"] == tci)[0]
        for r, ri in enumerate(rows):
            pwph[(c, r)] = (int(geom.res["pw"][ri]), int(geom.res["ph"][ri]))
    max_prec = max(pw * ph for pw, ph in pwph.values())
    step_p = 1
    step_c = max_prec * step_p
    step_r = nc * step_c
    step_l = max_res * step_r
    prog = tcod.progression
    out = []

    if prog in (0, 1):          # LRCP, RLCP: plain nested loops (each index is visited once)
        if prog == 0:
            for l in range(layers):
                for r in range(max_res):
                    for c in range(nc):
                        if r >= numres[c]:
                            continue
                        pw, ph = pwph[(c, r)]
                        for k in range(pw * ph):
                            out.append((c, r, k, l))
        else:
            for r in range(max_res):
                for l in range(layers):
                    for c in range(nc):
                        if r >= numres[c]:
                            continue
                        pw, ph = pwph[(c, r)]
                        for k in range(pw * ph):
                            out.append((c, r, k, l))
        return np.array(out, dtype=np.int64).reshape(-1, 4)

    include = set()
    dxs = [cs.dx[c] for c in range(nc)]
    dys = [cs.dy[c] for c in range(nc)]

    def mindxdy(comps):
        dx = dy = 0
        for c in comps:
            for r in range(numres[c]):
                pdx, pdy = tcod.comps[c].precincts[r]
                e = pdx + numres[c] - 1 - r
                if e < 32 and dxs[c] <= 0xFFFFFFFF // (1 << e):
                    v = dxs[c] * (1 << e)
                    dx = v if not dx else min(dx, v)
                e = pdy + numres[c] - 1 - r
                if e < 32 and dys[c] <= 0xFFFFFFFF // (1 << e):
                    v = dys[c] * (1 << e)
                    dy = v if not dy else min(dy, v)
        return dx, dy

    def visit(c, r, x, y):
        """The body shared by RPCL, PCRL and CPRL: returns the precinct index or None."""
        pdx, pdy = tcod.comps[c].precincts[r]
        levelno = numres[c] - 1 - r
        cdx, cdy = dxs[c], dys[c]
        trx0 = _ceildiv(tx0, cdx << levelno)
        try0 = _ceildiv(ty0, cdy << levelno)
        trx1 = _ceildiv(tx1, cdx << levelno)
        try1 = _ceildiv(ty1, cdy << levelno)
        rpx, rpy = pdx + levelno, pdy + levelno
        # (OpenJPEG's overflow guards on the shifts: values here are far below 2^32; checked by the caller)
        if not (y % (cdy << rpy) == 0 or (y == ty0 and ((try0 << levelno) % (1 << rpy)))):
            return None
        if not (x % (cdx << rpx) == 0 or (x == tx0 and ((trx0 << levelno) % (1 << rpx)))):
            return None
        pw, ph = pwph[(c, r)]
        if pw == 0 or ph == 0:
            return None
        if trx0 == trx1 or try0 == try1:
            return None
        prci = (_ceildiv(x, cdx << levelno) >> pdx) - (trx0 >> pdx)
        prcj = (_ceildiv(y, cdy << levelno) >> pdy) - (try0 >> pdy)
        return prci + prcj * pw

    def emit(c, r, k):
        for l in range(layers):
            idx = l * step_l + r * step_r + c * step_c + k * step_p
            if idx not in include:
                include.add(idx)
                out.append((c, r, k, l))

    def scan(dx, dy):
        y = ty0
        while y < ty1:
            x = tx0
            while x < tx1:
                yield x, y
                x += dx - (x % dx)
            y += dy - (y % dy)

    for c in range(nc):
        for r in range(numres[c]):
            pdx, pdy = tcod.comps[c].precincts[r]
            if (cs.dx[c] << (pdx + numres[c] - 1 - r)) >= (1 << 32) or (cs.dy[c] << (pdy + numres[c] - 1 - r)) >= (1 << 32):
                raise Unsupported("precinct size overflows 32 bits on the reference grid")
    if prog == 2:               # RPCL
        dx, dy = mindxdy(range(nc))
        if dx == 0 or dy == 0:
            return np.zeros((0, 4), np.int64)
        for r in range(max_res):
            for x, y in scan(dx, dy):
                for c in range(nc):
                    if r >= numres[c]:
                        continue
                    k = visit(c, r, x, y)
                    if k is not None:
                        emit(c, r, k)
    elif prog == 3:             # PCRL
        dx, dy = mindxdy(range(nc))
        if dx == 0 or dy == 0:
            return np.zeros((0, 4), np.int64)
        for x, y in scan(dx, dy):
            for c in range(nc):
                for r in range(min(max_res, numres[c])):
                    k = visit(c, r, x, y)
                    if k is not None:
                        emit(c, r, k)
    elif prog == 4:             # CPRL
        for c in range(nc):
            dx, dy = mindxdy([c])
            if dx == 0 or dy == 0:
                # OpenJPEG returns "no more packets" here, ending the whole iteration
                break
            for x, y in scan(dx, dy):
                for r in range(min(max_res, numres[c])):
                    k = visit(c, r, x, y)
                    if k is not None:
                        emit(c, r, k)
    else:
        raise Unsupported(f"progression order {prog}")
    return np.array(out, dtype=np.int64).reshape(-1, 4)

