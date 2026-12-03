"""What OpenJPEG 2.5.4 allocates to decode a file, estimated from its headers, for the memory limit (__init__).

The estimate (estimate()) is the sum of seven parts, each from OpenJPEG's own allocation sites, with the struct sizes
of the 2.5.4 build (tools/openjpeg/opj_sizes.c prints them from its headers; tools/build_native.sh fails when they
differ from SIZES below). It is the same estimate as exact-gpu-jpeg2000's ("ej2k size-guard estimate v2"), with two
differences: the wavelet row size is this build's (32 bytes on arm64, without SSE2), and the output counts every
component (see output).
  image    the image buffers SIZ states: per component ceil-divided width x height x 4
  palette  a JP2 palette OpenJPEG applies (pclr with cmap): one int32 plane of the largest component per channel
  params   per tile (and the default): opj_tcp_t, its opj_tccp_t per component, the MCT/MCC records and, with MCT,
           MCC or MCO markers, their copies; per tile the index record and 100 marker records
  tile     the code-block, precinct and tag tree records of the largest tile, at the worst coding style of any COD or
           COC (main header and every tile-part header); with more than one tile, the tile buffer
  wavelet  one row buffer per wavelet job (one per thread) and the main one, of the largest tile side
  input    our copy of the file for OpenJPEG's stream, OpenJPEG's copy of the tile data, its 1 MiB stream buffer
  output   our copies of the components in their output types (int32 with a palette): all of them, since on macOS
           the OpenJPEG buffers freed after each copy stay in the footprint (exact-gpu-jpeg2000 counts the largest)
The codestream is found and stepped through as OpenJPEG does: the JP2 boxes as opj_jp2_read_header_procedure walks
them, the codestream right after the jp2c box header whatever its length, and in the main header an unknown marker
skipped two bytes at a time until a known one (opj_j2k_read_unk: words below FF00 are skipped; another unknown FFxx
is allowed only after SIZ, its handler's states being main and tile-part header); the first known marker after SOC
must be SIZ.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

# struct sizes and constants of OpenJPEG 2.5.4 on this build (checked by tools/build_native.sh)
SIZES = {
    "opj_tcp_t": 5696, "opj_tccp_t": 1080, "opj_tile_index_t": 56, "opj_marker_info_t": 24,
    "opj_mct_data_t": 32, "opj_simple_mcc_decorrelation_data_t": 32,
    "opj_tcd_cblk_dec_t": 88, "opj_tcd_seg_t": 24, "opj_tgt_node_t": 24, "opj_tcd_precinct_t": 56,
    "opj_tgt_tree_t": 32, "opj_tcd_tilecomp_t": 112, "opj_tcd_resolution_t": 192,
    "dwt_row_bytes": 32,             # dwt.c: PARALLEL_COLS_53 * 4 (5/3) and sizeof(opj_v8_t) (9/7), arm64 (no SSE2)
}
_S = SIZES
HEAP = 16                            # per allocation (the allocator's rounding)
NB_SEGS = 10                         # OPJ_J2K_DEFAULT_NB_SEGS
PER_CBLK = _S["opj_tcd_cblk_dec_t"] + NB_SEGS * _S["opj_tcd_seg_t"] + HEAP + 2 * -(-NB_SEGS * _S["opj_tgt_node_t"] // 3)
PER_PREC = _S["opj_tcd_precinct_t"] + 2 * (_S["opj_tgt_tree_t"] + 2 * HEAP + 28 * _S["opj_tgt_node_t"])
DEFAULT_RECORDS = 10 * _S["opj_mct_data_t"] + 10 * _S["opj_simple_mcc_decorrelation_data_t"]
PER_TILE_INDEX = _S["opj_tile_index_t"] + 100 * _S["opj_marker_info_t"]
STREAM_BUFFER = 1 << 20
KNOWN = frozenset((0xFF50, 0xFF51, 0xFF52, 0xFF53, 0xFF55, 0xFF57, 0xFF58, 0xFF59, 0xFF5C, 0xFF5D, 0xFF5E, 0xFF5F,
                   0xFF60, 0xFF61, 0xFF63, 0xFF64, 0xFF74, 0xFF75, 0xFF77, 0xFF78, 0xFF90, 0xFF91))
SOT, SOD, SIZ, COD, COC = 0xFF90, 0xFF93, 0xFF51, 0xFF52, 0xFF53
MCT_MARKERS = (0xFF74, 0xFF75, 0xFF77)
MAX_TILE_PARTS = 1 << 17
PARTS = ("image", "palette", "params", "tile", "wavelet", "input", "output")


@dataclass
class Estimate:
    need: int                        # bytes, the sum of parts
    parts: dict                      # each part's bytes
    wide: bool                       # a palette with a signed or direct-use channel: every component as int32

    def describe(self):
        return ", ".join(f"{k} {v / 2**30:.2f} GiB" for k, v in self.parts.items() if v)


class _Style:
    """The worst coding style over every COD and COC: most resolutions, smallest code-blocks and precincts."""

    def __init__(self):
        self.seen = False
        self.nl = 0
        self.cbw = self.cbh = 99
        self.ppx = [15] * 33
        self.ppy = [15] * 33

    def take(self, b, p, end, coc, csiz):
        """The COD (coc False) or COC segment at p (its marker), ending at end."""
        q = p + 4 + ((1 if csiz < 257 else 2) if coc else 0)
        if q + 1 > end:
            return
        scod = b[q]
        sp = q + (1 if coc else 5)            # COC: Scoc then SPcoc; COD: Scod, SGcod (4 bytes), then SPcod
        if sp + 4 > end:
            return
        nl = min(b[sp], 32)
        self.seen = True
        self.nl = max(self.nl, nl)
        self.cbw = min(self.cbw, (b[sp + 1] & 0x0F) + 2)
        self.cbh = min(self.cbh, (b[sp + 2] & 0x0F) + 2)
        if scod & 1:
            for r in range(nl + 1):
                if sp + 5 + r >= end:
                    break
                v = b[sp + 5 + r]
                self.ppx[r] = min(self.ppx[r], v & 0x0F)
                self.ppy[r] = min(self.ppy[r], v >> 4)


def _codestream_at(data):
    """(offset of the codestream, palette or None) as OpenJPEG finds them, or None when it fails before."""
    if data[:12] == b"\x00\x00\x00\x0cjP  \r\n\x87\n":
        from . import _codestream as csp
        return csp.jp2_for_guard(data)
    return 0, None


def _walk(b, o):
    """Step through the main header and every tile-part header from SOC at o. Returns (SIZ offset, style, M) or
    None when OpenJPEG refuses the main header before SIZ. M is the sum of the MCT, MCC and MCO segment lengths."""
    n = len(b)
    if b[o:o + 2] != b"\xff\x4f":
        return None
    u16 = lambda q: (b[q] << 8) | b[q + 1]      # noqa: E731
    p = o + 2
    siz = None
    st = _Style()
    m_bytes = 0
    csiz = 0
    skipping = False                           # inside opj_j2k_read_unk: a word below FF00 is skipped
    while p + 2 <= n:
        m = u16(p)
        if m not in KNOWN and (skipping or m >= 0xFF00):
            if m >= 0xFF00 and skipping and siz is None:
                return None                    # an unknown FFxx where SIZ is expected: not compliant, OpenJPEG fails
            skipping = True                    # an unknown marker: two bytes at a time until a known marker
            p += 2
            continue
        skipping = False
        if m < 0xFF00:
            break                              # OpenJPEG refuses here; what was read stands
        if siz is None and m != SIZ:
            return None                        # the first known marker after SOC must be SIZ
        if m == SOT:
            break
        if p + 4 > n:
            break
        seg = u16(p + 2)
        end = min(p + 2 + seg, n)
        if m == SIZ:
            siz = p
            if p + 40 <= n:
                csiz = u16(p + 38)          # SIZ at p: Lsiz p+2, Rsiz p+4, Xsiz p+6 ... Csiz p+38, components p+40
        elif m in (COD, COC):
            st.take(b, p, end, m == COC, csiz)
        elif m in MCT_MARKERS:
            m_bytes += seg
        p += 2 + seg
    if siz is None:
        return None
    # tile-part headers: COD and COC there count too
    parts = 0
    while p + 12 <= n and u16(p) == SOT and parts < MAX_TILE_PARTS:
        psot = struct.unpack_from(">I", b, p + 6)[0]
        q = p + 12
        lim = n if psot < 14 else min(p + psot, n)
        while q + 4 <= lim:
            m = u16(q)
            if m in (SOD, SOT) or m < 0xFF00:
                break
            if m not in KNOWN:
                q += 2
                continue
            seg = u16(q + 2)
            if m in (COD, COC):
                st.take(b, q, min(q + 2 + seg, lim), m == COC, csiz)
            q += 2 + seg
        parts += 1
        if psot < 14 or p + psot + 2 > n:
            break
        p += psot
    return siz, st, m_bytes


def _records(tw, th, st):
    """Code-block, precinct and tag tree records of one tile-component (tcd.c opj_tcd_init_tile)."""
    nl = st.nl
    rec = _S["opj_tcd_tilecomp_t"] + (nl + 1) * _S["opj_tcd_resolution_t"]
    for r in range(nl + 1):
        k = nl - r
        rw, rh = -(-tw // (1 << k)) + 1, -(-th // (1 << k)) + 1
        px, py = st.ppx[r], st.ppy[r]
        nprec = (-(-rw // (1 << px)) + 1) * (-(-rh // (1 << py)) + 1)
        if r == 0:
            bands, bw, bh = 1, rw, rh
            ex, ey = min(st.cbw, px), min(st.cbh, py)
        else:
            bands = 3
            bw, bh = -(-tw // (1 << (k + 1))) + 1, -(-th // (1 << (k + 1))) + 1
            ex = min(st.cbw, px - 1) if px > 0 else st.cbw
            ey = min(st.cbh, py - 1) if py > 0 else st.cbh
        ncb = (-(-bw // (1 << ex)) + 1) * (-(-bh // (1 << ey)) + 1)
        rec += bands * (ncb * PER_CBLK + nprec * PER_PREC)
    return rec


def estimate(data, dtype="narrow", threads=1, out=True):
    """The Estimate for decoding data with OpenJPEG on `threads` threads, or None when the headers cannot be read
    here (OpenJPEG then decides). out=False leaves our output copy out."""
    from ._decode import comp_dtypes
    try:
        at = _codestream_at(data)
        if at is None:
            return None
        o, pal = at
        w = _walk(data, o)
        if w is None:
            return None
        p, st, m_bytes = w
        if p + 40 > len(data):
            return None
        x1, y1, x0, y0, xt, yt, xto, yto = struct.unpack_from(">8I", data, p + 6)
        c = struct.unpack_from(">H", data, p + 38)[0]
        if p + 40 + 3 * c > len(data) or c == 0 or x1 <= x0 or y1 <= y0:
            return None
        W, H = x1 - x0, y1 - y0
        t = 0
        if xt and yt and xto < x1 and yto < y1:
            t = -(-(x1 - xto) // xt) * -(-(y1 - yto) // yt)
            if t > 65535:
                t = 0
        tp = max(t, 1)
        sizes, precs, sgnds, tiles = [], [], [], []
        tile_w, tile_h = min(xt or W, W), min(yt or H, H)
        for i in range(c):
            ss, dx, dy = data[p + 40 + 3 * i], data[p + 41 + 3 * i], data[p + 42 + 3 * i]
            if dx == 0 or dy == 0:
                return None
            wc = -(-x1 // dx) - -(-x0 // dx)
            hc = -(-y1 // dy) - -(-y0 // dy)
            sizes.append(wc * hc)
            precs.append((ss & 0x7F) + 1)
            sgnds.append(ss >> 7)
            tiles.append((min(wc, -(-tile_w // dx) + 1), min(hc, -(-tile_h // dy) + 1)))
        big = max(sizes)
        parts = dict.fromkeys(PARTS, 0)
        parts["image"] = 4 * sum(sizes)
        wide = False
        planes = 0
        if pal is not None:
            planes = len(pal.prec)
            wide = any(pal.sgnd[i] or pal.mtyp[i] == 0 for i in range(len(pal.prec)))
        if data[:12] == b"\x00\x00\x00\x0cjP  \r\n\x87\n":
            from . import _codestream as csp
            if not csp.jp2_canonical(data):
                # a layout outside the canonical one: the largest palette anywhere before the codestream, and int32
                # output if any palette there could leave its narrow type, whatever OpenJPEG would make of the boxes
                any_npc, any_wide = csp.jp2_palette_anywhere(data, o)
                planes = max(planes, any_npc)
                wide = wide or any_wide
        parts["palette"] = planes * big * 4
        mct = c * c * 4 + 17 * m_bytes + 1024 if m_bytes else 0
        parts["params"] = (tp + 1) * (_S["opj_tcp_t"] + c * _S["opj_tccp_t"] + DEFAULT_RECORDS + mct) + tp * PER_TILE_INDEX
        if st.seen:
            cache = {}
            for tw_th in tiles:
                if tw_th not in cache:
                    cache[tw_th] = _records(*tw_th, st)
                parts["tile"] += cache[tw_th]
        if tp > 1:
            parts["tile"] += sum(4 * a * b for a, b in tiles)
        parts["wavelet"] = max(max(a, b) for a, b in tiles) * _S["dwt_row_bytes"] * (max(int(threads), 1) + 1)
        parts["input"] = 2 * len(data) + STREAM_BUFFER
        if out:
            # every output component, not only the largest: _openjpeg.decode frees each OpenJPEG buffer after its
            # copy, but on macOS freed large blocks stay in the process's footprint (bench/guard_peak.py measured an
            # RGB decode at the image plus all three copies)
            dts = comp_dtypes(precs, sgnds, "int32" if wide else dtype)
            parts["output"] = max(planes * big * 4, sum(n * dt.itemsize for n, dt in zip(sizes, dts)))
        return Estimate(sum(parts.values()), parts, wide)
    except (IndexError, struct.error, ValueError):
        return None
