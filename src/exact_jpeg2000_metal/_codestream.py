"""JPEG 2000 file and codestream header parsing (ISO/IEC 15444-1), strict.

Parses the JP2 box structure (if any) and every marker segment of the main header and of each tile-part
header, and records where each tile-part's packet data lies. Nothing here decodes packets.

Every inconsistency raises ``Unsupported`` (decline to OpenJPEG) or ``CodestreamError``; the caller turns
both into a CPU decode with a reason. The parser never reads past the buffer.

The parsing rules are ported from OpenJPEG 2.5.4 (j2k.c, jp2.c), BSD 2-clause: see licenses/OpenJPEG-LICENSE.txt
and licenses/OpenJPEG-file-notices.txt.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field


class Unsupported(Exception):
    """A valid file the GPU path does not reproduce: decline to OpenJPEG with this reason."""


class CodestreamError(Exception):
    """A malformed file: decline to OpenJPEG, which decides whether it decodes it."""


SOC, SOT, SOD, EOC, SIZ = 0xFF4F, 0xFF90, 0xFF93, 0xFFD9, 0xFF51
COD, COC, RGN, QCD, QCC, POC = 0xFF52, 0xFF53, 0xFF5E, 0xFF5C, 0xFF5D, 0xFF5F
TLM, PLM, PLT, PPM, PPT, CRG, COM = 0xFF55, 0xFF57, 0xFF58, 0xFF60, 0xFF61, 0xFF63, 0xFF64
CAP, CPF, SOP, EPH = 0xFF50, 0xFF59, 0xFF91, 0xFF92
MARKER_NAMES = {SOC: "SOC", SOT: "SOT", SOD: "SOD", EOC: "EOC", SIZ: "SIZ", COD: "COD", COC: "COC", RGN: "RGN",
                QCD: "QCD", QCC: "QCC", POC: "POC", TLM: "TLM", PLM: "PLM", PLT: "PLT", PPM: "PPM", PPT: "PPT",
                CRG: "CRG", COM: "COM", CAP: "CAP", CPF: "CPF", SOP: "SOP", EPH: "EPH"}

# code-block style bits
CBLK_BYPASS, CBLK_RESET, CBLK_TERMALL, CBLK_VSC, CBLK_PTERM, CBLK_SEGSYM, CBLK_HT, CBLK_HTMIX = 1, 2, 4, 8, 16, 32, 64, 128


@dataclass
class CodingStyle:        # COD/COC for one component
    precincts_defined: bool = False
    numres: int = 6              # decomposition levels + 1
    cblkw_exp: int = 6           # log2 code-block width
    cblkh_exp: int = 6
    cblk_style: int = 0
    transform: int = 0           # 0 = 9/7 irreversible, 1 = 5/3 reversible
    precincts: list = field(default_factory=list)   # (ppx, ppy) per resolution, 15/15 default

    def copy(self):
        c = CodingStyle(**{k: getattr(self, k) for k in ("precincts_defined", "numres", "cblkw_exp", "cblkh_exp",
                                                          "cblk_style", "transform")})
        c.precincts = list(self.precincts)
        return c


@dataclass
class Quant:              # QCD/QCC for one component
    style: int = 0               # 0 none, 1 scalar derived, 2 scalar expounded
    guard_bits: int = 2
    steps: list = field(default_factory=list)       # (exponent, mantissa) per subband, in codestream order

    def copy(self):
        return Quant(self.style, self.guard_bits, list(self.steps))


@dataclass
class TileCoding:         # COD-level parameters, per tile
    sop: bool = False
    eph: bool = False
    progression: int = 0         # 0 LRCP, 1 RLCP, 2 RPCL, 3 PCRL, 4 CPRL
    layers: int = 1
    mct: int = 0
    comps: list = field(default_factory=list)       # CodingStyle per component
    quants: list = field(default_factory=list)      # Quant per component
    roishift: list = field(default_factory=list)    # per component
    poc: list = field(default_factory=list)
    # bookkeeping: whether a COC / QCC came from this level (main or tile) for precedence rules
    coc_from: list = field(default_factory=list)
    qcc_from: list = field(default_factory=list)


@dataclass
class TilePart:
    tile: int
    part: int
    num_parts: int
    data_start: int              # offset (in the codestream) of the first byte after SOD
    data_end: int                # offset one past the last byte of this tile-part
    ppt: list = field(default_factory=list)
    plt: list = field(default_factory=list)


@dataclass
class Codestream:
    data: bytes                  # the codestream (from SOC)
    offset_in_file: int
    rsiz: int = 0
    xsiz: int = 0
    ysiz: int = 0
    x0: int = 0
    y0: int = 0
    tw_size: int = 0             # XTsiz
    th_size: int = 0
    tx0: int = 0
    ty0: int = 0
    ncomp: int = 0
    prec: list = field(default_factory=list)
    sgnd: list = field(default_factory=list)
    dx: list = field(default_factory=list)
    dy: list = field(default_factory=list)
    main: TileCoding = None
    tiles: dict = field(default_factory=dict)       # tile index -> TileCoding (after its first tile-part header)
    parts: list = field(default_factory=list)       # TilePart in codestream order
    markers: set = field(default_factory=set)       # names of every marker seen
    has_ppm: bool = False
    has_eoc: bool = False
    trailing: int = 0            # bytes after EOC
    last_psot0: bool = False     # the last tile-part has Psot 0 (OpenJPEG reads it to the end of the file)
    comments: int = 0

    @property
    def ntiles_x(self):
        return -(-(self.xsiz - self.tx0) // self.tw_size)

    @property
    def ntiles_y(self):
        return -(-(self.ysiz - self.ty0) // self.th_size)


@dataclass
class JP2Info:
    has_jp2: bool = False
    ihdr: tuple | None = None    # (h, w, nc, bpc, c, unk, ipr)
    colr: list = field(default_factory=list)        # (meth, prec, approx, enumcs or None, icc length)
    pclr: bool = False
    cmap: bool = False
    cdef: list | None = None     # (channel, type, assoc)
    bpcc: bool = False
    res: bool = False
    jp2c_offset: int = 0
    jp2c_length: int = 0
    canonical: bool = True       # jp2_canonical and jp2_tail_regular (set by parse); the GPU path declines a file
                                 # that is not (_host.support_check, last)


def _u16(b, o):
    if o + 2 > len(b):
        raise CodestreamError("truncated")
    return (b[o] << 8) | b[o + 1]


def _u32(b, o):
    if o + 4 > len(b):
        raise CodestreamError("truncated")
    return struct.unpack_from(">I", b, o)[0]


_ST_SIG, _ST_FTYP, _ST_HDR, _ST_UNKNOWN = 1, 2, 4, 8
_JP2H_SUBBOXES = (b"ihdr", b"colr", b"bpcc", b"pclr", b"cmap", b"cdef")


def parse_jp2(data: bytes) -> JP2Info:
    """Walk the JP2 boxes as OpenJPEG 2.5.4's opj_jp2_read_header_procedure does (jp2.c), with its state rules:
    the signature box first, the file type box second (nothing in between), jp2h before jp2c; a box of undefined
    length only for jp2c. Anything OpenJPEG rejects raises CodestreamError; anything it reads in a way this
    parser does not (a second jp2h, a jp2h sub-box outside jp2h after it) raises Unsupported."""
    info = JP2Info(has_jp2=True)
    o, n = 0, len(data)
    state = 0
    while o + 8 <= n:
        lbox = _u32(data, o)
        tbox = data[o + 4:o + 8]
        hdr = 8
        if lbox == 1:
            if o + 16 > n:
                raise CodestreamError("truncated XL box")
            lbox = struct.unpack_from(">Q", data, o + 8)[0]
            hdr = 16
        elif lbox == 0:
            if tbox != b"jp2c":
                raise CodestreamError(f"box {tbox!r} of undefined length (OpenJPEG fails)")
            lbox = n - o
        if tbox == b"jp2c":
            if not state & _ST_HDR or info.ihdr is None:
                raise CodestreamError("jp2c before jp2h (OpenJPEG fails)")
            if lbox < hdr or o + lbox > n:     # OpenJPEG tolerates a jp2c box running to the end; we do not
                raise Unsupported("jp2c box length past the end of the file")
            info.jp2c_offset, info.jp2c_length = o + hdr, lbox - hdr
            # recorded, and declined on by _host.support_check after its other reasons (so a file declined for a
            # palette, cdef, PPM and so on keeps that reason, as exact-gpu-jpeg2000 gives it)
            info.canonical = jp2_canonical(data)
            return info
        if lbox < hdr or o + lbox > n:
            raise CodestreamError(f"box {tbox!r} length {lbox} out of range")
        body = data[o + hdr:o + lbox]
        if tbox == b"jP  ":
            if state != 0:
                raise CodestreamError("signature box not first (OpenJPEG fails)")
            if len(body) != 4 or body != b"\r\n\x87\n":
                raise CodestreamError("bad JP2 signature box")
            state |= _ST_SIG
        elif tbox == b"ftyp":
            if state != _ST_SIG:
                raise CodestreamError("ftyp box not second (OpenJPEG fails)")
            if len(body) < 8 or (len(body) - 8) % 4:
                raise CodestreamError("bad ftyp box size")
            state |= _ST_FTYP
        elif tbox == b"jp2h":
            if not state & _ST_FTYP:
                if state & _ST_UNKNOWN:            # JP2_STATE_UNKNOWN (0x7fffffff) also sets the ftyp bit
                    raise Unsupported("jp2h without ftyp after an ignored box (OpenJPEG may read it)")
                raise CodestreamError("jp2h before ftyp (OpenJPEG fails)")
            if state & _ST_HDR:
                raise Unsupported("a second jp2h box (OpenJPEG reads it again)")
            _parse_jp2h(body, info)
            state |= _ST_HDR
        elif tbox in _JP2H_SUBBOXES:
            # OpenJPEG reads a jp2h sub-box outside jp2h once its state has the header bit, and JP2_STATE_UNKNOWN is
            # 0x7fffffff (jp2.h): an unknown box, or a first misplaced sub-box (ignored), sets that bit too, so every
            # later sub-box is applied even before jp2h
            if state & (_ST_HDR | _ST_UNKNOWN):
                raise Unsupported(f"{tbox.decode('latin-1')!r} box outside jp2h (OpenJPEG applies it)")
            state |= _ST_UNKNOWN               # this first one is skipped by OpenJPEG, with a warning
        else:
            if not state & _ST_SIG:
                raise CodestreamError("first box is not the JP2 signature (OpenJPEG fails)")
            if not state & _ST_FTYP:
                if state & _ST_UNKNOWN:            # as above: the ftyp bit is set by JP2_STATE_UNKNOWN
                    raise Unsupported("a box without ftyp after an ignored box (OpenJPEG may go on)")
                raise CodestreamError("second box is not ftyp (OpenJPEG fails)")
            state |= _ST_UNKNOWN
        o += lbox
    raise CodestreamError("no jp2c box")


_HANDLED_TOP = (b"jP  ", b"ftyp", b"jp2h", b"jp2c")          # OpenJPEG's jp2_header table, and jp2c
_HANDLED_SUB = (b"ihdr", b"colr", b"bpcc", b"pclr", b"cmap", b"cdef")   # its jp2_img_header table


def jp2_canonical(data: bytes) -> bool:
    """A canonical JP2 layout: jP, ftyp, then boxes OpenJPEG has no handler for (it skips them) and exactly one jp2h,
    then jp2c; in jp2h, ihdr first and once, colr any number of times (parse_jp2 takes the one OpenJPEG takes), bpcc,
    pclr, cmap, cdef and res at most once each; every length regular (an XL length with the high word 0 is regular; a
    length 0 only on jp2c). Outside that (a jp2h sub-box outside jp2h, a second jp2h, a repeated pclr, cmap, cdef,
    bpcc, res or ihdr, an unreadable length) the GPU path declines the file (parse_jp2) and the memory limit's palette
    and dtype rule turns conservative (jp2_palette_anywhere): four divergences between how OpenJPEG walks JP2 boxes
    and how this package did were found by audits, and an odd layout must not produce wrong samples through a fifth.
    An unknown box only sets OpenJPEG's UNKNOWN state, which changes nothing unless a sub-box comes outside jp2h."""
    o, n = 0, len(data)
    seq = []
    while o + 8 <= n:
        lbox = struct.unpack_from(">I", data, o)[0]
        tbox = bytes(data[o + 4:o + 8])
        hdr = 8
        if lbox == 1:                          # XL: regular only with the high word 0
            if o + 16 > n or struct.unpack_from(">I", data, o + 8)[0] != 0:
                return False
            lbox, hdr = struct.unpack_from(">I", data, o + 12)[0], 16
        if tbox == b"jp2c":
            if lbox != 0 and (lbox < hdr or o + lbox > n):
                return False
            break
        if lbox < hdr or o + lbox > n:
            return False
        seq.append(tbox)
        if tbox == b"jp2h":
            q, end, subs = o + hdr, o + lbox, []
            while q < end:
                if end - q < 8:
                    return False
                sl = struct.unpack_from(">I", data, q)[0]
                if sl < 8 or q + sl > end:
                    return False
                subs.append(bytes(data[q + 4:q + 8]))
                q += sl
            once = [t for t in subs[1:] if t != b"colr"]
            if not subs or subs[0] != b"ihdr" or b"ihdr" in subs[1:] or len(set(once)) != len(once):
                return False
        o += lbox
    else:
        return False                           # no jp2c
    if seq[:2] != [b"jP  ", b"ftyp"] or seq.count(b"jp2h") != 1:
        return False
    return all(t == b"jp2h" or (t not in _HANDLED_TOP and t not in _HANDLED_SUB) for t in seq[2:])


def jp2_tail_regular(data: bytes, p: int) -> bool:
    """What follows the codestream's EOC (data[p:]), as OpenJPEG reads it: opj_jp2_end_decompress walks the boxes
    again from where its codestream decoder stopped, right after EOC (also inside the jp2c box; with a last tile-part
    of Psot 0, at the end of the file, which _parse handles), and a box there that
    fails (a jP, ftyp or malformed jp2h sub-box, a bad length) fails the decode after the samples are made. Regular
    (the GPU path may take the file) only when that is fewer than 8 bytes, or boxes of regular length (8 or more, no
    XL, not past the end) of types OpenJPEG has no handler for, then fewer than 8 bytes; conservative: a second jp2c
    or a box past the end, which OpenJPEG accepts, are not regular either."""
    n = len(data)
    while n - p >= 8:
        lbox = struct.unpack_from(">I", data, p)[0]
        tbox = bytes(data[p + 4:p + 8])
        if lbox < 8 or p + lbox > n or tbox in _HANDLED_TOP or tbox in _HANDLED_SUB:
            return False
        p += lbox
    return True


def jp2_palette_anywhere(data: bytes, upto: int):
    """For a non-canonical JP2: (the largest pclr channel count, whether a palette could make a channel leave its
    narrow type) over every pclr and cmap tag in data[:upto], wherever it sits and whatever OpenJPEG would make of
    it: a byte scan, not a box walk. wide when any pclr has a signed channel, or a pclr and a cmap direct use (MTYP 0)
    are both present."""
    npc, signed, pal, direct = 0, False, False, False
    k = data.find(b"pclr", 4, upto)
    while k >= 0:
        # NPC follows the 2-byte NE: at k + 6 after an 8-byte header; after an XL header (LBox 1) at k + 14. Both
        # are read (whichever the box is, the other read only adds a conservative guess)
        for c_at in ((k + 6, k + 14) if data[k - 4:k] == b"\0\0\0\1" else (k + 6,)):
            if c_at + 1 <= upto:
                c = data[c_at]
                pal = True
                npc = max(npc, c)
                signed = signed or max(data[c_at + 1:min(c_at + 1 + c, upto)], default=0) >= 0x80
        k = data.find(b"pclr", k + 1, upto)
    k = data.find(b"cmap", 4, upto)
    while k >= 0 and not direct:
        # MTYP is byte 2 of each 4-byte entry; entries start at k + 4 (k + 12 after an XL header: the same byte
        # alignment). At most 255 entries are read by OpenJPEG (one per pclr channel), so the scan is bounded; this
        # keeps the scan linear in the file size (an unbounded one was quadratic: audit 5)
        lbox = struct.unpack_from(">I", data, k - 4)[0] if k >= 4 else 0
        stop = min(k - 4 + lbox if lbox >= 8 else upto, upto, k + 12 + 4 * 255)
        direct = 0 in data[k + 6:stop - 1:4]
        k = data.find(b"cmap", k + 1, upto)
    return npc, signed or (pal and direct)


@dataclass
class JP2Palette:
    """The palette OpenJPEG applies (a pclr box and a cmap box, both read): per output channel its precision, sign,
    and the cmap entry (component, mapping type: 1 palette, 0 direct use)."""
    prec: list
    sgnd: list
    cmp: list
    mtyp: list


def jp2_for_guard(data: bytes):
    """Where OpenJPEG 2.5.4 starts reading the codestream of a JP2 file, and the palette it applies, found as
    opj_jp2_read_header_procedure does (jp2.c), more leniently than parse_jp2: for the memory limit only, which must
    see every file OpenJPEG decodes. (codestream offset, JP2Palette or None), or None when OpenJPEG fails before it
    reads the codestream. OpenJPEG reads the codestream from just after the jp2c box header to the end of the file,
    whatever the box length says (past the end, or 8: an empty box); it reads a second jp2h box, and a jp2h sub-box
    that comes after jp2h (outside it); a second pclr or cmap box fails it. A box header OpenJPEG cannot read (an XL
    length of 2^32 or more, an undefined length over 4 GiB) ends its box walk without an error: the codestream is then
    read right after that header."""
    o, n = 0, len(data)
    seen_jp2h = False
    # OpenJPEG's header bit: jp2h, or JP2_STATE_UNKNOWN (0x7fffffff, jp2.h), which an unknown box or a first ignored
    # misplaced sub-box sets; with it, a jp2h sub-box outside jp2h is read (has_jp2h, needed for the codestream, is
    # only set by a real jp2h)
    header_bit = False
    pal = {"pclr": None, "cmap": None, "cdef": False}

    def sub(tbox, body):                       # a jp2h sub-box OpenJPEG reads: False when it fails there
        if tbox == b"pclr":
            if pal["pclr"] is not None or len(body) < 3:
                return False
            ne, npc = (body[0] << 8) | body[1], body[2]
            if ne == 0 or ne > 1024 or npc == 0 or len(body) < 3 + npc:
                return False
            chans = [((body[3 + i] & 0x7F) + 1, body[3 + i] >> 7) for i in range(npc)]
            # every entry must be in the box (opj_jp2_read_pclr fails without a message otherwise)
            if len(body) < 3 + npc + ne * sum(min((prec + 7) >> 3, 4) for prec, _ in chans):
                return False
            pal["pclr"] = chans
        elif tbox == b"cdef":
            if pal["cdef"]:
                return False                   # a second cdef: opj_jp2_read_cdef fails without a message
            pal["cdef"] = True
        elif tbox == b"cmap":
            if pal["pclr"] is None or pal["cmap"] is not None:
                return False
            npc = len(pal["pclr"])
            if len(body) < 4 * npc:
                return False
            pal["cmap"] = [((body[4 * i] << 8) | body[4 * i + 1], body[4 * i + 2]) for i in range(npc)]
        return True

    def found(at):                             # the codestream at `at`, with the palette read so far
        p = None
        if pal["pclr"] is not None and pal["cmap"] is not None:
            p = JP2Palette([c[0] for c in pal["pclr"]], [c[1] for c in pal["pclr"]],
                           [m[0] for m in pal["cmap"]], [m[1] for m in pal["cmap"]])
        return at, p

    while o + 8 <= n:
        lbox = struct.unpack_from(">I", data, o)[0]
        tbox = bytes(data[o + 4:o + 8])
        hdr = 8
        if lbox == 1:
            if o + 16 > n:
                return None                    # a short XL read: what is left cannot hold a codestream
            if struct.unpack_from(">I", data, o + 8)[0] != 0:
                # opj_jp2_read_boxhdr fails ("box sizes higher than 2^32") after reading the 16 header bytes; the
                # box walk just ends there (opj_jp2_read_header_procedure returns true) and, once jp2h has been
                # read, OpenJPEG reads the codestream right after those 16 bytes, whatever the box type
                return found(o + 16) if seen_jp2h else None
            lbox = struct.unpack_from(">I", data, o + 12)[0]
            hdr = 16
        elif lbox == 0 and n - o - 8 > 0xFFFFFFFF - 8:
            # a box of undefined length over 4 GiB: opj_jp2_read_boxhdr fails after 8 bytes; the same as above
            return found(o + 8) if seen_jp2h else None
        if tbox == b"jp2c":
            if not seen_jp2h:
                return None
            return found(o + hdr)
        if lbox == 0 or lbox < hdr:
            return None
        end = o + lbox
        if tbox == b"jp2h" or (tbox in _JP2H_SUBBOXES and (seen_jp2h or header_bit)):
            if end > n:
                return None
            if tbox == b"jp2h":
                q = o + hdr
                while q < end:
                    if end - q < 8:
                        return None
                    sl, sh = struct.unpack_from(">I", data, q)[0], 8
                    if sl == 1:                # an XL sub-box (opj_jp2_read_boxhdr_char): high word must be 0
                        if end - q < 16 or struct.unpack_from(">I", data, q + 8)[0] != 0:
                            return None
                        sl, sh = struct.unpack_from(">I", data, q + 12)[0], 16
                    if sl < sh or q + sl > end:
                        return None
                    if not sub(bytes(data[q + 4:q + 8]), data[q + sh:q + sl]):
                        return None
                    q += sl
                seen_jp2h = True
                header_bit = True
            elif not sub(tbox, data[o + hdr:end]):
                return None
        elif end > n:
            return None
        elif tbox not in (b"jP  ", b"ftyp"):    # an unknown box, or a first misplaced sub-box (ignored): header bit
            header_bit = True
        o = end
    return None


def _parse_jp2h(b, info):
    """The jp2h sub-boxes, with OpenJPEG 2.5.4's rules (jp2.c opj_jp2_read_jp2h and the box handlers): an error
    there fails OpenJPEG's decode, so it is a CodestreamError here (decode() then leaves the file to OpenJPEG)."""
    o, n = 0, len(b)
    while o < n:
        if n - o < 8:
            raise CodestreamError("jp2h: a box of less than 8 bytes (OpenJPEG fails)")
        lbox = _u32(b, o)
        tbox = b[o + 4:o + 8]
        if lbox == 1:
            raise Unsupported(f"jp2h sub-box {tbox!r} with an XL length (OpenJPEG may read it)")
        if lbox < 8 or o + lbox > n:
            raise CodestreamError(f"jp2h sub-box {tbox!r} bad length")
        body = b[o + 8:o + lbox]
        if tbox == b"ihdr":
            if info.ihdr is None:                  # OpenJPEG ignores a second ihdr box, before any check
                if len(body) != 14:
                    raise CodestreamError("ihdr size")
                h, w = struct.unpack_from(">II", body, 0)
                nc = struct.unpack_from(">H", body, 8)[0]
                if h < 1 or w < 1 or nc < 1 or nc > 16384:
                    raise CodestreamError("ihdr: bad width, height or component count (OpenJPEG fails)")
                info.ihdr = (h, w, nc, body[10], body[11], body[12], body[13])
        elif tbox == b"colr":
            if len(body) < 3:
                raise CodestreamError("colr size")
            # OpenJPEG (jp2.c opj_jp2_read_colr) ignores every colr box after the first one with METH 1 or 2; a box
            # with METH 0 or above 2 is skipped without counting as seen, so the boxes after it are still read
            if not any(c[0] in (1, 2) for c in info.colr):
                meth = body[0]
                if meth == 1 and len(body) < 7:
                    raise CodestreamError("colr: enumerated method with fewer than 7 bytes (OpenJPEG fails)")
                if meth == 2 and len(body) == 3:
                    raise CodestreamError("colr: ICC method with an empty profile (OpenJPEG fails: it cannot "
                                          "allocate 0 bytes)")
                enumcs = struct.unpack_from(">I", body, 3)[0] if meth == 1 else None
                info.colr.append((meth, body[1], body[2], enumcs, len(body) - 3 if meth != 1 else 0))
        elif tbox == b"pclr":
            info.pclr = True
        elif tbox == b"cmap":
            info.cmap = True
        elif tbox == b"cdef":
            if len(body) < 2:
                raise CodestreamError("cdef size")
            k = struct.unpack_from(">H", body, 0)[0]
            if len(body) != 2 + 6 * k:     # OpenJPEG allows bytes after the entries; kept as exact-gpu-jpeg2000
                raise CodestreamError("cdef size")     # labels it (a decline either way: decode() goes to OpenJPEG)
            info.cdef = [struct.unpack_from(">HHH", body, 2 + 6 * i) for i in range(k)]
        elif tbox == b"bpcc":
            if len(body) != (info.ihdr[2] if info.ihdr is not None else 0):
                raise CodestreamError("bpcc: length is not the ihdr component count (OpenJPEG fails)")
            info.bpcc = True
        elif tbox == b"res ":
            info.res = True
        o += lbox


def _parse_cod_sp(b, o, end, scod_precincts):
    """SPcod / SPcoc: returns CodingStyle and new offset."""
    if o + 5 > end:
        raise CodestreamError("COD/COC too short")
    cs = CodingStyle()
    levels = b[o]
    if levels > 32:
        raise CodestreamError("more than 32 decomposition levels")
    cs.numres = levels + 1
    xcb, ycb = (b[o + 1] & 0xF) + 2, (b[o + 2] & 0xF) + 2
    if b[o + 1] > 8 or b[o + 2] > 8 or xcb + ycb > 12:
        raise CodestreamError("code-block size out of range")
    cs.cblkw_exp, cs.cblkh_exp = xcb, ycb
    cs.cblk_style = b[o + 3]
    cs.transform = b[o + 4]
    if cs.transform > 1:
        raise Unsupported(f"wavelet transform {cs.transform} (Part 2)")
    o += 5
    cs.precincts_defined = bool(scod_precincts)
    if scod_precincts:
        if o + cs.numres > end:
            raise CodestreamError("COD/COC precinct list too short")
        cs.precincts = [(b[o + i] & 0xF, b[o + i] >> 4) for i in range(cs.numres)]
        for r, (px, py) in enumerate(cs.precincts):
            if r > 0 and (px == 0 or py == 0):
                raise CodestreamError("precinct exponent 0 above resolution 0")
        o += cs.numres
    else:
        cs.precincts = [(15, 15)] * cs.numres
    return cs, o


def _parse_quant(b, o, end):
    if o + 1 > end:
        raise CodestreamError("QCD/QCC too short")
    s = b[o]
    q = Quant(style=s & 0x1F, guard_bits=s >> 5)
    o += 1
    if q.style == 0:
        q.steps = [(b[i] >> 3, 0) for i in range(o, end)]
    elif q.style in (1, 2):
        if (end - o) % 2:
            raise CodestreamError("QCD/QCC odd length")
        q.steps = [(_u16(b, i) >> 11, _u16(b, i) & 0x7FF) for i in range(o, end, 2)]
        if q.style == 1 and len(q.steps) != 1:
            raise CodestreamError("scalar derived with more than one step")
    else:
        raise CodestreamError(f"quantization style {q.style}")
    if not q.steps:
        raise CodestreamError("no quantization steps")
    return q


def _check_informational(code, b, s, e, ncomp):
    """The checks OpenJPEG makes on markers whose contents it does not use (j2k.c opj_j2k_read_plt / _tlm / _plm /
    _crg): a failing one makes OpenJPEG reject the file, so the GPU path declines it too (found by fuzzing)."""
    size = e - s
    if code == PLT:
        if size < 1:
            raise CodestreamError("PLT marker too short (OpenJPEG rejects it)")
        packet_len = 0
        for i in range(s + 1, e):
            t = b[i]
            if t & 0x80:
                packet_len = ((packet_len | (t & 0x7F)) << 7) & 0xFFFFFFFF
            else:
                packet_len = 0
        if packet_len != 0:
            raise CodestreamError("PLT marker ends inside a packet length (OpenJPEG rejects it)")
    elif code == TLM:
        if size < 2:
            raise CodestreamError("TLM marker too short (OpenJPEG rejects it)")
    elif code == PLM:
        if size < 1:
            raise CodestreamError("PLM marker too short (OpenJPEG rejects it)")
    elif code == CRG:
        if size != ncomp * 4:
            raise CodestreamError("CRG marker size (OpenJPEG rejects it)")


def parse_codestream(data: bytes, offset_in_file: int = 0) -> Codestream:
    b = data
    n = len(b)
    if not isinstance(b, memoryview):
        b = memoryview(b)
    cs_data = b
    if n < 4 or _u16(b, 0) != SOC or _u16(b, 2) != SIZ:
        raise CodestreamError("no SOC + SIZ")
    cs = Codestream(data=cs_data, offset_in_file=offset_in_file)
    cs.markers.add("SOC")
    o = 2
    # ---- SIZ
    lsiz = _u16(b, o + 2)
    if o + 2 + lsiz > n or lsiz < 41:
        raise CodestreamError("SIZ length")
    p = o + 4
    cs.rsiz = _u16(b, p)
    (cs.xsiz, cs.ysiz, cs.x0, cs.y0, cs.tw_size, cs.th_size, cs.tx0, cs.ty0) = struct.unpack_from(">8I", b, p + 2)
    cs.ncomp = _u16(b, p + 34)
    if cs.ncomp < 1 or cs.ncomp > 16384 or lsiz != 38 + 3 * cs.ncomp:
        raise CodestreamError("SIZ component count / length")
    if not (cs.x0 < cs.xsiz and cs.y0 < cs.ysiz) or cs.tw_size == 0 or cs.th_size == 0:
        raise CodestreamError("SIZ image / tile geometry")
    if cs.tx0 > cs.x0 or cs.ty0 > cs.y0 or cs.tx0 + cs.tw_size <= cs.x0 or cs.ty0 + cs.th_size <= cs.y0:
        raise CodestreamError("SIZ tile origin")
    if max(cs.xsiz, cs.ysiz) >= (1 << 30):            # (tiles are clipped to the image, as in OpenJPEG)
        raise Unsupported("image coordinates of 2^30 or more (OpenJPEG fails on some near 2^31)")
    for i in range(cs.ncomp):
        ss, xr, yr = b[p + 36 + 3 * i], b[p + 37 + 3 * i], b[p + 38 + 3 * i]
        cs.prec.append((ss & 0x7F) + 1)
        cs.sgnd.append(ss >> 7)
        cs.dx.append(xr)
        cs.dy.append(yr)
        if xr == 0 or yr == 0:
            raise CodestreamError("component subsampling 0")
        if cs.prec[-1] > 38:
            raise CodestreamError("precision > 38")
    cs.markers.add("SIZ")
    o += 2 + lsiz
    ccomp_bytes = 1 if cs.ncomp < 257 else 2

    def comp_index(at):
        return b[at] if ccomp_bytes == 1 else _u16(b, at)

    main = TileCoding()
    main.comps = [None] * cs.ncomp
    main.quants = [None] * cs.ncomp
    main.roishift = [0] * cs.ncomp
    main.coc_from = [False] * cs.ncomp
    main.qcc_from = [False] * cs.ncomp
    have_cod = have_qcd = False
    cod_default = qcd_default = None

    def parse_segment(code, seg_start, seg_end, tc, in_tile, defaults):
        nonlocal have_cod, have_qcd
        q = seg_start
        if code == COD:
            if q + 5 > seg_end:
                raise CodestreamError("COD too short")
            scod = b[q]
            tc.sop, tc.eph = bool(scod & 2), bool(scod & 4)
            if scod & ~7:
                raise CodestreamError("COD Scod reserved bits")
            tc.progression = b[q + 1]
            tc.layers = _u16(b, q + 2)
            tc.mct = b[q + 4]
            if tc.progression > 4 or tc.layers == 0 or tc.mct > 1:
                raise CodestreamError("COD progression/layers/MCT")
            style, q2 = _parse_cod_sp(b, q + 5, seg_end, scod & 1)
            if q2 != seg_end:
                raise CodestreamError("COD length")
            # as OpenJPEG does (opj_j2k_copy_tile_component_parameters): a COD replaces every component's
            # coding style, including one set by an earlier COC in the same header
            for c in range(cs.ncomp):
                tc.comps[c] = style.copy()
            defaults["cod"] = style
            if not in_tile:
                have_cod = True
        elif code == COC:
            c = comp_index(q)
            q += ccomp_bytes
            if c >= cs.ncomp or q + 1 > seg_end:
                raise CodestreamError("COC component")
            scoc = b[q]
            style, q2 = _parse_cod_sp(b, q + 1, seg_end, scoc & 1)
            if q2 != seg_end:
                raise CodestreamError("COC length")
            tc.comps[c] = style
            tc.coc_from[c] = True
        elif code == QCD:
            qq = _parse_quant(b, q, seg_end)
            # as OpenJPEG does (opj_j2k_copy_tile_quantization_parameters): a QCD replaces every component's
            for c in range(cs.ncomp):
                tc.quants[c] = qq.copy()
            if not in_tile:
                have_qcd = True
        elif code == QCC:
            c = comp_index(q)
            q += ccomp_bytes
            if c >= cs.ncomp:
                raise CodestreamError("QCC component")
            tc.quants[c] = _parse_quant(b, q, seg_end)
            tc.qcc_from[c] = True
        elif code == RGN:
            c = comp_index(q)
            q += ccomp_bytes
            if c >= cs.ncomp or q + 2 != seg_end or b[q] != 0:
                raise CodestreamError("RGN")
            tc.roishift[c] = b[q + 1]
        elif code == POC:
            k = 5 + 2 * ccomp_bytes
            if (seg_end - q) % k or seg_end - q < k:
                raise CodestreamError("POC length")
            for i in range(q, seg_end, k):
                rs = b[i]
                csp = comp_index(i + 1)
                lye = _u16(b, i + 1 + ccomp_bytes)
                re_ = b[i + 3 + ccomp_bytes]
                ce = comp_index(i + 4 + ccomp_bytes)
                pp = b[i + 4 + 2 * ccomp_bytes]
                tc.poc.append((rs, csp, lye, re_, ce, pp))
        else:
            raise AssertionError

    # ---- main header
    defaults_main = {}
    while True:
        code = _u16(b, o)
        if code == SOT:
            break
        if code < 0xFF30:
            raise CodestreamError(f"expected a marker at {o}, found {code:04X}")
        if code <= 0xFF3F:              # reserved markers without a segment: skipped (as OpenJPEG does)
            cs.markers.add(f"{code:04X}")
            o += 2
            continue
        L = _u16(b, o + 2)
        if L < 2 or o + 2 + L > n:
            raise CodestreamError(f"marker {code:04X} length")
        name = MARKER_NAMES.get(code, f"{code:04X}")
        cs.markers.add(name)
        s, e = o + 4, o + 2 + L
        if code in (COD, COC, QCD, QCC, RGN, POC):
            parse_segment(code, s, e, main, False, defaults_main)
        elif code == PPM:
            cs.has_ppm = True
        elif code in (TLM, PLM, CRG):
            _check_informational(code, b, s, e, cs.ncomp)
        elif code == COM:
            cs.comments += 1
        elif code in (CAP, CPF):
            raise Unsupported("Part 15 (HTJ2K) or Part 2 capabilities marker")
        else:
            raise Unsupported(f"marker {name} in the main header")
        o = e
    if not have_cod or not have_qcd:
        raise CodestreamError("main header without COD or QCD")
    cs.main = main

    # ---- tile-parts
    ntiles = cs.ntiles_x * cs.ntiles_y
    if ntiles > 65535:
        raise CodestreamError("more than 65535 tiles")
    seen_parts = {}
    while True:
        if o + 2 > n:
            break                        # no EOC
        code = _u16(b, o)
        if code == EOC:
            cs.has_eoc = True
            cs.markers.add("EOC")
            cs.trailing = n - (o + 2)
            break
        if code != SOT:
            raise CodestreamError(f"expected SOT or EOC at {o}, found {code:04X}")
        if o + 12 > n:
            raise CodestreamError("truncated SOT")
        if _u16(b, o + 2) != 10:
            raise CodestreamError("SOT length")
        isot = _u16(b, o + 4)
        psot = _u32(b, o + 6)
        tpsot, tnsot = b[o + 10], b[o + 11]
        if isot >= ntiles:
            raise CodestreamError("tile index out of range")
        sot_start = o
        end = n if psot == 0 else sot_start + psot
        if end > n:
            raise Unsupported("tile-part runs past the end of the data (truncated file)")
        if psot != 0 and psot < 14:
            raise CodestreamError("Psot too small")
        exp = seen_parts.get(isot, 0)
        if tpsot != exp:
            raise Unsupported("tile-parts out of order")
        seen_parts[isot] = exp + 1
        o += 12
        first = tpsot == 0
        if first and (len(cs.tiles) + 1) * cs.ncomp > (1 << 20):
            raise Unsupported("more than a million tile components")
        if first:
            tc = TileCoding(sop=main.sop, eph=main.eph, progression=main.progression, layers=main.layers,
                            mct=main.mct, comps=[c.copy() for c in main.comps],
                            quants=[q.copy() for q in main.quants], roishift=list(main.roishift),
                            poc=list(main.poc), coc_from=[False] * cs.ncomp, qcc_from=[False] * cs.ncomp)
            cs.tiles[isot] = tc
        else:
            tc = cs.tiles[isot]
        tp = TilePart(tile=isot, part=tpsot, num_parts=tnsot, data_start=0, data_end=end)
        tile_defaults = {}
        tile_poc_reset = True
        while True:
            code = _u16(b, o)
            if code == SOD:
                o += 2
                cs.markers.add("SOD")
                break
            if code < 0xFF30:
                raise CodestreamError(f"expected a marker in a tile-part header at {o}")
            if code <= 0xFF3F:
                raise CodestreamError(f"marker {code:04X} in a tile-part header (OpenJPEG fails)")
            L = _u16(b, o + 2)
            if L < 2 or o + 2 + L > end:
                raise CodestreamError("tile-part marker length")
            name = MARKER_NAMES.get(code, f"{code:04X}")
            cs.markers.add(name)
            s, e = o + 4, o + 2 + L
            if code in (COD, COC, QCD, QCC, RGN):
                if not first:
                    raise Unsupported(f"{name} in a non-first tile-part header")
                parse_segment(code, s, e, tc, True, tile_defaults)
            elif code == POC:
                if tile_poc_reset and first:
                    tc.poc = []
                    tile_poc_reset = False
                parse_segment(code, s, e, tc, True, tile_defaults)
            elif code == PPT:
                tp.ppt.append((s, e))
            elif code == PLT:
                _check_informational(code, b, s, e, cs.ncomp)
                tp.plt.append((s, e))
            elif code == COM:
                cs.comments += 1
            else:
                raise Unsupported(f"marker {name} in a tile-part header")
            o = e
        tp.data_start = o
        if o > end:
            raise CodestreamError("tile-part header past Psot")
        cs.parts.append(tp)
        o = end
        if psot == 0:
            cs.last_psot0 = True
            # last tile-part runs to EOC: OpenJPEG takes the data up to the final two bytes if they are EOC
            if n >= 2 and _u16(b, n - 2) == EOC:
                tp.data_end = n - 2
                cs.has_eoc = True
                cs.markers.add("EOC")
            break
    return cs


def parse(data: bytes):
    """Parse a .jp2 or a raw codestream. Returns (JP2Info or None, Codestream).

    Every read is bounds-checked; as a second line of defence, an index or unpacking error anywhere in the parse
    is reported as a malformed file (CodestreamError), never raised as itself."""
    try:
        return _parse(data)
    except (IndexError, struct.error, ValueError, OverflowError) as e:
        raise CodestreamError(f"malformed header ({type(e).__name__}: {e})") from None


def _parse(data: bytes):
    data = bytes(data)
    if data[:12] == b"\x00\x00\x00\x0cjP  \r\n\x87\n":
        jp = parse_jp2(data)
        cs = parse_codestream(memoryview(data)[jp.jp2c_offset:jp.jp2c_offset + jp.jp2c_length], jp.jp2c_offset)
        # the GPU path also needs what follows EOC to be regular (OpenJPEG reads it after decoding); without EOC
        # support_check declines first. A last tile-part with Psot 0 runs, in OpenJPEG, to the end of the FILE, not
        # of the jp2c box (opj_j2k_read_sod): with anything after the box it finds no EOC there and leaves the tiles
        # waiting for EOC undecoded (audit 6), so such a file is canonical only when the jp2c box ends the file
        jp.canonical = (jp.canonical and cs.has_eoc
                        and jp2_tail_regular(data, jp.jp2c_offset + jp.jp2c_length - cs.trailing)
                        and not (cs.last_psot0 and jp.jp2c_offset + jp.jp2c_length != len(data)))
        return jp, cs
    if data[:4] == b"\xff\x4f\xff\x51":
        return None, parse_codestream(data, 0)
    raise CodestreamError("not a JPEG 2000 file")
