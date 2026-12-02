// _t2_core.h: Tier-2 (packet headers and packet data) of OpenJPEG 2.5.4, ported line by line from t2.c
// (opj_t2_read_packet_header, opj_t2_read_packet_data, opj_t2_init_seg, opj_t2_getnumpasses,
// opj_t2_getcommacode), bio.c (the bit reader with its 0xFF bit stuffing) and tgt.c (tag trees).
// One source, compiled twice: as CUDA device code (the t2_decode kernel, one thread per tile) and as host C
// (the native helper ej2k_t2, ctypes). OpenJPEG is BSD-2-clause; see licenses/OpenJPEG-LICENSE.txt and the
// notices of t2.c, bio.c and tgt.c in licenses/OpenJPEG-file-notices.txt.
#ifndef EJ_T2_CORE_H
#define EJ_T2_CORE_H
#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
#define EJ_FN __device__ static
#define EJ_RESTRICT __restrict__
#define EJ_ERR(e, bits) atomicOr((e), (bits))
#define EJ_CHUNK(cnt) atomicAdd((cnt), 1ULL)
#else
#define EJ_FN static
#define EJ_RESTRICT __restrict
// host: tiles may run on several threads (ej2k_t2_decode_mt), so the two shared words are updated atomically; every
// other array a tile writes belongs to that tile's own code-blocks and precincts. Chunk indices then follow the
// threads' interleaving, which changes nothing: each code-block's chunks are a linked list in its tile's packet order.
#if defined(_MSC_VER)
#include <intrin.h>
#define EJ_ERR(e, bits) _InterlockedOr((volatile long *)(e), (long)(bits))
#define EJ_CHUNK(cnt) ((unsigned long long)_InterlockedExchangeAdd64((volatile long long *)(cnt), 1LL))
#else
#define EJ_ERR(e, bits) __atomic_fetch_or((e), (bits), __ATOMIC_RELAXED)
#define EJ_CHUNK(cnt) __atomic_fetch_add((cnt), 1ULL, __ATOMIC_RELAXED)
#endif
#endif

// error bits (host: _decoder.ERR_NAMES)
#define E_SOP          (1u << 0)   // SOP marker expected but missing / no room (OpenJPEG warns)
#define E_EPH          (1u << 1)   // EPH missing (OpenJPEG fails)
#define E_PAST_END     (1u << 2)   // packet header read past the tile data (OpenJPEG reads zeros)
#define E_SEG_LONG     (1u << 3)   // code-block segment past the tile data (OpenJPEG: partial, warns)
#define E_BITNUMBER    (1u << 4)   // length field over 32 bits (OpenJPEG fails)
#define E_SEGCAP       (1u << 5)   // more segments than our per-code-block capacity
#define E_CHUNKCAP     (1u << 6)   // more chunks than allocated
#define E_IMSB         (1u << 7)   // zero-bitplane tag tree ran past the band's bit depth
#define E_BPNO         (1u << 8)   // roishift + numbps >= 31 (OpenJPEG warns and skips the block)
#define E_TRAILING     (1u << 9)   // packet data did not end where the tile data ends
#define E_HDRLEN       (1u << 10)  // zero-length packet header with data (OpenJPEG fails)
#define E_PTERM        (1u << 11)  // PTERM check would warn
#define E_TGT          (1u << 12)  // tag-tree depth beyond 31 levels
#define E_OVERFLOW     (1u << 13)  // an intermediate value left the int32 range where OpenJPEG's paths may differ

// Tier-2: packet headers and packet data (t2.c), one thread per tile; bio.c's bit reader and tgt.c's tag trees.
struct ej_bio {
    const OPJ_BYTE *start, *end, *bp;
    OPJ_UINT32 buf, ct;
    OPJ_UINT32 past;    // set when bytein ran past the end (OpenJPEG then reads zero bits)
};
EJ_FN void ej_bio_init_dec(ej_bio *bio, const OPJ_BYTE *bp, OPJ_UINT32 len)
{
    bio->start = bp; bio->end = bp + len; bio->bp = bp; bio->buf = 0; bio->ct = 0; bio->past = 0;
}
EJ_FN OPJ_BOOL ej_bio_bytein(ej_bio *bio)
{
    bio->buf = (bio->buf << 8) & 0xffff;
    bio->ct = bio->buf == 0xff00 ? 7 : 8;
    if (bio->bp >= bio->end) { bio->past = 1; return OPJ_FALSE; }
    bio->buf |= *bio->bp++;
    return OPJ_TRUE;
}
EJ_FN OPJ_UINT32 ej_bio_getbit(ej_bio *bio)
{
    if (bio->ct == 0) ej_bio_bytein(bio);
    bio->ct--;
    return (bio->buf >> bio->ct) & 1;
}
EJ_FN OPJ_UINT32 ej_bio_read(ej_bio *bio, OPJ_UINT32 n)
{
    OPJ_UINT32 v = 0U;
    for (OPJ_INT32 i = (OPJ_INT32)n - 1; i >= 0; i--) v |= ej_bio_getbit(bio) << i;
    return v;
}
EJ_FN OPJ_BOOL ej_bio_inalign(ej_bio *bio)
{
    if ((bio->buf & 0xff) == 0xff) {
        if (!ej_bio_bytein(bio)) return OPJ_FALSE;
    }
    bio->ct = 0;
    return OPJ_TRUE;
}
EJ_FN OPJ_UINT32 ej_getnumpasses(ej_bio *bio)
{
    OPJ_UINT32 n;
    if (!ej_bio_read(bio, 1)) return 1;
    if (!ej_bio_read(bio, 1)) return 2;
    if ((n = ej_bio_read(bio, 2)) != 3) return (3 + n);
    if ((n = ej_bio_read(bio, 5)) != 31) return (6 + n);
    return (37 + ej_bio_read(bio, 7));
}
EJ_FN OPJ_UINT32 ej_getcommacode(ej_bio *bio)
{
    OPJ_UINT32 n = 0;
    while (ej_bio_read(bio, 1)) {
        ++n;
        if (bio->past && n > 64) break;     // only reachable past the end, which is flagged
    }
    return n;
}
EJ_FN OPJ_UINT32 ej_floorlog2(OPJ_UINT32 a)
{
    OPJ_UINT32 l;
    for (l = 0; a > 1; ++l) a >>= 1;
    return l;
}

// Tag tree of a precinct: nodes level by level (level 0 = the cw x ch leaves in raster order), each level's
// node (x, y) has parent (x/2, y/2) in the next level: the layout opj_tgt_create builds.
struct ej_tgt { int *value; int *low; int cw, ch; };

EJ_FN OPJ_UINT32 ej_tgt_decode(ej_bio *bio, ej_tgt t, OPJ_UINT32 leafno, OPJ_INT32 threshold,
                                           unsigned *err)
{
    int idx[32];
    int nl = 0;
    int w = t.cw, h = t.ch, base = 0;
    int x = (int)(leafno % (OPJ_UINT32)t.cw), y = (int)(leafno / (OPJ_UINT32)t.cw);
    // path from the leaf to the root
    for (;;) {
        idx[nl++] = base + y * w + x;
        if (w * h <= 1) break;
        base += w * h;
        w = (w + 1) / 2; h = (h + 1) / 2; x >>= 1; y >>= 1;
        if (nl >= 32) { EJ_ERR(err, E_TGT); return 0; }
    }
    // opj_tgt_decode: from the root down
    OPJ_INT32 low = 0;
    int k = nl - 1;
    int node = idx[k];
    for (;;) {
        if (low > t.low[node]) t.low[node] = low;
        else low = t.low[node];
        while (low < threshold && low < t.value[node]) {
            if (ej_bio_read(bio, 1)) t.value[node] = low;
            else ++low;
        }
        t.low[node] = low;
        if (k == 0) break;
        node = idx[--k];
    }
    return (t.value[node] < threshold) ? 1 : 0;
}

// segment initialisation (t2.c opj_t2_init_seg / tcd.c opj_tcd_reinit_segment)
EJ_FN void ej_init_seg(unsigned *slen, int *spasses, int *smax, int *snew, int index, OPJ_UINT32 cblksty,
                                   int first)
{
    slen[index] = 0; spasses[index] = 0; snew[index] = 0;
    if (cblksty & J2K_CCP_CBLKSTY_TERMALL) smax[index] = 1;
    else if (cblksty & J2K_CCP_CBLKSTY_LAZY) {
        if (first) smax[index] = 10;
        else smax[index] = ((smax[index - 1] == 1) || (smax[index - 1] == 10)) ? 2 : 1;
    } else smax[index] = 109;
}

EJ_FN void ej_t2_tile(
    int t, const long long *EJ_RESTRICT tile_data_off, const long long *EJ_RESTRICT tile_data_len,
    const OPJ_BYTE *EJ_RESTRICT tiledata,
    const int *EJ_RESTRICT tile_pk0, const int *EJ_RESTRICT tile_npk, const int *EJ_RESTRICT pk,   // pk: c,r,k,l
    const int *EJ_RESTRICT tile_tc0, const int *EJ_RESTRICT tile_sop, const int *EJ_RESTRICT tile_eph,
    const int *EJ_RESTRICT tc_res0, const int *EJ_RESTRICT tc_style,
    const int *EJ_RESTRICT res_band0, const int *EJ_RESTRICT res_nbands,
    const int *EJ_RESTRICT band_prc0, const int *EJ_RESTRICT band_empty, const int *EJ_RESTRICT band_numbps,
    const int *EJ_RESTRICT prc_cw, const int *EJ_RESTRICT prc_ch, const int *EJ_RESTRICT prc_cb0,
    const long long *EJ_RESTRICT prc_node0, int *EJ_RESTRICT tgt_incl_value, int *EJ_RESTRICT tgt_incl_low,
    int *EJ_RESTRICT tgt_imsb_value, int *EJ_RESTRICT tgt_imsb_low,
    // per code-block state and results
    int segcap, unsigned *EJ_RESTRICT cb_numbps, int *EJ_RESTRICT cb_numlenbits, int *EJ_RESTRICT cb_numsegs,
    int *EJ_RESTRICT cb_numnew, unsigned *EJ_RESTRICT seg_len, int *EJ_RESTRICT seg_passes,
    int *EJ_RESTRICT seg_max, int *EJ_RESTRICT seg_new, unsigned *EJ_RESTRICT seg_newlen,
    // chunks: per code-block linked list in packet order
    long long chunkcap, unsigned long long *EJ_RESTRICT chunk_count, long long *EJ_RESTRICT chunk_off,
    unsigned *EJ_RESTRICT chunk_len, long long *EJ_RESTRICT chunk_next, long long *EJ_RESTRICT cb_chunk_head,
    long long *EJ_RESTRICT cb_chunk_tail, unsigned *EJ_RESTRICT err)
{
    const OPJ_BYTE *src = tiledata + tile_data_off[t];
    const long long maxlen = tile_data_len[t];
    long long pos = 0;
    const int sop = tile_sop[t], eph = tile_eph[t];
    for (int pi = 0; pi < tile_npk[t]; ++pi) {
        const int *p = pk + 4LL * (tile_pk0[t] + pi);
        const int compno = p[0], resno = p[1], precno = p[2], layno = p[3];
        const int tc = tile_tc0[t] + compno;
        const OPJ_UINT32 cblksty = (OPJ_UINT32)tc_style[tc];
        const int resi = tc_res0[tc] + resno;
        const int b0 = res_band0[resi], nb = res_nbands[resi];
        if (layno == 0) {
            for (int b = b0; b < b0 + nb; ++b) {
                if (band_empty[b]) continue;
                const int prc = band_prc0[b] + precno;
                const int n = prc_cw[prc] * prc_ch[prc];
                // opj_tgt_reset on both trees; numsegs = real_num_segs = 0 for the precinct's code-blocks
                long long nn = 0;
                { int w = prc_cw[prc], h = prc_ch[prc];
                  if (w * h > 0) for (;;) { nn += (long long)w * h; if (w * h <= 1) break; w = (w + 1) / 2; h = (h + 1) / 2; } }
                const long long n0 = prc_node0[prc];
                for (long long i = 0; i < nn; ++i) {
                    tgt_incl_value[n0 + i] = 999; tgt_incl_low[n0 + i] = 0;
                    tgt_imsb_value[n0 + i] = 999; tgt_imsb_low[n0 + i] = 0;
                }
                for (int i = 0; i < n; ++i) cb_numsegs[prc_cb0[prc] + i] = 0;
            }
        }
        // ---- opj_t2_read_packet_header
        const OPJ_BYTE *cur = src + pos;
        const long long remaining = maxlen - pos;
        if (sop) {
            if (remaining < 6) { EJ_ERR(err, E_SOP); }
            else if (cur[0] != 0xff || cur[1] != 0x91) { EJ_ERR(err, E_SOP); }
            else cur += 6;
        }
        ej_bio bio;
        ej_bio_init_dec(&bio, cur, (OPJ_UINT32)(src + maxlen - cur));
        OPJ_UINT32 present = ej_bio_read(&bio, 1);
        if (!present) {
            ej_bio_inalign(&bio);
            const OPJ_BYTE *hd = cur + (bio.bp - bio.start);
            if (eph) {
                if ((src + maxlen) - hd < 2) { EJ_ERR(err, E_EPH); return; }
                if (hd[0] != 0xff || hd[1] != 0x92) { EJ_ERR(err, E_EPH); return; }
                hd += 2;
            }
            if (bio.past) EJ_ERR(err, E_PAST_END);
            pos = hd - src;
            continue;
        }
        for (int b = b0; b < b0 + nb; ++b) {
            if (band_empty[b]) continue;
            const int prc = band_prc0[b] + precno;
            const int cw = prc_cw[prc], ch = prc_ch[prc];
            const int ncb = cw * ch;
            ej_tgt incl = { tgt_incl_value + prc_node0[prc], tgt_incl_low + prc_node0[prc], cw, ch };
            ej_tgt imsb = { tgt_imsb_value + prc_node0[prc], tgt_imsb_low + prc_node0[prc], cw, ch };
            for (int cblkno = 0; cblkno < ncb; cblkno++) {
                const int cb = prc_cb0[prc] + cblkno;
                unsigned *slen = seg_len + (long long)cb * segcap;
                int *spasses = seg_passes + (long long)cb * segcap;
                int *smax = seg_max + (long long)cb * segcap;
                int *snew = seg_new + (long long)cb * segcap;
                unsigned *snewlen = seg_newlen + (long long)cb * segcap;
                OPJ_UINT32 included;
                if (!cb_numsegs[cb]) included = ej_tgt_decode(&bio, incl, (OPJ_UINT32)cblkno, layno + 1, err);
                else included = ej_bio_read(&bio, 1);
                if (!included) { cb_numnew[cb] = 0; continue; }
                if (!cb_numsegs[cb]) {
                    OPJ_UINT32 i = 0;
                    while (!ej_tgt_decode(&bio, imsb, (OPJ_UINT32)cblkno, (OPJ_INT32)i, err)) {
                        ++i;
                        if (i > 1100) { EJ_ERR(err, E_IMSB); return; }
                    }
                    const int bn = band_numbps[b];
                    if ((OPJ_UINT32)bn + 1 < i) {
                        cb_numbps[cb] = (OPJ_UINT32)(bn + 1 - (int)i);
                        EJ_ERR(err, E_IMSB);
                    } else {
                        cb_numbps[cb] = (OPJ_UINT32)bn + 1 - i;
                    }
                    cb_numlenbits[cb] = 3;
                }
                cb_numnew[cb] = (int)ej_getnumpasses(&bio);
                OPJ_UINT32 increment = ej_getcommacode(&bio);
                cb_numlenbits[cb] += (int)increment;
                int segno = 0;
                if (!cb_numsegs[cb]) {
                    ej_init_seg(slen, spasses, smax, snew, 0, cblksty, 1);
                } else {
                    segno = cb_numsegs[cb] - 1;
                    if (spasses[segno] == smax[segno]) {
                        ++segno;
                        if (segno >= segcap) { EJ_ERR(err, E_SEGCAP); return; }
                        ej_init_seg(slen, spasses, smax, snew, segno, cblksty, 0);
                    }
                }
                int n = cb_numnew[cb];
                do {
                    int nn = smax[segno] - spasses[segno];
                    snew[segno] = nn < n ? nn : n;
                    OPJ_UINT32 bit_number = (OPJ_UINT32)cb_numlenbits[cb] + ej_floorlog2((OPJ_UINT32)snew[segno]);
                    if (bit_number > 32) { EJ_ERR(err, E_BITNUMBER); return; }
                    snewlen[segno] = ej_bio_read(&bio, bit_number);
                    n -= snew[segno];
                    if (n > 0) {
                        ++segno;
                        if (segno >= segcap) { EJ_ERR(err, E_SEGCAP); return; }
                        ej_init_seg(slen, spasses, smax, snew, segno, cblksty, 0);
                    }
                } while (n > 0);
            }
        }
        if (!ej_bio_inalign(&bio)) { EJ_ERR(err, E_PAST_END); return; }
        const OPJ_BYTE *hd = cur + (bio.bp - bio.start);
        if (bio.past) EJ_ERR(err, E_PAST_END);
        if (eph) {
            if ((src + maxlen) - hd < 2) { EJ_ERR(err, E_EPH); return; }
            if (hd[0] != 0xff || hd[1] != 0x92) { EJ_ERR(err, E_EPH); return; }
            hd += 2;
        }
        if (hd == src + pos) { EJ_ERR(err, E_HDRLEN); return; }
        long long dpos = hd - src;
        // ---- opj_t2_read_packet_data
        for (int b = b0; b < b0 + nb; ++b) {
            if (band_empty[b]) continue;
            const int prc = band_prc0[b] + precno;
            const int ncb = prc_cw[prc] * prc_ch[prc];
            for (int cblkno = 0; cblkno < ncb; ++cblkno) {
                const int cb = prc_cb0[prc] + cblkno;
                if (!cb_numnew[cb]) continue;
                unsigned *slen = seg_len + (long long)cb * segcap;
                int *spasses = seg_passes + (long long)cb * segcap;
                int *smax = seg_max + (long long)cb * segcap;
                int *snew = seg_new + (long long)cb * segcap;
                unsigned *snewlen = seg_newlen + (long long)cb * segcap;
                int s;
                if (!cb_numsegs[cb]) { s = 0; ++cb_numsegs[cb]; }
                else {
                    s = cb_numsegs[cb] - 1;
                    if (spasses[s] == smax[s]) { ++s; ++cb_numsegs[cb]; }
                }
                do {
                    if (dpos + (long long)snewlen[s] > maxlen) { EJ_ERR(err, E_SEG_LONG); return; }
                    unsigned long long ci = EJ_CHUNK(chunk_count);
                    if ((long long)ci >= chunkcap) { EJ_ERR(err, E_CHUNKCAP); return; }
                    chunk_off[ci] = tile_data_off[t] + dpos;
                    chunk_len[ci] = snewlen[s];
                    chunk_next[ci] = -1;
                    // chunks are also tagged with their segment through chunk order + seg lengths
                    if (cb_chunk_tail[cb] < 0) cb_chunk_head[cb] = (long long)ci;
                    else chunk_next[cb_chunk_tail[cb]] = (long long)ci;
                    cb_chunk_tail[cb] = (long long)ci;
                    dpos += snewlen[s];
                    slen[s] += snewlen[s];
                    spasses[s] += snew[s];
                    cb_numnew[cb] -= snew[s];
                    if (cb_numnew[cb] > 0) { ++s; ++cb_numsegs[cb]; }
                } while (cb_numnew[cb] > 0);
            }
        }
        pos = dpos;
    }
    if (pos != maxlen) EJ_ERR(err, E_TRAILING);
}

#endif
