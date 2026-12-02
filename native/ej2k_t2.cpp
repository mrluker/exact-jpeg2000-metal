// ej2k_t2: Tier-2 on the CPU, the native helper of exact-gpu-jpeg2000.
// Ported from OpenJPEG 2.5.4 (t2.c, bio.c, tgt.c, through _t2_core.h), BSD 2-clause: see
// licenses/OpenJPEG-LICENSE.txt and licenses/OpenJPEG-file-notices.txt.
// The same source as the GPU kernel t2_decode (_t2_core.h), compiled as host code; tiles one after another, or on several threads.
// Build: tools/build_native.bat (MSVC, Windows) or tools/build_native.sh (GCC or Clang, Linux and macOS).
// Loaded by _native.py through ctypes.
#include <stdint.h>
#include <string.h>
#include <atomic>
#include <thread>
#include <vector>
typedef unsigned int OPJ_UINT32;
typedef int OPJ_INT32;
typedef unsigned char OPJ_BYTE;
typedef int OPJ_BOOL;
#define OPJ_TRUE 1
#define OPJ_FALSE 0
#define J2K_CCP_CBLKSTY_LAZY 0x01
#define J2K_CCP_CBLKSTY_TERMALL 0x04
#include "../src/exact_jpeg2000_metal/_t2_core.h"

#if defined(_WIN32)
#define EJ_EXPORT extern "C" __declspec(dllexport)
#else
#define EJ_EXPORT extern "C" __attribute__((visibility("default")))
#endif

EJ_EXPORT int ej2k_t2_abi(void) { return 3; }

EJ_EXPORT void ej2k_t2_decode(
    int ntiles, const long long *EJ_RESTRICT tile_data_off, const long long *EJ_RESTRICT tile_data_len,
    const OPJ_BYTE *EJ_RESTRICT tiledata,
    const int *EJ_RESTRICT tile_pk0, const int *EJ_RESTRICT tile_npk, const int *EJ_RESTRICT pk,   
    const int *EJ_RESTRICT tile_tc0, const int *EJ_RESTRICT tile_sop, const int *EJ_RESTRICT tile_eph,
    const int *EJ_RESTRICT tc_res0, const int *EJ_RESTRICT tc_style,
    const int *EJ_RESTRICT res_band0, const int *EJ_RESTRICT res_nbands,
    const int *EJ_RESTRICT band_prc0, const int *EJ_RESTRICT band_empty, const int *EJ_RESTRICT band_numbps,
    const int *EJ_RESTRICT prc_cw, const int *EJ_RESTRICT prc_ch, const int *EJ_RESTRICT prc_cb0,
    const long long *EJ_RESTRICT prc_node0, int *EJ_RESTRICT tgt_incl_value, int *EJ_RESTRICT tgt_incl_low,
    int *EJ_RESTRICT tgt_imsb_value, int *EJ_RESTRICT tgt_imsb_low,
    
    int segcap, unsigned *EJ_RESTRICT cb_numbps, int *EJ_RESTRICT cb_numlenbits, int *EJ_RESTRICT cb_numsegs,
    int *EJ_RESTRICT cb_numnew, unsigned *EJ_RESTRICT seg_len, int *EJ_RESTRICT seg_passes,
    int *EJ_RESTRICT seg_max, int *EJ_RESTRICT seg_new, unsigned *EJ_RESTRICT seg_newlen,
    
    long long chunkcap, unsigned long long *EJ_RESTRICT chunk_count, long long *EJ_RESTRICT chunk_off,
    unsigned *EJ_RESTRICT chunk_len, long long *EJ_RESTRICT chunk_next, long long *EJ_RESTRICT cb_chunk_head,
    long long *EJ_RESTRICT cb_chunk_tail, unsigned *EJ_RESTRICT err)
{
    for (int t = 0; t < ntiles; ++t) {
        ej_t2_tile(t, tile_data_off, tile_data_len, tiledata, tile_pk0, tile_npk, pk, tile_tc0, tile_sop, tile_eph, tc_res0, tc_style, res_band0, res_nbands, band_prc0, band_empty, band_numbps, prc_cw, prc_ch, prc_cb0, prc_node0, tgt_incl_value, tgt_incl_low, tgt_imsb_value, tgt_imsb_low, segcap, cb_numbps, cb_numlenbits, cb_numsegs, cb_numnew, seg_len, seg_passes, seg_max, seg_new, seg_newlen, chunkcap, chunk_count, chunk_off, chunk_len, chunk_next, cb_chunk_head, cb_chunk_tail, err);
    }
}

// Tiles on nthreads threads (each takes the next tile from a shared counter); the results are the same as one tile
// after another (see the host atomics in _t2_core.h). Used for images of several tiles.
EJ_EXPORT void ej2k_t2_decode_mt(int nthreads, 
    int ntiles, const long long *EJ_RESTRICT tile_data_off, const long long *EJ_RESTRICT tile_data_len,
    const OPJ_BYTE *EJ_RESTRICT tiledata,
    const int *EJ_RESTRICT tile_pk0, const int *EJ_RESTRICT tile_npk, const int *EJ_RESTRICT pk,   
    const int *EJ_RESTRICT tile_tc0, const int *EJ_RESTRICT tile_sop, const int *EJ_RESTRICT tile_eph,
    const int *EJ_RESTRICT tc_res0, const int *EJ_RESTRICT tc_style,
    const int *EJ_RESTRICT res_band0, const int *EJ_RESTRICT res_nbands,
    const int *EJ_RESTRICT band_prc0, const int *EJ_RESTRICT band_empty, const int *EJ_RESTRICT band_numbps,
    const int *EJ_RESTRICT prc_cw, const int *EJ_RESTRICT prc_ch, const int *EJ_RESTRICT prc_cb0,
    const long long *EJ_RESTRICT prc_node0, int *EJ_RESTRICT tgt_incl_value, int *EJ_RESTRICT tgt_incl_low,
    int *EJ_RESTRICT tgt_imsb_value, int *EJ_RESTRICT tgt_imsb_low,
    
    int segcap, unsigned *EJ_RESTRICT cb_numbps, int *EJ_RESTRICT cb_numlenbits, int *EJ_RESTRICT cb_numsegs,
    int *EJ_RESTRICT cb_numnew, unsigned *EJ_RESTRICT seg_len, int *EJ_RESTRICT seg_passes,
    int *EJ_RESTRICT seg_max, int *EJ_RESTRICT seg_new, unsigned *EJ_RESTRICT seg_newlen,
    
    long long chunkcap, unsigned long long *EJ_RESTRICT chunk_count, long long *EJ_RESTRICT chunk_off,
    unsigned *EJ_RESTRICT chunk_len, long long *EJ_RESTRICT chunk_next, long long *EJ_RESTRICT cb_chunk_head,
    long long *EJ_RESTRICT cb_chunk_tail, unsigned *EJ_RESTRICT err)
{
    // no exception may cross the C boundary (ctypes): a thread that cannot be started (thread limit) or a failed
    // allocation leaves the remaining tiles to the calling thread, which takes them from the same counter
    std::atomic<int> next(0);
    if (nthreads > ntiles) nthreads = ntiles;
    auto work = [&]() {
        for (int t = next.fetch_add(1); t < ntiles; t = next.fetch_add(1)) {
            ej_t2_tile(t, tile_data_off, tile_data_len, tiledata, tile_pk0, tile_npk, pk, tile_tc0, tile_sop, tile_eph, tc_res0, tc_style, res_band0, res_nbands, band_prc0, band_empty, band_numbps, prc_cw, prc_ch, prc_cb0, prc_node0, tgt_incl_value, tgt_incl_low, tgt_imsb_value, tgt_imsb_low, segcap, cb_numbps, cb_numlenbits, cb_numsegs, cb_numnew, seg_len, seg_passes, seg_max, seg_new, seg_newlen, chunkcap, chunk_count, chunk_off, chunk_len, chunk_next, cb_chunk_head, cb_chunk_tail, err);
        }
    };
    std::vector<std::thread> pool;
    try {
        pool.reserve((size_t)(nthreads > 1 ? nthreads - 1 : 0));
        for (int i = 1; i < nthreads; ++i) pool.emplace_back(work);
    } catch (...) {
    }
    work();
    for (auto &th : pool) th.join();
}

// Per code-block, from the Tier-2 results: its gathered bytes (segment lengths + 2 per segment, the FF FF after each),
// their exclusive prefix sum (where the gather writes it) and its coding passes. Segments past segcap do not count
// (as numpy's arange(segcap) < numsegs). Returns the total bytes.
EJ_EXPORT long long ej2k_cb_sizes(int ncb, int segcap, const int *cb_numsegs, const unsigned *seg_len,
                                  const int *seg_passes, long long *cbb, long long *dst, long long *passes)
{
    long long acc = 0;
    for (int cb = 0; cb < ncb; ++cb) {
        int n = cb_numsegs[cb];
        if (n > segcap) n = segcap;
        long long b = 0, p = 0;
        for (int s = 0; s < n; ++s) {
            b += (long long)seg_len[(long long)cb * segcap + s] + 2;
            p += seg_passes[(long long)cb * segcap + s];
        }
        cbb[cb] = b;
        dst[cb] = acc;
        passes[cb] = p;
        acc += b;
    }
    return acc;
}

// One stable counting-sort pass of order[] by key[order[i]] (ascending), through tmp.
static void ej_count_pass(int n, const long long *key, int *order, int *tmp)
{
    long long lo = key[0], hi = key[0];
    for (int i = 1; i < n; ++i) { if (key[i] < lo) lo = key[i]; if (key[i] > hi) hi = key[i]; }
    std::vector<int> cnt((size_t)(hi - lo) + 2, 0);
    for (int i = 0; i < n; ++i) cnt[(size_t)(key[order[i]] - lo) + 1]++;
    for (size_t k = 1; k < cnt.size(); ++k) cnt[k] += cnt[k - 1];
    for (int i = 0; i < n; ++i) tmp[cnt[(size_t)(key[order[i]] - lo)]++] = order[i];
    memcpy(order, tmp, sizeof(int) * (size_t)n);
}

// The Tier-1 launch order: the permutation numpy.lexsort((h, w, nbps, -passes)) gives (passes descending, then
// bit-planes, width and height ascending, ties by index), by four stable counting-sort passes, least significant key
// first. Keys are small integers. Returns 0, or -1 when a key's range is too wide for counting (the caller sorts).
static int ej_t1_order(int ncb, const int *w, const int *h, const unsigned *nbps, const long long *passes,
                       int *order)
{
    if (ncb <= 0) return 0;
    std::vector<long long> key((size_t)ncb);
    std::vector<int> tmp((size_t)ncb);
    for (int i = 0; i < ncb; ++i) order[i] = i;
    for (int k = 0; k < 4; ++k) {
        long long lo = 0, hi = 0;
        for (int i = 0; i < ncb; ++i) {
            const long long v = k == 0 ? h[i] : k == 1 ? w[i] : k == 2 ? (long long)nbps[i] : -passes[i];
            key[(size_t)i] = v;
            if (i == 0 || v < lo) lo = v;
            if (i == 0 || v > hi) hi = v;
        }
        if (hi - lo > (1LL << 24)) return -1;
        ej_count_pass(ncb, key.data(), order, tmp.data());
    }
    return 0;
}

// Gather on the CPU (same logic as the gather_cblk kernel): per code-block, its chunks concatenated and split into
// segments, with FF FF after each segment (what opj_mqc_init_dec_common writes there).
EJ_EXPORT void ej2k_gather(
    int ncb, const long long *cb_chunk_head, const long long *chunk_next, const long long *chunk_off,
    const unsigned *chunk_len, const OPJ_BYTE *tiledata, const int *cb_numsegs, int segcap,
    const unsigned *seg_len, const long long *cb_dst, OPJ_BYTE *dst)
{
    for (int cb = 0; cb < ncb; ++cb) {
        const int nsegs = cb_numsegs[cb];
        if (nsegs <= 0) continue;
        OPJ_BYTE *o = dst + cb_dst[cb];
        long long ch = cb_chunk_head[cb];
        unsigned in_chunk = 0;
        for (int s = 0; s < nsegs; ++s) {
            unsigned need = seg_len[(long long)cb * segcap + s];
            while (need > 0 && ch >= 0) {
                const unsigned avail = chunk_len[ch] - in_chunk;
                const unsigned k = avail < need ? avail : need;
                const OPJ_BYTE *sp = tiledata + chunk_off[ch] + in_chunk;
                memcpy(o, sp, k);
                o += k;
                need -= k;
                in_chunk += k;
                if (in_chunk == chunk_len[ch]) { ch = chunk_next[ch]; in_chunk = 0; }
            }
            o[0] = 0xFF;
            o[1] = 0xFF;
            o += 2;
        }
    }
}

// The exported entry: a failed allocation (std::bad_alloc) must not cross the C boundary; -1 makes the caller sort
// with numpy.lexsort instead.
EJ_EXPORT int ej2k_t1_order(int ncb, const int *w, const int *h, const unsigned *nbps, const long long *passes,
                            int *order)
{
    try {
        return ej_t1_order(ncb, w, h, nbps, passes, order);
    } catch (...) {
        return -1;
    }
}
