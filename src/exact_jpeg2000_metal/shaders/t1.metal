// Tier-1 on the GPU: OpenJPEG 2.5.4's per-code-block decode (t1.c opj_t1_decode_cblk and
// opj_t1_clbl_decode_processor, whole-tile case), around the passes generated from t1.c (t1_port.h,
// tools/gen_t1_metal.py). A port of exact-gpu-jpeg2000's t1_decode kernel (_kernels.cu), line by line; the comments
// follow it. OpenJPEG is BSD-2-clause: licenses/OpenJPEG-LICENSE.txt, licenses/OpenJPEG-file-notices.txt.
//
// Compiled with T1_CPW code-blocks per SIMD group (32 lanes; the host checks the width):
// - T1_CPW 1 (t1_decode_wpb): the first lane decodes a code-block, the group's 32 lanes clear its scratch and write
//   its output; code-blocks are taken from a queue;
// - T1_CPW 32 with T1_LANES 32 (t1_decode_il): every lane decodes its own code-block, the 32 lanes' scratch arrays
//   interleaved (element i of lane L at base + i * 32 + L), so lanes at the same loop position share memory
//   transactions; code-blocks at a fixed stride. No lane waits for another, so there is no barrier;
// - T1_CPW 8 (t1_decode_wpb8): eight code-blocks per SIMD group, groups of four lanes, the first decodes; the
//   barriers are whole-SIMD (see the loop);
// - T1_CPW 1 with T1_SMEM (t1_decode_smem, and t1_decode_smem16 with T1_DATA_T short): as wpb, with the scratch
//   arrays in threadgroup memory (a threadgroup is one SIMD group); short storage only for code-blocks whose
//   magnitudes stay below 2^14 (the host decides, as the CUDA library does).
#include <metal_stdlib>
using namespace metal;

typedef uint OPJ_UINT32;
typedef int OPJ_INT32;
typedef uchar OPJ_BYTE;
typedef ushort OPJ_UINT16;
typedef short OPJ_INT16;
typedef int OPJ_BOOL;
typedef uint opj_flag_t;
typedef ulong OPJ_UINT64;
typedef long OPJ_INT64;
#define OPJ_TRUE 1
#define OPJ_FALSE 0
#define INLINE inline __attribute__((always_inline))

#define J2K_CCP_CBLKSTY_LAZY 0x01
#define J2K_CCP_CBLKSTY_RESET 0x02
#define J2K_CCP_CBLKSTY_TERMALL 0x04
#define J2K_CCP_CBLKSTY_VSC 0x08
#define J2K_CCP_CBLKSTY_PTERM 0x10
#define J2K_CCP_CBLKSTY_SEGSYM 0x20

#define MQC_NUMCTXS 19
#define T1_CTX_AS threadgroup     // the MQ contexts (see the generator)
#define T1_TG 32                  // threads per threadgroup (the host launches exactly this)
#define E_BPNO  (1u << 8)    // as _t2_core.h
#define E_PTERM (1u << 11)
#define E_TINY  (1u << 14)   // a dequantised 9/7 value below 2^-90 (see dwt.metal: Apple GPUs flush denormals)

#ifndef T1_CPW
#define T1_CPW 1
#endif
#ifndef T1_LANES
#define T1_LANES 1
#endif
#ifndef T1_DATA_T
#define T1_DATA_T OPJ_INT32
#endif
#if defined(T1_SMEM) && T1_CPW == 1
#define T1_WSYNC() simdgroup_barrier(mem_flags::mem_threadgroup)
#ifdef T1_SMEM16
#define T1_KERNEL t1_decode_smem16
#else
#define T1_KERNEL t1_decode_smem
#endif
#elif T1_CPW == 1
#define T1_WSYNC() simdgroup_barrier(mem_flags::mem_device)
#define T1_KERNEL t1_decode_wpb
#elif T1_CPW == 8
#define T1_WSYNC() simdgroup_barrier(mem_flags::mem_device)
#define T1_KERNEL t1_decode_wpb8
#elif T1_CPW == 32
#define T1_WSYNC() ((void)0)
#define T1_KERNEL t1_decode_il
#else
#error "T1_CPW: 1, 8 or 32"
#endif
#ifdef T1_SMEM
#define T1_AS threadgroup     // where the scratch arrays live
#else
#define T1_AS device
#endif

typedef struct opj_mqc {
    OPJ_UINT32 c;
    OPJ_UINT32 a;
    OPJ_UINT32 ct;
    OPJ_UINT32 end_of_byte_stream_counter;
    device const OPJ_BYTE *bp;
    device const OPJ_BYTE *start;
    device const OPJ_BYTE *end;
    T1_CTX_AS OPJ_BYTE *ctxs;          // this thread's 19 contexts, a slice of threadgroup memory (as in CUDA)
    T1_CTX_AS OPJ_BYTE *curctx;
    constant OPJ_BYTE *lut_ctxno_zc_orient;
} opj_mqc_t;

// Lane-interleaved pointer (see _kernels.cu): element i of lane L at base + i * T1_LANES + L; indexing and pointer
// arithmetic scale by T1_LANES, so the ported OpenJPEG expressions are used unchanged.
template <typename T> struct LP {
    T1_AS T *p;
    INLINE LP() {}
    INLINE LP(T1_AS T *q) : p(q) {}
    INLINE T1_AS T &operator[](long i) const { return p[i * T1_LANES]; }
    INLINE T1_AS T &operator*() const { return *p; }
    INLINE LP operator+(long i) const { return LP(p + i * T1_LANES); }
    INLINE LP operator-(long i) const { return LP(p - i * T1_LANES); }
    INLINE thread LP &operator+=(long i) thread { p += i * T1_LANES; return *this; }
    INLINE thread LP &operator-=(long i) thread { p -= i * T1_LANES; return *this; }
    INLINE thread LP &operator++() thread { p += T1_LANES; return *this; }
    INLINE LP operator++(int) thread { LP t = *this; p += T1_LANES; return t; }
    INLINE thread LP &operator--() thread { p -= T1_LANES; return *this; }
    INLINE long operator-(const LP o) const { return (p - o.p) / T1_LANES; }
};
typedef LP<T1_DATA_T> DATAP;
typedef LP<opj_flag_t> FLAGP;

typedef struct opj_t1 {
    opj_mqc_t mqc;
    DATAP data;
    FLAGP flags;
    OPJ_UINT32 w;
    OPJ_UINT32 h;
    int cinfo;
} opj_t1_t;

#include "t1_port.h"

// MQ decoder initialisation (mqc.c). The gathered code-block buffer has 0xFF 0xFF after every segment, which is
// exactly what opj_mqc_init_dec_common writes there (and restores afterwards), so no write is needed here.
static void ej_mqc_resetstates(thread opj_mqc_t *mqc)
{
    for (int i = 0; i < MQC_NUMCTXS; i++) mqc->ctxs[i] = 0;
}
static void ej_mqc_setstate(thread opj_mqc_t *mqc, OPJ_UINT32 ctxno, OPJ_UINT32 msb, OPJ_INT32 prob)
{
    mqc->ctxs[ctxno] = (OPJ_BYTE)(msb + (OPJ_UINT32)(prob << 1));
}
static void ej_mqc_init_dec(thread opj_mqc_t *mqc, device const OPJ_BYTE *bp, OPJ_UINT32 len)
{
    mqc->start = bp;
    mqc->end = bp + len;
    mqc->bp = bp;
    opj_mqc_setcurctx(mqc, 0);
    mqc->end_of_byte_stream_counter = 0;
    if (len == 0) {
        mqc->c = 0xff << 16;
    } else {
        mqc->c = (OPJ_UINT32)(*mqc->bp << 16);
    }
    opj_mqc_bytein_macro(mqc, mqc->c, mqc->ct);
    mqc->c <<= 7;
    mqc->ct -= 7;
    mqc->a = 0x8000;
}
static void ej_mqc_raw_init_dec(thread opj_mqc_t *mqc, device const OPJ_BYTE *bp, OPJ_UINT32 len)
{
    mqc->start = bp;
    mqc->end = bp + len;
    mqc->bp = bp;
    mqc->c = 0;
    mqc->ct = 0;
}

#define T1_DATA_CAP 4096
#define T1_FLAGS_CAP 3080

struct T1Params {
    int ncb;
    int smem_data_words;     // T1_SMEM: 32-bit words of the data array (the flags follow)
};

// Tier-1, T1_CPW code-blocks per SIMD group. Inputs per code-block: rectangle size (w, h), band number, numbps (as
// Tier-2 decoded it, uint32 semantics), segment lengths and pass counts, and the gathered data (segments laid end to
// end, each followed by FF FF). Output: the coefficients /2 (reversible, C truncation) after ROI scaling, or for the
// 9/7 the bits of (float)coefficient * (0.5f * band stepsize), into the tile component buffer at OpenJPEG's subband
// position.
kernel void T1_KERNEL(
    device const int *cb_order [[buffer(0)]], device const int *cb_w [[buffer(1)]],
    device const int *cb_h [[buffer(2)]], device const int *cb_band [[buffer(3)]],
    device const uint *cb_numbps [[buffer(4)]], device const int *cb_nsegs [[buffer(5)]],
    device const int *cb_seg0 [[buffer(6)]], device const uint *seg_len [[buffer(7)]],
    device const int *seg_passes [[buffer(8)]], device const long *cb_data_off [[buffer(9)]],
    device const OPJ_BYTE *gathered [[buffer(10)]], device const int *cb_style [[buffer(11)]],
    device const int *cb_roishift [[buffer(12)]], device const int *cb_reversible [[buffer(13)]],
    device const float *cb_halfstep [[buffer(14)]], device const long *cb_out [[buffer(15)]],
    device const int *cb_stride [[buffer(16)]], device int *out [[buffer(17)]],
    device int *scratch_data [[buffer(18)]], device uint *scratch_flags [[buffer(19)]],
    device atomic_uint *err [[buffer(20)]], device atomic_int *t1_queue [[buffer(21)]],
    constant T1Params &P [[buffer(22)]],
#ifdef T1_SMEM
    threadgroup uint *t1_smem [[threadgroup(0)]],
#endif
    uint gid [[thread_position_in_grid]], uint gsize [[threads_per_grid]],
    uint simd_lane [[thread_index_in_simdgroup]], uint tg_tid [[thread_index_in_threadgroup]])
{
    threadgroup OPJ_BYTE s_ctxs[T1_TG * 20];
    const int ncb = P.ncb;
    const int T1_G = 32 / T1_CPW;
    const int slot = (int)(gid / (uint)T1_G);
    const int nslots = (int)(gsize / (uint)T1_G);
    const OPJ_UINT32 lane = simd_lane % (uint)T1_G, NLW = (OPJ_UINT32)T1_G;
    opj_t1_t t1s;
    thread opj_t1_t *t1 = &t1s;
    thread opj_mqc_t *mqc = &(t1->mqc);
    mqc->ctxs = s_ctxs + tg_tid * 20;
#ifdef T1_SMEM
    t1->data = DATAP((threadgroup T1_DATA_T *)t1_smem);
    t1->flags = FLAGP(t1_smem + P.smem_data_words);
    (void)scratch_data; (void)scratch_flags;
#else
    {
        const long grp = slot / T1_LANES, sub = slot % T1_LANES;
        t1->data = DATAP(scratch_data + grp * (long)T1_DATA_CAP * T1_LANES + sub);
        t1->flags = FLAGP(scratch_flags + grp * (long)T1_FLAGS_CAP * T1_LANES + sub);
    }
#endif
    t1->cinfo = 0;
    // code-blocks in cb_order: sorted on the host (passes, bit-planes, size; longest first). With one code-block per
    // SIMD group they are taken from a queue: each group starts on its own and then takes the next one not yet
    // taken (t1_queue, zeroed by the host for this launch); otherwise at a fixed stride. The order changes nothing
    // in any block's own decode.
    // Every lane of a SIMD group runs the same iterations and reaches every barrier (T1_WSYNC is a whole-SIMD
    // barrier; Metal has none for part of a group), so with several code-blocks per group the phases (clear,
    // decode, ROI, output) are guarded by flags instead of being skipped; a group with nothing to do waits.
    for (int k = slot;;) {
#if T1_CPW == 32
        if (k >= ncb) break;                          // no barriers: each lane on its own
#else
        if (!simd_any(k < ncb)) break;
#endif
        const bool have = k < ncb;
        const int cb = have ? cb_order[k] : 0;
        const OPJ_UINT32 w = have ? (OPJ_UINT32)cb_w[cb] : 0U, h = have ? (OPJ_UINT32)cb_h[cb] : 0U;
        const bool live = (w != 0 && h != 0);
        const OPJ_UINT32 orient = live ? (OPJ_UINT32)cb_band[cb] : 0U;
        const OPJ_UINT32 cblksty = live ? (OPJ_UINT32)cb_style[cb] : 0U;
        const OPJ_UINT32 roishift = live ? (OPJ_UINT32)cb_roishift[cb] : 0U;
        const OPJ_UINT32 numbps = live ? cb_numbps[cb] : 0U;
        OPJ_INT32 bpno_plus_one = (OPJ_INT32)(roishift + numbps);
        const int nsegs = live ? cb_nsegs[cb] : 0;
        const bool dec = live && bpno_plus_one < 31;
        if (live) {
            // opj_t1_allocate_buffers (the same final contents; the group's lanes share the stores)
            for (OPJ_UINT32 i = lane; i < w * h; i += NLW) t1->data[i] = 0;
            {
                OPJ_UINT32 flags_stride = w + 2U;
                OPJ_UINT32 flags_height = (h + 3U) / 4U;
                OPJ_UINT32 flagssize = (flags_height + 2U) * flags_stride;
                const OPJ_UINT32 top = 0, bot = (flags_height + 1) * flags_stride, part = flags_height * flags_stride;
                OPJ_UINT32 v = 0;
                if (h % 4 == 1) v |= T1_PI_1 | T1_PI_2 | T1_PI_3;
                else if (h % 4 == 2) v |= T1_PI_2 | T1_PI_3;
                else if (h % 4 == 3) v |= T1_PI_3;
                // zeros, then the guard rows above and below and the partial last stripe (rows written once each)
                for (OPJ_UINT32 i = lane; i < flagssize; i += NLW) {
                    opj_flag_t f = 0;
                    if (i < top + flags_stride || (i >= bot && i < bot + flags_stride))
                        f = (T1_PI_0 | T1_PI_1 | T1_PI_2 | T1_PI_3);
                    else if ((h % 4) && i >= part && i < part + flags_stride)
                        f = v;
                    t1->flags[i] = f;
                }
                t1->w = w;
                t1->h = h;
            }
            // opj_t1_decode_cblk
            mqc->lut_ctxno_zc_orient = g_lut_ctxno_zc + (orient << 9);
            if (!dec && lane == 0) atomic_fetch_or_explicit(err, E_BPNO, memory_order_relaxed);  // OpenJPEG skips it
        }
        T1_WSYNC();               // the cleared arrays, visible to lane 0
        if (dec && lane == 0) {
            OPJ_UINT32 passtype = 2;
            ej_mqc_resetstates(mqc);
            ej_mqc_setstate(mqc, T1_CTXNO_UNI, 0, 46);
            ej_mqc_setstate(mqc, T1_CTXNO_AGG, 0, 3);
            ej_mqc_setstate(mqc, T1_CTXNO_ZC, 0, 4);
            if (nsegs > 0) {
                device const OPJ_BYTE *cblkdata = gathered + cb_data_off[cb];
                ulong idx = 0;
                const int s0 = cb_seg0[cb];
                for (int segno = 0; segno < nsegs; ++segno) {
                    const OPJ_UINT32 len = seg_len[s0 + segno];
                    const int real_num_passes = seg_passes[s0 + segno];
                    OPJ_BYTE type = ((bpno_plus_one <= ((OPJ_INT32)(numbps)) - 4) && (passtype < 2) &&
                                     (cblksty & J2K_CCP_CBLKSTY_LAZY)) ? T1_TYPE_RAW : T1_TYPE_MQ;
                    if (type == T1_TYPE_RAW) ej_mqc_raw_init_dec(mqc, cblkdata + idx, len);
                    else ej_mqc_init_dec(mqc, cblkdata + idx, len);
                    idx += (ulong)len + 2;                // + the FF FF after each segment
                    for (int passno = 0; (passno < real_num_passes) && (bpno_plus_one >= 1); ++passno) {
                        switch (passtype) {
                        case 0:
                            if (type == T1_TYPE_RAW) opj_t1_dec_sigpass_raw(t1, bpno_plus_one, (OPJ_INT32)cblksty);
                            else opj_t1_dec_sigpass_mqc(t1, bpno_plus_one, (OPJ_INT32)cblksty);
                            break;
                        case 1:
                            if (type == T1_TYPE_RAW) opj_t1_dec_refpass_raw(t1, bpno_plus_one);
                            else opj_t1_dec_refpass_mqc(t1, bpno_plus_one);
                            break;
                        case 2:
                            opj_t1_dec_clnpass(t1, bpno_plus_one, (OPJ_INT32)cblksty);
                            break;
                        }
                        if ((cblksty & J2K_CCP_CBLKSTY_RESET) && type == T1_TYPE_MQ) {
                            ej_mqc_resetstates(mqc);
                            ej_mqc_setstate(mqc, T1_CTXNO_UNI, 0, 46);
                            ej_mqc_setstate(mqc, T1_CTXNO_AGG, 0, 3);
                            ej_mqc_setstate(mqc, T1_CTXNO_ZC, 0, 4);
                        }
                        if (++passtype == 3) {
                            passtype = 0;
                            bpno_plus_one--;
                        }
                    }
                }
                // PTERM check (OpenJPEG only warns; we decline) on the last segment's decoder
                if (cblksty & J2K_CCP_CBLKSTY_PTERM) {
                    if (mqc->bp + 2 < mqc->end || mqc->end_of_byte_stream_counter > 2)
                        atomic_fetch_or_explicit(err, E_PTERM, memory_order_relaxed);
                }
            }
        }                                             // lane 0
        T1_WSYNC();               // the decoded coefficients, visible to every lane
        // opj_t1_clbl_decode_processor: ROI scaling, then /2 into the tile buffer (each element on its own)
        DATAP datap = t1->data;
        if (dec && roishift) {
            if (roishift >= 31) {
                for (OPJ_UINT32 i = lane; i < w * h; i += NLW) datap[i] = 0;
            } else {
                OPJ_INT32 thresh = 1 << roishift;
                for (OPJ_UINT32 i = lane; i < w * h; i += NLW) {
                    OPJ_INT32 val = datap[i];
                    OPJ_INT32 mag = abs(val);
                    if (mag >= thresh) {
                        mag >>= roishift;
                        datap[i] = val < 0 ? -mag : mag;
                    }
                }
            }
        }
        T1_WSYNC();
        if (dec) {
            device int *tiledp = out + cb_out[cb];
            const int stride = cb_stride[cb];
            if (cb_reversible[cb]) {
                for (OPJ_UINT32 j = 0; j < h; ++j)
                    for (OPJ_UINT32 i = lane; i < w; i += NLW) tiledp[(long)j * stride + i] = datap[j * w + i] / 2;
            } else {
                // irreversible: OPJ_FLOAT32 tmp = ((OPJ_FLOAT32)(*datap)) * stepsize, stepsize = 0.5f *
                // band->stepsize (computed on the host); the float's bits go into the int32 tile buffer, as
                // OpenJPEG does. One rounding for the conversion and one for the product (see the self-check).
                // The result is checked like every 9/7 value (dwt.metal): not zero and below 2^-90 declines the file.
                const float st = cb_halfstep[cb];
                bool tiny = false;
                for (OPJ_UINT32 j = 0; j < h; ++j)
                    for (OPJ_UINT32 i = lane; i < w; i += NLW) {
                        const float fv = (float)datap[j * w + i] * st;
                        tiny = tiny || (fv != 0.0f && fabs(fv) < 0x1p-90f);
                        tiledp[(long)j * stride + i] = as_type<int>(fv);
                    }
                if (tiny) atomic_fetch_or_explicit(err, E_TINY, memory_order_relaxed);
            }
        }
        T1_WSYNC();               // the scratch is cleared for the next block only after this
#if T1_CPW == 1
        // the next code-block of this group: one atomic per group, its value broadcast to the group's lanes
        int n = 0;
        if (simd_lane == 0) n = atomic_fetch_add_explicit(t1_queue, 1, memory_order_relaxed);
        k = nslots + simd_broadcast(n, 0);
#else
        k += nslots;
#endif
    }
}
