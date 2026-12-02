// The inverse wavelets (5/3 integer, 9/7 float), the inverse colour transforms (RCT, ICT), the DC level shift, the
// clamp and the copy into the image: ports of exact-gpu-jpeg2000's kernels (_kernels.cu), which follow OpenJPEG
// 2.5.4's dwt.c (opj_dwt_decode_tile, opj_idwt53_h/_v, opj_v8dwt_decode), mct.c (opj_mct_decode,
// opj_mct_decode_real) and tcd.c (opj_tcd_dc_level_shift_decode). BSD-2-clause: licenses/OpenJPEG-LICENSE.txt and
// licenses/OpenJPEG-file-notices.txt.
//
// Float arithmetic: every add and multiply is one IEEE single-precision rounding to nearest, never fused (the bridge
// compiles with MTLMathModeSafe and "#pragma METAL fp contract(off)"; the self-check verifies it), in OpenJPEG's
// order. Apple GPUs flush denormal results to zero where OpenJPEG on the CPU keeps them, so every float result is
// checked: a value that is not zero and below 2^-90 in magnitude sets E_TINY and the file goes to OpenJPEG. While
// every operand is zero or at least 2^-90, a sum is zero or at least 2^-113 (its operands are multiples of 2^-113)
// and a product by one of the constants at least 2^-95, so no denormal can arise before the first E_TINY.
#include <metal_stdlib>
using namespace metal;

#define E_OVERFLOW (1u << 13)   // as _t2_core.h / _host.ERR_NAMES
#define E_TINY     (1u << 14)

// ---------------------------------------------------------------------------------------------------------
// The 5/3 lifting steps. The sums are int32 as in dwt.c; when one leaves the int32 range, OpenJPEG's own code paths
// disagree (its SIMD and plain C code use different formulas at the ends of a line, equal only without overflow),
// so the file is declined (E_OVERFLOW).
static inline int ej53_lo(int s, int a, int b, device atomic_uint *err)
{
    const long t = (long)a + b + 2;
    if (t != (long)(int)t) atomic_fetch_or_explicit(err, E_OVERFLOW, memory_order_relaxed);
    return (int)((uint)s - (uint)((int)t >> 2));
}
static inline int ej53_hi(int d, int a, int b, device atomic_uint *err)
{
    const long t = (long)a + b;
    if (t != (long)(int)t) atomic_fetch_or_explicit(err, E_OVERFLOW, memory_order_relaxed);
    return (int)((uint)d + (uint)((int)t >> 1));
}

// One line: the lifting steps of opj_idwt53_h / opj_idwt53_v (and their cas0 / cas1 / len 1 / len 2 cases), as the
// two passes they compute: first every low (s) sample, then every high (d) sample from the new s.
static void ej_idwt53_line(device const int *in_low, device const int *in_high, long lstep, int sn, int dn, int cas,
                           device int *out, long ostep, device atomic_uint *err)
{
    const int len = sn + dn;
    if (cas == 0) {
        if (len <= 1) {
            if (len == 1) out[0] = in_low[0];      // unmodified value
            return;
        }
        for (int i = 0; i < sn; ++i) {
            const int dl = in_high[(i > 0 ? i - 1 : 0) * lstep];
            const int dr = in_high[(i < dn ? i : dn - 1) * lstep];
            out[(2 * i) * ostep] = ej53_lo(in_low[i * lstep], dl, dr, err);
        }
        for (int i = 0; i < dn; ++i) {
            const int sl = out[(2 * i) * ostep];
            const int sr = out[(2 * (i + 1 < sn ? i + 1 : sn - 1)) * ostep];
            out[(2 * i + 1) * ostep] = ej53_hi(in_high[i * lstep], sl, sr, err);
        }
    } else {
        if (len == 1) {
            out[0] = in_low[0] / 2;                // tiledp[0] /= 2 (C truncation); sn = 0 so this is the sample
            return;
        }
        for (int i = 0; i < sn; ++i) {
            const int d0 = in_high[i * lstep];
            const int d1 = in_high[(i + 1 < dn ? i + 1 : dn - 1) * lstep];
            out[(2 * i + 1) * ostep] = ej53_lo(in_low[i * lstep], d0, d1, err);
        }
        for (int i = 0; i < dn; ++i) {
            const int sl = out[(2 * (i > 0 ? i - 1 : 0) + 1) * ostep];
            const int sr = out[(2 * (i < sn ? i : sn - 1) + 1) * ostep];
            out[(2 * i) * ostep] = ej53_hi(in_high[i * lstep], sl, sr, err);
        }
    }
}

struct LineJobs {
    int njobs;
    int vertical;       // 0: line = row k (element step 1); 1: line = column k (element step = stride)
};

// One thread per line (row or column) of every tile component that has this level: the line is lifted into tmp
// (same layout as buf) and copied back. Per tile component: offset, stride, length of the line, sn, cas.
kernel void idwt53_lines(device int *buf [[buffer(0)]], device int *tmp [[buffer(1)]],
                         device const int *job_tc [[buffer(2)]], device const int *job_k [[buffer(3)]],
                         device const long *tc_off [[buffer(4)]], device const int *tc_stride [[buffer(5)]],
                         device const int *tc_len [[buffer(6)]], device const int *tc_sn [[buffer(7)]],
                         device const int *tc_cas [[buffer(8)]], device atomic_uint *err [[buffer(9)]],
                         constant LineJobs &J [[buffer(10)]], uint j [[thread_position_in_grid]])
{
    if ((int)j >= J.njobs) return;
    const int tc = job_tc[j], k = job_k[j];
    const long stride = tc_stride[tc];
    const int n = tc_len[tc], sn = tc_sn[tc];
    const long base = tc_off[tc] + (J.vertical ? (long)k : (long)k * stride);
    const long st = J.vertical ? stride : 1;
    device int *L = buf + base;
    device int *T = tmp + base;
    ej_idwt53_line(L, L + (long)sn * st, st, sn, n - sn, tc_cas[tc], T, st, err);
    for (int i = 0; i < n; ++i) L[i * st] = T[i * st];
}

// ---------------------------------------------------------------------------------------------------------
// Inverse 9/7 (dwt.c opj_dwt_decode_tile_97 / opj_v8dwt_decode), float, in OpenJPEG's order: scale lows by K and
// highs by two_invK, then four lifting steps  w = w + ((l + r) * c)  and at the end of a line  w = w + (l * (c + c)).
#define EJ_K        1.230174105f
#define EJ_TWO_INVK 1.625732422f
#define EJ_ALPHA    (-1.586134342f)
#define EJ_BETA     (-0.052980118f)
#define EJ_GAMMA    0.882911075f
#define EJ_DELTA    0.443506852f
#define EJ_TINY     0x1p-90f

// a float result: flags E_TINY when it is not zero and below 2^-90 (see the top of this file)
static inline float ej_chk(float v, thread bool &tiny)
{
    tiny = tiny || (v != 0.0f && fabs(v) < EJ_TINY);
    return v;
}

// one lifting step on the interleaved line X (element i at X[i * xs]): updates positions start + 2i for i < nb from
// the other band (first sample at other_start, nother samples); m = min(nb, nother - start), as in opj_v8dwt_decode
static void ej_lift97(device float *X, long xs, int start, int nb, int nother, int other_start, float c,
                      thread bool &tiny)
{
    const int m = min(nb, nother - start);
    const int imax = min(nb, m);
    if (imax >= 1) {
        const float s = ej_chk(X[other_start * xs] + X[(start + 1) * xs], tiny);
        X[start * xs] = ej_chk(X[start * xs] + ej_chk(s * c, tiny), tiny);
        for (int i = 1; i < imax; ++i) {
            const long j = start + 2 * i;
            const float s2 = ej_chk(X[(j - 1) * xs] + X[(j + 1) * xs], tiny);
            X[j * xs] = ej_chk(X[j * xs] + ej_chk(s2 * c, tiny), tiny);
        }
    }
    if (m >= 0 && m < nb) {
        const float c2 = c + c;
        const long j = start + 2 * m;
        X[j * xs] = ej_chk(X[j * xs] + ej_chk(X[(j - 1) * xs] * c2, tiny), tiny);
    }
}

static void ej_idwt97_line(device float *X, long xs, int sn, int dn, int cas, thread bool &tiny)
{
    int a, b;
    if (cas == 0) {
        if (!((dn > 0) || (sn > 1))) return;
        a = 0; b = 1;
    } else {
        if (!((sn > 0) || (dn > 1))) return;
        a = 1; b = 0;
    }
    for (int i = 0; i < sn; ++i) X[(a + 2 * i) * xs] = ej_chk(X[(a + 2 * i) * xs] * EJ_K, tiny);
    for (int i = 0; i < dn; ++i) X[(b + 2 * i) * xs] = ej_chk(X[(b + 2 * i) * xs] * EJ_TWO_INVK, tiny);
    ej_lift97(X, xs, a, sn, dn, b, -EJ_DELTA, tiny);
    ej_lift97(X, xs, b, dn, sn, a, -EJ_GAMMA, tiny);
    ej_lift97(X, xs, a, sn, dn, b, -EJ_BETA, tiny);
    ej_lift97(X, xs, b, dn, sn, a, -EJ_ALPHA, tiny);
}

// one thread per line: interleaved into tmp (same layout as buf), lifted there, copied back
kernel void idwt97_lines(device int *buf [[buffer(0)]], device int *tmp [[buffer(1)]],
                         device const int *job_tc [[buffer(2)]], device const int *job_k [[buffer(3)]],
                         device const long *tc_off [[buffer(4)]], device const int *tc_stride [[buffer(5)]],
                         device const int *tc_len [[buffer(6)]], device const int *tc_sn [[buffer(7)]],
                         device const int *tc_cas [[buffer(8)]], device atomic_uint *err [[buffer(9)]],
                         constant LineJobs &J [[buffer(10)]], uint j [[thread_position_in_grid]])
{
    if ((int)j >= J.njobs) return;
    const int tc = job_tc[j], k = job_k[j];
    const long stride = tc_stride[tc];
    const int n = tc_len[tc], sn = tc_sn[tc], dn = n - sn, cas = tc_cas[tc];
    const long base = tc_off[tc] + (J.vertical ? (long)k : (long)k * stride);
    const long st = J.vertical ? stride : 1;
    device float *L = (device float *)(buf + base);
    device float *T = (device float *)(tmp + base);
    for (int i = 0; i < sn; ++i) T[(cas + 2 * i) * st] = L[i * st];
    for (int i = 0; i < dn; ++i) T[(1 - cas + 2 * i) * st] = L[(sn + i) * st];
    bool tiny = false;
    ej_idwt97_line(T, st, sn, dn, cas, tiny);
    for (int i = 0; i < n; ++i) L[i * st] = T[i * st];
    if (tiny) atomic_fetch_or_explicit(err, E_TINY, memory_order_relaxed);
}

// ---------------------------------------------------------------------------------------------------------
// The finish: inverse colour transform, DC shift, clamp, store into the components (opj_j2k_update_image_data).
// One thread per sample over a compact index space: each tile component with finish work is one range (r0: first
// index of each range, rtc: its tile component). Components 1 and 2 of an MCT tile have no range (the component-0
// thread writes all three). The components are one output buffer: component c starts at byte comp_off[c] and has
// comp_nb[c] bytes per sample (1: uint8/int8 up to 8 bits, 2: up to 16, 4: int32); values are already clamped to
// the component's range, which fits that width.
static inline void ej_store(device uchar *dst, long boff, int nb, long idx, int v)
{
    if (nb == 1) dst[boff + idx] = (uchar)v;
    else if (nb == 2) ((device ushort *)(dst + boff))[idx] = (ushort)v;
    else ((device int *)(dst + boff))[idx] = v;
}

static int ej_range(long i, int nr, device const long *r0)
{
    int lo = 0, hi = nr - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (r0[mid] <= i) lo = mid; else hi = mid - 1;
    }
    return lo;
}

struct FinishParams {
    long total;
    int nr;
};

// level shift with OpenJPEG's float-to-int rule (tcd.c): above (float)INT_MAX -> max, below INT_MIN -> min,
// else clamp(lrintf(v) + shift). lrintf rounds half to even; NaN gives the minimum. A sample of exactly 2^31 is
// declined: lrintf gives INT_MIN with MSVC's 32-bit long but 2^31 with glibc.
static int ej_dc_float(float v, int shift, int lo, int hi, device atomic_uint *err)
{
    if (isnan(v)) return lo;
    if (v > 2147483648.0f) return hi;
    if (v < -2147483648.0f) return lo;
    if (v == 2147483648.0f) { atomic_fetch_or_explicit(err, E_OVERFLOW, memory_order_relaxed); return hi; }
    long r = (long)(int)rint(v) + shift;
    return (int)(r < lo ? lo : (r > hi ? hi : r));
}

kernel void finish(device const int *buf [[buffer(0)]], device const long *r0 [[buffer(1)]],
                   device const int *rtc [[buffer(2)]], device const long *tc_off [[buffer(3)]],
                   device const int *tc_w [[buffer(4)]], device const int *tc_x0 [[buffer(5)]],
                   device const int *tc_y0 [[buffer(6)]], device const int *tc_comp [[buffer(7)]],
                   device const int *tc_mct [[buffer(8)]], device const int *tc_float [[buffer(9)]],
                   device const int *tc_cidx [[buffer(10)]], device const int *dc_shift [[buffer(11)]],
                   device const int *vmin [[buffer(12)]], device const int *vmax [[buffer(13)]],
                   device uchar *dst [[buffer(14)]], device const long *comp_off [[buffer(15)]],
                   device const int *comp_x0 [[buffer(16)]], device const int *comp_y0 [[buffer(17)]],
                   device const int *comp_w [[buffer(18)]], device const int *comp_nb [[buffer(19)]],
                   device atomic_uint *err [[buffer(20)]], constant FinishParams &P [[buffer(21)]],
                   uint gid [[thread_position_in_grid]])
{
    const long ic = (long)gid;
    if (ic >= P.total) return;
    const int r = ej_range(ic, P.nr, r0);
    const int tc = rtc[r];
    const int c = tc_comp[tc];
    const long k = ic - r0[r];
    const long i = tc_off[tc] + k;
    const int w = tc_w[tc];
    const int y = (int)(k / w), x = (int)(k % w);
    if (!tc_float[tc]) {
        if (tc_mct[tc] && tc_cidx[tc] <= 2) {
            if (tc_cidx[tc] != 0) return;             // done by the component-0 thread of this tile
            // opj_mct_decode (RCT)
            const int c0 = buf[i], c1 = buf[tc_off[tc + 1] + k], c2 = buf[tc_off[tc + 2] + k];
            const int g = (int)((uint)c0 - (uint)((c1 + c2) >> 2));
            const int vals[3] = { (int)((uint)c2 + (uint)g), g, (int)((uint)c1 + (uint)g) };
            for (int cc = 0; cc < 3; ++cc) {
                const int tcc = tc + cc;
                const int cg = tc_comp[tcc];
                int o = (int)((uint)vals[cc] + (uint)dc_shift[cg]);
                o = o < vmin[cg] ? vmin[cg] : (o > vmax[cg] ? vmax[cg] : o);
                ej_store(dst, comp_off[cg], comp_nb[cg],
                         (long)(tc_y0[tcc] + y - comp_y0[cg]) * comp_w[cg] + (tc_x0[tcc] + x - comp_x0[cg]), o);
            }
            return;
        }
        int o = (int)((uint)buf[i] + (uint)dc_shift[c]);
        o = o < vmin[c] ? vmin[c] : (o > vmax[c] ? vmax[c] : o);
        ej_store(dst, comp_off[c], comp_nb[c],
                 (long)(tc_y0[tc] + y - comp_y0[c]) * comp_w[c] + (tc_x0[tc] + x - comp_x0[c]), o);
        return;
    }
    if (tc_mct[tc] && tc_cidx[tc] <= 2) {
        if (tc_cidx[tc] != 0) return;
        // opj_mct_decode_real (ICT)
        const float Y = as_type<float>(buf[i]);
        const float U = as_type<float>(buf[tc_off[tc + 1] + k]);
        const float V = as_type<float>(buf[tc_off[tc + 2] + k]);
        bool tiny = false;
        const float rr = ej_chk(Y + ej_chk(V * 1.402f, tiny), tiny);
        const float gg = ej_chk(ej_chk(Y - ej_chk(U * 0.34413f, tiny), tiny) - ej_chk(V * 0.71414f, tiny), tiny);
        const float bb = ej_chk(Y + ej_chk(U * 1.772f, tiny), tiny);
        if (tiny) atomic_fetch_or_explicit(err, E_TINY, memory_order_relaxed);
        const float vals[3] = { rr, gg, bb };
        for (int cc = 0; cc < 3; ++cc) {
            const int tcc = tc + cc;
            const int cg = tc_comp[tcc];
            const int o = ej_dc_float(vals[cc], dc_shift[cg], vmin[cg], vmax[cg], err);
            ej_store(dst, comp_off[cg], comp_nb[cg],
                     (long)(tc_y0[tcc] + y - comp_y0[cg]) * comp_w[cg] + (tc_x0[tcc] + x - comp_x0[cg]), o);
        }
        return;
    }
    const int o = ej_dc_float(as_type<float>(buf[i]), dc_shift[c], vmin[c], vmax[c], err);
    ej_store(dst, comp_off[c], comp_nb[c],
             (long)(tc_y0[tc] + y - comp_y0[c]) * comp_w[c] + (tc_x0[tc] + x - comp_x0[c]), o);
}

// ---------------------------------------------------------------------------------------------------------
// Faster forms of the same arithmetic (exact-gpu-jpeg2000's idwt53_rows_batch / idwt97_rows_batch /
// idwt97_cols_tiled / idwt97_cols_back): each value sees the same operations, operands and order as above.

struct RowJobs {
    int njobs;
};

// rows, 5/3: one threadgroup per (tile component, row), the row interleaved in threadgroup memory (rows of at most
// 8,192 samples: 32 KB)
kernel void idwt53_rows_tg(device int *buf [[buffer(0)]], device const int *job_tc [[buffer(1)]],
                           device const int *job_y [[buffer(2)]], device const long *tc_off [[buffer(3)]],
                           device const int *tc_stride [[buffer(4)]], device const int *tc_rw [[buffer(5)]],
                           device const int *tc_sn [[buffer(6)]], device const int *tc_cas [[buffer(7)]],
                           device atomic_uint *err [[buffer(8)]], constant RowJobs &J [[buffer(9)]],
                           threadgroup int *X [[threadgroup(0)]],
                           uint jb [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                           uint nt [[threads_per_threadgroup]])
{
    const int tc = job_tc[jb];
    device int *row = buf + tc_off[tc] + (long)job_y[jb] * tc_stride[tc];
    const int rw = tc_rw[tc], sn = tc_sn[tc], cas = tc_cas[tc], dn = rw - sn;
    for (int i = t; i < sn; i += nt) X[cas + 2 * i] = row[i];
    for (int i = t; i < dn; i += nt) X[1 - cas + 2 * i] = row[sn + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (cas == 0) {
        if (rw > 1) {
            for (int i = t; i < sn; i += nt) {
                const int dl = X[2 * (i > 0 ? i - 1 : 0) + 1];
                const int dr = X[2 * (i < dn ? i : dn - 1) + 1];
                X[2 * i] = ej53_lo(X[2 * i], dl, dr, err);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = t; i < dn; i += nt) {
                const int sl = X[2 * i];
                const int sr = X[2 * (i + 1 < sn ? i + 1 : sn - 1)];
                X[2 * i + 1] = ej53_hi(X[2 * i + 1], sl, sr, err);
            }
        }
    } else {
        if (rw == 1) {
            if (t == 0) X[0] = X[0] / 2;
        } else {
            for (int i = t; i < sn; i += nt) {
                const int d0 = X[2 * i];
                const int d1 = X[2 * (i + 1 < dn ? i + 1 : dn - 1)];
                X[2 * i + 1] = ej53_lo(X[2 * i + 1], d0, d1, err);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = t; i < dn; i += nt) {
                const int sl = X[2 * (i > 0 ? i - 1 : 0) + 1];
                const int sr = X[2 * (i < sn ? i : sn - 1) + 1];
                X[2 * i] = ej53_hi(X[2 * i], sl, sr, err);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = t; i < rw; i += nt) row[i] = X[i];
}

// one 9/7 lifting step, every position of it in parallel by the threadgroup (threadgroup-memory line)
static void ej_lift97_tg(threadgroup float *X, int start, int nb, int nother, int other_start, float c, uint t,
                         uint nt, thread bool &tiny)
{
    const int m = min(nb, nother - start);
    const int imax = min(nb, m);
    for (int i = t; i < imax; i += nt) {
        const int j = start + 2 * i;
        const float l = (i == 0) ? X[other_start] : X[j - 1];
        const float s = ej_chk(l + X[j + 1], tiny);
        X[j] = ej_chk(X[j] + ej_chk(s * c, tiny), tiny);
    }
    if (t == 0 && m >= 0 && m < nb) {
        const float c2 = c + c;
        const int j = start + 2 * m;
        X[j] = ej_chk(X[j] + ej_chk(X[j - 1] * c2, tiny), tiny);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void idwt97_rows_tg(device int *buf [[buffer(0)]], device const int *job_tc [[buffer(1)]],
                           device const int *job_y [[buffer(2)]], device const long *tc_off [[buffer(3)]],
                           device const int *tc_stride [[buffer(4)]], device const int *tc_rw [[buffer(5)]],
                           device const int *tc_sn [[buffer(6)]], device const int *tc_cas [[buffer(7)]],
                           device atomic_uint *err [[buffer(8)]], constant RowJobs &J [[buffer(9)]],
                           threadgroup float *X [[threadgroup(0)]],
                           uint jb [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                           uint nt [[threads_per_threadgroup]])
{
    const int tc = job_tc[jb];
    device float *row = (device float *)(buf + tc_off[tc] + (long)job_y[jb] * tc_stride[tc]);
    const int rw = tc_rw[tc], sn = tc_sn[tc], cas = tc_cas[tc], dn = rw - sn;
    for (int i = t; i < sn; i += nt) X[cas + 2 * i] = row[i];
    for (int i = t; i < dn; i += nt) X[1 - cas + 2 * i] = row[sn + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int a, b;
    bool run;
    if (cas == 0) { run = (dn > 0) || (sn > 1); a = 0; b = 1; }
    else { run = (sn > 0) || (dn > 1); a = 1; b = 0; }
    bool tiny = false;
    if (run) {
        for (int i = t; i < sn; i += nt) X[a + 2 * i] = ej_chk(X[a + 2 * i] * EJ_K, tiny);
        for (int i = t; i < dn; i += nt) X[b + 2 * i] = ej_chk(X[b + 2 * i] * EJ_TWO_INVK, tiny);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ej_lift97_tg(X, a, sn, dn, b, -EJ_DELTA, t, nt, tiny);
        ej_lift97_tg(X, b, dn, sn, a, -EJ_GAMMA, t, nt, tiny);
        ej_lift97_tg(X, a, sn, dn, b, -EJ_BETA, t, nt, tiny);
        ej_lift97_tg(X, b, dn, sn, a, -EJ_ALPHA, t, nt, tiny);
    }
    for (int i = t; i < rw; i += nt) row[i] = X[i];
    if (tiny) atomic_fetch_or_explicit(err, E_TINY, memory_order_relaxed);
}

// 9/7 columns, tiled: one threadgroup per (tile component, 32 columns, C97_TY output rows), 32 x 8 threads. The tile
// and a halo of C97_H interleaved rows on each side are lifted in threadgroup memory; each lifting step can only be
// computed one row further in from a halo edge than the step before, so after the four steps the tile's own rows
// are exact. Every sample sees the same operations, operands and order as ej_idwt97_line (opj_v8dwt_decode):
//   scale: low (parity cas) * K, high * two_invK;   step on parity par: at p < n-1   X[p] += (L + X[p+1]) * c,
//   L = X[1] at p = 0 else X[p-1];   at p = n-1 (n >= 2)   X[p] += X[p-1] * (c + c).
// The result goes to tmp at the same place; idwt97_cols_back copies it to buf once every tile has read its rows.
#define C97_TY 64
#define C97_H  4
struct TileJobs {
    int njobs;
};
kernel void idwt97_cols_tiled(device const int *buf [[buffer(0)]], device int *tmp [[buffer(1)]],
                              device const int *job_tc [[buffer(2)]], device const int *job_x [[buffer(3)]],
                              device const int *job_y [[buffer(4)]], device const long *tc_off [[buffer(5)]],
                              device const int *tc_stride [[buffer(6)]], device const int *tc_rw [[buffer(7)]],
                              device const int *tc_len [[buffer(8)]], device const int *tc_sn [[buffer(9)]],
                              device const int *tc_cas [[buffer(10)]], device atomic_uint *err [[buffer(11)]],
                              constant TileJobs &J [[buffer(12)]],
                              uint2 jb2 [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]],
                              uint2 tsz [[threads_per_threadgroup]])
{
    threadgroup float S[C97_TY + 2 * C97_H][32];
    const uint jb = jb2.x;
    const int tc = job_tc[jb];
    const int tx = (int)tid.x, ty = (int)tid.y, ny = (int)tsz.y;
    const int x = job_x[jb] + tx, y0 = job_y[jb];
    const int n = tc_len[tc], sn = tc_sn[tc], dn = n - sn, cas = tc_cas[tc];
    const long stride = tc_stride[tc];
    const int lo = max(y0 - C97_H, 0), hi = min(y0 + C97_TY + C97_H, n);
    const bool colok = x < tc_rw[tc];
    device const float *L = (device const float *)(buf + tc_off[tc]) + x;
    for (int p = lo + ty; p < hi; p += ny) {
        float v = 0.0f;
        if (colok) {
            const int src = (((p - cas) & 1) == 0) ? ((p - cas) >> 1) : (sn + ((p - (1 - cas)) >> 1));
            v = L[(long)src * stride];
        }
        S[p - lo][tx] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool run = (cas == 0) ? ((dn > 0) || (sn > 1)) : ((sn > 0) || (dn > 1));
    bool tiny = false;
    if (run) {
        for (int p = lo + ty; p < hi; p += ny)
            S[p - lo][tx] = ej_chk(S[p - lo][tx] * ((((p - cas) & 1) == 0) ? EJ_K : EJ_TWO_INVK), tiny);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float cs[4] = { -EJ_DELTA, -EJ_GAMMA, -EJ_BETA, -EJ_ALPHA };
        for (int s = 0; s < 4; ++s) {
            const int par = (s & 1) ? (1 - cas) : cas;
            const float c = cs[s];
            const int p0 = lo + (((lo & 1) != par) ? 1 : 0);
            for (int p = p0 + 2 * ty; p < hi; p += 2 * ny) {
                if ((p == lo && lo > 0) || (p == hi - 1 && hi < n)) continue;      // neighbour outside the window
                if (p < n - 1) {
                    const float l = (p == 0) ? S[1][tx] : S[p - lo - 1][tx];
                    const float sm = ej_chk(l + S[p - lo + 1][tx], tiny);
                    S[p - lo][tx] = ej_chk(S[p - lo][tx] + ej_chk(sm * c, tiny), tiny);
                } else {
                    S[p - lo][tx] = ej_chk(S[p - lo][tx] + ej_chk(S[p - lo - 1][tx] * (c + c), tiny), tiny);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    // every operation is checked, the halo rows' too: a halo value that is not final can only add a decline
    if (tiny) atomic_fetch_or_explicit(err, E_TINY, memory_order_relaxed);
    if (!colok) return;
    device float *T = (device float *)(tmp + tc_off[tc]) + x;
    const int yend = min(y0 + C97_TY, n);
    for (int p = y0 + ty; p < yend; p += ny) T[(long)p * stride] = S[p - lo][tx];
}

kernel void idwt97_cols_back(device int *buf [[buffer(0)]], device const int *tmp [[buffer(1)]],
                             device const int *job_tc [[buffer(2)]], device const int *job_x [[buffer(3)]],
                             device const int *job_y [[buffer(4)]], device const long *tc_off [[buffer(5)]],
                             device const int *tc_stride [[buffer(6)]], device const int *tc_rw [[buffer(7)]],
                             device const int *tc_len [[buffer(8)]],
                             uint2 jb2 [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]],
                             uint2 tsz [[threads_per_threadgroup]])
{
    const uint jb = jb2.x;
    const int tc = job_tc[jb];
    const int x = job_x[jb] + (int)tid.x, y0 = job_y[jb];
    if (x >= tc_rw[tc]) return;
    const long stride = tc_stride[tc], off = tc_off[tc] + x;
    const int yend = min(y0 + C97_TY, tc_len[tc]);
    for (int p = y0 + (int)tid.y; p < yend; p += (int)tsz.y) buf[off + (long)p * stride] = tmp[off + (long)p * stride];
}
