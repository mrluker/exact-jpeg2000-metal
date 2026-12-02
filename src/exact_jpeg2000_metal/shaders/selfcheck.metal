// Self-check of the float arithmetic the 9/7 path needs: each expression is written exactly as OpenJPEG 2.5.4
// writes it (dwt.c opj_v8dwt_decode_step1/2, mct.c opj_mct_decode_real, t1.c dequantisation, opj_lrintf), and the
// host compares every result bit for bit with NumPy float32, which rounds once per operation and never fuses.
#include <metal_stdlib>
using namespace metal;

constant float LIFT[4] = {0.443506852f, 0.882911075f, -0.052980118f, -1.586134342f};  // delta, gamma, beta, alpha

kernel void selfcheck_float(device const float *in [[buffer(0)]],    // 4 per case: w, l, r, x
                            device const int *iin [[buffer(1)]],     // 1 per case
                            device float *out [[buffer(2)]],         // 12 per case
                            device int *oint [[buffer(3)]],          // 2 per case
                            constant uint &n [[buffer(4)]],
                            uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    const float w = in[4 * i], l = in[4 * i + 1], r = in[4 * i + 2], x = in[4 * i + 3];
    float c = LIFT[i & 3];
    device float *o = out + 12 * i;
    o[0] = w + ((l + r) * c);                 // lifting step, interior
    c = c + c;
    o[1] = w + (l * c);                       // lifting step, at the edge (c += c)
    o[2] = w * 1.230174105f;                  // K
    o[3] = w * 1.625732422f;                  // two_invK
    o[4] = w + (r * 1.402f);                  // ICT: y = w, u = l, v = r
    o[5] = (w - (l * 0.34413f)) - (r * 0.71414f);
    o[6] = w + (l * 1.772f);
    o[7] = float(iin[i]) * x;                 // dequantisation: int sample times the band's step
    o[8] = (w * 1e-20f) * 1e-19f;             // lands in the denormal range: recorded, not a pass/fail case
    o[9] = (l + r) - w;
    o[10] = w / x;                            // division (used by the encoder's quantisation)
    o[11] = 0.0f;
    oint[2 * i] = int(rint(float(iin[i]) * 0.5f));   // ties to even, as lrintf in the default rounding mode
    oint[2 * i + 1] = int(rint(w));
}
