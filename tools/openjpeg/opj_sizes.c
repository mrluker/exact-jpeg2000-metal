/* opj_sizes.c: the OpenJPEG 2.5.4 struct sizes and constants the memory limit's estimate uses
 * (src/exact_jpeg2000_metal/_alloc.py, SIZES), printed from OpenJPEG's own headers as "name value" lines, so that
 * tools/build_native.sh can check them against this build. dwt_row_bytes is the widest per-row wavelet buffer element
 * of dwt.c, whose macros are private to dwt.c: PARALLEL_COLS_53 * 4 bytes (5/3; 2 * VREG_INT_COUNT, with
 * VREG_INT_COUNT 16 with AVX-512, 8 with AVX2, else 4) and sizeof(opj_v8_t) (9/7: 8 floats), repeated here with the
 * same conditions. */
#include <stdio.h>
#include "opj_includes.h"

#if defined(__AVX512F__)
#define VREG_INT_COUNT 16
#elif defined(__AVX2__)
#define VREG_INT_COUNT 8
#else
#define VREG_INT_COUNT 4
#endif

#define P(name, v) printf("%s %zu\n", name, (size_t)(v))

int main(void)
{
    size_t cols53 = 2 * VREG_INT_COUNT * sizeof(OPJ_INT32), v8 = 8 * sizeof(OPJ_FLOAT32);
    P("opj_tcp_t", sizeof(opj_tcp_t));
    P("opj_tccp_t", sizeof(opj_tccp_t));
    P("opj_tile_index_t", sizeof(opj_tile_index_t));
    P("opj_marker_info_t", sizeof(opj_marker_info_t));
    P("opj_mct_data_t", sizeof(opj_mct_data_t));
    P("opj_simple_mcc_decorrelation_data_t", sizeof(opj_simple_mcc_decorrelation_data_t));
    P("opj_tcd_cblk_dec_t", sizeof(opj_tcd_cblk_dec_t));
    P("opj_tcd_seg_t", sizeof(opj_tcd_seg_t));
    P("opj_tgt_node_t", sizeof(opj_tgt_node_t));
    P("opj_tcd_precinct_t", sizeof(opj_tcd_precinct_t));
    P("opj_tgt_tree_t", sizeof(opj_tgt_tree_t));
    P("opj_tcd_tilecomp_t", sizeof(opj_tcd_tilecomp_t));
    P("opj_tcd_resolution_t", sizeof(opj_tcd_resolution_t));
    P("dwt_row_bytes", cols53 > v8 ? cols53 : v8);
    P("OPJ_J2K_DEFAULT_NB_SEGS", OPJ_J2K_DEFAULT_NB_SEGS);
    P("OPJ_J2K_MCT_DEFAULT_NB_RECORDS", OPJ_J2K_MCT_DEFAULT_NB_RECORDS);
    P("OPJ_J2K_MCC_DEFAULT_NB_RECORDS", OPJ_J2K_MCC_DEFAULT_NB_RECORDS);
    return 0;
}
