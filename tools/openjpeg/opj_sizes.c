/* opj_sizes.c: OpenJPEG 2.5.4's per-tile header allocations, printed from its own headers, so that tools/build_native.sh
 * can check the constants the memory limit uses (src/exact_jpeg2000_metal/__init__.py: OPJ_TCCP_BYTES,
 * OPJ_TILE_BYTES). opj_j2k_read_siz allocates per tile an opj_tcp_t (in cp->tcps), its opj_tccp_t per component, an
 * opj_tile_index_t with 100 opj_marker_info_t (opj_j2k_allocate_tile_element_cstr_index), and at the end of the main
 * header the default tcp's 10 opj_mct_data_t and 10 opj_simple_mcc_decorrelation_data_t records (opj_j2k_copy_default_tcp_and_create_tcd). */
#include <stdio.h>
#include "opj_includes.h"

int main(void)
{
    printf("%zu %zu\n", sizeof(opj_tccp_t),
           sizeof(opj_tcp_t) + sizeof(opj_tile_index_t) + 100 * sizeof(opj_marker_info_t)
           + OPJ_J2K_MCT_DEFAULT_NB_RECORDS * sizeof(opj_mct_data_t)
           + OPJ_J2K_MCC_DEFAULT_NB_RECORDS * sizeof(opj_simple_mcc_decorrelation_data_t));
    return 0;
}
