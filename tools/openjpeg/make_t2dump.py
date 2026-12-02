"""Copy the OpenJPEG 2.5.4 source and make its decoder write what Tier-2 found for every code-block (an independent
reference for this library's Tier-2; never used for samples).

python3 make_t2dump.py <src> <dst>, then build <dst> with tools/openjpeg/build.sh.
When $OPJ_T2DUMP names a file, opj_tcd_decode_tile appends, after its Tier-2 and before Tier-1, one record per
code-block in opj_tcd_init_tile's order (component, resolution, band, precinct, code-block), all little-endian
uint32: tile, comp, res, band, precinct, cblk, numbps, numsegs, real_num_segs, numchunks, then per segment
(numsegs of them) len, numpasses, real_num_passes, then the byte count of its chunks and the chunks' bytes.
Bands with no precinct array (empty) write nothing.

When $OPJ_T1DUMP names a file, opj_tcd_decode_tile appends after Tier-1 (before the inverse wavelet), per tile
component: tile, comp, width, height (uint32), then the tile component's buffer (width x height int32, row by row:
the coefficients in OpenJPEG's subband layout; for a 9/7 component the bits of the dequantised floats).
Whole-tile decoding only (no reduce, no area).
"""
import shutil
import sys

src, dst = sys.argv[1], sys.argv[2]
shutil.copytree(src, dst, ignore=shutil.ignore_patterns(".git"))
p = f"{dst}/src/lib/openjp2/tcd.c"
text = open(p).read()
start = text.index("OPJ_BOOL opj_tcd_decode_tile(")
end = text.index("OPJ_BOOL opj_tcd_update_tile_data(")
body = text[start:end]
marker = "/* FIXME _ProfStop(PGROUP_T2); */"
assert body.count(marker) == 1
body = body.replace(marker, "opj_t2dump_tile(p_tcd);")
marker = "/* FIXME _ProfStop(PGROUP_T1); */"
assert body.count(marker) == 1
body = body.replace(marker, "opj_t1dump_tile(p_tcd);")
helper = r'''
#include <stdlib.h>
static void opj_t2dump_u32(FILE *f, OPJ_UINT32 v)
{
    fwrite(&v, 4, 1, f);
}
static void opj_t2dump_tile(opj_tcd_t *p_tcd)
{
    const char *path = getenv("OPJ_T2DUMP");
    FILE *f;
    OPJ_UINT32 compno, resno, bandno, precno, cblkno, i;
    opj_tcd_tile_t *tile = p_tcd->tcd_image->tiles;
    if (path == NULL || path[0] == 0) {
        return;
    }
    f = fopen(path, "ab");
    if (f == NULL) {
        return;
    }
    for (compno = 0; compno < tile->numcomps; ++compno) {
        opj_tcd_tilecomp_t *tilec = &tile->comps[compno];
        for (resno = 0; resno < tilec->numresolutions; ++resno) {
            opj_tcd_resolution_t *res = &tilec->resolutions[resno];
            for (bandno = 0; bandno < res->numbands; ++bandno) {
                opj_tcd_band_t *band = &res->bands[bandno];
                if (band->precincts == NULL) {
                    continue;
                }
                for (precno = 0; precno < res->pw * res->ph; ++precno) {
                    opj_tcd_precinct_t *prc = &band->precincts[precno];
                    if (prc->cblks.dec == NULL) {
                        continue;
                    }
                    for (cblkno = 0; cblkno < prc->cw * prc->ch; ++cblkno) {
                        opj_tcd_cblk_dec_t *cb = &prc->cblks.dec[cblkno];
                        OPJ_UINT32 total = 0;
                        opj_t2dump_u32(f, p_tcd->tcd_tileno);
                        opj_t2dump_u32(f, compno);
                        opj_t2dump_u32(f, resno);
                        opj_t2dump_u32(f, bandno);
                        opj_t2dump_u32(f, precno);
                        opj_t2dump_u32(f, cblkno);
                        opj_t2dump_u32(f, cb->numbps);
                        opj_t2dump_u32(f, cb->numsegs);
                        opj_t2dump_u32(f, cb->real_num_segs);
                        opj_t2dump_u32(f, cb->numchunks);
                        for (i = 0; i < cb->numsegs; ++i) {
                            opj_t2dump_u32(f, cb->segs[i].len);
                            opj_t2dump_u32(f, cb->segs[i].numpasses);
                            opj_t2dump_u32(f, cb->segs[i].real_num_passes);
                        }
                        for (i = 0; i < cb->numchunks; ++i) {
                            total += cb->chunks[i].len;
                        }
                        opj_t2dump_u32(f, total);
                        for (i = 0; i < cb->numchunks; ++i) {
                            fwrite(cb->chunks[i].data, 1, cb->chunks[i].len, f);
                        }
                    }
                }
            }
        }
    }
    fclose(f);
}
static void opj_t1dump_tile(opj_tcd_t *p_tcd)
{
    const char *path = getenv("OPJ_T1DUMP");
    FILE *f;
    OPJ_UINT32 compno;
    opj_tcd_tile_t *tile = p_tcd->tcd_image->tiles;
    if (path == NULL || path[0] == 0 || !p_tcd->whole_tile_decoding) {
        return;
    }
    f = fopen(path, "ab");
    if (f == NULL) {
        return;
    }
    for (compno = 0; compno < tile->numcomps; ++compno) {
        opj_tcd_tilecomp_t *tilec = &tile->comps[compno];
        OPJ_UINT32 w = (OPJ_UINT32)(tilec->x1 - tilec->x0), h = (OPJ_UINT32)(tilec->y1 - tilec->y0);
        opj_t2dump_u32(f, p_tcd->tcd_tileno);
        opj_t2dump_u32(f, compno);
        opj_t2dump_u32(f, w);
        opj_t2dump_u32(f, tilec->data ? h : 0);
        if (tilec->data) {
            fwrite(tilec->data, 4, (size_t)w * h, f);
        }
    }
    fclose(f);
}

'''
text = text[:start] + helper + body + text[end:]
open(p, "w").write(text)
print(f"Tier-2 dump added to {p}")
