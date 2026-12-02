"""Copy the OpenJPEG 2.5.4 source and add per-stage wall-clock timers to the decode path of opj_tcd_decode_tile.

python3 make_timed.py <src> <dst>
The stages are OpenJPEG's own markers (FIXME _ProfStart/_ProfStop) in the decode function: T2, T1, DWT, MCT,
DC_SHIFT. Times accumulate in mach_absolute_time ticks; opj_prof_get(double out[5]) returns seconds, opj_prof_reset() clears.
The arithmetic is untouched (only clock reads are added), so decoded samples equal the untimed build's.
"""
import re
import shutil
import sys

src, dst = sys.argv[1], sys.argv[2]
shutil.copytree(src, dst, ignore=shutil.ignore_patterns(".git"))
p = f"{dst}/src/lib/openjp2/tcd.c"
text = open(p).read()
start = text.index("OPJ_BOOL opj_tcd_decode_tile(")
end = text.index("OPJ_BOOL opj_tcd_update_tile_data(")
body = text[start:end]
STAGES = ["T2", "T1", "DWT", "MCT", "DC_SHIFT"]
n = 0
for i, s in enumerate(STAGES):
    a = f"/* FIXME _ProfStart(PGROUP_{s}); */"
    b = f"/* FIXME _ProfStop(PGROUP_{s}); */"
    assert body.count(a) == 1 and body.count(b) == 1, s
    body = body.replace(a, f"const uint64_t opj_prof_t{i} = mach_absolute_time();")
    # the stop marker sits after the error return, so a failed stage is not counted (the decode fails anyway)
    body = body.replace(b, f"opj_prof_ns[{i}] += mach_absolute_time() - opj_prof_t{i};")
    n += 1
header = """
#include <mach/mach_time.h>
#include <stdint.h>
static uint64_t opj_prof_ns[5];
OPJ_API void OPJ_CALLCONV opj_prof_get(double out[5]);
OPJ_API void OPJ_CALLCONV opj_prof_reset(void);
void OPJ_CALLCONV opj_prof_get(double out[5])
{
    int i;
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    for (i = 0; i < 5; ++i) {
        out[i] = (double)opj_prof_ns[i] * tb.numer / tb.denom * 1e-9;
    }
}
void OPJ_CALLCONV opj_prof_reset(void)
{
    int i;
    for (i = 0; i < 5; ++i) {
        opj_prof_ns[i] = 0;
    }
}
"""
text = text[:start] + header + body + text[end:]
open(p, "w").write(text)
print(f"timed {n} stages in {p}")
