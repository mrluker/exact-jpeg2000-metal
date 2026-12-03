#!/bin/bash
# Build the native helpers into the package folder (macOS, Apple silicon; the Command Line Tools are enough):
#   libej2km_metal.dylib  the Metal bridge (Objective-C++, ARC)
#   libej2k_t2.dylib      Tier-2 on the CPU (C++; the same source as exact-gpu-jpeg2000's, _t2_core.h)
#   libopenjp2.7.dylib    OpenJPEG 2.5.4 built with -ffp-contract=off: the reference the GPU path reproduces, and
#                         the decoder of the CPU route. The package loads this copy unless EJ2K_OPENJPEG names
#                         another. Source: $OPENJPEG_SRC (an unpacked openjpeg-2.5.4), or the v2.5.4 release archive
#                         fetched by tools/fetch_openjpeg.py (its size and SHA-256 checked against
#                         bench/sources.json). --no-openjpeg skips it.
# usage: tools/build_native.sh [--no-openjpeg]
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=src/exact_jpeg2000_metal
CXX=${CXX:-clang++}
PY=${PYTHON:-python3}
$CXX -std=c++17 -O2 -fobjc-arc -fPIC -dynamiclib -fvisibility=hidden -ffp-contract=off \
     -mmacosx-version-min=14.0 -framework Metal -framework Foundation \
     -o "$OUT/libej2km_metal.dylib" native/ej2km_metal.mm
echo "built $OUT/libej2km_metal.dylib"
$CXX -std=c++17 -O2 -fPIC -dynamiclib -fvisibility=hidden -ffp-contract=off -mmacosx-version-min=14.0 \
     -o "$OUT/libej2k_t2.dylib" native/ej2k_t2.cpp
echo "built $OUT/libej2k_t2.dylib"
[ "${1:-}" = "--no-openjpeg" ] && exit 0

SRC=${OPENJPEG_SRC:-}
if [ -z "$SRC" ]; then
  rm -rf build/openjpeg-src && mkdir -p build/openjpeg-src
  SRC=$("$PY" -I tools/fetch_openjpeg.py build/openjpeg-src | tail -1)
fi
tools/openjpeg/build.sh "$SRC" build/openjpeg-strict -ffp-contract=off > /dev/null
cp build/openjpeg-strict/bin/libopenjp2.7.dylib "$OUT/libopenjp2.7.dylib"
# the memory limit's estimate (src/exact_jpeg2000_metal/_alloc.py) must use this OpenJPEG's struct sizes
${CC:-clang} -std=gnu99 -DMUTEX_pthread -Ibuild/openjpeg-strict/gen -I"$SRC/src/lib/openjp2" \
    -o build/openjpeg-strict/opj_sizes tools/openjpeg/opj_sizes.c
"$PY" -I -c "
import sys, subprocess; sys.path.insert(0, 'src')
from exact_jpeg2000_metal import _alloc as g
got = dict(l.split() for l in subprocess.run(['build/openjpeg-strict/opj_sizes'], capture_output=True, text=True,
                                             check=True).stdout.splitlines())
want = {k: str(v) for k, v in g.SIZES.items()}
want.update(OPJ_J2K_DEFAULT_NB_SEGS=str(g.NB_SEGS), OPJ_J2K_MCT_DEFAULT_NB_RECORDS='10', OPJ_J2K_MCC_DEFAULT_NB_RECORDS='10')
bad = {k: (got.get(k), v) for k, v in want.items() if got.get(k) != v}
print('OpenJPEG struct sizes for the memory limit:', len(want), 'checked,', 'all match' if not bad else 'DIFFER (this build, _alloc.py): ' + repr(bad))
sys.exit(0 if not bad else 1)"
# the copy must decode like the reference (three probe files; _openjpeg.reference_check)
"$PY" -I -c "
import sys; sys.path.insert(0, 'src')
from exact_jpeg2000_metal import _openjpeg
_openjpeg.load('$OUT/libopenjp2.7.dylib')
r = _openjpeg.reference_check()
print('built $OUT/libopenjp2.7.dylib: OpenJPEG', r['version'], '- reference check', 'passed' if r['ok'] else 'FAILED', r['differ'] or '')
sys.exit(0 if r['ok'] else 1)"
