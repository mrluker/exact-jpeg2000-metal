#!/bin/bash
# Build OpenJPEG 2.5.4 (libopenjp2.dylib + opj_compress + opj_decompress + opj_dump) with clang, no CMake.
# Mirrors CMake Release on AppleClang: -O3 -DNDEBUG, pthread mutex, no png/tiff/lcms (the data sets use PNM/raw).
# usage: build.sh <src dir> <out dir> [extra CFLAGS...]
set -euo pipefail
SRC=$(cd "$1" && pwd); OUT=$2; shift 2
EXTRA=("$@")
mkdir -p "$OUT/gen" "$OUT/obj" "$OUT/bin"
OUT=$(cd "$OUT" && pwd)

cat > "$OUT/gen/opj_config.h" <<'EOF'
#ifndef OPJ_CONFIG_H_INCLUDED
#define OPJ_CONFIG_H_INCLUDED
#define OPJ_VERSION_MAJOR 2
#define OPJ_VERSION_MINOR 5
#define OPJ_VERSION_BUILD 4
#endif
EOF
cat > "$OUT/gen/opj_config_private.h" <<'EOF'
#define OPJ_PACKAGE_VERSION "2.5.4"
#define OPJ_HAVE_FSEEKO ON
#define OPJ_HAVE_ALIGNED_ALLOC
#define OPJ_HAVE_POSIX_MEMALIGN
#if !defined(_POSIX_C_SOURCE)
#if defined(OPJ_HAVE_FSEEKO) || defined(OPJ_HAVE_POSIX_MEMALIGN)
#define _POSIX_C_SOURCE 200112L
#endif
#endif
#if !defined(__APPLE__)
#elif defined(__BIG_ENDIAN__)
# define OPJ_BIG_ENDIAN
#endif
EOF
cat > "$OUT/gen/opj_apps_config.h" <<'EOF'
#include "opj_config_private.h"
EOF

CF=(-O3 -DNDEBUG -std=gnu99 -fPIC -DMUTEX_pthread ${EXTRA[@]+"${EXTRA[@]}"} -I"$OUT/gen" -I"$SRC/src/lib/openjp2")
LIB=(thread bio cio dwt event ht_dec image invert j2k jp2 mct mqc openjpeg opj_clock pi t1 t2 tcd tgt function_list opj_malloc sparse_array)
objs=(); pids=()
for f in "${LIB[@]}"; do
  clang "${CF[@]}" -DOPJ_EXPORTS -c "$SRC/src/lib/openjp2/$f.c" -o "$OUT/obj/$f.o" &
  pids+=($!); objs+=("$OUT/obj/$f.o")
done
for p in "${pids[@]}"; do wait "$p"; done
clang -dynamiclib -install_name @rpath/libopenjp2.7.dylib -o "$OUT/bin/libopenjp2.7.dylib" "${objs[@]}" -lpthread -lm
ln -sf libopenjp2.7.dylib "$OUT/bin/libopenjp2.dylib"

AF=("${CF[@]}" -I"$SRC/src/bin/common" -I"$SRC/src/bin/jp2")
COMMON=("$SRC/src/bin/jp2/convert.c" "$SRC/src/bin/jp2/convertbmp.c" "$SRC/src/bin/jp2/index.c"
        "$SRC/src/bin/common/color.c" "$SRC/src/bin/common/opj_getopt.c")
for t in opj_compress opj_decompress opj_dump; do
  clang "${AF[@]}" -Wno-everything "$SRC/src/bin/jp2/$t.c" "${COMMON[@]}" -L"$OUT/bin" -lopenjp2 \
        -Wl,-rpath,@executable_path -lm -o "$OUT/bin/$t" &
done
wait
echo "built $OUT/bin"
