#!/bin/sh
# Build the native helpers into the package folder (macOS, Apple silicon; Command Line Tools are enough):
#   libej2km_metal.dylib  the Metal bridge (Objective-C++, ARC)
set -e
cd "$(dirname "$0")/.."
OUT=src/exact_jpeg2000_metal
CXX=${CXX:-clang++}
$CXX -std=c++17 -O2 -fobjc-arc -fPIC -dynamiclib -fvisibility=hidden -ffp-contract=off \
     -mmacosx-version-min=14.0 -framework Metal -framework Foundation \
     -o "$OUT/libej2km_metal.dylib" native/ej2km_metal.mm
echo "built $OUT/libej2km_metal.dylib"
