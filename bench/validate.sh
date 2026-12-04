#!/bin/bash
# Every correctness gate on the current code, in one run: the end-to-end gate (route rule; wpb and shared32 forced;
# the one-thread-per-line wavelet; Tier-2 on one thread; poisoned pooled buffers), the decode() and decode_batch
# gates, the unit tests, the fuzzing (11 runs of 10,000 cases: 8 of the GPU path, as exact-gpu-jpeg2000 publishes,
# 2 of the public calls, 1 of decode() on JP2 seeds made from the codestream seeds), the structural fuzzing
# (bench/struct_fuzz.py, 10,000 cases), the pinned fuzz cases, the
# memory limit's estimate against measured decodes, a check that it reads every decodable file's headers, and the concurrency gate on exact-gpu-jpeg2000's 15 files.
# usage: bench/validate.sh <libopenjp2 (-ffp-contract=off)> <data root> <fuzz seeds dir> <exact-gpu-jpeg2000 results dir> <out dir>
# $EJ2K_OPENJPEG_DEFAULT (optional): a build that fuses multiply-adds, which tests/test_reference.py must see refused.
# Every step's exit status is kept: a step that fails prints "FAILED: <step> (exit N)", and the script exits 1 after
# the last step when any failed. Each step's result file is removed before it runs, so an old one is never reported.
set -u
cd "$(dirname "$0")/.."
LIB=$1; DATA=$2; SEEDS=$3; PCR=$4; OUT=$5
PY=${PYTHON:-python3}
mkdir -p "$OUT/fuzz"
FAILS=0
failed() {   # step, exit status
  echo "FAILED: $1 (exit $2)"
  FAILS=$((FAILS + 1))
}
gate() {   # name, extra env..., -- extra args...
  local name=$1; shift
  local envs=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  rm -f "$OUT/gate_$name.json" "$OUT/pc_compare_$name.json"
  env EJ2K_DATA="$DATA" ${envs[@]+"${envs[@]}"} "$PY" -I bench/gate.py --lib "$LIB" --pc-survey "$PCR/survey.json" "$@" \
      --out "$OUT/gate_$name.json" > "$OUT/gate_$name.txt" 2>&1
  local rc=$?
  "$PY" -I bench/compare_pc_gate.py "$OUT/gate_$name.json" "$PCR/gate_native.json" "$OUT/pc_compare_$name.json" \
      > "$OUT/pc_compare_$name.txt" 2>&1
  local rc2=$?
  echo "gate $name: $(tail -1 "$OUT/gate_$name.txt") | $(tail -1 "$OUT/pc_compare_$name.txt")"
  [ $rc -eq 0 ] || failed "gate $name" $rc
  [ $rc2 -eq 0 ] || failed "gate $name against the PC gate" $rc2
}
gate rule --
gate wpb -- --route wpb
gate shared32 -- --route shared32
gate dwtlines EJ2KM_DWT=lines --
gate t2serial EJ2K_T2_THREADS=1 --
gate poison EJ2KM_POISON=1 --          # every pooled buffer filled with 0xAA when handed out
for pref in auto gpu; do                # the public decode(): identical whichever side decodes each file
  rm -f "$OUT/api_$pref.json"
  env EJ2K_DATA="$DATA" EJ2K_OPENJPEG="$LIB" "$PY" -I bench/api_gate.py --lib "$LIB" --pc-survey "$PCR/survey.json" \
      --prefer $pref --out "$OUT/api_$pref.json" > "$OUT/api_$pref.txt" 2>&1
  rc=$?
  echo "api gate prefer=$pref: $(tail -1 "$OUT/api_$pref.txt")"
  [ $rc -eq 0 ] || failed "api gate prefer=$pref" $rc
done
rm -f "$OUT/batch_gate.json"
env EJ2K_DATA="$DATA" EJ2K_OPENJPEG="$LIB" EJ2KM_POISON=1 "$PY" -I bench/batch_gate.py --lib "$LIB" \
    --out "$OUT/batch_gate.json" > "$OUT/batch_gate.txt" 2>&1
rc=$?
echo "batch gate (poisoned pools): $(tail -1 "$OUT/batch_gate.txt")"
[ $rc -eq 0 ] || failed "batch gate" $rc
for t in tests/test_*.py; do
  env EJ2K_OPENJPEG="$LIB" EJ2K_OPENJPEG_DEFAULT="${EJ2K_OPENJPEG_DEFAULT:-}" "$PY" "$t" > "$OUT/test.txt" 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then echo "test $(basename "$t"): ok ($(grep -c '^ok' "$OUT/test.txt") tests)"
  else echo "test $(basename "$t"): FAILED"; tail -5 "$OUT/test.txt"; failed "test $(basename "$t")" $rc; fi
done
FSEEDS=$SEEDS
fuzz() {   # name, seed, t1 (or empty), one VAR=value, extra fuzz.py arguments...
  local name=$1 seed=$2 t1=$3 envv=$4; shift 4
  local extra=(); [ -n "$t1" ] && extra=(--t1 "$t1")
  extra+=("$@")
  rm -f "$OUT/fuzz/fuzz_$name.json"
  env "$envv" EJ2K_OPENJPEG="$LIB" "$PY" -I bench/fuzz.py --seeds "$FSEEDS" --cases 10000 --seed "$seed" --workers 2 --lib "$LIB" \
      ${extra[@]+"${extra[@]}"} --out "$OUT/fuzz/fuzz_$name.json" > "$OUT/fuzz/fuzz_$name.txt" 2>&1
  local rc=$?
  # the count and every finding, from the JSON (a log's last line shows one finding at most)
  local rep rc2
  rep=$("$PY" -I bench/fuzz_report.py "$OUT/fuzz/fuzz_$name.json")
  rc2=$?
  echo "fuzz $name (seed $seed, t1 ${t1:-rule}): $rep"
  [ $rc -eq 0 ] || failed "fuzz $name" $rc
  [ $rc2 -eq 0 ] || failed "fuzz $name report" $rc2
}
fuzz native 281 "" X=1
fuzz t2serial 282 "" EJ2K_T2_THREADS=1
fuzz t1wpb 283 wpb X=1
fuzz t1il 284 il X=1
fuzz dwtlines 285 "" EJ2KM_DWT=lines
fuzz t1wpb8 286 wpb8 X=1
fuzz t1shared 287 shared X=1
fuzz native2 288 "" X=1
# the public calls decode a file the GPU path declines with OpenJPEG on every core, and the check decodes it again
# with OpenJPEG: a file of tens of thousands of empty tiles takes seconds each time (a 65,534-tile case took 2-4 s
# per OpenJPEG decode alone and passed 20 s with two workers), so these get 60 s per case
fuzz api 289 "" X=1 --api decode --timeout 60          # the public decode(prefer="gpu")
fuzz apibatch 290 "" EJ2KM_POISON=1 --api batch --timeout 60   # decode_batch, the case between two known-good files, poisoned
# JP2 seeds (bench/make_jp2_seeds.py: the codestream seeds in JP2 boxes, with palettes) through decode(): the JP2
# boxes, the palette and the memory limit's JP2 branch. A separate folder, so the runs above keep their cases.
rm -rf "$OUT/jp2seeds"
"$PY" -I bench/make_jp2_seeds.py "$SEEDS" "$OUT/jp2seeds" > "$OUT/jp2seeds.txt" 2>&1 || failed "make_jp2_seeds" $?
FSEEDS=$OUT/jp2seeds
fuzz apijp2 291 "" X=1 --api decode --timeout 60
FSEEDS=$SEEDS
# structural differential fuzzing (bench/struct_fuzz.py): tails after EOC and after jp2c, Psot 0, TNsot/TPsot/tile
# index, EOC moved, tile-parts split, merged and swapped, empty SODs, truncation at marker boundaries, unknown markers,
# PPM/PPT/PLT/TLM; decode() on every side and decode_batch against plain OpenJPEG
rm -f "$OUT/fuzz/struct.json"
env EJ2K_OPENJPEG="$LIB" "$PY" -I bench/struct_fuzz.py --seeds "$SEEDS" --lib "$LIB" --cases 10000 --seed 301 \
    --out "$OUT/fuzz/struct.json" > "$OUT/fuzz/struct.txt" 2>&1
rc=$?
echo "$(grep '^struct fuzz' "$OUT/fuzz/struct.txt")"
[ $rc -eq 0 ] || { failed "struct fuzz" $rc; tail -5 "$OUT/fuzz/struct.txt"; }
# the TLM overflow predicate against OpenJPEG 2.5.4 under AddressSanitizer (bench/tlm_overflow_check.py: the 1,500
# generated files with a TLM against the recorded labels): no overflow missed, no file OpenJPEG decodes refused
"$PY" -I bench/tlm_overflow_check.py --seeds "$SEEDS" --out "$OUT/tlm_overflow.json" > "$OUT/tlm_overflow.txt" 2>&1
rc=$?
echo "$(tail -1 "$OUT/tlm_overflow.txt")"
[ $rc -eq 0 ] || failed "tlm overflow" $rc
# no file OpenJPEG decodes may have headers the memory limit cannot read (it would be decoded unchecked): every gate
# file, the codestream seeds and the JP2 seeds (bench/guard_readable.py)
rm -f "$OUT/guard_readable.json"
env EJ2K_DATA="$DATA" "$PY" -I bench/guard_readable.py --lib "$LIB" --seeds "$SEEDS" --jp2-seeds "$OUT/jp2seeds" \
    --out "$OUT/guard_readable.json" > "$OUT/guard_readable.txt" 2>&1
rc=$?
echo "$(tail -1 "$OUT/guard_readable.txt")"
[ $rc -eq 0 ] || { failed "guard readable" $rc; tail -5 "$OUT/guard_readable.txt"; }
rm -rf "$OUT/jp2seeds"
# pinned fuzz cases (bench/fuzz_pins.py): the memory limit refuses 8542 and still decodes 8768 like OpenJPEG;
# the CPU route's peak memory on the 120 MP TCI stays within the stated allowance
env EJ2K_OPENJPEG="$LIB" "$PY" -I bench/fuzz_pins.py --seeds "$SEEDS" --lib "$LIB" \
    --peak-file "$DATA/sentinel2/T33UWP_20230711T094549_TCI.jp2" > "$OUT/pins.txt" 2>&1
rc=$?
echo "fuzz pins: $(tr '\n' ' ' < "$OUT/pins.txt")"
[ $rc -eq 0 ] || failed "fuzz pins" $rc
# the memory limit's estimate against measured decodes (bench/guard_peak.py): 16 files made here with opj_compress
# (4 x 4 code-blocks, 2 x 2 precincts, many tiles, 9/7), each decoded at 1 and at 10 OpenJPEG threads
rm -rf "$OUT/guardpeak" "$OUT/guard_peak.json"
"$PY" -I bench/guard_peak.py --opj "${EJ2K_OPJ_COMPRESS:-build/openjpeg-strict/bin/opj_compress}" --work "$OUT/guardpeak" \
    --out "$OUT/guard_peak.json" > "$OUT/guard_peak.txt" 2>&1
rc=$?
echo "guard peak: $(tail -1 "$OUT/guard_peak.txt")"
[ $rc -eq 0 ] || { failed "guard peak" $rc; tail -5 "$OUT/guard_peak.txt"; }
rm -rf "$OUT/guardpeak"
F=$DATA/generated
rm -f "$OUT/concurrency.json"
"$PY" -I bench/concurrency_gate.py --lib "$LIB" --out "$OUT/concurrency.json" --threads 4 --rounds 3 \
    $F/sizes/Y-rgb8/4MP.j2k $F/sizes/Y-rgb8/2MP.j2k $F/sizes/Y-rgb8/1MP.j2k $F/sizes/L-rgb8/1MP.j2k \
    $F/sizes/L-rgb8/4MP.j2k $F/sizes/Y-rgb8/0.25MP.j2k $F/bpp/Y-rgb8/r12.j2k $F/bpp/Y-rgb8/r4.j2k \
    $F/batchset/Y-rgb8/4MP/00.j2k $F/batchset/Y-rgb8/4MP/01.j2k $F/batchset/L-rgb8/1MP/00.j2k \
    $F/matrix/L-tiles512/deer.j2k $F/matrix/Y-tiles-prec/deer.j2k $F/matrix/Y9-default/spider_web.j2k \
    $F/sizes/Y-rgb8/8MP.j2k > "$OUT/concurrency.txt" 2>&1
rc=$?
echo "concurrency: $(tail -1 "$OUT/concurrency.txt")"
[ $rc -eq 0 ] || failed "concurrency" $rc
rm -f "$OUT"/*.txt "$OUT"/fuzz/*.txt
if [ $FAILS -gt 0 ]; then
  echo "validate: $FAILS steps FAILED"
  exit 1
fi
echo "validate: every step passed"
