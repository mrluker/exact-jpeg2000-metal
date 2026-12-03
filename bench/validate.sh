#!/bin/bash
# Every correctness gate on the current code, in one run: the end-to-end gate (route rule; wpb and shared32 forced;
# the one-thread-per-line wavelet; Tier-2 on one thread; poisoned pooled buffers), the unit tests, the fuzzing (8 runs of 10,000 cases, as exact-gpu-jpeg2000 publishes), and the
# concurrency gate on exact-gpu-jpeg2000's 15 files.
# usage: bench/validate.sh <libopenjp2 (-ffp-contract=off)> <data root> <fuzz seeds dir> <exact-gpu-jpeg2000 results dir> <out dir>
# $EJ2K_OPENJPEG_DEFAULT (optional): a build that fuses multiply-adds, which tests/test_reference.py must see refused.
set -u
cd "$(dirname "$0")/.."
LIB=$1; DATA=$2; SEEDS=$3; PCR=$4; OUT=$5
PY=${PYTHON:-python3}
mkdir -p "$OUT/fuzz"
gate() {   # name, extra env..., -- extra args...
  local name=$1; shift
  local envs=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  env EJ2K_DATA="$DATA" ${envs[@]+"${envs[@]}"} "$PY" -I bench/gate.py --lib "$LIB" --pc-survey "$PCR/survey.json" "$@" \
      --out "$OUT/gate_$name.json" > "$OUT/gate_$name.txt" 2>&1
  echo "gate $name: $(tail -1 "$OUT/gate_$name.txt") | $("$PY" -I bench/compare_pc_gate.py "$OUT/gate_$name.json" "$PCR/gate_native.json" "$OUT/pc_compare_$name.json" | tail -1)"
}
gate rule --
gate wpb -- --route wpb
gate shared32 -- --route shared32
gate dwtlines EJ2KM_DWT=lines --
gate t2serial EJ2K_T2_THREADS=1 --
gate poison EJ2KM_POISON=1 --          # every pooled buffer filled with 0xAA when handed out
for pref in auto gpu; do                # the public decode(): identical whichever side decodes each file
  env EJ2K_DATA="$DATA" EJ2K_OPENJPEG="$LIB" "$PY" -I bench/api_gate.py --lib "$LIB" --pc-survey "$PCR/survey.json" \
      --prefer $pref --out "$OUT/api_$pref.json" > "$OUT/api_$pref.txt" 2>&1
  echo "api gate prefer=$pref: $(tail -1 "$OUT/api_$pref.txt")"
done
env EJ2K_DATA="$DATA" EJ2K_OPENJPEG="$LIB" EJ2KM_POISON=1 "$PY" -I bench/batch_gate.py --lib "$LIB" \
    --out "$OUT/batch_gate.json" > "$OUT/batch_gate.txt" 2>&1
echo "batch gate (poisoned pools): $(tail -1 "$OUT/batch_gate.txt")"
for t in tests/test_*.py; do
  if env EJ2K_OPENJPEG="$LIB" EJ2K_OPENJPEG_DEFAULT="${EJ2K_OPENJPEG_DEFAULT:-}" "$PY" "$t" > "$OUT/test.txt" 2>&1; then echo "test $(basename "$t"): ok ($(grep -c '^ok' "$OUT/test.txt") tests)"
  else echo "test $(basename "$t"): FAILED"; tail -5 "$OUT/test.txt"; fi
done
fuzz() {   # name, seed, t1 (or empty), one VAR=value, extra fuzz.py arguments...
  local name=$1 seed=$2 t1=$3 envv=$4; shift 4
  local extra=(); [ -n "$t1" ] && extra=(--t1 "$t1")
  extra+=("$@")
  env "$envv" EJ2K_OPENJPEG="$LIB" "$PY" -I bench/fuzz.py --seeds "$SEEDS" --cases 10000 --seed "$seed" --workers 2 --lib "$LIB" \
      ${extra[@]+"${extra[@]}"} --out "$OUT/fuzz/fuzz_$name.json" > "$OUT/fuzz/fuzz_$name.txt" 2>&1
  echo "fuzz $name (seed $seed, t1 ${t1:-rule}): $(tail -1 "$OUT/fuzz/fuzz_$name.txt")"
}
fuzz native 281 "" X=1
fuzz t2serial 282 "" EJ2K_T2_THREADS=1
fuzz t1wpb 283 wpb X=1
fuzz t1il 284 il X=1
fuzz dwtlines 285 "" EJ2KM_DWT=lines
fuzz t1wpb8 286 wpb8 X=1
fuzz t1shared 287 shared X=1
fuzz native2 288 "" X=1
fuzz api 289 "" X=1 --api decode                      # the public decode(prefer="gpu")
fuzz apibatch 290 "" EJ2KM_POISON=1 --api batch       # decode_batch, the case between two known-good files, poisoned
F=$DATA/generated
"$PY" -I bench/concurrency_gate.py --lib "$LIB" --out "$OUT/concurrency.json" --threads 4 --rounds 3 \
    $F/sizes/Y-rgb8/4MP.j2k $F/sizes/Y-rgb8/2MP.j2k $F/sizes/Y-rgb8/1MP.j2k $F/sizes/L-rgb8/1MP.j2k \
    $F/sizes/L-rgb8/4MP.j2k $F/sizes/Y-rgb8/0.25MP.j2k $F/bpp/Y-rgb8/r12.j2k $F/bpp/Y-rgb8/r4.j2k \
    $F/batchset/Y-rgb8/4MP/00.j2k $F/batchset/Y-rgb8/4MP/01.j2k $F/batchset/L-rgb8/1MP/00.j2k \
    $F/matrix/L-tiles512/deer.j2k $F/matrix/Y-tiles-prec/deer.j2k $F/matrix/Y9-default/spider_web.j2k \
    $F/sizes/Y-rgb8/8MP.j2k > "$OUT/concurrency.txt" 2>&1
echo "concurrency: $(tail -1 "$OUT/concurrency.txt")"
rm -f "$OUT"/*.txt "$OUT"/fuzz/*.txt
