#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Kit payload (GPU lane): the whole evidence set in one lane acquisition, each step a separate process that
# loads the model once: clef2-load-smoke into $1/smoke; when it passes, clef2-parity into $1/parity-run and
# clef2-serve into $1/serve. When the smoke fails, clef2_trunk_load_test runs instead (separates a trunk load
# fault from a runner fault) and the job stops. $1 = kit output directory. Exit 0 only when every step passes.
set -u
OUT=${1:?kit output dir}
DIR=$(dirname "$0")
. "$DIR/common.sh"
step() {  # $1 = name, $2 = payload
  mkdir -p "$OUT/$1"
  local t0 t1 rc
  t0=$(date +%s)
  bash --noprofile --norc "$DIR/$2" "$OUT/$1"
  rc=$?
  t1=$(date +%s)
  echo "$1 rc=$rc seconds=$((t1 - t0)) end=$(date -u +%FT%TZ)" | tee -a "$OUT/steps.txt"
  return $rc
}
step smoke clef2-load-smoke.sh
if [ $? != 0 ]; then
  BIN=$BUILD/extensions/build/clef2/build/clef2_trunk_load_test
  mkdir -p "$OUT/trunk-load"
  if [ -x "$BIN" ]; then
    t0=$(date +%s)
    "$BIN" "$MODEL" 4096 > "$OUT/trunk-load/stdout.txt" 2> "$OUT/trunk-load/stderr.txt"
    echo "trunk-load rc=$? seconds=$(( $(date +%s) - t0 ))" | tee -a "$OUT/steps.txt"
  fi
  exit 1
fi
step parity-run clef2-parity.sh; rc1=$?
step serve clef2-serve.sh; rc2=$?
[ "$rc1" = 0 ] && [ "$rc2" = 0 ] && exit 0
exit 1
