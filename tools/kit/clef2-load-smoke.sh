#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Kit payload (GPU lane): one `gufo decide` on the README invoice request through the installed extension.
# Records load-plus-answer time and memory. $1 = kit output directory. Launch line: RECIPES.md step 4.
set -u
OUT=${1:?kit output dir}
. "$(dirname "$0")/common.sh"
clef2_check_release "$OUT" || exit 3
[ -d "$STORE" ] || { echo "no extension store at $STORE (run tools/kit/install-module.sh first)" | tee "$OUT/not-ready.txt"; exit 3; }
export HOME=$STORE/home GUFO_EXTENSIONS_DIR=$STORE/store
REQ=$SRC/tools/kit/requests/readme-invoice.json
cp "$REQ" "$OUT/request.json"
"$GUFO" --version > "$OUT/gufo-version.txt" 2>&1
"$GUFO" diagnose --section extensions --json > "$OUT/diagnose-extensions.json" 2> "$OUT/diagnose-extensions.err"
t0=$(date +%s.%N)
"$GUFO" decide --model "$MODEL" --clef2-context "$CONTEXT" --request "$REQ" > "$OUT/response.json" 2> "$OUT/decide.err" &
DP=$!
clef2_sample_memory "$OUT" "$DP" &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT
peak=0
while kill -0 "$DP" 2>/dev/null; do
  r=$(awk '/^VmHWM:/{print $2}' /proc/$DP/status 2>/dev/null); [ -n "$r" ] && [ "$r" -gt "$peak" ] && peak=$r
  sleep 1
done
wait "$DP"; rc=$?
t1=$(date +%s.%N)
kill $SAMPLER 2>/dev/null
echo "decide rc=$rc seconds=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", b-a}') peak_rss_kib=$peak" | tee "$OUT/timing.txt"
awk -F'\t' 'NR>1 && $2!=""{ if(min==""||$2<min)min=$2 } END{printf "min_mem_available_kib=%s\n", min}' "$OUT/rss.tsv" >> "$OUT/timing.txt"
exit $rc
