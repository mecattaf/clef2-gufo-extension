#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Kit payload (GPU lane, short): evidence d plus the serve request. Through the module installed by URL
# (tools/kit/url-install.sh): one `gufo decide` on the README request, then `gufo serve decision` with both
# served names and one POST /v1/systemone of the same request. $1 = kit output directory.
set -u
OUT=${1:?kit output dir}
. "$(dirname "$0")/common.sh"
clef2_check_release "$OUT" || exit 3
R=$W/clef2-url-smoke
[ -d "$R/store/clef2" ] || { echo "no URL-installed store at $R" | tee "$OUT/not-ready.txt"; exit 3; }
cp "$R/out/install.log" "$OUT/"
export HOME=$R/home GUFO_EXTENSIONS_DIR=$R/store
REQ=$SRC/tools/kit/requests/readme-invoice.json
cp "$REQ" "$OUT/request.json"
"$GUFO" diagnose --section extensions > "$OUT/diagnose.txt" 2>&1
t0=$(date +%s.%N)
"$GUFO" decide --model "$MODEL" --clef2-context "$CONTEXT" --request "$REQ" > "$OUT/decide.json" 2> "$OUT/decide.err"
echo "decide rc=$? seconds=$(awk -v a="$t0" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}')" | tee "$OUT/steps.txt"
PORT=${CLEF2_PORT:-18142}; URL=http://127.0.0.1:$PORT
"$GUFO" serve decision --model "$MODEL" --clef2-context "$CONTEXT" --served-model-name clef-2 \
  --served-model-name Cloudflare/clef-2 --host 127.0.0.1 --port "$PORT" > "$OUT/serve.log" 2>&1 &
SP=$!
trap 'kill $SP 2>/dev/null; wait $SP 2>/dev/null' EXIT
t0=$(date +%s.%N); ready=0
for i in $(seq 600); do
  if curl -fsS --max-time 2 "$URL/ready" > /dev/null 2>&1; then ready=1; break; fi
  kill -0 $SP 2>/dev/null || break
  sleep 1
done
echo "ready=$ready after $(awk -v a="$t0" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}') s" | tee -a "$OUT/steps.txt"
[ "$ready" = 1 ] || exit 1
curl -sS "$URL/v1/models" > "$OUT/models.json" 2>&1
t1=$(date +%s.%N)
code=$(curl -sS --max-time 600 -o "$OUT/response.json" -w '%{http_code}' -H 'Content-Type: application/json' \
  --data-binary @"$REQ" "$URL/v1/systemone" 2> "$OUT/curl.err")
echo "post http=$code seconds=$(awk -v a="$t1" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}')" | tee -a "$OUT/steps.txt"
grep -E 'VmRSS|VmHWM' /proc/$SP/status >> "$OUT/steps.txt" 2>&1
[ "$code" = 200 ] && grep -q '"choice":"overdue"' "$OUT/decide.json" && exit 0
exit 1
