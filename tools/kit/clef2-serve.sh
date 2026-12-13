#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Kit payload (GPU lane): `gufo serve decision`, one POST /v1/systemone with the README request, then stop.
# $1 = kit output directory.
set -u
OUT=${1:?kit output dir}
. "$(dirname "$0")/common.sh"
clef2_check_release "$OUT" || exit 3
[ -d "$STORE" ] || { echo "no extension store at $STORE (run tools/kit/install-module.sh first)" | tee "$OUT/not-ready.txt"; exit 3; }
export HOME=$STORE/home GUFO_EXTENSIONS_DIR=$STORE/store
PORT=${CLEF2_PORT:-18141}
URL=http://127.0.0.1:$PORT
REQ=$SRC/tools/kit/requests/readme-invoice.json
cp "$REQ" "$OUT/request.json"
"$GUFO" serve decision --model "$MODEL" --clef2-context "$CONTEXT" --served-model-name clef-2 --served-model-name Cloudflare/clef-2 \
  --host 127.0.0.1 --port "$PORT" > "$OUT/serve.log" 2>&1 &
SP=$!
clef2_sample_memory "$OUT" "$SP" &
SAMPLER=$!
trap 'kill $SP $SAMPLER 2>/dev/null; wait $SP 2>/dev/null' EXIT
t0=$(date +%s.%N)
ready=0
for i in $(seq 1500); do
  if curl -fsS --max-time 2 "$URL/ready" > /dev/null 2>&1; then ready=1; break; fi
  kill -0 $SP 2>/dev/null || break
  sleep 1
done
echo "ready=$ready after $(awk -v a="$t0" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}') s" > "$OUT/ready.txt"
grep -E 'VmRSS|VmHWM' /proc/$SP/status >> "$OUT/ready.txt" 2>&1
[ "$ready" = 1 ] || { echo "server not ready"; exit 1; }
curl -sS "$URL/v1/models" > "$OUT/models.json" 2>&1
t1=$(date +%s.%N)
curl -sS --max-time 600 -o "$OUT/response.json" -w '%{http_code}\n' -H 'Content-Type: application/json' \
  --data-binary @"$REQ" "$URL/v1/systemone" > "$OUT/http-code.txt" 2> "$OUT/curl.err"
echo "post seconds=$(awk -v a="$t1" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}') http=$(cat "$OUT/http-code.txt")" > "$OUT/timing.txt"
grep -E 'VmRSS|VmHWM' /proc/$SP/status >> "$OUT/timing.txt" 2>&1
kill $SP 2>/dev/null; wait $SP 2>/dev/null
trap - EXIT
kill $SAMPLER 2>/dev/null
[ "$(cat "$OUT/http-code.txt")" = 200 ] && exit 0
exit 1
