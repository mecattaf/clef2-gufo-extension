#!/usr/bin/env bash
# lane: cpu
# SPDX-License-Identifier: MIT
# Kit payload (cpu lane): the Stage B reference in float32 arithmetic (no autocast) on a few requests, to measure
# how far the reference itself moves with its arithmetic. Writes <W>/data/clef2-ref-f32. $1 = kit output dir.
# Requests: CLEF2_F32_REQUESTS (default readme-invoice,nested-json). The 4-layer f32 plumbing run peaked at 8 GiB anonymous.
set -uo pipefail
OUT=${1:?kit output dir}
. "$(dirname "$0")/common.sh"
SITE=${CLEF2_SITE:-$W/venv/clef2/site}
S=$W/clef2-reference.scratch
REQ=${CLEF2_F32_REQUESTS:-readme-invoice,nested-json}
DATA=$W/data/clef2-ref-f32
rm -rf "$S/offload-f32" "$DATA.partial"; mkdir -p "$S/offload-f32" "$S/hf-home"
cd "$S" || exit 2
nice -n 10 env -u HF_TOKEN HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  HF_HOME="$S/hf-home" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=16 CLEF2_HEAD_DIR="$MODEL" \
  "$PY" -I "$SRC/tools/reference/full_reference.py" --site "$SITE" --model-dir "$MODEL" --fixtures "$SRC/tests/fixtures" \
  --out "$DATA.partial" --offload "$S/offload-f32" --threads 16 --arithmetic f32 \
  --requests "$REQ" --required "$REQ" --budget-seconds 3000 > "$OUT/reference.log" 2>&1
rc=$?
echo "full_reference rc=$rc" >> "$OUT/reference.log"
cp "$DATA.partial/manifest.json" "$OUT/" 2>/dev/null
[ $rc = 0 ] && { rm -rf "$DATA"; mv "$DATA.partial" "$DATA"; }
rm -rf "$S/offload-f32"
exit $rc
