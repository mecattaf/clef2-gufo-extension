#!/usr/bin/env bash
# lane: cpu
# SPDX-License-Identifier: MIT
# GPU-kit payload: the Clef-2 Stage B reference (Cloudflare's code on the unmodified BF16 release, CPU only,
# disk offload from the original safetensors, n-gram table resident). A heavy-memory CPU job; it never opens
# the GPU or the NPU. $1 = kit output dir. Launch line: tools/reference/README.md ("Stage B").
# Environment (defaults derived from the kit location: <W>/gpu-kit/payloads/<this file>):
#   CLEF2_SRC       repository checkout holding tools/reference and tests/fixtures (default <W>/clef2-reference)
#   CLEF2_MODEL_DIR release snapshot (default /opt/models/weights/gufoext-clef-2)
#   CLEF2_REF_OUT   result directory (default <W>/data/clef2-ref); written as <out>.partial, renamed when complete
#   CLEF2_PY        python with CPU torch (default <W>/venv/python/bin/python3)
#   CLEF2_SITE      transformers >= 5.26 overlay (default <W>/venv/clef2/site)
#   CLEF2_ARGS      extra arguments for full_reference.py (for example "--arithmetic f32")
set -uo pipefail
OUT=${1:?kit output dir}
KIT=$(cd "$(dirname "$0")/.." && pwd)
W=$(dirname "$KIT")
SRC=${CLEF2_SRC:-$W/clef2-reference}
MODEL=${CLEF2_MODEL_DIR:-/opt/models/weights/gufoext-clef-2}
DATA=${CLEF2_REF_OUT:-$W/data/clef2-ref}
PY=${CLEF2_PY:-$W/venv/python/bin/python3}
SITE=${CLEF2_SITE:-$W/venv/clef2/site}
SCRATCH=$W/clef2-reference.scratch
mkdir -p "$SCRATCH/hf-home" "$(dirname "$DATA")"

for f in config.json model.safetensors.index.json joint_schema_model.py joint_head.safetensors tiktoken.model; do
  [ -f "$MODEL/$f" ] || { echo "release incomplete: $MODEL/$f missing" | tee "$OUT/not-ready.txt"; exit 3; }
done
n=$(ls "$MODEL"/model-*-of-00033.safetensors 2>/dev/null | wc -l)
[ "$n" = 33 ] || { echo "release incomplete: $n of 33 shards" | tee "$OUT/not-ready.txt"; exit 3; }

rm -rf "$DATA.partial" "$SCRATCH/offload"
cd "$SCRATCH" || exit 2
# shellcheck disable=SC2086
env -u HF_TOKEN HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$SCRATCH/hf-home" \
  TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=16 \
  nice -n 10 "$PY" -I "$SRC/tools/reference/full_reference.py" \
  --site "$SITE" --model-dir "$MODEL" --fixtures "$SRC/tests/fixtures" \
  --out "$DATA.partial" --offload "$SCRATCH/offload" --threads 16 --budget-seconds 2400 \
  ${CLEF2_ARGS:-} > "$OUT/reference.log" 2>&1
rc=$?
echo "full_reference rc=$rc" >> "$OUT/reference.log"
cp "$DATA.partial/manifest.json" "$OUT/" 2>/dev/null
du -sm "$SCRATCH/offload" >> "$OUT/reference.log" 2>&1
if [ $rc -eq 0 ]; then
  rm -rf "$DATA"
  mv "$DATA.partial" "$DATA"
  echo "reference: $DATA" >> "$OUT/reference.log"
fi
rm -rf "$SCRATCH/offload"
exit $rc
