#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Kit payload (GPU lane): gates G1-G4. clef2_parity on every fixture with hidden-state dumps against the
# reference, then the official head on the dumped states (G2). $1 = kit output directory.
set -u
OUT=${1:?kit output dir}
. "$(dirname "$0")/common.sh"
clef2_check_release "$OUT" || exit 3
BIN=$BUILD/extensions/build/clef2/build/clef2_parity
[ -x "$BIN" ] || BIN=$(find "$BUILD" -maxdepth 5 -name clef2_parity -type f -perm -u+x 2>/dev/null | head -1)
[ -x "$BIN" ] || { echo "clef2_parity not built under $BUILD" | tee "$OUT/not-ready.txt"; exit 3; }
[ -f "$REF/manifest.json" ] || { echo "reference missing at $REF (run tools/kit/clef2-reference.sh through the cpu lane first)" | tee "$OUT/not-ready.txt"; exit 3; }
clef2_sample_memory "$OUT" &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT
mkdir -p "$OUT/parity"
"$BIN" --model "$MODEL" --fixtures "$SRC/tests/fixtures/requests.json" --tokens "$SRC/tests/fixtures/tokens.json" \
  --reference "$REF" --out "$OUT/parity" --dump-hidden --context "$CONTEXT" > "$OUT/parity.log" 2>&1
rc=$?
echo "clef2_parity rc=$rc" >> "$OUT/parity.log"
cp "$OUT/parity/metrics.json" "$OUT/" 2>/dev/null
# G2: the official head (PyTorch, CPU, float32) on the device-captured hidden states. Needs no GPU.
env -u HF_TOKEN HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 \
  CLEF2_HEAD_DIR="$MODEL" CLEF2_MODEL_DIR="$MODEL" \
  "$PY" "$SRC/tools/reference/head_on_dump.py" --dump "$OUT/parity" > "$OUT/g2.log" 2>&1
rc2=$?
echo "head_on_dump rc=$rc2" >> "$OUT/g2.log"
cp "$OUT/parity/g2.json" "$OUT/" 2>/dev/null
du -sm "$OUT/parity" > "$OUT/parity-size.txt"
# Keep the device logits and answers; the hidden dumps (several hundred MB) stay in the work area, not the kit output.
[ "$rc" = 0 ] && [ "$rc2" = 0 ] && exit 0
exit 1
