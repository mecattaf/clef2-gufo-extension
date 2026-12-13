#!/usr/bin/env bash
# lane: cpu
# SPDX-License-Identifier: MIT
# Kit payload (CPU lane): the reference capture, only if data/clef2-ref/manifest.json is missing.
# Delegates to tools/reference/clef2-ref.payload.sh. $1 = kit output directory.
set -u
OUT=${1:?kit output dir}
. "$(dirname "$0")/common.sh"
if [ -f "$REF/manifest.json" ]; then echo "reference present at $REF; nothing to do" | tee "$OUT/skipped.txt"; exit 0; fi
export CLEF2_SRC=$SRC CLEF2_MODEL_DIR=$MODEL CLEF2_REF_OUT=$REF
exec bash "$SRC/tools/reference/clef2-ref.payload.sh" "$OUT"
