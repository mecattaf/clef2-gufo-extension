#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Kit payload (GPU lane): clef2-parity into $1, then clef2-serve into $1/serve, in one lane acquisition.
# The two steps are separate processes, so each loads the model once. Exit 0 only when both pass.
set -u
OUT=${1:?kit output dir}
DIR=$(dirname "$0")
bash --noprofile --norc "$DIR/clef2-parity.sh" "$OUT"
rc1=$?
echo "parity rc=$rc1" > "$OUT/steps.txt"
mkdir -p "$OUT/serve"
bash --noprofile --norc "$DIR/clef2-serve.sh" "$OUT/serve"
rc2=$?
echo "serve rc=$rc2" >> "$OUT/steps.txt"
[ "$rc1" = 0 ] && [ "$rc2" = 0 ] && exit 0
exit 1
