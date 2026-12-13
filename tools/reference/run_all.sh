#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Regenerate every golden, in order. Usage: run_all.sh [--out DIR]
# Prints the sha256 of every output. Run from anywhere; needs CLEF2_HEAD_DIR.
set -euo pipefail
cd "$(dirname "$0")"
PY="${CLEF2_PYTHON:-python3}"
ARGS=("$@")
"$PY" make_fixtures.py "${ARGS[@]}"
"$PY" tokens.py "${ARGS[@]}"
"$PY" answers.py "${ARGS[@]}"
"$PY" head_goldens.py "${ARGS[@]}"
if [ "${1:-}" = "--out" ]; then OUT="$2"; else OUT="../../tests/fixtures"; fi
(cd "$OUT" && find . -type f | sort | xargs sha256sum)
