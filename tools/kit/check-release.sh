#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Staging check: the release directory ($1, default $CLEF2_MODEL_DIR) holds the 50 files of
# tools/kit/release-files.txt with the listed sizes. Prints OK or the differences; exit 1 on any.
set -u
DIR=${1:-${CLEF2_MODEL_DIR:-/opt/models/weights/gufoext-clef-2}}
LIST=$(dirname "$0")/release-files.txt
bad=0
while read -r name size; do
  got=$(stat -L -c %s "$DIR/$name" 2>/dev/null) || { echo "missing: $name"; bad=1; continue; }
  [ "$got" = "$size" ] || { echo "size differs: $name is $got, expected $size"; bad=1; }
done < "$LIST"
n=$(find -L "$DIR" -maxdepth 1 -type f | wc -l)
[ "$n" = "$(wc -l < "$LIST")" ] || { echo "file count $n, expected $(wc -l < "$LIST")"; bad=1; }
[ "$bad" = 0 ] && echo "OK: $(wc -l < "$LIST") files"
exit $bad
