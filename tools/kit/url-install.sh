#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Not a kit payload: evidence d. Installs the tagged public commit by URL into an empty store with the deployed
# Gufo's SDK (compile only, no device). Run under the build lock. Output: <W>/clef2-url-smoke/{home,store,out}.
set -u
W=/var/tmp/extension-tests; R=$W/clef2-url-smoke
URL=${1:?url@commit}
rm -rf "$R"; mkdir -p "$R/home" "$R/store" "$R/out"
s=$(date +%s)
env HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CMAKE_BUILD_PARALLEL_LEVEL=24 HOME="$R/home" \
  GUFO_SDK_DIR="$W/sdk/gufo-0.41.0-sdk/lib/gufo/sdk" GUFO_EXTENSIONS_DIR="$R/store" \
  "$W/sdk/gufo-0.41.0/bin/gufo" extension install "$URL" --yes > "$R/out/install.log" 2>&1
rc=$?
echo "install rc=$rc seconds=$(( $(date +%s) - s )) warnings=$(grep -c -i 'warning' "$R/out/install.log")" | tee -a "$R/out/install.log"
exit $rc
