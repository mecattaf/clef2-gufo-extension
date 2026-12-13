#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Not a kit payload: installs the extension into a fresh store with the deployed Gufo's SDK (compile only,
# no device). Run under the build lock, outside the device lane. Output: $CLEF2_STORE/{home,store}.
set -eu
. "$(dirname "$0")/common.sh"
rm -rf "$STORE"; mkdir -p "$STORE/home" "$STORE/store"
env HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CMAKE_BUILD_PARALLEL_LEVEL=24 HOME="$STORE/home" \
  GUFO_SDK_DIR="$W/sdk/gufo-0.41.0-sdk/lib/gufo/sdk" GUFO_EXTENSIONS_DIR="$STORE/store" \
  "$GUFO" extension install "$SRC" --yes
