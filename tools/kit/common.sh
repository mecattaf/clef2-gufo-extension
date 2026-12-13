# SPDX-License-Identifier: MIT
# Shared by the kit payloads (sourced, not run). Paths follow the kit layout on the compute host:
#   <W>/gpu-kit/payloads/<payload>.sh, with the checkout at <W>/clef2-gufo-extension.
# Override with the variables below. Nothing here reads credentials or the network.
#   CLEF2_SRC        checkout holding tools/ and tests/fixtures   (default <W>/clef2-gufo-extension)
#   CLEF2_BUILD      build directory with clef2_parity            (default <SRC>.build)
#   CLEF2_STORE      extension store made by tools/kit/install-module.sh (default <SRC>.modules)
#   CLEF2_MODEL_DIR  the full release directory (50 files)         (required)
#   CLEF2_REF        reference capture directory                   (default <W>/data/clef2-ref)
#   CLEF2_PY         python with CPU torch                         (default <W>/venv/python/bin/python3)
KIT_PAYLOAD_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
W=${CLEF2_WORK:-/var/tmp/extension-tests}
SRC=${CLEF2_SRC:-$W/clef2-gufo-extension}
BUILD=${CLEF2_BUILD:-$SRC.build}
STORE=${CLEF2_STORE:-$SRC.modules}
MODEL=${CLEF2_MODEL_DIR:-/opt/models/weights/gufoext-clef-2}
REF=${CLEF2_REF:-$W/data/clef2-ref}
PY=${CLEF2_PY:-$W/venv/python/bin/python3}
GUFO=${CLEF2_GUFO:-$W/sdk/gufo-0.41.0/bin/gufo}
CONTEXT=${CLEF2_CONTEXT:-16384}

clef2_check_release() {  # $1 = output dir
  local f n
  for f in config.json model.safetensors.index.json joint_head.safetensors joint_head_config.json tiktoken.model tokenizer_config.json; do
    [ -f "$MODEL/$f" ] || { echo "release incomplete: $MODEL/$f missing" | tee "$1/not-ready.txt"; return 3; }
  done
  n=$(ls "$MODEL"/model-*-of-00033.safetensors 2>/dev/null | wc -l)
  [ "$n" = 33 ] || { echo "release incomplete: $n of 33 shards" | tee "$1/not-ready.txt"; return 3; }
}

# Samples MemAvailable and the process's RSS every 2 s into $1/rss.tsv (the kit writes its own mem.tsv) until killed. $2 = pid (optional).
clef2_sample_memory() {
  local out=$1 pid=${2:-}
  printf 'utc\tmem_available_kib\trss_kib\tgtt_used_bytes\n' > "$out/rss.tsv"
  while :; do
    printf '%s\t%s\t%s\t%s\n' "$(date -u +%FT%T)" "$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)" \
      "$( [ -n "$pid" ] && awk '/^VmRSS:/{print $2}' /proc/$pid/status 2>/dev/null )" \
      "$(cat /sys/class/drm/card1/device/mem_info_gtt_used 2>/dev/null)" >> "$out/rss.tsv"
    sleep 2
  done
}
