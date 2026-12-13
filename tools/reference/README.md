# Reference goldens (Stage A)

These scripts run Cloudflare's official Clef-2 Python code, unmodified, and write
the small fixtures the protocol and head packages test against. Only the head
file set is needed (not the 114 GB trunk): `joint_head.safetensors`,
`joint_head_config.json`, `joint_schema_model.py`, `tokenization_qwen4.py`,
`encoding_qwen4.py`, `tiktoken.model`, `tokenizer_config.json`. None of those
files is stored in this repository.

Environment used for the committed fixtures: Python 3.x venv with torch 2.14.1
(CPU), transformers 5.17.0, safetensors 0.8.0, tiktoken 0.12.0, tokenizers
0.23.2, numpy 2.5.3. Official files from `Cloudflare/clef-2` at revision
`0fe0dd34811ce7402715d7f37ea48ae3147394df`. Run under `HF_HUB_OFFLINE=1`.

## Commands

    export CLEF2_HEAD_DIR=/path/to/head-file-set
    export CLEF2_PYTHON=/path/to/venv/bin/python
    tools/reference/run_all.sh                 # rewrites tests/fixtures, prints sha256s
    tools/reference/run_all.sh --out /tmp/x    # same into another directory

Or one by one, from `tools/reference/` and in this order:

    python make_fixtures.py   # requests.json (pure Python)
    python tokens.py          # tokens.json (official tokenizer + encode_record, processor=None)
    python answers.py         # answers.json (seed 20261213, official softmax + systemone_answer)
    python head_goldens.py    # head/<id>.safetensors (requests 1, 3, 5) and head-tensors.json

Re-running reproduces byte-identical files (checked three times, single-threaded
torch, deterministic algorithms). SHA-256 of the committed files:

    5e3475ed1a40973f3af46f1040e9d8a75f2d04e9de81c809f67b641e6ef88e52  answers.json
    7d2667a564e963a3eef417c31ef4ebf280540318491dcf6c7305bd4c918f5648  head-tensors.json
    820390048199ac991251031f406611902316206b22ddf916bf6d2badd762994b  requests.json
    a110d8a0321d8b4c0364d4cf41fb23c2adb599994e9101f18f85c71ed219693c  tokens.json
    781fd4f77532e07d4156aec9d351a2f4b1473be7b6bc12b8cdcfcf34c634ba0d  head/noul-custom.safetensors
    e6a8f4e30c68c580a10a1534853dd3c4b5004db61662bbc7e14bad91dfc66697  head/readme-invoice.safetensors
    e87971d653a33beec03364e286ca5ad22fb25b1c8f0f6caebbafe9cdf684051c  head/score-5.safetensors

## Notes for consumers

- `joint_head.safetensors` stores BF16 tensors (see `head-tensors.json`). The
  head goldens run the official head in float32 (BF16 weights widened exactly),
  eval mode.
- The head reads `input_ids` only inside option spans. The goldens give the
  compact table `rows` (one row per unique id in `row_ids`, normal x 0.02,
  seeded SEED + token id) instead of a full vocabulary matrix.
- `hidden` is standard normal F32 seeded 20261213; per-question tensors are
  `lexical.NN` (per-option mean of `rows`) and `logits.NN`, NN = question index.
- Answers logits are float32 normal(0, 2), drawn from one generator in request
  and question order.

# Full-model reference (Stage B)

`full_reference.py` runs Cloudflare's code on the unmodified BF16 release, on the
CPU, and captures per request what the device parity gate compares against:
input ids, `last_hidden_state`, head logits, probabilities and the SystemOne
answer. The script docstring says exactly what runs and how.

- Code: `joint_schema_model.py` and the tokenizer, loaded from the release
  snapshot as they are; requests go through the official `systemone()`.
- Backbone: transformers' `Qwen4MoeForConditionalGeneration` (transformers
  5.26.0; the release config names 5.26.0.dev0; 5.17.0 does not have the class),
  `from_pretrained(dtype=bfloat16, attn_implementation="sdpa", use_kernels=False)`
  with a CPU/disk device map. Decoder blocks and the vision tower are
  disk-offloaded: accelerate reads each module's tensors from the original
  safetensors when it runs and drops them afterwards. The offload folder must
  stay empty: the script stops if it grows past 1 GiB. The n-gram table (38 GiB),
  the embeddings, the final mixer and lm_head stay resident.
- Arithmetic: `torch.autocast("cpu", dtype=torch.bfloat16)` around backbone and
  head, the official policy on another device. If an op has no BF16 CPU path or a
  value is non-finite, the script switches to float32 compute over the same BF16
  weights and reruns every request. The manifest records which was used.
- Checks before the backbone loads: the input ids and spans of every request equal
  `tests/fixtures/tokens.json`, and the release head in float32 reproduces
  `tests/fixtures/head/*` (tolerance 1e-4).
- Order: requests 1, 2, 3, 4, 5 and 7 always run; 6 and 8 run only if they fit
  before 2400 s from the start.

Environment: the CPU-torch venv used for Stage A (torch 2.14.1, accelerate
1.14.0, safetensors 0.8.0, tokenizers 0.23.2, tiktoken 0.12.0) plus an overlay
directory passed with `--site`, made with

    uv pip install --python <venv python> --target <overlay> --no-deps \
      transformers==5.26.0 huggingface-hub==2.4.0 httpx2==2.18.1 httpcore2==2.18.1 truststore==0.10.5

Outputs, under the run's `--out`: `<id>/{input_ids.json, hidden.f32,
logits.json, probabilities.json, answer.json}` and `manifest.json`. That holds
the sha256 of every file, the arithmetic, versions, load and wall time, the peak
memory and the offload folder size. `hidden.f32` is raw little-endian float32
`[T][2048]`. `logits.json` has the shape `tools/parity` reads, with
`logits_f32_head` per question: the release head in float32 on the same hidden
state, which is the head the device runs. The repository copies are
`tests/fixtures/reference/<id>.json` and `manifest.json`: logits, probabilities,
answers and the sha256 of `hidden.f32`. The hidden states stay with the run
outputs.

Plumbing test (not a reference: first N layers, no n-gram block, about 4 GiB):

    python -I full_reference.py --site <overlay> --model-dir <release> \
      --fixtures tests/fixtures --out <dir> --offload <dir> --smoke-layers 4 \
      --requests noul-custom --required noul-custom

## Stage B launch (development host)

The capture is a heavy-memory CPU job for the GPU kit's CPU lane. Expected peak
is about 42 GiB anonymous memory: the 38 GiB n-gram table, about 2 GiB of
process and activations, and one offloaded module at a time. The float32
fallback adds about 6 GiB. The 4-layer plumbing test peaked at 1.2 GiB
anonymous memory. The job declares 52 GiB and caps the scope at 60 GiB; the
headroom is page cache for the offloaded weights. Stage the payload, then launch it from the storage host in the
background:

    W=/var/tmp/extension-tests; K=$W/gpu-kit
    rsync -a --exclude .git ./ compute-host:$W/clef2-reference/
    ssh compute-host cp $W/clef2-reference/tools/reference/clef2-ref.payload.sh $K/payloads/clef2-ref.sh
    remote-exec compute-host --cwd $W -- systemd-run --user --scope -q -p MemoryMax=60G -p MemorySwapMax=0 -- \
      runtime-test -- env LANE=cpu WAIT=3600 \
      CLEF2_MODEL_DIR=/opt/models/weights/gufoext-clef-2 \
      bash --noprofile --norc $K/gpu_job.sh clef2-ref $K/payloads/clef2-ref.sh 3300 52

Exit 75 or 76: the lane was busy or memory was short; retry a few minutes later.
The result is `$W/data/clef2-ref` (written as `clef2-ref.partial`, renamed on
success). The kit output directory `$K/out/clef2-ref-<utc>/` holds
`reference.log` and a copy of `manifest.json`. Copy the repository fixtures with

    rsync -a compute-host:$W/data/clef2-ref/fixtures/reference/ tests/fixtures/reference/
