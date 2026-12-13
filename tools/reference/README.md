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
