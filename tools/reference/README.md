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

    run_all.sh prints them; see the result of `sha256sum tests/fixtures/*.json tests/fixtures/head/*`.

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
