# Third-party notices

This extension is an independent port. Its own source is MIT (see `LICENSE`).
Everything below is third-party material and keeps its own licence; the texts are
in `LICENSES/`.

## Source code

| Material | Where | Upstream and pin | Licence |
| --- | --- | --- | --- |
| Python-compatible JSON writer, Q8_0 quantizer, safetensors reader | `src/json_python.cpp`, `src/common/` | `mecattaf/reax-gufo-extension` at `ca57f0234a06433d8f9029a5e4dfdf949860f450` (v0.1.0); record in `src/VENDORED.md` | MIT: `LICENSE`; the engine it was ported with is under `LICENSES/reax-engine.txt` |
| Weight-layout conversions (norm fold, value-head order, decay, indexer split) | `src/trunk/weight_source.cpp`, `src/trunk/tensor_map.cpp` | `gufo-org/qwen38-flash-next-exl3-gufo-extension` 0.1.3: followed, not copied | MIT |
| Prompt encoding, span rules, joint schema head architecture, response format | `src/protocol/`, `src/head/` | `Cloudflare/clef-2` `joint_schema_model.py`, `tokenization_qwen4.py`, `encoding_qwen4.py` at `0fe0dd34811ce7402715d7f37ea48ae3147394df`: rewritten in C++, no file copied | Apache-2.0: `LICENSES/Apache-2.0.txt` |
| Q8_0 block format | `src/common/q8_quantize.cpp` | ggml (reference quantizer), via the reax donor | MIT |
| Qwen4 engine, tokenizer, safetensors reader | linked from the Gufo host through its public extension headers | Gufo 0.41.0 | MIT, not copied |
| Gufo public headers | included at build time from the Gufo SDK | Gufo 0.41.0 (API 0.3.76) | MIT, not copied into this repository |

## Model weights (not redistributed)

No weights are in this repository. `gufo model install clef-2` downloads the files
pinned in `extension.json` from Hugging Face.

| Component | Pin | Licence |
| --- | --- | --- |
| Clef-2 (trunk, joint head, tokenizer files) | `Cloudflare/clef-2` at `0fe0dd34811ce7402715d7f37ea48ae3147394df` | Apache-2.0: `LICENSES/Apache-2.0.txt` |
| Qwen4-35B-A3B (backbone the trunk was fine-tuned from) | Qwen team | Apache-2.0 |
