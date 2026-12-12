# Third-party notices

This extension is an independent port. Its own source is MIT (see `LICENSE`).
Everything below is third-party material and keeps its own licence; the texts are
in `LICENSES/`.

## Source code

| Material | Where | Upstream and pin | Licence |
| --- | --- | --- | --- |
| Python-compatible JSON writer, Q8_0 quantizer, safetensors reader | `src/json_python.cpp`, `src/common/` | `mecattaf/reax-gufo-extension` at `ca57f0234a06433d8f9029a5e4dfdf949860f450` (v0.1.0); record in `src/VENDORED.md` | MIT: `LICENSE`; the engine it was ported with is under `LICENSES/reax-engine.txt` |
| Gufo public headers | included at build time from the Gufo SDK | Gufo 0.41.0 (API 0.3.76) | MIT, not copied into this repository |

## Model weights (not redistributed)

No weights are in this repository. `gufo model install clef-2` downloads the files
pinned in `extension.json` from Hugging Face.

| Component | Pin | Licence |
| --- | --- | --- |
| Clef-2 (trunk, joint head, tokenizer files) | `Cloudflare/clef-2` at `0fe0dd34811ce7402715d7f37ea48ae3147394df` | Apache-2.0: `LICENSES/Apache-2.0.txt` |
| Qwen4-35B-A3B (backbone the trunk was fine-tuned from) | Qwen team | Apache-2.0 |
