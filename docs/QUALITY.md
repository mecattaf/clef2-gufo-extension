# Quality and measurements

Status: **0.1.0 candidate, not yet run on a device.** Every device cell in section 4 says `not run`. Nothing in
this file is a measured claim about the GPU path until a receipt is named next to it.

Claim labels used throughout: **written** (code exists), **compiled** (builds against Gufo 0.41.0 with HIP
gfx1151), **cpu-tested** (a ctest passed on the CPU), **measured** (observed on the device, receipt named),
**assumed** (reasoned or read, never run).

## 1. The reference and what it proves

Cloudflare publishes the model and its Python code (`joint_schema_model.py`, tokenizer and prompt code) but no
per-request outputs. Two references were produced from the official files at revision
`0fe0dd34811ce7402715d7f37ea48ae3147394df`:

| Stage | What runs | Captured | Label |
| --- | --- | --- | --- |
| A | The official tokenizer, `encode_record`, `render` and `JointSchemaHead` (PyTorch, float32) on seeded inputs | `tests/fixtures/{requests,tokens,answers}.json`, `tests/fixtures/head/*.safetensors` | measured on the CPU, reproducible byte for byte (three runs) |
| B | The official code and the unmodified BF16 weights on the CPU, requests through the official `systemone()`, backbone from transformers 5.26.0 under BF16 autocast, n-gram table memory-mapped | `tests/fixtures/reference/<id>.json` (ids, logits, float32-head logits, probabilities, answers, hidden-state hashes); the full hidden states stay outside Git | measured on the CPU, 8 requests, 23 questions |

It proves: the prompt, spans, option order and JSON output of this extension equal the official code (Stage A);
the head is the official head (Stage A); the device trunk, quantized, lands near the official trunk's final
hidden states and answers (Stage B, once run on the device).

It does not prove: bit equality with Cloudflare's CUDA deployment (the reference is CPU autocast, and
transformers 5.26.0 stands in for the release's 5.26.0.dev0); anything about images or video (text only).
The BF16 head and the float32 head differ by up to 0.049 in logit on the same hidden state; the device runs the
float32 head, so the reference file carries both (`logits` and `logits_f32_head`).

Top-2 probability margins: 22 of 23 questions have a margin of at least 0.10. The exception is
`mixed-ten / q_choice_empty` at 0.023, which G3 does not use for its argmax check.

## 2. Gates

| Gate | Statement | Where it is checked | Threshold |
| --- | --- | --- | --- |
| G1 | Input ids, question spans and option spans equal the official encoder's, on all 8 fixtures | `clef2.protocol` (CPU); `clef2_parity` on the device path | exact |
| G2 | The native HIP head equals the official head on the same device-captured hidden states | `clef2_parity --dump-hidden`, then `tools/reference/head_on_dump.py` | max abs logit diff <= 2e-3 |
| G3 | End to end: same argmax on every question whose reference top-2 margin is >= 0.10; probabilities close | `clef2_parity --reference` | max abs probability diff <= 0.05, mean <= 0.015 |
| G4 | Reported only: mean per-position cosine of the device final hidden states against the reference | `clef2_parity --reference` | none |

If G3 misses on probability but holds on argmax, the release is filed with the measured numbers and the gate
used, and this file says so.

## 3. What was run without a device

| Check | Result | Label |
| --- | --- | --- |
| Protocol: ids, spans, option ids, semantics strings and full response bodies on 8 fixtures (224 checks) | pass | cpu-tested |
| Head: CPU float32 twin against the official head's goldens (3 requests), max abs logit diff <= 1e-4 | pass | cpu-tested |
| Tensor map: every one of the 1466 index names classified, 1102 shapes checked against the safetensors headers, `EngineConfig` accepted by the qwen4_35b_a3b traits, 40 layers bound with the routed-expert conversion skipped | pass | cpu-tested |
| Q8_0 quantizer unit vectors, n-gram row-to-file arithmetic and rows read through the engine's own table | pass | cpu-tested |
| Routed gate/up Q8_0 conversion (22.8 GB) | not run on the CPU (over the test's memory cap) | written |
| All HIP targets, the trunk load test, the GPU smoke test and `clef2_parity` | build | compiled |
| `gufo extension install` of the tree into an empty store with the deployed SDK | pass | compiled |
| HIP head (hipBLAS GEMM and attention kernels), trunk upload, hidden-state capture, `Trunk::Run`, the provider through `gufo decide` and `gufo serve decision` | never executed | written, compiled |

STATUS.md lists the exact ctest results and the build.

## 4. Device results (filled by the hardware round)

Every cell below is `not run` until a kit output directory is named.

| Item | Result | Receipt |
| --- | --- | --- |
| Load time from the official files | not run | |
| Device memory after load / peak host memory during load | not run | |
| `clef2.gpu.smoke` | not run | |
| One `gufo decide` request (README invoice): wall seconds, tokens | not run | |
| Seconds per input token (decode pass) | not run | |
| G1 on the device path | not run | |
| G2 head max abs logit diff | not run | |
| G3 argmax agreement on margin >= 0.10 questions | not run | |
| G3 max / mean abs probability diff | not run | |
| G4 mean / min cosine | not run | |
| `gufo serve decision`, one `POST /v1/systemone` | not run | |
| Install by URL into an empty store | not run | |
| Request that reaches 16,384 tokens | not run | |
| Images and video | not supported in 0.1.0 | |

## 5. Not in 0.1.0

Images and video, batching, multi-token prediction, an all-rows final-hidden hook (which would replace one decode
pass per input token by one prefill; it needs a change in the host and is future work, not a dependency).
