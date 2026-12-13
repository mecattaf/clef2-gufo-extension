# Quality and measurements

Status: **0.1.0, run on the device** (AMD Strix Halo, Radeon 8060S, gfx1151; Linux 7.4.0-rc6; Gufo 0.41.0 `06aea4c`,
extension API 0.3.76) on 2026-12-13. Receipts: `docs/evidence/device-20261213/` (kit job `clef2-all-20261213T034121Z`).

In short, the weakest result first:

- **G3's max-probability bound (0.05) is not met**: 0.125 on one question against the official-policy reference
  (BF16 autocast), 0.194 on another against the float32 reference. The official code itself, run in those two
  arithmetics, differs by up to 0.257 on these questions (section 5), so the bound is tighter than the reference's
  own precision. Argmax agreement (22 of 22 clear questions against BF16, 23 of 23 against float32) and the mean
  bound (0.014 and 0.012, gate 0.015) are met. The release is filed with these numbers; the gate is not relaxed
  silently.
- G1 (tokens and spans) and G2 (native head against the official head, 2.4e-6) pass.
- 27 ms per input token, because the trunk runs one decode pass per input token (no all-rows hidden hook in Gufo
  0.41.0). Text only.

Claim labels used throughout: **written** (code exists), **compiled** (builds against Gufo 0.41.0 with HIP
gfx1151), **cpu-tested** (a ctest passed on the CPU), **measured** (observed on the device, receipt named),
**assumed** (reasoned or read, never run).

## 1. The reference and what it proves

Cloudflare publishes the model and its Python code (`joint_schema_model.py`, tokenizer and prompt code) but no
per-request outputs. Three references were produced from the official files at revision
`0fe0dd34811ce7402715d7f37ea48ae3147394df`:

| Stage | What runs | Captured | Label |
| --- | --- | --- | --- |
| A | The official tokenizer, `encode_record`, `render` and `JointSchemaHead` (PyTorch, float32) on seeded inputs | `tests/fixtures/{requests,tokens,answers}.json`, `tests/fixtures/head/*.safetensors` | measured on the CPU, reproducible byte for byte (three runs) |
| B | The official code and the unmodified BF16 weights on the CPU, requests through the official `systemone()`, backbone from transformers 5.26.0 under BF16 autocast, n-gram table memory-mapped | `tests/fixtures/reference/<id>.json` (ids, logits, float32-head logits, probabilities, answers, hidden-state hashes); the full hidden states stay outside Git | measured on the CPU, 8 requests, 23 questions |
| B32 | Stage B again in float32 arithmetic (no autocast; the BF16 weights widened exactly), same code, files and requests | `tests/fixtures/reference-f32/<id>.json` | measured on the CPU, 8 requests, 23 questions; deterministic (two runs equal) |

It proves: the prompt, spans, option order and JSON output of this extension equal the official code (Stage A);
the head is the official head (Stage A); the device trunk, quantized, gives the official answers (Stage B and B32,
section 4).

It does not prove: bit equality with Cloudflare's CUDA deployment (the references run on the CPU, not CUDA, and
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
used, and this file says so. It did (section 4): argmax and mean pass, the max bound does not.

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
| HIP head (hipBLAS GEMM and attention kernels), trunk upload, hidden-state capture, `Trunk::Run`, the provider through `gufo decide` and `gufo serve decision` | not run without a device; run on the device in section 4 | measured |

All five CPU ctests passed against the full release (none skipped); the build of every manifest target took 76 s.

## 4. Device results (measured)

Receipts are under `docs/evidence/device-20261213/` (E below). One lane acquisition, three steps, each a process
that loads the model once: smoke (`gufo decide`), parity (`clef2_parity` and `head_on_dump.py`), serve.

| Item | Result | Receipt |
| --- | --- | --- |
| Load from the official files (local NVMe) | 62 s (first load, `gufo decide` 69.4 s minus its 7.3 s decision); 36.9 s for the third load (`load_completed`) | E `smoke/timing.txt`, `smoke/decide.err`, `serve/serve.log` |
| Memory once loaded | 42.3 GB GPU memory (GTT, 39.4 GiB); process RSS 1.8 GB | E `mem.tsv`, `serve/ready.txt` |
| Memory at the peak of the load | MemAvailable fell by 61.5 GiB (66.0 GB; no other job ran during this step); process peak RSS 28.3 GB (host staging) | E `mem.tsv`, `smoke/timing.txt` |
| One `gufo decide` request (README invoice, 260 tokens) | rc 0; `overdue` 0.9977, `large` 0.9985 (reference: 0.9980, 0.9985); 7.29 s (trunk 7.18 s, head 0.095 s) | E `smoke/` |
| Seconds per input token (one decode pass each) | 27.6 ms in the smoke step (no other job on the host); 26.9 ms on all 8 parity requests (a CPU-only job of another project ran beside) | E `smoke/decide.err`, `parity/metrics.json` |
| Head | 7 to 27 ms per request (109 ms on the first) | E `parity/metrics.json` |
| G1 on the device path | pass: ids and spans equal on 8 of 8 requests | E `parity/metrics.json` |
| G2 head, max abs logit diff | pass: 2.4e-6 (gate 2e-3), 23 questions | E `parity/g2.json` |
| G3 against Stage B (BF16 autocast, the official policy) | argmax 22 of 22 questions with margin >= 0.10 (and 23 of 23 overall); mean 0.0140 (gate 0.015); **max 0.125, gate 0.05 not met** (`nested-json / healthy`; then 0.081, 0.063, 0.061; 19 of 23 within 0.05) | E `parity/metrics.json`, `gates/device-vs-bf16.json` |
| G3 against B32 (float32) | argmax 23 of 23; mean 0.0120; **max 0.194, not met** (`mixed-ten / q_score_missing`; every other question within 0.047) | E `gates/device-vs-f32.json` |
| G3 against Stage B's float32-head logits | argmax 22 of 22; mean 0.0142; max 0.127 | E `parity/metrics.json` (`G3_f32_head`) |
| G4 mean / min cosine of final hidden states | 0.952 / 0.322 against Stage B; 0.957 against B32 (4,040 positions) | E `parity/metrics.json`, `gates/device-vs-f32.json` |
| `gufo serve decision`, one `POST /v1/systemone` | loaded and listened (36.9 s); the POST got 404 `model_not_found`: the request names `Cloudflare/clef-2` and only `clef-2` was served. The README now serves both names. Not rerun on this commit | E `serve/` |
| Request that reaches 16,384 tokens | not run (about 7.5 minutes at the measured speed) | |
| Images and video | not supported in 0.1.0 | |

The device run is deterministic: the 36 prompt tokens that `readme-invoice` and `long-text` share give bit-identical
hidden states in both requests.

## 5. How precise the reference is

The per-position cosine between device and reference starts at 1.000 on the first three tokens and settles near
0.95. The same spread appears between the references themselves, measured on the same 8 requests:

| Comparison | Hidden cosine (mean) | G3 argmax | G3 max / mean probability diff | Within 0.05 |
| --- | --- | --- | --- | --- |
| Device vs B32 (float32) | 0.957 | 23 / 23 | 0.194 / 0.0120 | 22 of 23 |
| Stage B (BF16 autocast) vs B32 (float32) | 0.953 | 23 / 23 | 0.257 / 0.0200 | 19 of 23 |
| Device vs Stage B | 0.952 | 22 / 22 | 0.125 / 0.0140 | 19 of 23 |
| B32 run 1 vs run 2 (2 requests) | 1.000 | 4 / 4 | 0.000 / 0.000 | 4 of 4 |

Receipts: `docs/evidence/device-20261213/gates/` (made with `tools/parity/gate_offline.py`, the same arithmetic as
`clef2_parity`).

- The official code in its two arithmetics disagrees by more than the device disagrees with either: on
  `mixed-ten / q_score_missing` BF16 autocast and float32 differ by 0.257; on `nested-json / healthy` the device
  gives 0.898, float32 0.877 and BF16 autocast 0.773.
- The BF16-autocast run is not reproducible across prompt lengths. The 36 prompt tokens shared by two requests give
  hidden states that agree only to cosine 0.828 (max abs diff 11.1). The float32 run agrees to 0.998, the device
  exactly.
- So G3's 0.05 max bound, set before any of this was measured, is tighter than the reference's own precision on
  these questions. The release is filed on argmax agreement and the mean bound, with the max values above stated.

## 6. Not in 0.1.0

Images and video, batching, multi-token prediction, an all-rows final-hidden hook (which would replace one decode
pass per input token by one prefill; it needs a change in the host and is future work, not a dependency).
