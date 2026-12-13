# Status

Development-only (names hosts and paths; left out of the published commit, see RECIPES.md section 5).
State at the end of the integration round, 2026-12-13.

**(Pre-device notes below; section 0 is the device run.) First lines for the hardware agent.** The trunk is NOT `blocked-hidden` (the capture route is written and compiled).
The reference is NOT `waiting-weights`: it is captured (8 requests, 23 questions) at
`/var/tmp/extension-tests/data/clef2-ref` and in `tests/fixtures/reference/`. The full release is staged on compute-host
(`tools/kit/check-release.sh` says `OK: 50 files`). Nothing has run on the GPU. Do these, in order:

1. Check `gpu-kit/STOP`; `df -h /nix` >= 40 GB; rsync the worktree to `$EXT`; rebuild if the tree changed (RECIPES 1-2).
2. `tools/kit/install-module.sh` under the build lock (the device payloads use the installed module; measured to build).
3. Warm the weights, then kit job `clef2-load-smoke` (90 GiB, 1800 s). If it fails, `clef2_trunk_load_test`
   first (docs/TRUNK-DESIGN.md "If the load fails: what to look at first").
4. `clef2-parity` (90 GiB, 3000 s), then `clef2-serve` (90 GiB, 1500 s). Fill docs/QUALITY.md section 4 from the receipts.
5. For G3, `clef2_parity` compares against the reference `logits` (BF16 head). The device runs the float32 head,
   which differs from that by up to 0.049 in logit; if the probability gate is tight, compare against the
   `logits_f32_head` field of `tests/fixtures/reference/*.json` and say so in QUALITY.

## 0. Device run, 2026-12-13 (hardware round)

Kit job `clef2-all-20261213T034121Z` (compute-host `gpu-kit/out/`), need 72 GiB declared, measured peak 61.5 GiB: smoke rc 0,
parity rc 1 (G3 max bound only), serve loaded but POST 404 (served name; fixed in README and `tools/kit/clef2-serve.sh`).
4 min 10 s of device time. Receipts copied (paths scrubbed) to `docs/evidence/device-20261213/`.

| Gate / figure | Result | Kit dir |
| --- | --- | --- |
| G1 | pass 8/8 | clef2-all-20261213T034121Z/parity-run |
| G2 | pass, 2.4e-6 | clef2-all-20261213T034121Z/parity-run/g2.json |
| G3 vs BF16 ref | argmax 22/22, mean 0.0140, max 0.125 (gate 0.05 missed) | clef2-all-20261213T034121Z/parity-run/metrics.json |
| G3 vs f32 ref | argmax 23/23, mean 0.0120, max 0.194 (missed) | `$W/clef2-gates/device-vs-f32.json` |
| BF16 ref vs f32 ref | max 0.257, mean 0.0200 | `$W/clef2-gates/bf16ref-vs-f32.json` |
| Load | 62 s cold, 36.9 s warm | smoke/, serve/serve.log |
| Memory | GTT 42.3 GB steady, RSS 1.8 GB; peak MemAvailable drop 61.5 GiB | mem.tsv |
| Speed | 27.6 ms/token clean (smoke), 26.9 ms/token under CPU overlap | smoke/decide.err, parity |

CPU-lane jobs: `clef2-ref-f32-20261213T035045Z` (2 requests, f32, 190 s) and `clef2-ref-f32all-*` (8 requests, 231 s,
peak 8.8 GiB anon) wrote `$W/data/clef2-ref-f32` (fixtures copied to `tests/fixtures/reference-f32/`).

Finding: the per-position hidden cosine pattern (1.000 at positions 0-2, then ~0.95) is the reference's own arithmetic
spread, not a device fault: BF16-autocast reference disagrees with itself across prompt lengths (cos 0.828 on a shared
prefix), f32 reference 0.998, device bit-identical. Decision: file with G3 max bound stated as not met (NIGHT-RULES a).

## 0b. Filed, 2026-12-13

- Public repo `mecattaf/clef2-gufo-extension`: single scrubbed commit `08fa09cb54ae7773e562aa190ea5de4f77d4ea24`,
  tag `v0.1.0`, digest `sha256:be74d0ab00911538de814dd635a3576b599990dcf9b533a7a88d401800442574` (clean clone).
  This development history is the private repo `development repository` (renamed); worktree remotes point there.
- Install by URL into an empty store: rc 0, 9 s; kit job `clef2-url-smoke-20261213T040136Z`: decide rc 0, serve POST 200
  (receipts in `docs/evidence/url-smoke-20261213/`).
- Registry PR https://github.com/gufo-org/gufo-extension/pull/89 (author mecattaf), branch `add-clef2-0.1.0` of the fork,
  worktree `/tmp/extension-work/wt/registry-clef2`; `registry.py check` and `verify clef2` pass.
- Device time used tonight: 4 min 10 s (clef2-all) + 2 min 2 s (clef2-url-smoke).

## 1. Build and tests (measured this round)

Tree: branch `main` = merge of `provider` (protocol, head, trunk, provider), `goldens` and `reference`.
Build: fresh build dir `clef2-gufo-extension.build`, `-j24` under `build.lock`, MemoryMax=32G, kit STOP absent, `/nix` 68 GB free.
Configure and build of every manifest target (11, HIP gfx1151): `build status=0 in 76 s`, scope peak 6.7 GB.
`gufo extension install` of the tree into an empty store with the deployed Gufo 0.41.0 SDK: installed (sha256 20ba386c7633).

CPU ctests (`ctest -R '^clef2\.' -LE 'gpu|hip|npu'`, `ref.lock`, `runtime-test`, MemoryMax=16G, no GPU visible):

| ctest | Head set (`gufoext-clef-2-head`) | Full release (`gufoext-clef-2`) |
| --- | --- | --- |
| clef2.protocol | pass (4.9 s) | pass (0.9 s) |
| clef2.head | pass (11.2 s) | pass (0.9 s) |
| clef2.tensor_map | pass (2.9 s) | pass (0.8 s) |
| clef2.q8 | pass (0.06 s) | pass (0.06 s) |
| clef2.ngram_extent | pass (0.1 s) | pass (0.15 s) |

5 of 5 pass in both runs, none skipped. Tests registered but not run (label gpu): `clef2.gpu.head`, `clef2.trunk_load`,
`clef2.gpu.smoke`, `clef2.gpu.parity`.

Integration breakage fixed (no test was weakened): `clef2_add_ctest` set `ENVIRONMENT CLEF2_MODEL_DIR=<empty cmake
variable>`, which overrode the caller's environment, so every model test silently skipped (exit 77) when the model
directory came from the environment. It now sets the variable only when the cmake variable is non-empty.
Before the fix 3 of 5 tests skipped; after it none do.

Check of the head-only G2 path (not a gate result): `head_on_dump.py` run on the reference's own `hidden.f32` and BF16-head
`logits.json` gave max abs logit diff 0.0094 to 0.027 per request; that is the BF16-versus-float32 head gap, not a device number.

## 2. Components

| Component | Files | State |
| --- | --- | --- |
| Protocol (request parse, `encode_record`, spans, answers JSON, host tokenizer from tiktoken.model) | `src/protocol/` | cpu-tested against 8 official fixtures, 224 checks |
| Joint head, float32 | `src/head/` (CPU twin `math_cpu.cpp`, HIP `head.cpp`, `kernels.hip.cpp`) | CPU twin cpu-tested against official goldens; HIP head written and compiled, never run |
| Trunk (weight source, tensor map, n-gram extents, capture stage, `Trunk`) | `src/trunk/` | tensor map, q8, n-gram rows cpu-tested on the full release; `BindTrunk` cpu-tested with the routed gate/up conversion skipped; upload, capture and `Run` compiled, never run |
| Provider and runner (`decision` provider `clef2`, HIP only) | `src/provider.cpp`, `src/extension.cpp`, `src/runner.cpp` | compiled and installed as a module; never run |
| Parity tool, G2 script | `tools/parity/`, `tools/reference/head_on_dump.py` | tool compiled, G2 script run on reference data (above); gates never run on the device |
| Reference (Stage A fixtures, Stage B capture) | `tools/reference/`, `tests/fixtures/` | measured on the CPU |
| Kit payloads | `tools/kit/` | syntax-checked; exit 3 with `not-ready.txt` verified on the head-only directory; staging check verified; never run on the device |
| `models.lock.json` | root | generated by Gufo's `lock.py` (40 files, 113.87 GB); sizes equal the staged release |

Statuses returned by the packages: scaffold done, goldens done, protocol done, head done, trunk done, reference-full done
(not blocked-hidden, not waiting-weights), provider done (decision provider, runner, parity tool, GPU smoke test,
all compiled).

## 3. Open risks (plan section 5)

- **R1 hidden-state capture.** `Stages::Linear` on the head per decode row is read from the source, compiled, never
  exercised. If it fails there are the fallbacks in the plan (a one-row dummy from `DraftHead`, or `kReduceOutputs` plus
  our own final norm). The decode graph replay of the capture stage is the part most likely to misbehave.
- **R2 tensor layout.** Conversions (value-head reorder, decay, `1 + w` fold, gate/up split) follow the exl3 binder
  and the Hugging Face reference; sampled elements were checked on the CPU, nothing has met a device kernel. A clean
  load with wrong hidden states points there (TRUNK-DESIGN "If the load fails").
- **R3 host symbols.** `Traits()` and `rocm::Ops()` link from the host exports without a checkout: proven at link time
  (the trunk load test and the module install both link). Behaviour at run time is unproven.
- Memory: about 39 GB on the device, about 25 GB of host staging during load, peak about 64 GB (assumed from byte
  counts, not measured). Needs production idle; exit 76 means wait.
- Speed: one decode pass per input token; the host's 17.5 ms per token is assumed. The reference ran at 0.025 to
  0.082 s per token on the CPU for scale.

## 4. Release lint (measured)

`python3 tools/dev/lint_release.py` over the release set (tracked files minus STATUS.md, RECIPES.md, `tools/kit/`,
`tools/dev/`): `lint: 0 finding(s)`. It checks: no network, process launching, `execute_process`, FetchContent or
ExternalProject, environment access (`CLEF2_MODEL_DIR` and `getenv` appear only under `tests/` and `tools/`;
`cmake/clef2_tests.cmake` and `cmake/tests_*.cmake` count as tests and are excluded from the production path);
no prebuilt binaries (suffix and ELF/PE magic); no include of `gufo/ext/internal/` or of a host `src/` path;
no model id of another extension in the manifest or `extension.cmake`; every provider HIP-only and no CPU model
mention in `extension.json`; no host name, home or scratch path, person's name or journal path; an SPDX line on every
source. The check was tried against a planted violation and flagged all of it.

Trunk includes: only the public `gufo/ext/families/qwen/...` forwarding headers (seven, listed in docs/HEADERS.md);
the trunk did not need the checkout fallback. The two host symbols are declared in `src/trunk/host_decl.hpp`
(docs/HEADERS.md says so).

**History is dirty.** Earlier commits of `tools/reference/common.py`, `tools/reference/README.md`,
`tools/reference/clef2-ref.payload.sh` and `docs/TRUNK-DESIGN.md` name the build host and its paths (grep:
17, 5, 6 and 11 commits). The commit messages are clean. The filer must publish from a fresh single commit of the
release set (RECIPES section 5). Authorship metadata on the existing commits is the account's own.

## 5. Deviations this round

- `cmake/clef2_tests.cmake`: ENVIRONMENT handling, see section 1.
- `tools/reference/common.py`: the default head directory was a host path; it now defaults to a name that does not
  exist, so the scripts require `CLEF2_HEAD_DIR` (the kit payloads and docs set it).
- `tools/reference/README.md`: the host-specific Stage B launch section is replaced by a pointer; the launch line
  is in RECIPES.md.
- The kit payload `clef2-reference.sh` is a wrapper around `tools/reference/clef2-ref.payload.sh` (lane: cpu).
- Payload memory samples go to `rss.tsv`, because the kit writes its own `mem.tsv`.
- Not done: `gufo decide` and `gufo serve decision` through the host CLI were not run (no device), so the option
  names `--clef2-context` in the payloads are taken from `extension.json` and unverified.

## 6. Trunk: hidden-state capture decision (clef2-trunk, read from Gufo v0.41.0 @06aea4c source)

Decision: keep the planned route. The weight source gives the output head (`lm_head`) a
`format_state`; the executor then calls our `Stages::Linear` for it, and `LinearInput::x` is the
row the head reads: `s_.mixed`, the output of the model-level hyper-connection mixer `hc_head`,
which "doubles as the output norm" (weights.hpp:150). That is the post-final-norm hidden state.

What the source shows [read]:
- `Executor::Dense` hands a tensor with `format_state` to `StageLinear` (rocm/executor_layers.cpp:144-148);
  `StageLinear` calls `stages_->Linear` (rocm/executor.cpp:1014-1020).
- After the last layer, a pass runs `HcMix(hc_head, ...)` then `Dense(output, s_.mixed, s_.logits, n_logits)`
  (rocm/executor_passes.cpp:832-840).
- Without an MTP or DFlash2 drafter `max_logit_rows` is 1 (engine.cpp:301-306), so every pass reaches the
  head on exactly one row, its last. There is no public all-rows path in v0.41.0.
- `Session::Evaluate` feeds one token per pass (engine.cpp:1224-1241). One `Evaluate` per input id
  therefore yields the hidden row of every position.
- `DraftHead` is called only when an MTP block is loaded (engine.cpp:224-232). MTP stays off, so it keeps
  its default (empty head).
- Decode passes replay as HIP graphs (rocm/executor_passes.cpp:302-304). The stage therefore copies `x` into
  one fixed scratch row (graph-safe), and `Trunk::Run` copies that row into row t of its [T][2048] matrix
  after each `Evaluate`. It also zeroes `out` (the unused logits) so the logits stay deterministic.

Cost: one decode pass per input token (about 17.5 ms per token on this host [assumed from the host's
note]). Fallbacks (DraftHead dummy, kReduceOutputs) are not needed.
