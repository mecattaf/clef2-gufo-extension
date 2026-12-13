# Clef-2 trunk on the host's qwen4exp engine

Owner: clef2-trunk. Engine: Gufo v0.41.0 (06aea4c), the shared qwen4exp
("Flash-Next") engine, reached only through the experimental extension
headers listed under [Headers](#headers). File:line references are to the
Gufo v0.41.0 tree, under `src/families/qwen/` unless a path says otherwise.

Each claim carries one label:

- **[read]**: read in the Gufo source or the release's metadata.
- **[compiled]**: compiled and linked on the build host.
- **[cpu-tested]**: exercised by a CPU ctest that passed.
- **[assumed]**: not checked yet. The GPU round must confirm or refute it.

## Status (2026-12-13, coding round)

- [compiled] `gufo_clef2` and `gufo_clef2_hip` (in-tree, Gufo v0.41.0, HIP
  gfx1151). `clef2_trunk_load_test` links the HIP archive into an
  executable, which resolves the host's `Traits()`/`Ops()` and the engine.
- [cpu-tested] `clef2.tensor_map`, `clef2.q8` and `clef2.ngram_extent`
  pass, both with the head set and against the full release. The full-release
  run covers:
  - every index name classified;
  - 1102 headers;
  - `EngineConfig` validated and accepted by the traits;
  - n-gram rows read through the engine's table.
- [cpu-tested] `Clef2WeightSource::BindTrunk` against the full release,
  with `skip_routed_experts` (`clef2.tensor_map`):
  - all 40 layers bind, with 2.16 GB of host conversions;
  - the qwen4_35b_a3b traits accept the Config and the weights;
  - sampled elements confirm the DeltaNet value-head reorder, A = −exp(A_log),
    the (1 + w) fold, and the unfolded `linear_attn.norm`.
- Not run on the CPU: the routed gate/up Q8_0 conversion. It holds 22.8 GB,
  which is over the CPU test's memory cap; `clef2.q8` covers the quantizer
  itself.
- [measured] On the GPU (docs/QUALITY.md section 4): the routed gate/up
  conversion, `Upload`, `CaptureStages` and `Trunk::Run` load the release in
  about 62 s, capture one hidden row per decode pass (27 ms per token), and
  give the official answers on 8 requests; the head's input rows match the
  reference to the precision the reference itself has (QUALITY section 5).

## What `clef2::Trunk` does

`Trunk::Load(model_dir, max_context)` (src/trunk/trunk.cpp) calls
`qwen4exp::Model::Load` with these four arguments:

- `Clef2WeightSource` (src/trunk/weight_source.*): binds the official
  Cloudflare/clef-2 safetensors (BF16) to the engine's `ModelWeights`.
- `CaptureStages` (src/trunk/stages.*): the default stages, except for the
  output head.
- the Qwen4-35B-A3B `ModelTraits` that the host exports (src/trunk/host_decl.hpp).
- the Qwen4-35B-A3B `Qwen4expOps` operator table that the host exports.

`max_context` defaults to 16384. `Trunk::Run(ids)` calls `Session::Evaluate`
once per id. After each pass it copies the captured hidden row into row t of
a device matrix [max_context][2048] F32, which `hidden()` returns.
`OutputRows(ids)` returns the `lm_head` rows of those ids as F32. It reads
them from the mapped release file; the head never reaches the device.

## Capture route

Decision: the output head gets a `format_state`, and `Stages::Linear`
reads that head's input rows. This is the plan's decision 1, kept after a
check against the source [read]. It was confirmed on the device (docs/QUALITY.md section 4).

1. `Clef2WeightSource::BindTrunk` gives `ModelWeights::output` a `format_state`,
   `HeadCaptureState()`, and no payload: type kI32, cols 2048, rows 248320.
2. The device upload sends that tensor through `Projection` → `CopyFormat` →
   `WeightSource::Upload` (qwen4exp_engine/rocm/device_model.cpp:888-891,
   207-210, 145-162). Our `Upload` allocates a 256-byte token and returns a
   Tensor carrying the same `format_state`. The uploaded type is kI32
   (device_model.cpp:160), so `output_bytes_` is 0 (device_model.cpp:1108)
   and no head bytes are resident.
3. After the last layer, a pass runs `HcMix(hc_head, ...)` and then
   `Dense(output, s_.mixed, s_.logits, n_logits)`
   (qwen4exp_engine/rocm/executor_passes.cpp:832-840).
   - `hc_head` is the final mixer. weights.hpp:150 says it "doubles as the
     output norm", so `s_.mixed` is the post-final-norm hidden state.
4. `Dense` hands a tensor that has a `format_state` to `StageLinear`
   (rocm/executor_layers.cpp:144-148), which calls `Stages::Linear`
   (rocm/executor.cpp:1014-1020). `LinearInput::x` is `s_.mixed`.
5. With no MTP or DFlash2 drafter, `max_logit_rows` is 1
   (qwen4exp_engine/engine.cpp:301-306), so each pass reaches the head on
   exactly one row, its last.
6. `Session::Evaluate` runs one token per pass (engine.cpp:1224-1241).
   One `Evaluate` per input id therefore yields every position's row.
7. `DraftHead` is called only when an MTP block is loaded
   (engine.cpp:224-232). MTP is off, so it is never called.
8. Decode passes are recorded as HIP graphs and replayed
   (rocm/executor_passes.cpp:302-304). `CaptureStages::Linear` therefore
   queues the same work on every pass:
   - a device-to-device copy of the last input row into a fixed scratch row
     (`ScratchBytes` = 2048 floats);
   - a memset of the logits buffer, so that it stays deterministic.

   It does not synchronize and does not allocate. `Trunk::Run` copies the
   scratch row after `Evaluate` returns; the pass has completed by then,
   because the executor's `Run` synchronizes by default
   (rocm/executor.hpp:986-988).

Cost: one decode pass per input token [read]. v0.41.0 has no public
all-rows path, so prefill-width passes cannot be used for capture.

## Load order (engine.cpp:124-330) [read]

1. `source->Open`
2. `BindTrunk`
3. traits `AcceptsConfig`. The Qwen4 geometry must match: 40 layers,
   hidden 2048, head_dim 256, 16 heads, 32 value heads, ...
   (models/qwen4_35b_a3b/traits.cpp).
4. vision `Encoder::Open(VisionPath)`
5. `Tokenizer`
6. `Ngram`
7. `DeviceModel::Upload`: a measuring walk then `UploadDone(true)`, then an
   uploading walk then `UploadDone(false)`
8. Executor

`Clef2WeightSource::VisionPath` returns `<dir>/config.json`.
`Encoder::Open` looks for `mmproj-BF16.gguf` in the parent of that path
and one level above it (vision/encoder.hip:600-613) [read]. Neither
`<dir>` nor its parent holds one (checked on the build host),
so the vision tower stays unloaded and `Open` returns null, which Load
accepts.

## Tensor names → engine descriptors

`TensorMap::Build` (src/trunk/tensor_map.cpp) holds the full list. The
`clef2.tensor_map` test checks that every one of the 1466 names in
`model.safetensors.index.json` is in one of these four groups:

- bound to a descriptor;
- one of the 128 n-gram parts;
- one of the 3 n-gram constants;
- under a skipped prefix (`model.visual.`, `mtp.`).

The shapes and dtypes in the table were checked against the headers of
all 33 release shards (2026-12-13): 1102 of 1102 bound, constant and part
tensors match, and none disagrees. Every float tensor is BF16, `A_log` and
`dt_bias` included. The three PLE constants are I64. Each n-gram part is
[1250028, 128], so the table holds 160,003,584 rows (41 GB) [read, with a
Python header reader; clef2.tensor_map repeats the check in C++ when
CLEF2_MODEL_DIR holds the shards].

`L` below is `model.language_model.layers.{i}.`. H = 2048, HC = 4 × 2048 =
8192, R = 256, E = 256, I = 512, SI = 512.

Each row gives the release name and shape, the engine descriptor, and what
binding and upload do to it:

- **"mapped"**: the `TensorRef` points into the mmapped file (`shard`, `file_offset`).
- **"host"**: the weight source converts the tensor into host memory (`kHostShard`) and frees it in `UploadDone(false)`.

| Release name [shape] | Descriptor | Binding → device |
|---|---|---|
| `model.language_model.embed_tokens.weight` [248320, H] | `token_embd` | mapped BF16 → BF16 (`CopyAsQ8_0` keeps BF16) |
| `lm_head.weight` [248320, H] | `output` | format_state only (capture); rows read by `HeadRows` |
| `model.language_model.hyper_connection_mixer.hc_norm.weight` [HC] (the binder would tile an [H] gamma; the release stores [HC]) | `hc_head.norm` | host F32, (1 + w) folded |
| `…hyper_connection_mixer.input_mix_weight_down.weight` [R, HC] | `hc_head.down` | mapped BF16 → Q8_0 (device_model.cpp:776) |
| `…hyper_connection_mixer.input_mix_weight_up.weight` [HC, R] | `hc_head.up` | mapped BF16 → Q8_0 |
| `L{attn,mlp}_hyper_connection.hc_norm.weight` [HC] | `hc_attn/hc_ffn.norm` | host F32, (1 + w) |
| `L{attn,mlp}_hyper_connection.input_mix_weight_down.weight` [R, HC] | `.down` | mapped BF16 → Q8_0 |
| `L{attn,mlp}_hyper_connection.input_mix_weight_up.weight` [HC, R] | `.up` | mapped BF16 → Q8_0 |
| `L{attn,mlp}_hyper_connection.block_inject_weight.weight` [4, HC] | `.inject` | mapped BF16 → F32 |
| `Llinear_attn.in_proj_qkv.weight` [8192, H] | `ssm_qkv` | host BF16, value-head rows reordered → F16 (with `ssm_gate`) |
| `Llinear_attn.in_proj_z.weight` [4096, H] | `ssm_gate` | host BF16, value-head rows reordered → F16 |
| `Llinear_attn.out_proj.weight` [H, 4096] | `ssm_out` | host BF16, value-head columns reordered → F16 |
| `Llinear_attn.conv1d.weight` [8192, 1, 4] | `ssm_conv1d` | host F32 [channels][4], value channels reordered |
| `Llinear_attn.A_log` [32] | `ssm_a` | host F32, A = −exp(A_log), reordered |
| `Llinear_attn.dt_bias` [32] | `ssm_dt` | host F32, reordered |
| `Llinear_attn.in_proj_a.weight` [32, H] | `ssm_alpha` | host F32, rows reordered → F16 |
| `Llinear_attn.in_proj_b.weight` [32, H] | `ssm_beta` | host F32, rows reordered → F16 |
| `Llinear_attn.norm.weight` [128] | `ssm_norm` | host F32, not folded |
| `Lself_attn.q_proj.weight` [8192, H] | `attn_q` | mapped BF16 → F16 (q, k, v stacked) |
| `Lself_attn.{k,v}_proj.weight` [512, H] | `attn_k`, `attn_v` | mapped BF16 → F16 |
| `Lself_attn.o_proj.weight` [H, 4096] | `attn_out` | mapped BF16 → F16 |
| `Lself_attn.{q,k}_norm.weight` [256] | `attn_q_norm`, `attn_k_norm` | host F32, (1 + w) |
| `Lself_attn.indexer.index_qk_proj.weight` [640, H] | `indexer_q` (rows 0-511), `indexer_k` (rows 512-639) | host Q8_0 |
| `Lself_attn.indexer.{q,k}_layernorm.weight` [128] | `indexer_q_norm`, `indexer_k_norm` | host F32, (1 + w) |
| `L1.ple.key_proj.weight` [HC, 2048] | `ple_key` | host Q8_0 |
| `L1.ple.value_proj.weight` [H, 2048] | `ple_value` | host Q8_0 |
| `L1.ple.norm_{key,query,conv}.weight` | `ple_norm_*` | host F32, (1 + w) |
| `L1.ple.conv1d.weight` [C, 1, 4] | `ple_conv1d` | host F32 [C][4] |
| `L1.ple.ple_embedding.layer_multipliers` [3] | `Config::ple_multipliers` | integers, read at bind |
| `L1.ple.ple_embedding.ngram_heads_offsets` [16] | `Config::ple_head_offsets` | integers |
| `L1.ple.ple_embedding.ngram_heads_vocab_sizes` [16] | `Config::ple_head_vocab`, `ple_rows` | integers |
| `L1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight` [rows, 128] | n-gram table | `NgramTable::OpenEncoded` over the parts, in order |
| `Lmlp.gate.weight` [E, H] | `router` | host F32 → F16 (with the shared gate) |
| `Lmlp.shared_expert_gate.weight` [1, H] | `shexp_gate_inp` | host F32 |
| `Lmlp.experts.gate_up_proj` [E, 2I, H] | `ffn_gate_exps` (rows 0..I-1), `ffn_up_exps` (rows I..2I-1) | host Q8_0 per expert, threaded |
| `Lmlp.experts.down_proj` [E, H, I] | `ffn_down_exps` | mapped BF16 → Q8_0 per tensor (device_model.cpp:220-226) |
| `Lmlp.shared_expert.{gate,up}_proj.weight` [SI, H] | `shexp_gate`, `shexp_up` | mapped BF16 → F16 |
| `Lmlp.shared_expert.down_proj.weight` [H, SI] | `shexp_down` | mapped BF16 → F16 |
| `model.visual.*`, `mtp.*` | none | skipped (vision and MTP are out of scope for 0.1.0) |

The layout conversions follow the exl3 Flash-Next extension's
`flash_next/bind.cpp`, which reads the same Hugging Face layout for the
same engine:

- the (1 + w) norm fold;
- `ValueHeadOrder` from grouped to tiled value heads (reference.cpp:284: value head h reads key head h % k_heads);
- the DeltaNet conv1d channel reorder;
- the indexer split;
- the PLE Q8_0 conversion.

PLE layer: `config.json` lists `ple_layer_ids: [2]`, but the release
stores that module under `layers.1.ple.*`. So the ids count from 1, and
`Config::ple_layer` is 1, the 0-based layer that holds the module.
The exl3 Flash-Next binder makes the same choice: it finds the layer by its
`ple.key_proj.weight` tensor. Classifying the index found this. Before the fix, 137 names were unknown
and 137 missing; after it, none [checked by a Python run of the same
classification; clef2.tensor_map checks it in C++].

RoPE: `rope_parameters.mrope_interleaved` is true. For text tokens, the
three M-RoPE position axes are equal, so the section layout does not change
the rotation [read]. The trunk feeds text only.

The engine `Config` comes from `config.json` `text_config` plus the three
PLE integer tensors (`EngineConfig`). It is then checked by
`Config::Validated(c, true)` and by the traits.

## Memory plan

These are byte counts from the release's shapes (GB = 10^9 bytes).
The Halo GPU memory is system memory, so device and host share 128 GB.

Device (resident while loaded):

| Part | Encoding | GB |
|---|---|---|
| Routed experts, 40 × (gate + up + down) | Q8_0 | 34.23 |
| Linear-attention qkv, z, out (30 layers) | F16 | 2.01 |
| Full attention q/k/v/o (10 layers) | F16 | 0.55 |
| Shared experts | F16 | 0.25 |
| Hyper-connection mixers (81) | Q8_0 (+F32 inject) | 0.37 |
| Token embedding | BF16 | 1.02 |
| Router + shared gate, indexer, PLE projections, norms | F16/Q8_0/F32 | 0.08 |
| Output head | 256-byte token | 0 |
| KV cache (16384, 10 layers, F16) + DeltaNet state | | ≈0.40 |
| `Trunk::hidden()` [16384][2048] F32 | | 0.13 |
| **Total** | | **≈39** |

Host, during `Load`:

- Gate/up halves quantized to Q8_0 (`kHostShard`): 22.82 GB.
- Reordered DeltaNet BF16 projections: 2.01 GB.
- Small F32 and Q8_0 tensors: < 0.1 GB.

All of it is held from `BindTrunk` to `UploadDone(false)` and then freed.
Peak resident is therefore about 25 GB host plus about 39 GB device, about
64 GB. The plan quantized everything on the host, for 77 GiB.

The page cache comes on top of that, and all of it can be reclaimed:

- `QuantizeExperts` drops each expert's release pages after reading them
  (`ReleaseMappedRange`).
- The uploader drops mapped tensors' pages after copying them
  (device_model.cpp:86-96).

The release is 113.6 GB. Its BF16 routed experts (64.4 GB) are read once.

The n-gram table is the 128 parts in files 1-11, 41 GB [read]. It is never resident: `NgramTable` reads it row by row with
pread, through the page cache (`ReopenCachedRandomReadFile`, `POSIX_FADV_RANDOM`).

## N-gram table

`NgramTable::OpenEncoded(file, offset, rows, row_dim, row_bytes, decoder)`
(qwen4exp_model/ngram.hpp:103-106) reads each row from a single file. The
release splits the table into 128 parts across 11 files, so
`Clef2WeightSource::Ngram` uses an indirection:

1. It hands the table a sparse anonymous file: `memfd_create` sized to rows
   × 256 bytes. Holes read as zeros and store nothing.
2. The decoder ignores the bytes it receives. It locates the row with
   `NgramExtents::Locate` (part → file, offset) and reads the 256 BF16 bytes
   from that file with `ReadFileAt` (`NgramRowReader`).
3. It widens them exactly to F32.

Decoders cannot report errors, so a failed read yields a zero row and is
counted. `Trunk::Run` fails if any read failed.

[cpu-tested] `clef2.ngram_extent` tests the row arithmetic and the decode.
Against the full release, it also reads 385 rows twice (cache misses, then
hits) through the engine's own `NgramTable` opened by
`Clef2WeightSource::Ngram` over the sparse index. Every row equals the
mapped bytes, with no decoder failure.

## Headers

Everything the trunk includes from Gufo:

- `<gufo/ext/families/qwen/models/flash_next/weight_source.hpp>`
  (experimental; it pulls in `<gufo/ext/families/qwen/text/tokenizer.hpp>`,
  `config.hpp`, `weights.hpp`, `ngram.hpp`, `model_traits.hpp`).
- `<gufo/ext/families/qwen/models/flash_next/config.hpp>`, `weights.hpp`,
  `ngram.hpp`, `stages.hpp`, `model.hpp` (experimental family headers).
- `<gufo/ext/platform/mapped_file.hpp>` (PlatformFile, ReadFileAt,
  ReopenCachedRandomReadFile) and `<gufo/ext/platform/prefault.hpp>`
  (ReleaseMappedRange).
- Through src/common: `<gufo/ext/safetensors.hpp>`, `<gufo/ext/json.hpp>`,
  `<gufo/ext/gguf_reader.hpp>` (GgufMappedRegion).
- `<hip/hip_runtime.h>` (stages.cpp and trunk.cpp only; HIP target).
- src/trunk/host_decl.hpp declares two host symbols whose declarations Gufo
  ships only in private headers:
  - `gufo::models::qwen4_35b_a3b::Traits()`
    (src/models/qwen4_35b_a3b/traits.hpp);
  - `gufo::models::qwen4_35b_a3b::rocm::Ops()`
    (src/models/qwen4_35b_a3b/kernels/rocm/model_ops.hpp:10).

  They are defined in the libraries the host exports to an extension that
  depends on `qwen4_35b_a3b` (`gufo::qwen4_35b_a3b`,
  `gufo::qwen4_35b_a3b_hip`). If an SDK build stops exporting them, the
  fallback is the plan's: vendor the two definitions.

## Layout facts read from the Hugging Face reference, and the assumptions left

Items 1 to 5 were assumptions in the first draft. They were then read in
the Hugging Face reference implementation of this architecture,
`transformers` 5.17.0 `models/qwen4_exp/modeling_qwen4_exp.py` [read]. The
GPU round still has to confirm the numerics.

1. The linear-attention value heads are grouped: q and k are
   `repeat_interleave`d by V/K (modeling_qwen4_exp.py:582-584), so value
   head v reads key head v / (V/K). The engine reads value head h with key
   head h % K (reference.cpp:284), so the `ValueHeadOrder` reorder applies.
2. `experts.gate_up_proj` is [gate; up]: `linear(x, gate_up_proj[e]).chunk(2, dim=-1)`
   (:951).
3. `q_proj` output is viewed as [heads, 2 × head_dim] and chunked into
   q | gate per head (:867-868). That is the layout the engine reads.
4. `Qwen4ExpTextRMSNorm` multiplies by (1 + w) (:171): q/k_norm, the indexer
   q/k_layernorm, hc_norm, and the PLE norm_key/query/conv (:690-691,
   :843-844, :1009, :1204-1206). `linear_attn.norm` is `RMSNormGated`,
   which multiplies by w (:180-194). So the fold applies to all of them
   except `linear_attn.norm`.
5. The table is `torch.cat` of `ngram_embedding.shard_*` along dim 0
   (conversion_mapping.py:1826-1828). The reverse op is
   `Chunk(split_ngram_parts)`, so shard i is the i-th row block. The PLE
   module applies at `layer_idx + 1 in ple_layer_ids` (:1268); that is the
   1-based reading above.

Still assumed:

6. No `mmproj-BF16.gguf` appears in the model directory or its parent on
   the GPU host.
7. (Checked on the CPU) The `/proc/self/fd` reopen of the memfd works:
   `clef2.ngram_extent` reads through it. On a failed reopen the table
   falls back to a duplicate (ngram.cpp:189-192).

## If the load fails: what to look at first

The error string `Trunk::Load` returns names the stage.

- "traits reject" or "Config": `EngineConfig`. Print the bound Config.
  `clef2.tensor_map` runs the same traits check on the CPU.
- "device allocation failed": the memory plan. Check the free GPU memory and
  the other resident models.
- "encoded tensor … is only supported on a stage-run projection": a
  `format_state` leaked onto a non-projection. Only `output` may carry one.
- n-gram errors: `Clef2WeightSource::Ngram` and the shard paths.
- Wrong hidden states with a clean load: look at the conversions in
  weight_source.cpp in this order: value-head reorder (DeltaNet), (1 + w)
  fold, gate/up split, then `Trunk::Run`'s n-gram read-failure count. The
  layouts were read from the HF reference (above) and have run on the
  device (QUALITY section 4).

## Deviations from the plan

1. **Memory route (plan decision 3).** The plan quantized every matrix to
   Q8_0 on the host. Instead, matrices are bound as mapped BF16 wherever the
   device upload already converts per tensor:
   - routed `down_proj` and the mixers become Q8_0;
   - dense projections become F16, which is more precise than the plan's Q8_0.

   The host converts only what the upload cannot:
   - the fused `gate_up_proj` split (to Q8_0);
   - the value-head reorders;
   - folded norms.

   Host peak goes from about 77 GiB to about 25 GB plus device.
2. **trunk.cpp moved to the HIP library.** It calls `hipMalloc`/`hipMemcpy`
   and links `Ops()`, so it is in `CLEF2_TRUNK_HIP_SOURCES` (`gufo_clef2_hip`).
   `tensor_map`, `ngram_extents` and `weight_source` stay in the host
   library `gufo_clef2`.
3. **extension.json** gains three test targets and their `tests` entries.
   cmake/clef2_tests.cmake requires this for any test target, so the shared
   file had to change.
