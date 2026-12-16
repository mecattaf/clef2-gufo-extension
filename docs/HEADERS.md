# Gufo experimental and family headers

Every `gufo/ext/experimental/**` and `gufo/ext/families/**` header this tree includes, with the files that
include it. The table is produced by the development tree's release lint, which is not part of the release.

| Header | Included by |
| --- | --- |
| `gufo/ext/families/qwen/models/flash_next/config.hpp` | `src/trunk/weight_source.hpp` |
| `gufo/ext/families/qwen/models/flash_next/model.hpp` | `src/trunk/trunk.cpp` |
| `gufo/ext/families/qwen/models/flash_next/ngram.hpp` | `src/trunk/weight_source.hpp` |
| `gufo/ext/families/qwen/models/flash_next/stages.hpp` | `src/trunk/stages.hpp` |
| `gufo/ext/families/qwen/models/flash_next/weight_source.hpp` | `src/trunk/weight_source.hpp` |
| `gufo/ext/families/qwen/models/flash_next/weights.hpp` | `src/trunk/weight_source.hpp` |
| `gufo/ext/families/qwen/text/tokenizer.hpp` | `src/protocol/encode.hpp`, `src/protocol/tokenizer.hpp`, `src/runner.cpp` |

The extension uses no `gufo/ext/experimental/**` header. All seven family headers belong to the Qwen4 engine
that the host exports to extensions listing `qwen4_35b_a3b` in `depends`; the weight source, stages, config,
n-gram table and model entry points are the only way an extension can run that engine on a non-GGUF
checkpoint, and all seven resolved from the installed SDK when the module was built (the checkout fallback
in `extension.cmake` was not needed).

## Declared, not included

`src/trunk/host_decl.hpp` declares two host symbols with the host's exact signatures:
`gufo::models::qwen4_35b_a3b::Traits()` and `gufo::models::qwen4_35b_a3b::rocm::Ops()`. Gufo ships their
declarations only in private headers; the definitions are exported by the host libraries
`gufo::qwen4_35b_a3b` and `gufo::qwen4_35b_a3b_hip`, which the manifest's `depends` makes available.
Nothing is included from `gufo/ext/internal/` or from the host's `src/`. A host that changes either
signature breaks the link, not the behaviour silently.

## Other public headers

`gufo/ext/decision.hpp`, `gufo/ext/registry.hpp`, `gufo/ext/json.hpp`, `gufo/ext/safetensors.hpp`,
`gufo/ext/gguf_reader.hpp`, `gufo/ext/platform/mapped_file.hpp`, `gufo/ext/platform/prefault.hpp`, and the
generated `gufo/ext/generated/clef2_constants.hpp`; plus ROCm's `hip/hip_runtime.h` and `hipblas/hipblas.h`.

## Compatibility of 0.1.1

The manifest selects API 0.3.110 only. The declarations in
`src/trunk/host_decl.hpp` match `traits.hpp` and `kernels/rocm/model_ops.hpp`
under `src/models/qwen4_35b_a3b` at Gufo `e7b6c36e`. Link success alone cannot
verify C++ return types. Compare the declarations before changing either bound.

Gufo supplies hipBLAS as the CMake target `roc::hipblas`. Its Nix package
uses `rocmPackages.hipblas`. The SDK does not require a separate hipBLAS
pkg-config file.
