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
| `gufo/ext/families/qwen/models/qwen4_35b_a3b/traits.hpp` | `src/trunk/trunk.cpp`, `tests/trunk_tensor_map.cpp` |
| `gufo/ext/families/qwen/text/tokenizer.hpp` | `src/protocol/encode.hpp`, `src/protocol/tokenizer.hpp`, `src/runner.cpp` |

The Qwen family headers are experimental. The manifest lists
`qwen4_35b_a3b` in `depends`. Its exported targets provide the definitions
of `gufo::models::qwen4_35b_a3b::Traits()` and
`gufo::models::qwen4_35b_a3b::rocm::Ops()`. Both declarations come from the
SDK. The tensor map test only needs the CPU traits. The HIP trunk links
`gufo_ext_hip` for the operator table.

## Other public headers

`gufo/ext/decision.hpp`, `gufo/ext/registry.hpp`, `gufo/ext/json.hpp`, `gufo/ext/safetensors.hpp`,
`gufo/ext/gguf_reader.hpp`, `gufo/ext/platform/mapped_file.hpp`, `gufo/ext/platform/prefault.hpp`, and the
generated `gufo/ext/generated/clef2_constants.hpp`; plus ROCm's `hip/hip_runtime.h` and `hipblas/hipblas.h`.

## Compatibility of 0.1.1

The minimum API is provisional until the public header lands upstream.
CMake checks for the specific header, since a different revision could take
the next API number first. Rebuild and test whenever the Gufo SDK changes.

Gufo supplies hipBLAS as the CMake target `roc::hipblas`. Its Nix package
uses `rocmPackages.hipblas`. The SDK does not require a separate hipBLAS
pkg-config file.
