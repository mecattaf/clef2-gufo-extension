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

The manifest's `qwen4_35b_a3b` dependency provides the model libraries.
The tensor map test uses `Traits()` without requiring HIP. The HIP trunk
also uses `rocm::Ops()` through the same family header and links
`gufo_ext_hip`. [Gufo #2122](https://github.com/gufo-org/gufo/pull/2122)
exposes both declarations. The compiler now sees the host's return types
when it checks the assignments to `qwen4exp::ModelOptions`.

## Other public headers

`gufo/ext/decision.hpp`, `gufo/ext/registry.hpp`, `gufo/ext/json.hpp`, `gufo/ext/safetensors.hpp`,
`gufo/ext/gguf_reader.hpp`, `gufo/ext/platform/mapped_file.hpp`, `gufo/ext/platform/prefault.hpp`, and the
generated `gufo/ext/generated/clef2_constants.hpp`; plus ROCm's `hip/hip_runtime.h` and `hipblas/hipblas.h`.

## Compatibility of 0.2.2

The manifest declares API 0.3.113 or later, so later 0.3 Gufo revisions
accept it. The last build and tests ran on Gufo `4b866ba6`. The Qwen family
headers are experimental and Gufo may change them. If a later revision breaks
the build, a later release fixes it. Rebuild and test both the CPU tensor map
and the HIP provider on a new Gufo revision.

Gufo supplies hipBLAS as the CMake target `roc::hipblas`. Its Nix package
uses `rocmPackages.hipblas`. The SDK does not require a separate hipBLAS
pkg-config file.
