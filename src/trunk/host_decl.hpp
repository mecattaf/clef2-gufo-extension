// SPDX-License-Identifier: MIT
// Owner: clef2-trunk. The two Qwen4-35B-A3B symbols the host exports to
// extensions that list "qwen4_35b_a3b" in `depends` (Gufo v0.41.0
// host-extensions.cmake exports gufo::qwen4_35b_a3b and, in HIP builds,
// gufo::qwen4_35b_a3b_hip). Gufo ships their declarations only in private
// headers (src/models/qwen4_35b_a3b/traits.hpp and
// kernels/rocm/model_ops.hpp), so they are declared here with the host's
// exact signatures; the definitions link from the exported libraries.
// docs/HEADERS.md records this.
#pragma once

namespace gufo::models::qwen4exp {
class ModelTraits;
namespace rocm {
struct Qwen4expOps;
}  // namespace rocm
}  // namespace gufo::models::qwen4exp

namespace gufo::models::qwen4_35b_a3b {

/// Qwen4-35B-A3B's ModelTraits (src/models/qwen4_35b_a3b/traits.cpp).
[[nodiscard]] const qwen4exp::ModelTraits& Traits() noexcept;

namespace rocm {
/// Qwen4-35B-A3B's operator table (kernels/rocm/model_ops.hip.cpp).
[[nodiscard]] const qwen4exp::rocm::Qwen4expOps& Ops() noexcept;
}  // namespace rocm

}  // namespace gufo::models::qwen4_35b_a3b
