// SPDX-License-Identifier: MIT
// Owner: clef2-trunk. The host qwen4exp engine's Stages, unchanged except for
// the output head, which carries HeadCaptureState() as its format_state: the
// executor hands that projection to Linear(), whose input rows are the final
// hidden states (the output of the model-level hyper-connection mixer, the
// model's output norm). Linear() copies the last input row into a fixed
// scratch row and zeroes the logits it was asked for; nothing else changes.
//
// Experimental surface (docs/HEADERS.md):
// <gufo/ext/families/qwen/models/flash_next/stages.hpp>.
#pragma once

#include <cstddef>
#include <cstdint>
#include <gufo/ext/families/qwen/models/flash_next/stages.hpp>
#include <string>

namespace clef2::trunk {

class CaptureStages final : public ::gufo::ext::qwen::qwen4exp::Stages {
 public:
  [[nodiscard]] std::size_t ScratchBytes(
      const ::gufo::ext::qwen::qwen4exp::Limits& limits) const override;
  bool Attach(const ::gufo::ext::qwen::qwen4exp::Attachment& attachment,
              std::string* error) override;
  bool Linear(const ::gufo::ext::qwen::qwen4exp::StageContext& ctx,
              const ::gufo::ext::qwen::qwen4exp::Tensor& w,
              const ::gufo::ext::qwen::qwen4exp::LinearInput& in, float* out) override;

  /// Device F32 [width()]: the hidden row of the most recent pass's last
  /// token. Valid after the pass that wrote it has completed.
  [[nodiscard]] const float* row() const noexcept { return row_; }
  [[nodiscard]] std::uint32_t width() const noexcept { return width_; }
  /// Passes that reached the head since Attach.
  [[nodiscard]] std::uint64_t captures() const noexcept { return captures_; }

 private:
  float* row_{nullptr};
  std::uint32_t width_{0};
  std::uint64_t captures_{0};
};

}  // namespace clef2::trunk
