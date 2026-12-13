// SPDX-License-Identifier: MIT
// Float32 CPU twin of the joint schema head. Compiled into the test targets only:
// it is the reference the HIP head is checked against, never a serving path.
#pragma once

#include <memory>
#include <span>
#include <string>
#include <vector>

#include "head/head.hpp"
#include "head/weights.hpp"

namespace clef2::head {

class CpuHead {
 public:
  static std::unique_ptr<CpuHead> Load(const std::string& model_dir, std::string* error);
  explicit CpuHead(std::unique_ptr<Weights> weights) : weights_(std::move(weights)) {}
  // Same contract as clef2::Head::Run, over host memory: hidden is F32 [tokens][2048].
  bool Run(const float* hidden, std::uint32_t tokens, std::span<const QuestionSpans> questions,
           std::span<const float> option_lexical_means,
           std::vector<std::vector<float>>* logits, std::string* error) const;
  [[nodiscard]] const Weights& weights() const { return *weights_; }

 private:
  std::unique_ptr<Weights> weights_;
};

}  // namespace clef2::head
