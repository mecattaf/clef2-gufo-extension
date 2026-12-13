// SPDX-License-Identifier: MIT
// Owner: clef2-head. Fixed interface. The CPU twin (tests only) has the same
// signature over host memory.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace clef2 {
struct QuestionSpans {
  int type;
  std::pair<std::uint32_t, std::uint32_t> question;
  std::vector<std::pair<std::uint32_t, std::uint32_t>> options;
};

class Head {
 public:
  virtual ~Head() = default;
  static std::unique_ptr<Head> Load(const std::string& model_dir, std::string* error);
  // device_hidden: F32 [tokens][2048]. option_lexical_means: host F32
  // [total options][2048], question order. logits gets one vector per question.
  virtual bool Run(const float* device_hidden, std::uint32_t tokens,
                   std::span<const QuestionSpans> questions,
                   std::span<const float> option_lexical_means,
                   std::vector<std::vector<float>>* logits, std::string* error);
};
}  // namespace clef2
