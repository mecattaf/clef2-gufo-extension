// SPDX-License-Identifier: MIT
#include "head/head.hpp"

namespace clef2 {
std::unique_ptr<Head> Head::Load(const std::string& /*model_dir*/, std::string* error) {
  if (error) *error = "clef2::Head::Load: not implemented";
  return nullptr;
}
bool Head::Run(const float* /*device_hidden*/, std::uint32_t /*tokens*/,
               std::span<const QuestionSpans> /*questions*/,
               std::span<const float> /*option_lexical_means*/,
               std::vector<std::vector<float>>* /*logits*/, std::string* error) {
  if (error) *error = "clef2::Head::Run: not implemented";
  return false;
}
}  // namespace clef2
