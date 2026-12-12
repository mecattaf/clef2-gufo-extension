// SPDX-License-Identifier: MIT
#include "protocol/tokenizer.hpp"

namespace clef2 {
std::unique_ptr<gufo::tokenization::QwenTokenizer> BuildTokenizer(
    const std::string& /*model_dir*/, std::string* error) {
  if (error) *error = "clef2::BuildTokenizer: not implemented";
  return nullptr;
}
}  // namespace clef2
