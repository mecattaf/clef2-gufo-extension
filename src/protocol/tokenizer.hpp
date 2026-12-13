// SPDX-License-Identifier: MIT
// Owner: clef2-protocol. Fixed interface; the trunk's WeightSource::Tokenizer calls it.
#pragma once

#include <gufo/ext/families/qwen/text/tokenizer.hpp>

#include <memory>
#include <string>

namespace clef2 {
// Builds the Qwen tokenizer from the official tiktoken.model and
// tokenizer_config.json in model_dir. On failure returns null and sets *error.
std::unique_ptr<gufo::tokenization::QwenTokenizer> BuildTokenizer(
    const std::string& model_dir, std::string* error);
}  // namespace clef2
