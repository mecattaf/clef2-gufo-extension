// SPDX-License-Identifier: MIT
// encode_record of the official joint_schema_model.py, text records only.
#pragma once

#include "head/head.hpp"
#include "protocol/request.hpp"

#include <gufo/ext/families/qwen/text/tokenizer.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace clef2 {

// json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True);
// strings are returned verbatim.
std::string Render(const Value& value);

struct OptionText {
  std::string id;
  // Absent when the criterion is null: the semantics object then omits it.
  std::optional<Value> description;
};
// question_options() of the official code, in the order the prompt lists them.
std::vector<OptionText> QuestionOptions(const Question& question);

struct EncodeOptions {
  std::int64_t max_length = 16384;
  std::optional<std::int64_t> max_state_tokens;
};

struct EncodedRecord {
  std::vector<std::int32_t> ids;
  std::vector<QuestionSpans> spans;                     // half-open token ranges
  std::vector<std::string> question_ids;                // request order
  std::vector<std::vector<std::string>> option_ids;     // per question, prompt order
  std::vector<std::string> instruction_texts;           // rendered instruction per question
  std::vector<std::vector<std::string>> option_texts;   // render(semantics) per option, per question
};

bool EncodeRecord(const gufo::tokenization::QwenTokenizer& tokenizer, const Request& request,
                  const EncodeOptions& options, EncodedRecord* out, std::string* error);

}  // namespace clef2
