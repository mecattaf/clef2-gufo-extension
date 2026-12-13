// SPDX-License-Identifier: MIT
#include "protocol/encode.hpp"

#include <algorithm>

namespace clef2 {
namespace {

constexpr const char* kSystemPrompt =
    "Read the complete state and schema. Decide every field jointly. Each answer "
    "must be exactly one of that field's allowed options.";

void RenderInto(const Value& value, std::string* out) {
  if (value.is_array()) {
    out->push_back('[');
    bool first = true;
    for (const auto& item : value.items()) {
      if (!first) out->push_back(',');
      first = false;
      RenderInto(item, out);
    }
    out->push_back(']');
  } else if (value.is_object()) {
    // sort_keys: code point order, which is UTF-8 byte order. A repeated key
    // keeps its last value, as a Python dict does.
    std::vector<std::pair<const std::string*, const Value*>> members;
    for (const auto& [key, item] : value.members()) {
      const auto same = std::find_if(members.begin(), members.end(),
                                     [&](const auto& m) { return *m.first == key; });
      if (same != members.end()) {
        same->second = &item;
      } else {
        members.emplace_back(&key, &item);
      }
    }
    std::sort(members.begin(), members.end(),
              [](const auto& a, const auto& b) { return *a.first < *b.first; });
    out->push_back('{');
    bool first = true;
    for (const auto& [key, item] : members) {
      if (!first) out->push_back(',');
      first = false;
      *out += Value(*key).dump();
      out->push_back(':');
      RenderInto(*item, out);
    }
    out->push_back('}');
  } else if (value.is_number()) {
    *out += PythonJson(value);
  } else {
    // null, true, false and strings: the host writer matches ensure_ascii=False.
    *out += value.dump();
  }
}

const Value* Member(const Value& object, const char* key) { return object.find(key); }

}  // namespace

std::string Render(const Value& value) {
  if (value.is_string()) return value.str();
  std::string out;
  RenderInto(value, &out);
  return out;
}

std::vector<OptionText> QuestionOptions(const Question& question) {
  std::vector<OptionText> options;
  const Value* criteria = Member(question.json, "criteria");
  const auto description_of = [](const Value& v) -> std::optional<Value> {
    if (v.is_null()) return std::nullopt;
    return v;
  };
  if (question.type == QuestionType::kNoul) {
    Value defaults = Value::object();
    defaults.append_member("true", Value("The proposition is true or the answer is yes."));
    defaults.append_member("false", Value("The proposition is false or the answer is no."));
    for (const char* key : {"true", "false"}) {
      const Value* given = criteria != nullptr && criteria->is_object() ? criteria->find(key) : nullptr;
      // criteria.update(...) keeps the last value of a repeated key; find() is first.
      if (given != nullptr) {
        for (const auto& [name, v] : criteria->members()) {
          if (name == key) given = &v;
        }
      }
      options.push_back({key, description_of(given != nullptr ? *given : *defaults.find(key))});
    }
  } else if (question.type == QuestionType::kChoice) {
    std::vector<std::pair<std::string, const Value*>> sorted;
    for (const auto& [key, v] : criteria->members()) {
      const auto same = std::find_if(sorted.begin(), sorted.end(),
                                     [&](const auto& m) { return m.first == key; });
      if (same != sorted.end()) {
        same->second = &v;
      } else {
        sorted.emplace_back(key, &v);
      }
    }
    std::sort(sorted.begin(), sorted.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    for (const auto& [key, v] : sorted) options.push_back({key, description_of(*v)});
  } else {
    std::size_t index = 0;
    for (const auto& v : criteria->items()) options.push_back({std::to_string(index++), description_of(v)});
  }
  return options;
}

bool EncodeRecord(const gufo::tokenization::QwenTokenizer& tokenizer, const Request& request,
                  const EncodeOptions& options, EncodedRecord* out, std::string* error) {
  if (options.max_length <= 0 || (options.max_state_tokens && *options.max_state_tokens < 0)) {
    *error = "max_length must be positive and max_state_tokens must be nonnegative";
    return false;
  }
  const auto tokens = [&](const std::string& text) {
    return tokenizer.Encode(text, gufo::tokenization::TokenizerOptions{false, false, true});
  };
  std::vector<std::int32_t> schema_ids;
  const auto extend = [&](const std::string& text) {
    for (const auto id : tokens(text)) schema_ids.push_back(static_cast<std::int32_t>(id));
  };

  EncodedRecord record;
  extend("\n\nSCHEMA FIELDS:\n");
  std::vector<QuestionSpans> spans;
  std::size_t index = 0;
  for (const Question& question : request.questions) {
    extend("\nFIELD " + std::to_string(index + 1) + "\nID: " + question.id +
           "\nTYPE: " + question.type_name + "\nINSTRUCTION: ");
    const auto question_start = static_cast<std::uint32_t>(schema_ids.size());
    const Value* instructions = Member(question.json, "instructions");
    const std::string instruction_text =
        instructions == nullptr || instructions->is_null() ||
                (instructions->is_string() && instructions->str().empty())
            ? question.id
            : Render(*instructions);
    extend(instruction_text);
    record.instruction_texts.push_back(instruction_text);
    const auto question_end = static_cast<std::uint32_t>(schema_ids.size());
    extend("\nALLOWED OPTIONS:\n");

    QuestionSpans entry{static_cast<int>(question.type), {question_start, question_end}, {}};
    std::vector<std::string> option_ids;
    std::vector<std::string> option_texts;
    std::size_t option_index = 0;
    for (const OptionText& option : QuestionOptions(question)) {
      extend("OPTION " + std::to_string(option_index + 1) + ": ");
      const auto start = static_cast<std::uint32_t>(schema_ids.size());
      Value semantics = Value::object();
      semantics.append_member("option_id", Value(option.id));
      if (option.description) semantics.append_member("description", *option.description);
      const std::string text = Render(semantics);
      extend(text);
      entry.options.emplace_back(start, static_cast<std::uint32_t>(schema_ids.size()));
      option_ids.push_back(option.id);
      option_texts.push_back(text);
      extend("\n");
      ++option_index;
    }
    extend("END FIELD\n");
    spans.push_back(std::move(entry));
    record.question_ids.push_back(question.id);
    record.option_ids.push_back(std::move(option_ids));
    record.option_texts.push_back(std::move(option_texts));
    ++index;
  }

  std::vector<std::int32_t> prefix;
  for (const auto id : tokens(std::string("<|im_start|>system\n") + kSystemPrompt +
                              "<|im_end|>\n<|im_start|>user\nSTATE:\n")) {
    prefix.push_back(static_cast<std::int32_t>(id));
  }
  std::vector<std::int32_t> suffix;
  for (const auto id : tokens("\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:")) {
    suffix.push_back(static_cast<std::int32_t>(id));
  }
  std::vector<std::int32_t> state;
  for (const auto id : tokens(Render(request.state))) state.push_back(static_cast<std::int32_t>(id));
  if (options.max_state_tokens && static_cast<std::int64_t>(state.size()) > *options.max_state_tokens) {
    state.resize(static_cast<std::size_t>(*options.max_state_tokens));
  }
  const auto fixed = static_cast<std::int64_t>(prefix.size() + schema_ids.size() + suffix.size());
  if (fixed > options.max_length) {
    *error = "schema requires " + std::to_string(fixed) + " tokens before state; maximum is " +
             std::to_string(options.max_length);
    return false;
  }
  const auto room = static_cast<std::size_t>(options.max_length - fixed);
  if (state.size() > room) state.resize(room);

  const auto offset = static_cast<std::uint32_t>(prefix.size() + state.size());
  for (auto& span : spans) {
    span.question.first += offset;
    span.question.second += offset;
    for (auto& option : span.options) {
      option.first += offset;
      option.second += offset;
    }
  }
  record.ids = std::move(prefix);
  record.ids.insert(record.ids.end(), state.begin(), state.end());
  record.ids.insert(record.ids.end(), schema_ids.begin(), schema_ids.end());
  record.ids.insert(record.ids.end(), suffix.begin(), suffix.end());
  record.spans = std::move(spans);
  *out = std::move(record);
  return true;
}

}  // namespace clef2
