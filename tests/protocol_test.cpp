// SPDX-License-Identifier: MIT
// clef2.protocol: tokenizer, request parsing, encode_record and answers against
// the goldens made with Cloudflare's own code (tests/fixtures/*.json).
// CLEF2_MODEL_DIR must hold tiktoken.model and tokenizer_config.json; unset skips.
#include "protocol/answers.hpp"
#include "protocol/encode.hpp"
#include "protocol/request.hpp"
#include "protocol/tokenizer.hpp"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

namespace {

int g_failures = 0;
int g_checks = 0;

void Fail(const std::string& name, const std::string& what) {
  ++g_failures;
  std::cerr << "FAIL " << name << ": " << what << "\n";
}
void Check(bool ok, const std::string& name, const std::string& what) {
  ++g_checks;
  if (!ok) Fail(name, what);
}

bool ReadAll(const std::string& path, std::string* out) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  std::ostringstream buffer;
  buffer << in.rdbuf();
  *out = buffer.str();
  return true;
}

using clef2::Value;

// A fixture file is either {name: entry} or [{"name"|"id": name, ...}].
std::vector<std::pair<std::string, const Value*>> Entries(const Value& root) {
  std::vector<std::pair<std::string, const Value*>> out;
  if (root.is_object()) {
    for (const auto& [key, value] : root.members()) out.emplace_back(key, &value);
  } else if (root.is_array()) {
    for (const auto& item : root.items()) {
      std::string name = item.member_str("name", item.member_str("id"));
      out.emplace_back(name, &item);
    }
  }
  return out;
}

const Value* Find(const std::vector<std::pair<std::string, const Value*>>& entries,
                  const std::string& name) {
  for (const auto& [key, value] : entries) {
    if (key == name) return value;
  }
  return nullptr;
}

const Value* First(const Value& v, std::initializer_list<const char*> keys) {
  for (const char* key : keys) {
    if (const Value* found = v.find(key)) return found;
  }
  return nullptr;
}

std::string Span(const Value& v) {
  return v.is_array() && v.size() == 2
             ? "[" + v.items()[0].dump() + "," + v.items()[1].dump() + "]"
             : "?";
}

// Exact comparison of a parsed response with the golden: same members in the same
// order, same strings, and numbers spelled the same (1.0 is not 1).
bool Same(const Value& a, const Value& b, const std::string& path, std::string* why) {
  if (a.type() != b.type()) {
    *why = path + ": type differs";
    return false;
  }
  if (a.is_number()) {
    const auto x = a.dump(Value::Numbers::kAsParsed);
    const auto y = b.dump(Value::Numbers::kAsParsed);
    if (x != y) *why = path + ": " + x + " != " + y;
    return x == y;
  }
  if (a.is_object()) {
    if (a.members().size() != b.members().size()) {
      *why = path + ": member count differs";
      return false;
    }
    for (std::size_t i = 0; i < a.members().size(); ++i) {
      if (a.members()[i].first != b.members()[i].first) {
        *why = path + ": key " + a.members()[i].first + " != " + b.members()[i].first;
        return false;
      }
      if (!Same(a.members()[i].second, b.members()[i].second, path + "/" + a.members()[i].first, why)) {
        return false;
      }
    }
    return true;
  }
  if (a.is_array()) {
    if (a.size() != b.size()) {
      *why = path + ": length differs";
      return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
      if (!Same(a.items()[i], b.items()[i], path + "/" + std::to_string(i), why)) return false;
    }
    return true;
  }
  if (a.dump() != b.dump()) *why = path + ": " + a.dump() + " != " + b.dump();
  return a.dump() == b.dump();
}

void UnitChecks(const gufo::tokenization::QwenTokenizer& tokenizer) {
  // Special-token spellings inside text become their ids.
  const auto ids = tokenizer.Encode("<|im_start|>x<|im_end|><think></think>",
                                    gufo::tokenization::TokenizerOptions{false, false, true});
  Check(!ids.empty() && ids.front() == 248045 && ids.back() == 248069, "special",
        "special tokens in text are not their ids");
  // Media is refused with the documented message.
  clef2::Request request;
  std::string error;
  Check(!clef2::ParseRequest(
            R"({"model":"m","state":1,"images":["x"],"questions":{"q":{"type":"noul"}}})", &request, &error) &&
            error == clef2::kMediaUnsupported,
        "media", "images not rejected: " + error);
  Check(!clef2::ParseRequest(R"({"model":"m","state":1,"questions":{"q":{"type":"choice"}}})", &request,
                             &error) &&
            error == "q: criteria must not be empty",
        "criteria", error);
  Check(!clef2::ParseRequest(R"({"model":"m","state":1,"questions":{}})", &request, &error) &&
            error == "at least one question is required",
        "questions", error);
  // render: sorted keys, compact, non-ASCII verbatim, Python number spelling.
  const auto v = gufo::json::parse(R"({"b":[1,2.0,1e-7,"é"],"a":null,"c":true})");
  Check(clef2::Render(v) == "{\"a\":null,\"b\":[1,2.0,1e-07,\"\xc3\xa9\"],\"c\":true}", "render",
        clef2::Render(v));
  Check(clef2::PythonFloat(0.5) == "0.5" && clef2::PythonFloat(1.0) == "1.0" &&
            clef2::PythonFloat(1e-5) == "1e-05" && clef2::PythonRound4(0.12345) == 0.1235,
        "float", "python float printing");
}

}  // namespace

int main() {
  const char* model_dir = std::getenv("CLEF2_MODEL_DIR");
  if (model_dir == nullptr || *model_dir == '\0') {
    std::cout << "clef2.protocol: CLEF2_MODEL_DIR is not set; skipping\n";
    return 77;
  }
  std::string error;
  auto tokenizer = clef2::BuildTokenizer(model_dir, &error);
  if (!tokenizer) {
    std::cerr << "BuildTokenizer failed: " << error << "\n";
    return 1;
  }
  UnitChecks(*tokenizer);

  const char* fixtures_env = std::getenv("CLEF2_FIXTURES");
  const std::string fixtures = fixtures_env != nullptr && *fixtures_env != '\0' ? fixtures_env : "tests/fixtures";
  std::string requests_text;
  std::string tokens_text;
  std::string answers_text;
  if (!ReadAll(fixtures + "/requests.json", &requests_text) ||
      !ReadAll(fixtures + "/tokens.json", &tokens_text) ||
      !ReadAll(fixtures + "/answers.json", &answers_text)) {
    std::cerr << "fixtures missing in " << fixtures << "\n";
    return 1;
  }
  const Value requests_root = gufo::json::parse(requests_text);
  const Value tokens_root = gufo::json::parse(tokens_text);
  const Value answers_root = gufo::json::parse(answers_text);
  const auto requests = Entries(requests_root);
  const auto tokens = Entries(tokens_root);
  const auto answers = Entries(answers_root);
  Check(!requests.empty(), "fixtures", "no requests");

  int fixtures_run = 0;
  for (const auto& [name, entry] : requests) {
    const Value* body = entry->find("request") != nullptr ? entry->find("request") : entry;
    clef2::Request request;
    if (!clef2::ParseRequestValue(*body, &request, &error)) {
      Fail(name, "parse: " + error);
      continue;
    }
    clef2::EncodeOptions options;
    if (const Value* m = First(*entry, {"max_length"})) options.max_length = static_cast<std::int64_t>(m->as_double());
    if (const Value* m = First(*entry, {"max_state_tokens"}); m != nullptr && m->is_number()) {
      options.max_state_tokens = static_cast<std::int64_t>(m->as_double());
    }
    clef2::EncodedRecord encoded;
    if (!clef2::EncodeRecord(*tokenizer, request, options, &encoded, &error)) {
      Fail(name, "encode: " + error);
      continue;
    }
    ++fixtures_run;

    const Value* golden = Find(tokens, name);
    if (golden == nullptr) {
      Fail(name, "no tokens.json entry");
      continue;
    }
    const Value* ids = First(*golden, {"input_ids", "ids"});
    if (ids == nullptr || !ids->is_array()) {
      Fail(name, "tokens.json entry has no input_ids");
    } else {
      bool same = ids->size() == encoded.ids.size();
      std::size_t at = 0;
      for (; same && at < encoded.ids.size(); ++at) same = static_cast<std::int32_t>(ids->items()[at].as_double()) == encoded.ids[at];
      Check(same, name,
            "input_ids differ (got " + std::to_string(encoded.ids.size()) + " tokens, golden " +
                std::to_string(ids->size()) + ", first difference at " + std::to_string(at - (same ? 0 : 1)) + ")");
    }
    if (const Value* strings = First(*golden, {"option_texts", "option_renders"}); strings != nullptr && strings->is_array()) {
      bool same = strings->size() == encoded.option_texts.size();
      for (std::size_t i = 0; same && i < strings->size(); ++i) same = strings->items()[i].str() == encoded.option_texts[i];
      Check(same, name, "option render strings differ");
    }
    if (const Value* state = First(*golden, {"state_render", "render_state"}); state != nullptr && state->is_string()) {
      Check(clef2::Render(request.state) == state->str(), name, "state render differs");
    }
    const Value* golden_questions = First(*golden, {"questions"});
    if (golden_questions == nullptr || !golden_questions->is_array() ||
        golden_questions->size() != encoded.spans.size()) {
      Fail(name, "question list differs in length");
    } else {
      for (std::size_t q = 0; q < encoded.spans.size(); ++q) {
        const Value& gq = golden_questions->items()[q];
        const auto& span = encoded.spans[q];
        const std::string where = name + "/" + encoded.question_ids[q];
        Check(gq.member_str("question_id", gq.member_str("id")) == encoded.question_ids[q], where, "question id");
        Check(static_cast<int>(gq.member_double("question_type", gq.member_double("type", -1))) == span.type, where,
              "question type");
        const Value* qs = First(gq, {"question_span"});
        Check(qs != nullptr && Span(*qs) == "[" + std::to_string(span.question.first) + "," +
                                                std::to_string(span.question.second) + "]",
              where, "question span");
        const Value* os = First(gq, {"option_spans"});
        const Value* oi = First(gq, {"option_ids"});
        bool spans_ok = os != nullptr && os->size() == span.options.size();
        bool opts_ok = oi != nullptr && oi->size() == encoded.option_ids[q].size();
        for (std::size_t i = 0; spans_ok && i < span.options.size(); ++i) {
          spans_ok = Span(os->items()[i]) == "[" + std::to_string(span.options[i].first) + "," +
                                                 std::to_string(span.options[i].second) + "]";
        }
        for (std::size_t i = 0; opts_ok && i < encoded.option_ids[q].size(); ++i) {
          opts_ok = oi->items()[i].str() == encoded.option_ids[q][i];
        }
        Check(spans_ok, where, "option spans");
        Check(opts_ok, where, "option ids");
      }
    }

    // Response: from the golden logits (or probabilities) to the official body.
    const Value* answer_entry = Find(answers, name);
    if (answer_entry == nullptr) {
      Fail(name, "no answers.json entry");
      continue;
    }
    const Value* logits_json = First(*answer_entry, {"logits"});
    const Value* probs_json = First(*answer_entry, {"probabilities"});
    const Value* expected = First(*answer_entry, {"response", "answers_response", "body"});
    if (expected == nullptr && answer_entry->find("answers") != nullptr) expected = answer_entry;
    if ((logits_json == nullptr && probs_json == nullptr) || expected == nullptr) {
      Fail(name, "answers.json entry has no logits and response");
      continue;
    }
    const Value* source = logits_json != nullptr ? logits_json : probs_json;
    std::vector<std::vector<float>> logits;
    for (const auto& row : source->items()) {
      std::vector<float> values;
      for (const auto& x : row.items()) {
        const double v = x.as_double();
        values.push_back(static_cast<float>(logits_json != nullptr ? v : std::log(v)));
      }
      logits.push_back(std::move(values));
    }
    std::string response;
    if (!clef2::BuildResponse(request, encoded, logits, &response, &error)) {
      Fail(name, "response: " + error);
      continue;
    }
    std::string why;
    ++g_checks;
    if (!Same(gufo::json::parse(response), *expected, "", &why)) Fail(name, "response differs: " + why + "\n  got " + response);
  }
  Check(fixtures_run == static_cast<int>(requests.size()), "fixtures", "not every fixture was encoded");
  std::cout << "clef2.protocol: " << fixtures_run << " fixtures, " << g_checks << " checks, " << g_failures
            << " failures\n";
  return g_failures == 0 ? 0 : 1;
}
