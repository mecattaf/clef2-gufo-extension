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
int g_softmax_exact = 0;
int g_softmax_total = 0;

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

// tokens.json and answers.json hold {"records": [{"id": ..., ...}]}.
const Value* Record(const Value& root, const std::string& id) {
  const Value* records = root.find("records");
  if (records == nullptr || !records->is_array()) return nullptr;
  for (const auto& item : records->items()) {
    if (item.member_str("id") == id) return &item;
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
  Check(requests_root.is_array() && !requests_root.empty(), "fixtures", "no requests");

  int fixtures_run = 0;
  for (const Value& entry : requests_root.items()) {
    const std::string name = entry.member_str("id");
    clef2::Request request;
    if (!clef2::ParseRequestValue(entry, &request, &error)) {
      Fail(name, "parse: " + error);
      continue;
    }
    clef2::EncodedRecord encoded;
    if (!clef2::EncodeRecord(*tokenizer, request, clef2::EncodeOptions{}, &encoded, &error)) {
      Fail(name, "encode: " + error);
      continue;
    }
    ++fixtures_run;

    const Value* golden = Record(tokens_root, name);
    if (golden == nullptr) {
      Fail(name, "no tokens.json record");
      continue;
    }
    const Value* ids = golden->find("input_ids");
    if (ids == nullptr || !ids->is_array()) {
      Fail(name, "tokens.json record has no input_ids");
    } else {
      std::size_t at = 0;
      bool same = ids->size() == encoded.ids.size();
      for (; same && at < encoded.ids.size(); ++at) {
        same = static_cast<std::int32_t>(ids->items()[at].as_double()) == encoded.ids[at];
      }
      Check(same, name,
            "input_ids differ (got " + std::to_string(encoded.ids.size()) + " tokens, golden " +
                std::to_string(ids->size()) + ", first difference near " + std::to_string(at) + ")");
    }
    Check(static_cast<std::size_t>(golden->member_size("token_count")) == encoded.ids.size(), name, "token_count");
    Check(clef2::Render(request.state) == golden->member_str("state_render"), name, "state render differs");

    const Value* golden_questions = golden->find("questions");
    if (golden_questions == nullptr || !golden_questions->is_array() ||
        golden_questions->size() != encoded.spans.size()) {
      Fail(name, "question list differs in length");
    } else {
      for (std::size_t q = 0; q < encoded.spans.size(); ++q) {
        const Value& gq = golden_questions->items()[q];
        const auto& span = encoded.spans[q];
        const std::string where = name + "/" + encoded.question_ids[q];
        Check(gq.member_str("id") == encoded.question_ids[q], where, "question id");
        Check(static_cast<int>(gq.member_double("type_id", -1)) == span.type, where, "question type");
        Check(gq.member_str("instructions_render") == encoded.instruction_texts[q], where, "instruction render");
        const Value* qs = gq.find("question_span");
        Check(qs != nullptr && Span(*qs) == "[" + std::to_string(span.question.first) + "," +
                                                std::to_string(span.question.second) + "]",
              where, "question span");
        const Value* os = gq.find("option_spans");
        const Value* oi = gq.find("option_ids");
        const Value* options = gq.find("options");
        bool spans_ok = os != nullptr && os->size() == span.options.size();
        bool opts_ok = oi != nullptr && oi->size() == encoded.option_ids[q].size();
        bool text_ok = options != nullptr && options->size() == encoded.option_texts[q].size();
        for (std::size_t i = 0; spans_ok && i < span.options.size(); ++i) {
          spans_ok = Span(os->items()[i]) == "[" + std::to_string(span.options[i].first) + "," +
                                                 std::to_string(span.options[i].second) + "]";
        }
        for (std::size_t i = 0; opts_ok && i < encoded.option_ids[q].size(); ++i) {
          opts_ok = oi->items()[i].str() == encoded.option_ids[q][i];
        }
        for (std::size_t i = 0; text_ok && i < encoded.option_texts[q].size(); ++i) {
          text_ok = options->items()[i].member_str("semantics") == encoded.option_texts[q][i] &&
                    options->items()[i].member_str("id") == encoded.option_ids[q][i];
        }
        Check(spans_ok, where, "option spans");
        Check(opts_ok, where, "option ids");
        Check(text_ok, where, "option semantics render");
      }
    }

    // Response: from the golden logits to the official body.
    const Value* answer = Record(answers_root, name);
    const Value* expected = answer != nullptr ? answer->find("response") : nullptr;
    const Value* answer_questions = answer != nullptr ? answer->find("questions") : nullptr;
    if (expected == nullptr || answer_questions == nullptr || !answer_questions->is_array()) {
      Fail(name, "no answers.json record");
      continue;
    }
    std::vector<std::vector<float>> logits;
    for (const auto& question : answer_questions->items()) {
      std::vector<float> values;
      if (const Value* row = question.find("logits")) {
        for (const auto& x : row->items()) values.push_back(static_cast<float>(x.as_double()));
      }
      logits.push_back(std::move(values));
    }
    // The float32 softmax follows torch's arithmetic; torch's own exp is within
    // one ulp, so allow a few float ulps here (the response below is exact).
    for (std::size_t q = 0; q < logits.size() && q < answer_questions->size(); ++q) {
      const Value* probs = answer_questions->items()[q].find("probabilities");
      const auto mine = clef2::SoftmaxF32(logits[q]);
      bool same = probs != nullptr && probs->size() == mine.size();
      for (std::size_t i = 0; same && i < mine.size(); ++i) {
        const double want = probs->members()[i].second.as_double();
        same = probs->members()[i].first == encoded.option_ids[q][i] &&
               std::fabs(want - mine[i]) <= 4.0 * 1.2e-7 * want;
        g_softmax_exact += want == mine[i] ? 1 : 0;
        ++g_softmax_total;
      }
      Check(same, name + "/" + encoded.question_ids[q], "softmax differs from torch beyond float rounding");
    }
    std::string response;
    if (!clef2::BuildResponse(request, encoded, logits, &response, &error)) {
      Fail(name, "response: " + error);
      continue;
    }
    std::string why;
    ++g_checks;
    if (!Same(gufo::json::parse(response), *expected, "", &why)) {
      Fail(name, "response differs: " + why + "\n  got " + response);
    }
  }
  Check(fixtures_run == static_cast<int>(requests_root.size()), "fixtures", "not every fixture was encoded");
  std::cout << "clef2.protocol: " << fixtures_run << " fixtures, " << g_checks << " checks, " << g_failures
            << " failures; softmax probabilities bit-exact " << g_softmax_exact << "/" << g_softmax_total << "\n";
  return g_failures == 0 ? 0 : 1;
}
