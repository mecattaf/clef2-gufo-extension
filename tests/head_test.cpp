// SPDX-License-Identifier: MIT
// clef2.head: the float32 CPU twin of the joint schema head against goldens made by
// the official JointSchemaHead (PyTorch, F32, eval mode) from the same weights.
//
//   CLEF2_MODEL_DIR  directory holding joint_head.safetensors and joint_head_config.json
//   CLEF2_FIXTURES   directory holding tokens.json and head/<id>.safetensors
//
// Exits 77 (skipped) when either is unset. Golden layout: see LoadGolden.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/safetensors_files.hpp"
#include "head/math_cpu.hpp"
#include "head/weights.hpp"

namespace {

namespace fs = std::filesystem;
constexpr double kTolerance = 1e-4;

int failures = 0;
void Expect(bool ok, const std::string& what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++failures;
  }
}

template <typename T>
std::vector<T> Copy(const clef2::common::SafetensorsTensor& t) {
  std::vector<T> v(t.bytes.size() / sizeof(T));
  std::memcpy(v.data(), t.bytes.data(), t.bytes.size());
  return v;
}

struct Golden {
  std::string id;
  std::uint32_t tokens{0};
  std::vector<float> hidden, lexical, logits;
  std::vector<clef2::QuestionSpans> questions;
};

// One record of tokens.json: question types and spans as the protocol encoder produces them.
std::vector<clef2::QuestionSpans> RecordQuestions(const gufo::json::Value& record) {
  std::vector<clef2::QuestionSpans> out;
  const auto* questions = record.find("questions");
  if (questions == nullptr || !questions->is_array()) throw std::runtime_error("record without questions");
  auto span = [](const gufo::json::Value& v) {
    return std::pair<std::uint32_t, std::uint32_t>{static_cast<std::uint32_t>(v.items().at(0).as_size()),
                                                    static_cast<std::uint32_t>(v.items().at(1).as_size())};
  };
  for (const auto& q : questions->items()) {
    clef2::QuestionSpans question;
    question.type = static_cast<int>(q.member_size("type_id"));
    question.question = span(*q.find("question_span"));
    for (const auto& o : q.find("option_spans")->items()) question.options.push_back(span(o));
    out.push_back(std::move(question));
  }
  return out;
}

// Goldens of the clef2-goldens package: tests/fixtures/head/<id>.safetensors holds hidden F32 [T][2048],
// lexical.NN F32 [options][2048] and logits.NN F32 [options] for question NN (record order), made by
// the official JointSchemaHead; the spans and types come from tokens.json for the same id.
Golden LoadGolden(const fs::path& fixtures, const gufo::json::Value& record, bool q8) {
  const std::string id = record.member_str("id");
  clef2::common::SafetensorsFiles files(fixtures / "head", {id + ".safetensors"});
  const clef2::common::SafetensorsFiles expected(fixtures / (q8 ? "head-q8" : "head"),
                                               {id + ".safetensors"});
  Golden g;
  g.id = id;
  g.questions = RecordQuestions(record);
  const auto& hidden = files.Require("hidden");
  g.tokens = static_cast<std::uint32_t>(hidden.shape[0]);
  Expect(g.tokens == record.member_size("token_count"), id + ": hidden rows equal token_count");
  g.hidden = Copy<float>(hidden);
  for (std::size_t q = 0; q < g.questions.size(); ++q) {
    char suffix[24];
    std::snprintf(suffix, sizeof suffix, ".%02zu", q);
    const auto lexical = Copy<float>(files.Require(std::string("lexical") + suffix));
    const auto logits = Copy<float>(expected.Require(std::string("logits") + suffix));
    Expect(logits.size() == g.questions[q].options.size(), id + ": logits per option");
    g.lexical.insert(g.lexical.end(), lexical.begin(), lexical.end());
    g.logits.insert(g.logits.end(), logits.begin(), logits.end());
  }
  return g;
}

// Records of tokens.json that have a head golden file.
std::vector<gufo::json::Value> GoldenRecords(const fs::path& fixtures) {
  const auto tokens = clef2::common::ReadJsonFile(fixtures / "tokens.json", std::size_t{64} << 20U);
  std::vector<gufo::json::Value> out;
  const auto* records = tokens.find("records");
  if (records == nullptr) throw std::runtime_error("tokens.json has no records");
  for (const auto& r : records->items()) {
    if (fs::exists(fixtures / "head" / (r.member_str("id") + ".safetensors"))) out.push_back(r);
  }
  return out;
}

// Writes a safetensors file holding one BF16 scalar named `name`.
void WriteOneTensorFile(const fs::path& path, const std::string& name) {
  const std::string header = "{\"" + name + "\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}}";
  std::ofstream out(path, std::ios::binary);
  const std::uint64_t n = header.size();
  out.write(reinterpret_cast<const char*>(&n), sizeof n);
  out << header;
  const char zero[2] = {0, 0};
  out.write(zero, 2);
}

void TestLoaderRejects(const std::string& model_dir) {
  // A directory with the real config but a file holding one unknown tensor.
  const fs::path dir = fs::temp_directory_path() / ("clef2_head_test_" + std::to_string(::getpid()));
  fs::create_directories(dir);
  fs::copy_file(fs::path(model_dir) / "joint_head_config.json", dir / "joint_head_config.json",
                fs::copy_options::overwrite_existing);
  WriteOneTensorFile(dir / "joint_head.safetensors", "bogus.weight");
  std::string error;
  auto w = clef2::head::LoadWeights(dir.string(), &error);
  Expect(w == nullptr, "an unknown and incomplete tensor set must not load");
  Expect(error.find("unexpected bogus.weight") != std::string::npos && error.find("missing ") != std::string::npos,
         "the error names the unexpected and the missing tensors, got: " + error.substr(0, 200));
  std::error_code ec;
  fs::remove_all(dir, ec);
  error.clear();
  Expect(clef2::head::LoadWeights("/nonexistent/clef2", &error) == nullptr && !error.empty(),
         "a missing directory fails with a message");
}

void TestRequestValidation(const clef2::head::Weights& weights) {
  using clef2::QuestionSpans;
  std::string error;
  const std::size_t h = weights.config.hidden_size;
  std::vector<float> lex(2 * h);
  std::vector<QuestionSpans> ok = {{1, {0, 2}, {{2, 3}, {3, 4}}}};
  Expect(clef2::head::ValidateRequest(weights.config, 4, ok, lex, &error), "valid request: " + error);
  Expect(!clef2::head::ValidateRequest(weights.config, 3, ok, lex, &error), "span past the tokens");
  Expect(!clef2::head::ValidateRequest(weights.config, 4, ok, std::span<const float>(lex).first(h), &error),
         "lexical rows must match the option count");
  std::vector<QuestionSpans> bad_type = {{3, {0, 2}, {{2, 3}, {3, 4}}}};
  Expect(!clef2::head::ValidateRequest(weights.config, 4, bad_type, lex, &error), "type 3");
  std::vector<QuestionSpans> empty_span = {{1, {2, 2}, {{2, 3}, {3, 4}}}};
  Expect(!clef2::head::ValidateRequest(weights.config, 4, empty_span, lex, &error), "empty span");
  Expect(!clef2::head::ValidateRequest(weights.config, 4, {}, {}, &error), "no questions");
}

}  // namespace

int main() {
  const char* model = std::getenv("CLEF2_MODEL_DIR");
  const char* fixtures = std::getenv("CLEF2_FIXTURES");
  if (model == nullptr || *model == '\0' || fixtures == nullptr || *fixtures == '\0') {
    std::printf("SKIP: CLEF2_MODEL_DIR or CLEF2_FIXTURES is not set\n");
    return 77;
  }
  try {
    std::string error;
    auto head = clef2::head::CpuHead::Load(model, &error);
    if (!head) {
      std::fprintf(stderr, "FAIL: load: %s\n", error.c_str());
      return 1;
    }
    TestLoaderRejects(model);
    TestRequestValidation(head->weights());

    const auto records = GoldenRecords(fs::path(fixtures));
    Expect(records.size() >= 3, "at least three head goldens");
    for (const auto& record : records) {
      const Golden g = LoadGolden(fs::path(fixtures), record,
                                  fs::is_regular_file(fs::path(model) / "clef2-q8.gguf"));
      const std::string id = g.id;
      std::vector<std::vector<float>> logits;
      if (!head->Run(g.hidden.data(), g.tokens, g.questions, g.lexical, &logits, &error)) {
        std::fprintf(stderr, "FAIL: %s: run: %s\n", id.c_str(), error.c_str());
        ++failures;
        continue;
      }
      std::vector<float> flat;
      for (const auto& q : logits) flat.insert(flat.end(), q.begin(), q.end());
      Expect(flat.size() == g.logits.size(), id + ": logit count");
      double worst = 0, scale = 0;
      for (std::size_t i = 0; i < std::min(flat.size(), g.logits.size()); ++i) {
        worst = std::max(worst, std::fabs(static_cast<double>(flat[i]) - g.logits[i]));
        scale = std::max(scale, std::fabs(static_cast<double>(g.logits[i])));
      }
      std::printf("%s: tokens %u questions %zu options %zu max abs logit diff %.3e (max |logit| %.3f)\n",
                  id.c_str(), g.tokens, g.questions.size(), g.logits.size(), worst, scale);
      Expect(worst <= kTolerance, id + ": max abs logit difference above " + std::to_string(kTolerance));
    }
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "FAIL: exception: %s\n", ex.what());
    return 1;
  }
  if (failures != 0) return 1;
  std::printf("clef2.head: ok\n");
  return 0;
}
