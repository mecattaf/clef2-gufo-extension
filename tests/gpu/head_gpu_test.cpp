// SPDX-License-Identifier: MIT
// clef2.gpu.head: the HIP joint schema head against the same goldens as clef2.head.
// The hidden matrix is uploaded from the fixture to the device, exactly as the trunk's
// output would be. Written and compiled in the coding round; not run.
//
//   CLEF2_MODEL_DIR, CLEF2_FIXTURES as in head_test.cpp. Exits 77 when either is unset.
//   Tolerance: max abs logit difference 2e-3 (the plan's G2 gate); the F32 CPU twin holds 1e-4.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/safetensors_files.hpp"
#include "head/head.hpp"

namespace {

namespace fs = std::filesystem;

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
    auto head = clef2::Head::Load(model, &error);
    if (!head) {
      std::fprintf(stderr, "FAIL: load: %s\n", error.c_str());
      return 1;
    }
    const auto records = GoldenRecords(fs::path(fixtures));
    Expect(records.size() >= 3, "at least three head goldens");
    for (const auto& record : records) {
      const Golden g = LoadGolden(fs::path(fixtures), record,
                                  fs::is_regular_file(fs::path(model) / "clef2-q8.gguf"));
      const std::string id = g.id;
      float* device_hidden = nullptr;
      if (hipMalloc(reinterpret_cast<void**>(&device_hidden), g.hidden.size() * sizeof(float)) != hipSuccess ||
          hipMemcpy(device_hidden, g.hidden.data(), g.hidden.size() * sizeof(float), hipMemcpyHostToDevice) !=
              hipSuccess) {
        std::fprintf(stderr, "FAIL: %s: could not upload the hidden matrix\n", id.c_str());
        ++failures;
        continue;
      }
      std::vector<std::vector<float>> logits;
      const bool ran = head->Run(device_hidden, g.tokens, g.questions, g.lexical, &logits, &error);
      (void)hipFree(device_hidden);
      if (!ran) {
        std::fprintf(stderr, "FAIL: %s: run: %s\n", id.c_str(), error.c_str());
        ++failures;
        continue;
      }
      std::vector<float> flat;
      for (const auto& q : logits) flat.insert(flat.end(), q.begin(), q.end());
      Expect(flat.size() == g.logits.size(), id + ": logit count");
      double worst = 0;
      for (std::size_t i = 0; i < std::min(flat.size(), g.logits.size()); ++i) {
        worst = std::max(worst, std::fabs(static_cast<double>(flat[i]) - g.logits[i]));
      }
      std::printf("%s: tokens %u options %zu max abs logit diff %.3e\n", id.c_str(), g.tokens,
                  g.logits.size(), worst);
      Expect(worst <= 2e-3, id + ": max abs logit difference above 2e-3");
    }
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "FAIL: exception: %s\n", ex.what());
    return 1;
  }
  if (failures != 0) return 1;
  std::printf("clef2.gpu.head: ok\n");
  return 0;
}
