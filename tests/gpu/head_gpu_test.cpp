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
#include <string>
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

Golden LoadGolden(const fs::path& dir, const std::string& id) {
  clef2::common::SafetensorsFiles files(dir, {id + ".safetensors"});
  Golden g;
  g.id = id;
  const auto& hidden = files.Require("hidden");
  g.tokens = static_cast<std::uint32_t>(hidden.shape.at(0));
  g.hidden = Copy<float>(hidden);
  g.lexical = Copy<float>(files.Require("lexical"));
  g.logits = Copy<float>(files.Require("logits"));
  const auto spans = Copy<std::int32_t>(files.Require("spans"));
  const auto types = Copy<std::int32_t>(files.Require("types"));
  const auto counts = Copy<std::int32_t>(files.Require("option_counts"));
  std::size_t next_option = types.size();
  for (std::size_t q = 0; q < types.size(); ++q) {
    clef2::QuestionSpans question;
    question.type = types[q];
    question.question = {static_cast<std::uint32_t>(spans[2 * q]), static_cast<std::uint32_t>(spans[2 * q + 1])};
    for (std::int32_t k = 0; k < counts[q]; ++k, ++next_option) {
      question.options.push_back({static_cast<std::uint32_t>(spans[2 * next_option]),
                                  static_cast<std::uint32_t>(spans[2 * next_option + 1])});
    }
    g.questions.push_back(std::move(question));
  }
  return g;
}

std::vector<std::string> CaseIds(const fs::path& fixtures) {
  const auto index = clef2::common::ReadJsonFile(fixtures / "head-tensors.json", std::size_t{1} << 20U);
  const auto* cases = index.find("cases");
  std::vector<std::string> ids;
  if (cases != nullptr) {
    for (const auto& [name, value] : cases->members()) ids.push_back(name);
  }
  return ids;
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
    const auto ids = CaseIds(fs::path(fixtures));
    Expect(ids.size() >= 3, "head-tensors.json lists at least three goldens");
    for (const auto& id : ids) {
      const Golden g = LoadGolden(fs::path(fixtures) / "head", id);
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
