// SPDX-License-Identifier: MIT
// clef2.gpu.smoke (GPU; compiled in the coding round, run by the hardware round).
// Loads the full release from CLEF2_MODEL_DIR (or argv[1]), answers fixture 1
// from tests/fixtures/requests.json (CLEF2_FIXTURES), and checks that every
// question has finite probabilities that sum to 1 (noul: one finite value in [0,1]).
// Exit 77 (skipped) without a model directory.
#include <gufo/ext/json.hpp>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "runner.hpp"

namespace {
using Value = gufo::json::Value;
void Require(bool yes, const std::string& what) {
  if (!yes) throw std::runtime_error("smoke: " + what);
}
std::string ReadFile(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  Require(static_cast<bool>(in), "cannot read " + path.string());
  std::stringstream text;
  text << in.rdbuf();
  return text.str();
}
}  // namespace

int main(int argc, char** argv) {
  std::string dir = argc > 1 ? argv[1] : "";
  if (dir.empty()) {
    const char* env = std::getenv("CLEF2_MODEL_DIR");
    dir = env != nullptr ? env : "";
  }
  if (dir.empty() ||
      (!std::filesystem::is_regular_file(std::filesystem::path(dir) / "model-00001-of-00033.safetensors") &&
       !std::filesystem::is_regular_file(std::filesystem::path(dir) / "clef2-q8.gguf"))) {
    std::cout << "clef2.gpu.smoke: no release shards in '" << dir << "'; skipped\n";
    return 77;
  }
  try {
    const char* fixtures_env = std::getenv("CLEF2_FIXTURES");
    const std::filesystem::path fixtures = fixtures_env != nullptr ? fixtures_env : "tests/fixtures";
    const Value all = gufo::json::parse(ReadFile(fixtures / "requests.json"));
    Require(all.is_array() && !all.items().empty(), "requests.json is empty");
    Value request = Value::object();
    for (const auto& [key, value] : all.items().front().members())
      if (key != "id") request[key] = value;

    clef2::RunnerOptions options;
    options.model_dir = dir;
    options.context = 4096;
    std::string error;
    auto runner = clef2::Runner::Create(options, &error);
    Require(runner != nullptr, "load failed: " + error);
    clef2::Outcome outcome;
    const auto failure = runner->Run(request, false, &outcome, &error);
    Require(failure == clef2::Failure::kNone, "request failed: " + error);

    const Value response = gufo::json::parse(outcome.response);
    const Value* answers = response.find("answers");
    Require(answers != nullptr && !answers->empty(), "no answers");
    for (const auto& [name, answer] : answers->members()) {
      if (const Value* noul = answer.find("noul")) {
        const double x = noul->as_double();
        Require(std::isfinite(x) && x >= 0.0 && x <= 1.0, name + ": noul out of range");
        continue;
      }
      const Value* p = answer.find("probabilities");
      Require(p != nullptr, name + ": no probabilities");
      double total = 0;
      for (const auto& [option, value] : p->members()) {
        const double x = value.as_double();
        Require(std::isfinite(x) && x >= 0.0 && x <= 1.0, name + "/" + option + ": out of range");
        total += x;
      }
      // Probabilities are rounded to four decimals in the response.
      Require(std::abs(total - 1.0) < 1e-3, name + ": probabilities sum to " + std::to_string(total));
    }
    // The raw logits are finite and each question's softmax sums to 1 before rounding.
    for (const auto& question : outcome.logits) {
      double sum = 0;
      float top = -INFINITY;
      for (float x : question) { Require(std::isfinite(x), "non-finite logit"); top = std::fmax(top, x); }
      for (float x : question) sum += std::exp(static_cast<double>(x - top));
      Require(sum >= 1.0 && std::isfinite(sum), "softmax denominator");
    }
    std::cout << "clef2.gpu.smoke: ok tokens=" << outcome.stats.tokens << " trunk="
              << outcome.stats.trunk_seconds << "s head=" << outcome.stats.head_seconds << "s\n";
    return 0;
  } catch (const std::exception& exception) {
    std::cerr << "clef2.gpu.smoke: FAILED: " << exception.what() << '\n';
    return 1;
  }
}
