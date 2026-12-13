// SPDX-License-Identifier: MIT
// The Clef-2 decision provider (HIP). `gufo decide --model DIR --request FILE`
// and `gufo serve decision --model DIR` (POST /v1/systemone) reach it through
// the host's decision capability.
#include <gufo/ext/decision.hpp>
#include <gufo/ext/generated/clef2_constants.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/registry.hpp>

#include <memory>
#include <stdexcept>
#include <string>

#include "release_probe.hpp"
#include "runner.hpp"

namespace clef2 {
namespace {
constexpr const char* kContextOption = "--clef2-context";
constexpr const char* kMaxStateOption = "--clef2-max-state-tokens";

class DecisionAdapter final : public gufo::ext::DecisionRunner {
 public:
  explicit DecisionAdapter(std::unique_ptr<Runner> runner) : runner_(std::move(runner)) {}

  gufo::json::Value Decide(const gufo::json::Value& request) override {
    Outcome outcome;
    std::string error;
    switch (runner_->Run(request, false, &outcome, &error)) {
      case Failure::kNone:
        return gufo::json::parse(outcome.response);
      case Failure::kInvalid:
        throw std::invalid_argument(error);  // the host answers it as the request's error
      case Failure::kInternal:
        break;
    }
    throw std::runtime_error("clef2: " + error);
  }
  std::string ModelId() const override { return "clef-2"; }

 private:
  std::unique_ptr<Runner> runner_;
};

std::unique_ptr<gufo::ext::DecisionRunner> CreateRunner(
    const gufo::ext::DecisionRunnerOptions& options, std::string* error) {
  try {
    RunnerOptions config;
    config.model_dir = options.model_root;
    if (const auto* context = gufo::ext::FindOption<std::int64_t>(options.provider_options, kContextOption)) {
      if (*context <= 0 || *context > 1048576) {
        if (error) *error = std::string(kContextOption) + " must be between 1 and 1048576";
        return nullptr;
      }
      config.context = static_cast<std::uint32_t>(*context);
    }
    if (const auto* limit = gufo::ext::FindOption<std::int64_t>(options.provider_options, kMaxStateOption)) {
      if (*limit <= 0) {
        if (error) *error = std::string(kMaxStateOption) + " must be positive";
        return nullptr;
      }
      config.max_state_tokens = *limit;
    }
    auto runner = Runner::Create(config, error);
    if (!runner) return nullptr;
    return std::make_unique<DecisionAdapter>(std::move(runner));
  } catch (const std::exception& exception) {
    if (error) *error = exception.what();
    return nullptr;
  }
}
}  // namespace
}  // namespace clef2

void clef2_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(gufo::ext::generated::extension_clef2::kProvider_clef2);
  registry.AddDecisionProvider({.id = "clef2", .probe = &clef2::ProbeReleaseRoot,
      .resolve = &clef2::ResolveReleaseRoot, .create = &clef2::CreateRunner});
}
