// SPDX-License-Identifier: MIT
// Owner: clef2-provider. Scaffold stub: registers the provider; creating a runner fails.
#include <gufo/ext/decision.hpp>
#include <gufo/ext/generated/clef2_constants.hpp>
#include <gufo/ext/registry.hpp>

#include <memory>
#include <string>

#include "release_probe.hpp"

namespace clef2 {
namespace {
std::unique_ptr<gufo::ext::DecisionRunner> CreateRunner(
    const gufo::ext::DecisionRunnerOptions&, std::string* error) {
  if (error) *error = "clef2 provider: not implemented";
  return nullptr;
}
}  // namespace
}  // namespace clef2

void clef2_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(gufo::ext::generated::extension_clef2::kProvider_clef2);
  registry.AddDecisionProvider({.id = "clef2", .probe = &clef2::ProbeReleaseRoot,
      .resolve = &clef2::ResolveReleaseRoot, .create = &clef2::CreateRunner});
}
