// SPDX-License-Identifier: MIT
#include <gufo/ext/decision.hpp>
#include <gufo/ext/registry.hpp>

#include <filesystem>
#include <string>

#include "release_probe.hpp"

namespace clef2 {
bool ProbeReleaseRoot(std::string_view model_root) {
  const std::filesystem::path root{std::string(model_root)};
  std::error_code ec;
  return std::filesystem::is_regular_file(root / "model.safetensors.index.json", ec) &&
         std::filesystem::is_regular_file(root / "joint_head.safetensors", ec) &&
         std::filesystem::is_regular_file(root / "tiktoken.model", ec);
}
bool ResolveReleaseRoot(std::string_view model_root, std::string* error) {
  if (ProbeReleaseRoot(model_root)) return true;
  if (error) *error = "not an official Clef-2 directory";
  return false;
}
}  // namespace clef2

void clef2_register([[maybe_unused]] gufo::ext::Registry& registry) {
#if !defined(ENGINE_ENABLE_HIP)
  registry.AddDecisionProvider({.id = "clef2", .probe = &clef2::ProbeReleaseRoot,
      .resolve = &clef2::ResolveReleaseRoot, .create = nullptr});
#endif
}
