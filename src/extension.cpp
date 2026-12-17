// SPDX-License-Identifier: MIT
#include <gufo/ext/decision.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/registry.hpp>

#include <exception>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include "release_probe.hpp"

namespace clef2 {
bool ProbeReleaseRoot(std::string_view model_root) {
  const std::filesystem::path root{std::string(model_root)};
  std::error_code ec;
  if (!std::filesystem::is_regular_file(root / "joint_head_config.json", ec) ||
      !std::filesystem::is_regular_file(root / "joint_head.safetensors", ec))
    return false;
  std::ifstream in(root / "config.json", std::ios::binary);
  if (!in) return false;
  std::stringstream text;
  text << in.rdbuf();
  try {
    return gufo::json::parse(text.str()).member_str("model_type") == "qwen4_moe";
  } catch (const std::exception&) {
    return false;
  }
}
bool ResolveReleaseRoot(std::string_view model_root, std::string* error) {
  if (!ProbeReleaseRoot(model_root)) {
    if (error) *error = "not a Clef-2 directory (config.json model_type qwen4_moe, "
                        "joint_head_config.json, joint_head.safetensors)";
    return false;
  }
  const std::filesystem::path root{std::string(model_root)};
  std::error_code ec;
  const bool q8 = std::filesystem::is_regular_file(root / "clef2-q8.gguf", ec);
  const bool indexed = std::filesystem::is_regular_file(root / "model.safetensors.index.json", ec);
  if (q8 == indexed) {
    if (error) *error = "expected exactly one of clef2-q8.gguf or model.safetensors.index.json";
    return false;
  }
  for (const char* name : {"tiktoken.model", "tokenizer_config.json"}) {
    if (!std::filesystem::is_regular_file(root / name, ec)) {
      if (error) *error = std::string("missing ") + name;
      return false;
    }
  }
  return true;
}
}  // namespace clef2

// Clef-2 runs on the GPU only. Without HIP this registers the probe and the
// resolver so the host can name the model and say it needs HIP; there is no
// runner factory, so nothing is served and nothing falls back.
void clef2_register([[maybe_unused]] gufo::ext::Registry& registry) {
#if !defined(ENGINE_ENABLE_HIP)
  registry.AddDecisionProvider({.id = "clef2", .probe = &clef2::ProbeReleaseRoot,
      .resolve = &clef2::ResolveReleaseRoot, .create = nullptr});
#endif
}
