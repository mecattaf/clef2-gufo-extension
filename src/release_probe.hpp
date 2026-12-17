// SPDX-License-Identifier: MIT
#pragma once
#include <string>
#include <string_view>

namespace clef2 {
// True when model_root holds the original or prepared Clef-2 files: config.json with
// model_type qwen4_moe, joint_head_config.json and joint_head.safetensors.
bool ProbeReleaseRoot(std::string_view model_root);
// Checks every file the provider reads (index, tokenizer files, head files);
// sets *error on failure.
bool ResolveReleaseRoot(std::string_view model_root, std::string* error);
}  // namespace clef2
