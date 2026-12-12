// SPDX-License-Identifier: MIT
#pragma once
#include <string>
#include <string_view>

namespace clef2 {
// True when model_root holds the official Clef-2 files (index, head, tokenizer).
bool ProbeReleaseRoot(std::string_view model_root);
// Checks the files the provider reads; sets *error on failure.
bool ResolveReleaseRoot(std::string_view model_root, std::string* error);
}  // namespace clef2
