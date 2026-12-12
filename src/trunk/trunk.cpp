// SPDX-License-Identifier: MIT
#include "trunk/trunk.hpp"

namespace clef2 {
std::unique_ptr<Trunk> Trunk::Load(const std::string& /*model_dir*/,
                                   std::uint32_t /*max_context*/, std::string* error) {
  if (error) *error = "clef2::Trunk::Load: not implemented";
  return nullptr;
}
bool Trunk::Run(std::span<const std::int32_t> /*ids*/, std::string* error) {
  if (error) *error = "clef2::Trunk::Run: not implemented";
  return false;
}
const float* Trunk::hidden() const { return nullptr; }
bool Trunk::OutputRows(std::span<const std::int32_t> /*token_ids*/,
                       std::vector<float>* /*rows*/, std::string* error) const {
  if (error) *error = "clef2::Trunk::OutputRows: not implemented";
  return false;
}
}  // namespace clef2
