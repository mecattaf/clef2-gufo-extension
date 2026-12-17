// SPDX-License-Identifier: MIT
// Owner: clef2-trunk. Fixed interface.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace clef2 {
class Trunk {
 public:
  virtual ~Trunk() = default;
  // Loads an original or prepared Q8 directory. On failure returns null and sets *error.
  static std::unique_ptr<Trunk> Load(const std::string& model_dir,
                                     std::uint32_t max_context, std::string* error);
  // Runs the prompt; afterwards hidden() holds the final-normed rows.
  virtual bool Run(std::span<const std::int32_t> ids, std::string* error);
  // Device F32 [ids.size()][2048], valid until the next Run.
  virtual const float* hidden() const;
  // Host F32 [n][2048]: lm_head rows for the given token ids.
  virtual bool OutputRows(std::span<const std::int32_t> token_ids,
                          std::vector<float>* rows, std::string* error) const;
};
}  // namespace clef2
