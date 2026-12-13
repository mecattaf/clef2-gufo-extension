// SPDX-License-Identifier: MIT
// The Clef-2 request runner: SystemOne request -> prompt ids -> trunk -> head
// -> SystemOne response. Used by the provider and by the parity tool, so both
// run the same code.
#pragma once

#include "protocol/encode.hpp"
#include "protocol/request.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace clef2 {

struct RunnerOptions {
  std::string model_dir;
  std::uint32_t context = 16384;  // longest complete prompt (the official default max_length)
  std::optional<std::int64_t> max_state_tokens;
};

struct RequestStats {
  std::uint32_t tokens = 0;
  double trunk_seconds = 0;
  double head_seconds = 0;
};

struct Outcome {
  std::string response;                        // SystemOne response body, compact JSON text
  EncodedRecord encoded;                       // ids, spans, option ids
  std::vector<std::vector<float>> logits;      // per question, per option in prompt order
  RequestStats stats;
  std::vector<float> hidden;                   // host copy [tokens][2048]; only when requested
};

// kInvalid: the request is rejected (the model's own ValueError cases, an
// over-long prompt, unsupported media). kInternal: loading or device failure.
enum class Failure { kNone, kInvalid, kInternal };

class Runner {
 public:
  virtual ~Runner() = default;
  // Loads tokenizer, head and trunk from the official files. Null plus *error on failure.
  static std::unique_ptr<Runner> Create(const RunnerOptions& options, std::string* error);
  // One request at a time (an internal mutex serializes callers).
  virtual Failure Run(const Value& request, bool keep_hidden, Outcome* out,
                      std::string* error) = 0;
};

}  // namespace clef2
