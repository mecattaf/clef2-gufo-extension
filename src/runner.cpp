// SPDX-License-Identifier: MIT
#include "runner.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <map>
#include <mutex>

#include <gufo/ext/families/qwen/text/tokenizer.hpp>

#include "head/head.hpp"
#include "protocol/answers.hpp"
#include "protocol/tokenizer.hpp"
#include "trunk/trunk.hpp"

namespace clef2 {
namespace {
constexpr std::size_t kHidden = 2048;

double Seconds(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}

class RunnerImpl final : public Runner {
 public:
  RunnerImpl(RunnerOptions options, std::unique_ptr<gufo::tokenization::QwenTokenizer> tokenizer,
             std::unique_ptr<Head> head, std::unique_ptr<Trunk> trunk)
      : options_(std::move(options)), tokenizer_(std::move(tokenizer)), head_(std::move(head)),
        trunk_(std::move(trunk)) {}

  Failure Run(const Value& request_value, bool keep_hidden, Outcome* out,
              std::string* error) override {
    std::lock_guard<std::mutex> lock(mutex_);
    auto fail = [&](Failure kind, const std::string& message) {
      if (error) *error = message;
      return kind;
    };
    try {
      *out = Outcome{};
      Request request;
      std::string message;
      if (!ParseRequestValue(request_value, &request, &message)) return fail(Failure::kInvalid, message);
      EncodeOptions encode;
      encode.max_length = options_.context;
      encode.max_state_tokens = options_.max_state_tokens;
      if (!EncodeRecord(*tokenizer_, request, encode, &out->encoded, &message))
        return fail(Failure::kInvalid, message);
      const auto& ids = out->encoded.ids;
      out->stats.tokens = static_cast<std::uint32_t>(ids.size());

      const auto t0 = std::chrono::steady_clock::now();
      if (!trunk_->Run(ids, &message)) return fail(Failure::kInternal, "trunk: " + message);
      const auto t1 = std::chrono::steady_clock::now();

      // Lexical rows: the output-embedding row of every token inside an option
      // span, fetched once per distinct id, averaged per option over its span
      // (repeats count, as output_embedding_weight[token_ids].mean(0) does).
      std::vector<std::int32_t> unique;
      for (const auto& question : out->encoded.spans)
        for (const auto& [start, end] : question.options)
          for (std::uint32_t i = start; i < end; ++i) unique.push_back(ids[i]);
      std::sort(unique.begin(), unique.end());
      unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
      std::vector<float> rows;
      if (!trunk_->OutputRows(unique, &rows, &message))
        return fail(Failure::kInternal, "output rows: " + message);
      if (rows.size() != unique.size() * kHidden)
        return fail(Failure::kInternal, "output rows: unexpected size");
      std::map<std::int32_t, std::size_t> row_of;
      for (std::size_t i = 0; i < unique.size(); ++i) row_of[unique[i]] = i;
      std::vector<float> lexical;
      std::vector<double> sum(kHidden);
      for (const auto& question : out->encoded.spans) {
        for (const auto& [start, end] : question.options) {
          std::fill(sum.begin(), sum.end(), 0.0);
          for (std::uint32_t i = start; i < end; ++i) {
            const float* row = rows.data() + row_of[ids[i]] * kHidden;
            for (std::size_t d = 0; d < kHidden; ++d) sum[d] += row[d];
          }
          const double count = std::max<std::uint32_t>(end - start, 1);
          for (std::size_t d = 0; d < kHidden; ++d) lexical.push_back(static_cast<float>(sum[d] / count));
        }
      }

      const auto t2 = std::chrono::steady_clock::now();
      if (!head_->Run(trunk_->hidden(), out->stats.tokens, out->encoded.spans, lexical,
                      &out->logits, &message))
        return fail(Failure::kInternal, "head: " + message);
      const auto t3 = std::chrono::steady_clock::now();
      out->stats.trunk_seconds = Seconds(t0, t1);
      out->stats.head_seconds = Seconds(t2, t3);

      if (keep_hidden) {
        out->hidden.resize(static_cast<std::size_t>(out->stats.tokens) * kHidden);
        if (hipMemcpy(out->hidden.data(), trunk_->hidden(), out->hidden.size() * sizeof(float),
                      hipMemcpyDeviceToHost) != hipSuccess)
          return fail(Failure::kInternal, "hidden copy failed");
      }
      if (!BuildResponse(request, out->encoded, out->logits, &out->response, &message))
        return fail(Failure::kInternal, "response: " + message);
      std::fprintf(stderr, "clef2: tokens=%u trunk=%.3fs head=%.3fs\n", out->stats.tokens,
                   out->stats.trunk_seconds, out->stats.head_seconds);
      return Failure::kNone;
    } catch (const std::exception& exception) {
      return fail(Failure::kInternal, exception.what());
    }
  }

 private:
  std::mutex mutex_;
  RunnerOptions options_;
  std::unique_ptr<gufo::tokenization::QwenTokenizer> tokenizer_;
  std::unique_ptr<Head> head_;
  std::unique_ptr<Trunk> trunk_;
};
}  // namespace

std::unique_ptr<Runner> Runner::Create(const RunnerOptions& options, std::string* error) {
  try {
    if (options.context == 0) {
      if (error) *error = "context must be positive";
      return nullptr;
    }
    std::string message;
    auto tokenizer = BuildTokenizer(options.model_dir, &message);
    if (!tokenizer) {
      if (error) *error = "tokenizer: " + message;
      return nullptr;
    }
    auto head = Head::Load(options.model_dir, &message);
    if (!head) {
      if (error) *error = "head: " + message;
      return nullptr;
    }
    auto trunk = Trunk::Load(options.model_dir, options.context, &message);
    if (!trunk) {
      if (error) *error = "trunk: " + message;
      return nullptr;
    }
    return std::make_unique<RunnerImpl>(options, std::move(tokenizer), std::move(head),
                                        std::move(trunk));
  } catch (const std::exception& exception) {
    if (error) *error = exception.what();
    return nullptr;
  }
}
}  // namespace clef2
