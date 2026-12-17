// SPDX-License-Identifier: MIT
// Owner: clef2-trunk. clef2::Trunk on the host's shared qwen4exp engine (HIP).
//
// Load: the official release through Clef2WeightSource, the Qwen4-35B-A3B
// traits and operator table the host exports via the Qwen family header, and
// CaptureStages. Run: one Session::Evaluate per input id (a decode pass of
// one row; without a drafter every pass reaches the output head on exactly
// one row, engine.cpp:301-306), then the captured hidden row is copied into
// row t of a device matrix. See docs/TRUNK-DESIGN.md.
#include "trunk/trunk.hpp"

#include <hip/hip_runtime.h>

#include <gufo/ext/families/qwen/models/flash_next/model.hpp>
#include <gufo/ext/families/qwen/models/qwen4_35b_a3b/traits.hpp>
#include <utility>

#include "trunk/stages.hpp"
#include "trunk/weight_source.hpp"

namespace clef2 {
namespace {

namespace qm = ::gufo::models::qwen4exp;

constexpr std::uint32_t kDefaultContext = 16384;

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

class TrunkImpl final : public Trunk {
 public:
  ~TrunkImpl() override {
    session_.reset();
    model_.reset();
    if (hidden_ != nullptr) {
      (void)hipFree(hidden_);
    }
  }

  bool Run(std::span<const std::int32_t> ids, std::string* error) override {
    if (ids.empty() || ids.size() > max_context_) {
      SetError(error, "clef2::Trunk::Run: " + std::to_string(ids.size()) +
                          " tokens, the context holds 1 to " + std::to_string(max_context_));
      return false;
    }
    session_->Reset();
    (void)source_->TakeNgramReadFailures();
    const std::size_t row_bytes = std::size_t{width_} * sizeof(float);
    for (std::size_t t = 0; t < ids.size(); ++t) {
      std::string message;
      if (!session_->Evaluate(ids[t], &message)) {
        SetError(error, "clef2::Trunk::Run: token " + std::to_string(t) + ": " + message);
        session_->Reset();
        return false;
      }
      // Evaluate returns after its pass completed (the executor synchronizes
      // its stream), so the captured row is final.
      if (hipMemcpy(hidden_ + t * width_, stages_->row(), row_bytes, hipMemcpyDeviceToDevice) !=
          hipSuccess) {
        SetError(error, "clef2::Trunk::Run: hidden-state copy failed");
        return false;
      }
    }
    if (stages_->captures() == 0) {
      SetError(error, "clef2::Trunk::Run: the output head never reached the capture stage");
      return false;
    }
    if (const std::uint64_t failed = source_->TakeNgramReadFailures(); failed != 0) {
      SetError(error, "clef2::Trunk::Run: " + std::to_string(failed) +
                          " n-gram table rows could not be read");
      return false;
    }
    return true;
  }

  [[nodiscard]] const float* hidden() const override { return hidden_; }

  bool OutputRows(std::span<const std::int32_t> token_ids, std::vector<float>* rows,
                  std::string* error) const override {
    return source_->HeadRows(token_ids, rows, error);
  }

  std::shared_ptr<qm::Model> model_;
  std::unique_ptr<qm::Session> session_;
  trunk::Clef2WeightSource* source_{nullptr};  // owned by model_
  trunk::CaptureStages* stages_{nullptr};      // owned by model_
  float* hidden_{nullptr};
  std::uint32_t max_context_{0};
  std::uint32_t width_{0};
};

}  // namespace

std::unique_ptr<Trunk> Trunk::Load(const std::string& model_dir, std::uint32_t max_context,
                                   std::string* error) {
  if (max_context == 0) {
    max_context = kDefaultContext;
  }
  auto source = std::make_unique<trunk::Clef2WeightSource>();
  auto stages = std::make_unique<trunk::CaptureStages>();
  auto impl = std::make_unique<TrunkImpl>();
  impl->source_ = source.get();
  impl->stages_ = stages.get();
  impl->max_context_ = max_context;
  qm::ModelOptions options;
  options.max_context = max_context;
  options.traits = &::gufo::models::qwen4_35b_a3b::Traits();
  options.ops = &::gufo::models::qwen4_35b_a3b::rocm::Ops();
  std::string message;
  impl->model_ = qm::Model::Load(model_dir, options, std::move(stages), std::move(source), &message);
  if (!impl->model_) {
    SetError(error, "clef2::Trunk::Load: " + message);
    return nullptr;
  }
  impl->session_ =
      impl->model_->CreateSession(::gufo::core::SessionMode::kAutoregressive, max_context, &message);
  if (!impl->session_) {
    SetError(error, "clef2::Trunk::Load: session: " + message);
    return nullptr;
  }
  impl->width_ = impl->model_->config().hidden_size;
  if (impl->stages_->width() != impl->width_) {
    SetError(error, "clef2::Trunk::Load: the capture stage was not attached to the head");
    return nullptr;
  }
  void* hidden = nullptr;
  if (hipMalloc(&hidden, std::size_t{max_context} * impl->width_ * sizeof(float)) != hipSuccess) {
    SetError(error, "clef2::Trunk::Load: hidden-state matrix allocation failed");
    return nullptr;
  }
  impl->hidden_ = static_cast<float*>(hidden);
  return impl;
}

// The base class keeps the interface's stubs; Load returns TrunkImpl.
bool Trunk::Run(std::span<const std::int32_t> /*ids*/, std::string* error) {
  SetError(error, "clef2::Trunk::Run: not a loaded trunk");
  return false;
}
const float* Trunk::hidden() const { return nullptr; }
bool Trunk::OutputRows(std::span<const std::int32_t> /*token_ids*/, std::vector<float>* /*rows*/,
                       std::string* error) const {
  SetError(error, "clef2::Trunk::OutputRows: not a loaded trunk");
  return false;
}

}  // namespace clef2
