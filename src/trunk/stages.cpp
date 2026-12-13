// SPDX-License-Identifier: MIT
// Owner: clef2-trunk. See stages.hpp and docs/TRUNK-DESIGN.md.
//
// Rules from the engine's stages.hpp this follows: queue on ctx.stream and
// never synchronize; take device memory only from ScratchBytes(); give the
// same launches for a pass shape (decode passes are recorded as HIP graphs
// and replayed): the copy source (the executor's scratch row) and target
// (our scratch row) are fixed for a pass shape.
#include "trunk/stages.hpp"

#include <hip/hip_runtime.h>

#include "trunk/weight_source.hpp"

namespace clef2::trunk {

namespace fx = ::gufo::ext::qwen::qwen4exp;

std::size_t CaptureStages::ScratchBytes(const fx::Limits& limits) const {
  // One hidden row, rounded to 256 bytes.
  const std::size_t bytes = std::size_t{limits.output.cols()} * sizeof(float);
  return (bytes + 255) / 256 * 256;
}

bool CaptureStages::Attach(const fx::Attachment& attachment, std::string* error) {
  if (attachment.limits.output.format_state() != HeadCaptureState()) {
    if (error != nullptr) {
      *error = "clef2: the output head does not carry the capture state";
    }
    return false;
  }
  if (attachment.scratch == nullptr ||
      attachment.scratch_bytes < std::size_t{attachment.limits.output.cols()} * sizeof(float)) {
    if (error != nullptr) {
      *error = "clef2: no scratch for the hidden-state row";
    }
    return false;
  }
  row_ = static_cast<float*>(attachment.scratch);
  width_ = attachment.limits.output.cols();
  captures_ = 0;
  return hipMemset(row_, 0, std::size_t{width_} * sizeof(float)) == hipSuccess;
}

bool CaptureStages::Linear(const fx::StageContext& ctx, const fx::Tensor& w,
                           const fx::LinearInput& in, float* out) {
  if (w.format_state() != HeadCaptureState()) {
    // The weight source encodes no other tensor.
    if (ctx.error != nullptr) {
      *ctx.error = "clef2: unexpected encoded projection";
    }
    return false;
  }
  if (in.x == nullptr || in.rows == 0 || in.slots != 1 || in.ids != nullptr ||
      w.cols() != width_) {
    if (ctx.error != nullptr) {
      *ctx.error = "clef2: unexpected output head input";
    }
    return false;
  }
  const float* last = in.x + std::size_t{in.rows - 1} * w.cols();
  if (hipMemcpyAsync(row_, last, std::size_t{width_} * sizeof(float), hipMemcpyDeviceToDevice,
                     ctx.stream) != hipSuccess ||
      hipMemsetAsync(out, 0, std::size_t{in.rows} * w.rows() * sizeof(float), ctx.stream) !=
          hipSuccess) {
    if (ctx.error != nullptr) {
      *ctx.error = "clef2: hidden-state capture copy failed";
    }
    return false;
  }
  ++captures_;
  return true;
}

}  // namespace clef2::trunk
