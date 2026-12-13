// SPDX-License-Identifier: MIT
// The joint schema head on the GPU. Weights are uploaded once as F32. A request
// reads the device hidden matrix, uploads spans and lexical means, runs the whole
// head on the device (hipBLAS sgemm for the linears, the kernels of kernels.hip.cpp
// for everything else) and downloads only the logits. The CPU does packing only.
#include "head/head.hpp"

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "head/kernels.hpp"
#include "head/weights.hpp"

namespace clef2 {
namespace {

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
  }
}
void CheckBlas(hipblasStatus_t s, const char* what) {
  if (s != HIPBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(what) + ": hipBLAS status " + std::to_string(static_cast<int>(s)));
  }
}

// Owning device allocation.
class Buf {
 public:
  Buf() = default;
  explicit Buf(std::size_t bytes) {
    if (bytes == 0) bytes = 4;
    Check(hipMalloc(&ptr_, bytes), "hipMalloc");
  }
  Buf(Buf&& o) noexcept : ptr_(std::exchange(o.ptr_, nullptr)) {}
  Buf& operator=(Buf&& o) noexcept {
    if (this != &o) {
      Release();
      ptr_ = std::exchange(o.ptr_, nullptr);
    }
    return *this;
  }
  Buf(const Buf&) = delete;
  Buf& operator=(const Buf&) = delete;
  ~Buf() { Release(); }
  [[nodiscard]] float* f() const { return static_cast<float*>(ptr_); }
  [[nodiscard]] int* i() const { return static_cast<int*>(ptr_); }

 private:
  void Release() {
    if (ptr_ != nullptr) (void)hipFree(ptr_);
    ptr_ = nullptr;
  }
  void* ptr_{nullptr};
};

Buf Upload(const std::vector<float>& v) {
  Buf b(v.size() * sizeof(float));
  if (!v.empty()) Check(hipMemcpy(b.f(), v.data(), v.size() * sizeof(float), hipMemcpyHostToDevice), "upload");
  return b;
}
Buf UploadInts(const std::vector<int>& v) {
  Buf b(v.size() * sizeof(int));
  if (!v.empty()) Check(hipMemcpy(b.i(), v.data(), v.size() * sizeof(int), hipMemcpyHostToDevice), "upload");
  return b;
}

struct DNorm {
  Buf w, b;
};
struct DLinear {
  Buf w, b;
};
struct DAttention {
  Buf in_w, in_b, out_w, out_b;
};
struct DRouting {
  DNorm query_norm, memory_norm, feedforward_norm;
  DAttention attention;
  DLinear ff1, ff2;
};
struct DDecoder {
  DAttention self_attn, cross_attn;
  DLinear ff1, ff2;
  DNorm norm1, norm2, norm3;
};

DNorm Up(const head::Norm& n) { return {Upload(n.weight), Upload(n.bias)}; }
DLinear Up(const head::Linear& l) { return {Upload(l.weight), l.bias.empty() ? Buf() : Upload(l.bias)}; }
DAttention Up(const head::Attention& a) {
  return {Upload(a.in_weight), Upload(a.in_bias), Upload(a.out_weight), Upload(a.out_bias)};
}

// Scratch for one request: every allocation lives until the request ends.
class Scratch {
 public:
  float* Floats(std::size_t n) {
    bufs_.emplace_back(n * sizeof(float));
    return bufs_.back().f();
  }
  int* Ints(const std::vector<int>& v) {
    bufs_.push_back(UploadInts(v));
    return bufs_.back().i();
  }

 private:
  std::vector<Buf> bufs_;
};

class HipHead final : public Head {
 public:
  explicit HipHead(const head::Weights& w) : cfg_(w.config) {
    Check(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking), "stream");
    CheckBlas(hipblasCreate(&blas_), "hipblasCreate");
    CheckBlas(hipblasSetStream(blas_, stream_), "hipblasSetStream");
    hidden_norm_ = Up(w.hidden_norm);
    memory_ = Up(w.memory_projection);
    question_ = Up(w.question_projection);
    option_question_ = Up(w.option_question_projection);
    global_ = Up(w.global_projection);
    option_context_ = Up(w.option_context_projection);
    option_lexical_ = Up(w.option_lexical_projection);
    type_embedding_ = Upload(w.type_embedding);
    for (const auto& l : w.routing) {
      routing_.push_back({Up(l.query_norm), Up(l.memory_norm), Up(l.feedforward_norm),
                          Up(l.attention), Up(l.ff1), Up(l.ff2)});
    }
    summary_norm_ = Up(w.option_summary_norm);
    for (const auto& l : w.layers) {
      layers_.push_back({Up(l.self_attn), Up(l.cross_attn), Up(l.ff1), Up(l.ff2), Up(l.norm1),
                         Up(l.norm2), Up(l.norm3)});
    }
    field_norm_ = Up(w.field_norm);
    option_norm_ = Up(w.option_norm);
    scorer1_ = Up(w.scorer1);
    scorer2_ = Up(w.scorer2);
    constexpr double kLn100 = 4.605170185988092;
    prior_scale_ = static_cast<float>(std::exp(std::min<double>(w.prior_logit_scale, kLn100)));
    joint_scale_ = static_cast<float>(std::exp(std::min<double>(w.joint_logit_scale, kLn100)));
    gate_ = static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(w.residual_gate))));
    Check(hipStreamSynchronize(stream_), "weight upload");
  }
  ~HipHead() override {
    if (blas_ != nullptr) (void)hipblasDestroy(blas_);
    if (stream_ != nullptr) (void)hipStreamSynchronize(stream_);
    if (stream_ != nullptr) (void)hipStreamDestroy(stream_);
  }

  bool Run(const float* device_hidden, std::uint32_t tokens,
           std::span<const QuestionSpans> questions, std::span<const float> option_lexical_means,
           std::vector<std::vector<float>>* logits, std::string* error) override {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!head::ValidateRequest(cfg_, tokens, questions, option_lexical_means, error)) return false;
    try {
      Compute(device_hidden, tokens, questions, option_lexical_means, logits);
      return true;
    } catch (const std::exception& ex) {
      (void)hipStreamSynchronize(stream_);
      if (error != nullptr) *error = std::string("clef2 head: ") + ex.what();
      return false;
    }
  }

 private:
  // C[m][n] (+)= A[m][k] * W[n][k]^T, all row-major; beta 1 accumulates into C.
  void Gemm(const float* a, int m, int k, const float* w, int n, float* c, float beta) {
    const float alpha = 1.F;
    CheckBlas(hipblasSgemm(blas_, HIPBLAS_OP_T, HIPBLAS_OP_N, n, m, k, &alpha, w, k, a, k, &beta, c, n),
              "hipblasSgemm");
  }
  float* Project(Scratch& s, const float* a, int m, int k, const Buf& w, int n) {
    float* c = s.Floats(static_cast<std::size_t>(m) * n);
    Gemm(a, m, k, w.f(), n, c, 0.F);
    return c;
  }
  float* Norm(Scratch& s, const float* x, int rows, int dim, const DNorm& n) {
    float* y = s.Floats(static_cast<std::size_t>(rows) * dim);
    head::kernels::LayerNorm(stream_, x, n.w.f(), n.b.f(), y, rows, dim);
    return y;
  }
  // x += MHA(q_in, kv_in, kv_in): nn.MultiheadAttention with packed in_proj, batch 1, no masks.
  void AttendResidual(Scratch& s, const DAttention& a, float* x, const float* q_in, int nq,
                      const float* kv_in, int nk) {
    const int e = static_cast<int>(cfg_.width), heads = static_cast<int>(cfg_.heads);
    const std::size_t ee = static_cast<std::size_t>(e) * e;
    float* q = s.Floats(static_cast<std::size_t>(nq) * e);
    float* k = s.Floats(static_cast<std::size_t>(nk) * e);
    float* v = s.Floats(static_cast<std::size_t>(nk) * e);
    float* ctx = s.Floats(static_cast<std::size_t>(nq) * e);
    Gemm(q_in, nq, e, a.in_w.f(), e, q, 0.F);
    head::kernels::AddBias(stream_, q, a.in_b.f(), nq, e);
    Gemm(kv_in, nk, e, a.in_w.f() + ee, e, k, 0.F);
    head::kernels::AddBias(stream_, k, a.in_b.f() + e, nk, e);
    Gemm(kv_in, nk, e, a.in_w.f() + 2 * ee, e, v, 0.F);
    head::kernels::AddBias(stream_, v, a.in_b.f() + 2 * e, nk, e);
    head::kernels::Attention(stream_, q, k, v, ctx, nq, nk, heads);
    Gemm(ctx, nq, e, a.out_w.f(), e, x, 1.F);
    head::kernels::AddBias(stream_, x, a.out_b.f(), nq, e);
  }
  // x += Linear(GELU(Linear(x_norm)))
  void FeedForwardResidual(Scratch& s, const DLinear& l1, const DLinear& l2, float* x,
                           const float* x_norm, int rows) {
    const int w = static_cast<int>(cfg_.width), f = static_cast<int>(cfg_.feedforward);
    float* h = s.Floats(static_cast<std::size_t>(rows) * f);
    Gemm(x_norm, rows, w, l1.w.f(), f, h, 0.F);
    head::kernels::AddBiasGelu(stream_, h, l1.b.f(), rows, f);
    Gemm(h, rows, f, l2.w.f(), w, x, 1.F);
    head::kernels::AddBias(stream_, x, l2.b.f(), rows, w);
  }

  void Compute(const float* hidden, std::uint32_t tokens_u, std::span<const QuestionSpans> questions,
               std::span<const float> lexical, std::vector<std::vector<float>>* logits) {
    namespace K = head::kernels;
    const int H = static_cast<int>(cfg_.hidden_size), W = static_cast<int>(cfg_.width);
    const int T = static_cast<int>(tokens_u), nq = static_cast<int>(questions.size());
    Scratch s;

    // Packing: spans (questions first, then options in question order) and index tables.
    std::vector<int> spans, types, opt_question, opt_offset{0};
    for (const auto& q : questions) {
      spans.push_back(static_cast<int>(q.question.first));
      spans.push_back(static_cast<int>(q.question.second));
      types.push_back(q.type);
    }
    int max_options = 0;
    for (std::size_t qi = 0; qi < questions.size(); ++qi) {
      for (const auto& o : questions[qi].options) {
        spans.push_back(static_cast<int>(o.first));
        spans.push_back(static_cast<int>(o.second));
        opt_question.push_back(static_cast<int>(qi));
      }
      max_options = std::max(max_options, static_cast<int>(questions[qi].options.size()));
      opt_offset.push_back(static_cast<int>(opt_question.size()));
    }
    const int N = static_cast<int>(opt_question.size());
    const int* d_spans = s.Ints(spans);
    const int* d_types = s.Ints(types);
    const int* d_opt_question = s.Ints(opt_question);
    const int* d_opt_offset = s.Ints(opt_offset);
    float* d_lexical = s.Floats(lexical.size());
    Check(hipMemcpyAsync(d_lexical, lexical.data(), lexical.size() * sizeof(float),
                         hipMemcpyHostToDevice, stream_),
          "lexical upload");
    // The hidden matrix was written by the trunk, possibly on another stream: wait for it.
    Check(hipDeviceSynchronize(), "wait for hidden");

    const float* hn = Norm(s, hidden, T, H, hidden_norm_);
    const float* memory = Project(s, hn, T, H, memory_.w, W);
    const float* global = hn + static_cast<std::size_t>(T - 1) * H;
    float* means = s.Floats(static_cast<std::size_t>(nq + N) * H);
    K::SpanMeans(stream_, hn, H, d_spans, nq + N, means);
    const float* qvec = means;
    const float* ctx = means + static_cast<std::size_t>(nq) * H;

    // Option queries: context projection + lexical projection + question projection.
    float* routed = Project(s, ctx, N, H, option_context_.w, W);
    Gemm(d_lexical, N, H, option_lexical_.w.f(), W, routed, 1.F);
    const float* qp = Project(s, qvec, nq, H, option_question_.w, W);
    K::AddQuestionRows(stream_, routed, qp, d_opt_question, N, W);
    for (const auto& layer : routing_) {
      const float* qn = Norm(s, routed, N, W, layer.query_norm);
      const float* mn = Norm(s, memory, T, W, layer.memory_norm);
      AttendResidual(s, layer.attention, routed, qn, N, mn, T);
      const float* fn = Norm(s, routed, N, W, layer.feedforward_norm);
      FeedForwardResidual(s, layer.ff1, layer.ff2, routed, fn, N);
    }

    // Fields: question projection + option summary + global projection + type embedding.
    const float* base = Project(s, qvec, nq, H, question_.w, W);
    float* summaries = s.Floats(static_cast<std::size_t>(nq) * W);
    K::RoutingSummary(stream_, routed, base, d_opt_offset, summaries, nq, W, max_options);
    const float* summary_norm = Norm(s, summaries, nq, W, summary_norm_);
    const float* global_proj = Project(s, global, 1, H, global_.w, W);
    float* fields = s.Floats(static_cast<std::size_t>(nq) * W);
    K::CombineFields(stream_, base, summary_norm, global_proj, type_embedding_.f(), d_types, fields, nq, W);

    for (const auto& layer : layers_) {
      const float* n1 = Norm(s, fields, nq, W, layer.norm1);
      AttendResidual(s, layer.self_attn, fields, n1, nq, n1, nq);
      const float* n2 = Norm(s, fields, nq, W, layer.norm2);
      AttendResidual(s, layer.cross_attn, fields, n2, nq, memory, T);
      const float* n3 = Norm(s, fields, nq, W, layer.norm3);
      FeedForwardResidual(s, layer.ff1, layer.ff2, fields, n3, nq);
    }
    const float* final_fields = Norm(s, fields, nq, W, field_norm_);

    // Scoring.
    const float* options = Norm(s, routed, N, W, option_norm_);
    float* features = s.Floats(static_cast<std::size_t>(N) * 4 * W);
    K::Features(stream_, final_fields, options, d_opt_question, features, N, W);
    float* hid = s.Floats(static_cast<std::size_t>(N) * W);
    Gemm(features, N, 4 * W, scorer1_.w.f(), W, hid, 0.F);
    K::AddBiasGelu(stream_, hid, scorer1_.b.f(), N, W);
    float* anchors = s.Floats(static_cast<std::size_t>(nq) * H);
    K::Anchors(stream_, qvec, global, anchors, nq, H);
    float* d_logits = s.Floats(static_cast<std::size_t>(N));
    K::Score(stream_, d_lexical, anchors, final_fields, options, hid, scorer2_.w.f(), scorer2_.b.f(),
             d_opt_question, prior_scale_, joint_scale_, gate_, d_logits, N, H, W);

    std::vector<float> host(static_cast<std::size_t>(N));
    Check(hipMemcpyAsync(host.data(), d_logits, host.size() * sizeof(float), hipMemcpyDeviceToHost, stream_),
          "logits download");
    Check(hipStreamSynchronize(stream_), "head run");
    logits->assign(questions.size(), {});
    for (int o = 0; o < N; ++o) (*logits)[static_cast<std::size_t>(opt_question[o])].push_back(host[o]);
  }

  head::Config cfg_;
  hipStream_t stream_{nullptr};
  hipblasHandle_t blas_{nullptr};
  std::mutex mutex_;
  DNorm hidden_norm_, summary_norm_, field_norm_, option_norm_;
  DLinear memory_, question_, option_question_, global_, option_context_, option_lexical_, scorer1_, scorer2_;
  Buf type_embedding_;
  std::vector<DRouting> routing_;
  std::vector<DDecoder> layers_;
  float prior_scale_{1}, joint_scale_{1}, gate_{0.5F};
};

}  // namespace

std::unique_ptr<Head> Head::Load(const std::string& model_dir, std::string* error) {
  auto weights = head::LoadWeights(model_dir, error);
  if (!weights) return nullptr;
  try {
    return std::make_unique<HipHead>(*weights);
  } catch (const std::exception& ex) {
    if (error != nullptr) *error = std::string("clef2 head: ") + ex.what();
    return nullptr;
  }
}

bool Head::Run(const float*, std::uint32_t, std::span<const QuestionSpans>, std::span<const float>,
               std::vector<std::vector<float>>*, std::string* error) {
  if (error != nullptr) *error = "clef2::Head::Run: use the object returned by Head::Load";
  return false;
}

}  // namespace clef2
