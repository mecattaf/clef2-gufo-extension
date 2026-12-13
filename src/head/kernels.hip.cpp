// SPDX-License-Identifier: MIT
#include "head/kernels.hpp"

#include <hip/hip_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace clef2::head::kernels {
namespace {

constexpr int kThreads = 256;  // a power of two: the reductions below halve it
constexpr int kHeadDim = 64;

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    throw std::runtime_error(std::string("clef2 head: ") + what + ": " + hipGetErrorString(e));
  }
}

// Sum over a block of kThreads; every thread gets the total. `sh` holds kThreads floats.
__device__ float BlockSum(float v, float* sh) {
  const int t = threadIdx.x;
  sh[t] = v;
  __syncthreads();
  for (int s = kThreads / 2; s > 0; s >>= 1) {
    if (t < s) sh[t] += sh[t + s];
    __syncthreads();
  }
  const float r = sh[0];
  __syncthreads();
  return r;
}

__device__ float GeluErf(float x) { return 0.5F * x * (1.0F + erff(x * 0.70710678118654752F)); }

__global__ void LayerNormKernel(const float* x, const float* w, const float* b, float* y, int dim) {
  __shared__ float sh[kThreads];
  const float* row = x + static_cast<size_t>(blockIdx.x) * dim;
  float* out = y + static_cast<size_t>(blockIdx.x) * dim;
  float sum = 0.F;
  for (int i = threadIdx.x; i < dim; i += kThreads) sum += row[i];
  const float mean = BlockSum(sum, sh) / static_cast<float>(dim);
  float sq = 0.F;
  for (int i = threadIdx.x; i < dim; i += kThreads) {
    const float d = row[i] - mean;
    sq += d * d;
  }
  const float inv = rsqrtf(BlockSum(sq, sh) / static_cast<float>(dim) + 1e-5F);
  for (int i = threadIdx.x; i < dim; i += kThreads) out[i] = (row[i] - mean) * inv * w[i] + b[i];
}

__global__ void AddBiasKernel(float* y, const float* b, int cols, size_t total) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < total) y[i] += b[i % cols];
}

__global__ void AddBiasGeluKernel(float* y, const float* b, int cols, size_t total) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < total) y[i] = GeluErf(y[i] + b[i % cols]);
}

__global__ void SpanMeansKernel(const float* x, int dim, const int* spans, float* out) {
  const int start = spans[2 * blockIdx.x], end = spans[2 * blockIdx.x + 1];
  for (int c = threadIdx.x; c < dim; c += kThreads) {
    double acc = 0.0;
    for (int r = start; r < end; ++r) acc += x[static_cast<size_t>(r) * dim + c];
    out[static_cast<size_t>(blockIdx.x) * dim + c] = static_cast<float>(acc / (end - start));
  }
}

__global__ void AddQuestionRowsKernel(float* acc, const float* per_question, const int* opt_question,
                                      int width) {
  const float* src = per_question + static_cast<size_t>(opt_question[blockIdx.x]) * width;
  float* dst = acc + static_cast<size_t>(blockIdx.x) * width;
  for (int c = threadIdx.x; c < width; c += kThreads) dst[c] += src[c];
}

// One block of 64 threads per (query, head). Each thread runs an online softmax over its
// strided share of the keys; the 64 partial states are merged in shared memory.
__global__ void AttentionKernel(const float* q, const float* k, const float* v, float* out, int nk,
                                int heads) {
  __shared__ float sq[kHeadDim];
  __shared__ float sm[kHeadDim];
  __shared__ float sl[kHeadDim];
  __shared__ float sacc[kHeadDim][kHeadDim + 1];
  const int e = heads * kHeadDim;
  const int qi = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
  sq[t] = q[static_cast<size_t>(qi) * e + h * kHeadDim + t];
  __syncthreads();
  float m = -INFINITY, l = 0.F;
  float acc[kHeadDim];
  for (int d = 0; d < kHeadDim; ++d) acc[d] = 0.F;
  for (int j = t; j < nk; j += kHeadDim) {
    const float* kr = k + static_cast<size_t>(j) * e + h * kHeadDim;
    float s = 0.F;
    for (int d = 0; d < kHeadDim; ++d) s += sq[d] * kr[d];
    s *= 0.125F;  // 1 / sqrt(64)
    if (s > m) {
      const float c = expf(m - s);  // exp(-inf) = 0 on the first key
      l *= c;
      for (int d = 0; d < kHeadDim; ++d) acc[d] *= c;
      m = s;
    }
    const float p = expf(s - m);
    l += p;
    const float* vr = v + static_cast<size_t>(j) * e + h * kHeadDim;
    for (int d = 0; d < kHeadDim; ++d) acc[d] += p * vr[d];
  }
  sm[t] = m;
  sl[t] = l;
  for (int d = 0; d < kHeadDim; ++d) sacc[t][d] = acc[d];
  __syncthreads();
  float big = -INFINITY;
  for (int i = 0; i < kHeadDim; ++i) big = fmaxf(big, sm[i]);
  float denom = 0.F, num = 0.F;
  for (int i = 0; i < kHeadDim; ++i) {
    const float c = expf(sm[i] - big);  // 0 for threads that saw no key
    denom += c * sl[i];
    num += c * sacc[i][t];
  }
  out[static_cast<size_t>(qi) * e + h * kHeadDim + t] = num / denom;
}

__global__ void RoutingSummaryKernel(const float* options, const float* fields, const int* offset,
                                     float* summaries, int width) {
  extern __shared__ float shared[];  // kThreads reduction floats, then one score per option
  float* sh = shared;
  float* score = shared + kThreads;
  const int q = blockIdx.x;
  const int first = offset[q], n = offset[q + 1] - offset[q];
  const float* field = fields + static_cast<size_t>(q) * width;
  const float scale = rsqrtf(static_cast<float>(width));
  for (int k = 0; k < n; ++k) {
    const float* o = options + static_cast<size_t>(first + k) * width;
    float part = 0.F;
    for (int c = threadIdx.x; c < width; c += kThreads) part += o[c] * field[c];
    const float total = BlockSum(part, sh);
    if (threadIdx.x == 0) score[k] = total * scale;
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    float big = -INFINITY;
    for (int k = 0; k < n; ++k) big = fmaxf(big, score[k]);
    float sum = 0.F;
    for (int k = 0; k < n; ++k) {
      score[k] = expf(score[k] - big);
      sum += score[k];
    }
    for (int k = 0; k < n; ++k) score[k] /= sum;
  }
  __syncthreads();
  for (int c = threadIdx.x; c < width; c += kThreads) {
    float acc = 0.F;
    for (int k = 0; k < n; ++k) acc += score[k] * options[static_cast<size_t>(first + k) * width + c];
    summaries[static_cast<size_t>(q) * width + c] = acc;
  }
}

__global__ void CombineFieldsKernel(const float* base, const float* summary_norm,
                                    const float* global_proj, const float* type_embedding,
                                    const int* types, float* fields, int width) {
  const size_t row = static_cast<size_t>(blockIdx.x) * width;
  for (int c = threadIdx.x; c < width; c += kThreads) {
    fields[row + c] = base[row + c] + summary_norm[row + c] + global_proj[c] +
                      type_embedding[static_cast<size_t>(types[blockIdx.x]) * width + c];
  }
}

__global__ void FeaturesKernel(const float* fields, const float* options, const int* opt_question,
                               float* features, int width) {
  const float* f = fields + static_cast<size_t>(opt_question[blockIdx.x]) * width;
  const float* p = options + static_cast<size_t>(blockIdx.x) * width;
  float* out = features + static_cast<size_t>(blockIdx.x) * 4 * width;
  for (int c = threadIdx.x; c < width; c += kThreads) {
    out[c] = f[c];
    out[width + c] = p[c];
    out[2 * width + c] = f[c] * p[c];
    out[3 * width + c] = fabsf(f[c] - p[c]);
  }
}

__global__ void AnchorsKernel(const float* qvec, const float* global, float* anchors, int hidden) {
  __shared__ float sh[kThreads];
  const float* qrow = qvec + static_cast<size_t>(blockIdx.x) * hidden;
  float* out = anchors + static_cast<size_t>(blockIdx.x) * hidden;
  float sq = 0.F;
  for (int c = threadIdx.x; c < hidden; c += kThreads) {
    const float v = qrow[c] + global[c];
    sq += v * v;
  }
  const float inv = 1.F / fmaxf(sqrtf(BlockSum(sq, sh)), 1e-12F);
  for (int c = threadIdx.x; c < hidden; c += kThreads) out[c] = (qrow[c] + global[c]) * inv;
}

__global__ void ScoreKernel(const float* lexical, const float* anchors, const float* fields,
                            const float* options, const float* hid, const float* w2,
                            const float* b2, const int* opt_question, float prior_scale,
                            float joint_scale, float gate, float* logits, int hidden, int width) {
  __shared__ float sh[kThreads];
  const int o = blockIdx.x;
  const int q = opt_question[o];
  const float* lex = lexical + static_cast<size_t>(o) * hidden;
  const float* anchor = anchors + static_cast<size_t>(q) * hidden;
  float lex_sq = 0.F, lex_dot = 0.F;
  for (int c = threadIdx.x; c < hidden; c += kThreads) {
    lex_sq += lex[c] * lex[c];
    lex_dot += lex[c] * anchor[c];
  }
  const float lex_norm = fmaxf(sqrtf(BlockSum(lex_sq, sh)), 1e-12F);
  const float prior = prior_scale * (BlockSum(lex_dot, sh) / lex_norm);
  const float* f = fields + static_cast<size_t>(q) * width;
  const float* p = options + static_cast<size_t>(o) * width;
  const float* hrow = hid + static_cast<size_t>(o) * width;
  float ff = 0.F, pp = 0.F, fp = 0.F, rd = 0.F;
  for (int c = threadIdx.x; c < width; c += kThreads) {
    ff += f[c] * f[c];
    pp += p[c] * p[c];
    fp += f[c] * p[c];
    rd += hrow[c] * w2[c];
  }
  const float f_norm = fmaxf(sqrtf(BlockSum(ff, sh)), 1e-8F);
  const float p_norm = fmaxf(sqrtf(BlockSum(pp, sh)), 1e-8F);
  const float cosine = BlockSum(fp, sh) / (f_norm * p_norm);
  const float residual = BlockSum(rd, sh) + b2[0];
  if (threadIdx.x == 0) logits[o] = prior + gate * (joint_scale * cosine + residual);
}

}  // namespace

void LayerNorm(hipStream_t s, const float* x, const float* w, const float* b, float* y, int rows,
               int dim) {
  LayerNormKernel<<<rows, kThreads, 0, s>>>(x, w, b, y, dim);
  Check(hipGetLastError(), "layer norm launch");
}
void AddBias(hipStream_t s, float* y, const float* b, int rows, int cols) {
  const size_t total = static_cast<size_t>(rows) * cols;
  AddBiasKernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, s>>>(y, b, cols, total);
  Check(hipGetLastError(), "bias launch");
}
void AddBiasGelu(hipStream_t s, float* y, const float* b, int rows, int cols) {
  const size_t total = static_cast<size_t>(rows) * cols;
  AddBiasGeluKernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, s>>>(y, b, cols, total);
  Check(hipGetLastError(), "bias+gelu launch");
}
void SpanMeans(hipStream_t s, const float* x, int dim, const int* spans, int n, float* out) {
  SpanMeansKernel<<<n, kThreads, 0, s>>>(x, dim, spans, out);
  Check(hipGetLastError(), "span means launch");
}
void AddQuestionRows(hipStream_t s, float* acc, const float* per_question, const int* opt_question,
                     int options, int width) {
  AddQuestionRowsKernel<<<options, kThreads, 0, s>>>(acc, per_question, opt_question, width);
  Check(hipGetLastError(), "question rows launch");
}
void Attention(hipStream_t s, const float* q, const float* k, const float* v, float* out, int nq,
               int nk, int heads) {
  AttentionKernel<<<dim3(nq, heads), kHeadDim, 0, s>>>(q, k, v, out, nk, heads);
  Check(hipGetLastError(), "attention launch");
}
void RoutingSummary(hipStream_t s, const float* options, const float* fields, const int* opt_offset,
                    float* summaries, int questions, int width, int max_options) {
  const size_t shared = (static_cast<size_t>(kThreads) + static_cast<size_t>(max_options)) * sizeof(float);
  RoutingSummaryKernel<<<questions, kThreads, shared, s>>>(options, fields, opt_offset, summaries,
                                                           width);
  Check(hipGetLastError(), "routing summary launch");
}
void CombineFields(hipStream_t s, const float* base, const float* summary_norm,
                   const float* global_proj, const float* type_embedding, const int* types,
                   float* fields, int questions, int width) {
  CombineFieldsKernel<<<questions, kThreads, 0, s>>>(base, summary_norm, global_proj,
                                                     type_embedding, types, fields, width);
  Check(hipGetLastError(), "combine fields launch");
}
void Features(hipStream_t s, const float* fields, const float* options, const int* opt_question,
              float* features, int options_total, int width) {
  FeaturesKernel<<<options_total, kThreads, 0, s>>>(fields, options, opt_question, features, width);
  Check(hipGetLastError(), "features launch");
}
void Anchors(hipStream_t s, const float* qvec, const float* global, float* anchors, int questions,
             int hidden) {
  AnchorsKernel<<<questions, kThreads, 0, s>>>(qvec, global, anchors, hidden);
  Check(hipGetLastError(), "anchors launch");
}
void Score(hipStream_t s, const float* lexical, const float* anchors, const float* fields,
           const float* options, const float* hid, const float* w2, const float* b2,
           const int* opt_question, float prior_scale, float joint_scale, float gate, float* logits,
           int options_total, int hidden, int width) {
  ScoreKernel<<<options_total, kThreads, 0, s>>>(lexical, anchors, fields, options, hid, w2, b2,
                                                 opt_question, prior_scale, joint_scale, gate,
                                                 logits, hidden, width);
  Check(hipGetLastError(), "score launch");
}

}  // namespace clef2::head::kernels
