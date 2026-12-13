// SPDX-License-Identifier: MIT
// Launchers for the small HIP kernels of the joint schema head (kernels.hip.cpp).
// All pointers are device pointers; all matrices are row-major F32.
#pragma once

#include <hip/hip_runtime.h>

namespace clef2::head::kernels {

// y[r] = LayerNorm(x[r]) * w + b, eps 1e-5, biased variance (torch.nn.LayerNorm).
void LayerNorm(hipStream_t s, const float* x, const float* w, const float* b, float* y, int rows,
               int dim);
// y[r][c] += b[c]
void AddBias(hipStream_t s, float* y, const float* b, int rows, int cols);
// y[r][c] = gelu_erf(y[r][c] + b[c])
void AddBiasGelu(hipStream_t s, float* y, const float* b, int rows, int cols);
// out[i] = mean of rows [spans[2i], spans[2i+1]) of x[.][dim]
void SpanMeans(hipStream_t s, const float* x, int dim, const int* spans, int n, float* out);
// acc[o][c] += per_question[opt_question[o]][c]
void AddQuestionRows(hipStream_t s, float* acc, const float* per_question, const int* opt_question,
                     int options, int width);
// out = softmax(q k^T / 8) v per head, heads of 64; q [nq][heads*64], k and v [nk][heads*64].
void Attention(hipStream_t s, const float* q, const float* k, const float* v, float* out, int nq,
               int nk, int heads);
// Per question: weights = softmax over its options of (option . field) / sqrt(width);
// summary = weights-weighted sum of its options. opt_offset has questions+1 entries.
void RoutingSummary(hipStream_t s, const float* options, const float* fields, const int* opt_offset,
                    float* summaries, int questions, int width, int max_options);
// fields[q] = base[q] + summary_norm[q] + global_proj + type_embedding[types[q]]
void CombineFields(hipStream_t s, const float* base, const float* summary_norm,
                   const float* global_proj, const float* type_embedding, const int* types,
                   float* fields, int questions, int width);
// features[o] = [field, option, field * option, |field - option|]
void Features(hipStream_t s, const float* fields, const float* options, const int* opt_question,
              float* features, int options_total, int width);
// anchors[q] = normalize(qvec[q] + global), eps 1e-12
void Anchors(hipStream_t s, const float* qvec, const float* global, float* anchors, int questions,
             int hidden);
// logit[o] = prior_scale * (normalize(lex[o]) . anchor) +
//            gate * (joint_scale * cosine(field, option) + residual), where
// residual = hid[o] . w2 + b2 (hid is already activated).
void Score(hipStream_t s, const float* lexical, const float* anchors, const float* fields,
           const float* options, const float* hid, const float* w2, const float* b2,
           const int* opt_question, float prior_scale, float joint_scale, float gate, float* logits,
           int options_total, int hidden, int width);

}  // namespace clef2::head::kernels
