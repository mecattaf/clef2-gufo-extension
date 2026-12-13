// SPDX-License-Identifier: MIT
#include "head/math_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <thread>

namespace clef2::head {
namespace {

using Vec = std::vector<float>;
constexpr float kLnEps = 1e-5F;
constexpr double kLn100 = 4.605170185988092;  // std::log(100.0)

void ParallelRows(std::size_t rows, const std::function<void(std::size_t, std::size_t)>& body) {
  const std::size_t threads = std::min<std::size_t>(
      std::max<std::size_t>(1, std::thread::hardware_concurrency()), std::min<std::size_t>(rows, 16));
  if (threads <= 1) {
    body(0, rows);
    return;
  }
  std::vector<std::thread> pool;
  const std::size_t chunk = (rows + threads - 1) / threads;
  for (std::size_t t = 0; t < threads; ++t) {
    const std::size_t a = t * chunk, b = std::min(rows, a + chunk);
    if (a < b) pool.emplace_back(body, a, b);
  }
  for (auto& th : pool) th.join();
}

Vec LayerNorm(const float* x, std::size_t rows, std::size_t dim, const Norm& n) {
  Vec y(rows * dim);
  ParallelRows(rows, [&](std::size_t a, std::size_t b) {
    for (std::size_t r = a; r < b; ++r) {
      const float* row = x + r * dim;
      double mean = 0;
      for (std::size_t i = 0; i < dim; ++i) mean += row[i];
      mean /= static_cast<double>(dim);
      double var = 0;
      for (std::size_t i = 0; i < dim; ++i) {
        const double d = row[i] - mean;
        var += d * d;
      }
      var /= static_cast<double>(dim);
      const double inv = 1.0 / std::sqrt(var + kLnEps);
      for (std::size_t i = 0; i < dim; ++i) {
        y[r * dim + i] = static_cast<float>((row[i] - mean) * inv * n.weight[i] + n.bias[i]);
      }
    }
  });
  return y;
}

// y[rows][out] = x[rows][in] * W[out][in]^T + b
Vec Affine(const float* x, std::size_t rows, std::size_t in, const float* w, const float* b,
           std::size_t out) {
  Vec y(rows * out);
  ParallelRows(rows, [&](std::size_t a, std::size_t e) {
    for (std::size_t r = a; r < e; ++r) {
      const float* xr = x + r * in;
      for (std::size_t o = 0; o < out; ++o) {
        const float* wr = w + o * in;
        double acc = b != nullptr ? b[o] : 0.0;
        for (std::size_t i = 0; i < in; ++i) acc += static_cast<double>(xr[i]) * wr[i];
        y[r * out + o] = static_cast<float>(acc);
      }
    }
  });
  return y;
}
Vec AffineOf(const float* x, std::size_t rows, const std::vector<float>& w,
             const std::vector<float>& b, std::size_t in, std::size_t out) {
  return Affine(x, rows, in, w.data(), b.empty() ? nullptr : b.data(), out);
}

float Gelu(float x) {
  return static_cast<float>(0.5 * x * (1.0 + std::erf(x * 0.7071067811865476)));
}

void AddInPlace(Vec* a, const Vec& b) {
  for (std::size_t i = 0; i < a->size(); ++i) (*a)[i] += b[i];
}

// nn.MultiheadAttention (batch 1, no masks) for E = heads * 64.
Vec Mha(const Attention& a, const float* q_in, std::size_t nq, const float* kv_in, std::size_t nk,
        std::size_t e, std::size_t heads) {
  const std::size_t hd = e / heads;
  const Vec q = Affine(q_in, nq, e, a.in_weight.data(), a.in_bias.data(), e);
  const Vec k = Affine(kv_in, nk, e, a.in_weight.data() + e * e, a.in_bias.data() + e, e);
  const Vec v = Affine(kv_in, nk, e, a.in_weight.data() + 2 * e * e, a.in_bias.data() + 2 * e, e);
  const double scale = 1.0 / std::sqrt(static_cast<double>(hd));
  Vec ctx(nq * e);
  ParallelRows(nq, [&](std::size_t lo, std::size_t hi) {
    std::vector<double> s(nk);
    for (std::size_t i = lo; i < hi; ++i) {
      for (std::size_t h = 0; h < heads; ++h) {
        double best = -INFINITY;
        for (std::size_t j = 0; j < nk; ++j) {
          double d = 0;
          for (std::size_t c = 0; c < hd; ++c) d += static_cast<double>(q[i * e + h * hd + c]) * k[j * e + h * hd + c];
          s[j] = d * scale;
          best = std::max(best, s[j]);
        }
        double sum = 0;
        for (std::size_t j = 0; j < nk; ++j) {
          s[j] = std::exp(s[j] - best);
          sum += s[j];
        }
        for (std::size_t c = 0; c < hd; ++c) {
          double acc = 0;
          for (std::size_t j = 0; j < nk; ++j) acc += s[j] * v[j * e + h * hd + c];
          ctx[i * e + h * hd + c] = static_cast<float>(acc / sum);
        }
      }
    }
  });
  return Affine(ctx.data(), nq, e, a.out_weight.data(), a.out_bias.data(), e);
}

// Linear, exact GELU, Linear.
Vec FeedForward(const float* x, std::size_t rows, const Linear& l1, const Linear& l2,
                std::size_t width, std::size_t inner) {
  Vec h = AffineOf(x, rows, l1.weight, l1.bias, width, inner);
  for (float& v : h) v = Gelu(v);
  return AffineOf(h.data(), rows, l2.weight, l2.bias, inner, width);
}

// Arithmetic mean of rows [start, end) of x[.][dim].
void SpanMean(const float* x, std::size_t dim, std::uint32_t start, std::uint32_t end, float* out) {
  for (std::size_t c = 0; c < dim; ++c) {
    double acc = 0;
    for (std::uint32_t r = start; r < end; ++r) acc += x[static_cast<std::size_t>(r) * dim + c];
    out[c] = static_cast<float>(acc / static_cast<double>(end - start));
  }
}

double Dot(const float* a, const float* b, std::size_t n) {
  double d = 0;
  for (std::size_t i = 0; i < n; ++i) d += static_cast<double>(a[i]) * b[i];
  return d;
}

}  // namespace

std::unique_ptr<CpuHead> CpuHead::Load(const std::string& model_dir, std::string* error) {
  auto w = LoadWeights(model_dir, error);
  if (!w) return nullptr;
  return std::make_unique<CpuHead>(std::move(w));
}

bool CpuHead::Run(const float* hidden, std::uint32_t tokens,
                  std::span<const QuestionSpans> questions,
                  std::span<const float> option_lexical_means,
                  std::vector<std::vector<float>>* logits, std::string* error) const {
  const Weights& w = *weights_;
  const std::size_t H = w.config.hidden_size, W = w.config.width, F = w.config.feedforward,
                    heads = w.config.heads;
  if (!ValidateRequest(w.config, tokens, questions, option_lexical_means, error)) return false;
  const std::size_t nq = questions.size();
  std::size_t total = 0;
  for (const auto& q : questions) total += q.options.size();

  const Vec hn = LayerNorm(hidden, tokens, H, w.hidden_norm);
  const Vec memory = AffineOf(hn.data(), tokens, w.memory_projection.weight, {}, H, W);
  const float* global = hn.data() + static_cast<std::size_t>(tokens - 1) * H;

  Vec qvec(nq * H), ctx(total * H);
  {
    std::size_t o = 0;
    for (std::size_t qi = 0; qi < nq; ++qi) {
      SpanMean(hn.data(), H, questions[qi].question.first, questions[qi].question.second, &qvec[qi * H]);
      for (const auto& s : questions[qi].options) {
        SpanMean(hn.data(), H, s.first, s.second, &ctx[o * H]);
        ++o;
      }
    }
  }

  // Option queries: context + lexical + question projections.
  Vec routed = AffineOf(ctx.data(), total, w.option_context_projection.weight, {}, H, W);
  {
    const Vec lex = AffineOf(option_lexical_means.data(), total, w.option_lexical_projection.weight, {}, H, W);
    const Vec qp = AffineOf(qvec.data(), nq, w.option_question_projection.weight, {}, H, W);
    std::size_t o = 0;
    for (std::size_t qi = 0; qi < nq; ++qi) {
      for (std::size_t k = 0; k < questions[qi].options.size(); ++k, ++o) {
        for (std::size_t c = 0; c < W; ++c) {
          routed[o * W + c] = routed[o * W + c] + lex[o * W + c] + qp[qi * W + c];
        }
      }
    }
  }
  for (const auto& layer : w.routing) {
    const Vec qn = LayerNorm(routed.data(), total, W, layer.query_norm);
    const Vec mn = LayerNorm(memory.data(), tokens, W, layer.memory_norm);
    AddInPlace(&routed, Mha(layer.attention, qn.data(), total, mn.data(), tokens, W, heads));
    const Vec fn = LayerNorm(routed.data(), total, W, layer.feedforward_norm);
    AddInPlace(&routed, FeedForward(fn.data(), total, layer.ff1, layer.ff2, W, F));
  }

  // Per question: routing weights over its options, then the option summary.
  const Vec base = AffineOf(qvec.data(), nq, w.question_projection.weight, {}, H, W);
  Vec summaries(nq * W);
  {
    std::size_t o = 0;
    for (std::size_t qi = 0; qi < nq; ++qi) {
      const std::size_t n = questions[qi].options.size();
      std::vector<double> s(n);
      double best = -INFINITY;
      for (std::size_t k = 0; k < n; ++k) {
        s[k] = Dot(&routed[(o + k) * W], &base[qi * W], W) / std::sqrt(static_cast<double>(W));
        best = std::max(best, s[k]);
      }
      double sum = 0;
      for (double& v : s) {
        v = std::exp(v - best);
        sum += v;
      }
      for (std::size_t c = 0; c < W; ++c) {
        double acc = 0;
        for (std::size_t k = 0; k < n; ++k) acc += s[k] / sum * routed[(o + k) * W + c];
        summaries[qi * W + c] = static_cast<float>(acc);
      }
      o += n;
    }
  }
  const Vec summary_norm = LayerNorm(summaries.data(), nq, W, w.option_summary_norm);
  const Vec global_proj = AffineOf(global, 1, w.global_projection.weight, {}, H, W);
  Vec fields(nq * W);
  for (std::size_t qi = 0; qi < nq; ++qi) {
    for (std::size_t c = 0; c < W; ++c) {
      fields[qi * W + c] = base[qi * W + c] + summary_norm[qi * W + c] + global_proj[c] +
                           w.type_embedding[static_cast<std::size_t>(questions[qi].type) * W + c];
    }
  }

  // Four pre-norm decoder layers over the questions of the record.
  for (const auto& layer : w.layers) {
    const Vec n1 = LayerNorm(fields.data(), nq, W, layer.norm1);
    AddInPlace(&fields, Mha(layer.self_attn, n1.data(), nq, n1.data(), nq, W, heads));
    const Vec n2 = LayerNorm(fields.data(), nq, W, layer.norm2);
    AddInPlace(&fields, Mha(layer.cross_attn, n2.data(), nq, memory.data(), tokens, W, heads));
    const Vec n3 = LayerNorm(fields.data(), nq, W, layer.norm3);
    AddInPlace(&fields, FeedForward(n3.data(), nq, layer.ff1, layer.ff2, W, F));
  }
  fields = LayerNorm(fields.data(), nq, W, w.field_norm);

  // Scoring.
  const double prior_scale = std::exp(std::min<double>(w.prior_logit_scale, kLn100));
  const double joint_scale = std::exp(std::min<double>(w.joint_logit_scale, kLn100));
  const double gate = 1.0 / (1.0 + std::exp(-static_cast<double>(w.residual_gate)));
  const Vec options = LayerNorm(routed.data(), total, W, w.option_norm);
  Vec features(total * 4 * W);
  {
    std::size_t o = 0;
    for (std::size_t qi = 0; qi < nq; ++qi) {
      for (std::size_t k = 0; k < questions[qi].options.size(); ++k, ++o) {
        const float* f = &fields[qi * W];
        const float* p = &options[o * W];
        float* out = &features[o * 4 * W];
        for (std::size_t c = 0; c < W; ++c) {
          out[c] = f[c];
          out[W + c] = p[c];
          out[2 * W + c] = f[c] * p[c];
          out[3 * W + c] = std::fabs(f[c] - p[c]);
        }
      }
    }
  }
  Vec hid = AffineOf(features.data(), total, w.scorer1.weight, w.scorer1.bias, 4 * W, W);
  for (float& v : hid) v = Gelu(v);
  const Vec residual = AffineOf(hid.data(), total, w.scorer2.weight, w.scorer2.bias, W, 1);

  logits->assign(nq, {});
  std::size_t o = 0;
  for (std::size_t qi = 0; qi < nq; ++qi) {
    Vec anchor(H);
    double norm = 0;
    for (std::size_t c = 0; c < H; ++c) {
      anchor[c] = qvec[qi * H + c] + global[c];
      norm += static_cast<double>(anchor[c]) * anchor[c];
    }
    const double inv = 1.0 / std::max(std::sqrt(norm), 1e-12);
    for (float& v : anchor) v = static_cast<float>(v * inv);
    for (std::size_t k = 0; k < questions[qi].options.size(); ++k, ++o) {
      const float* lex = &option_lexical_means[o * H];
      const double lex_norm = std::max(std::sqrt(Dot(lex, lex, H)), 1e-12);
      const double prior = prior_scale * Dot(lex, anchor.data(), H) / lex_norm;
      const float* f = &fields[qi * W];
      const float* p = &options[o * W];
      const double cosine = Dot(f, p, W) / (std::max(std::sqrt(Dot(f, f, W)), 1e-8) *
                                            std::max(std::sqrt(Dot(p, p, W)), 1e-8));
      const double joint = joint_scale * cosine + residual[o];
      (*logits)[qi].push_back(static_cast<float>(prior + gate * joint));
    }
  }
  return true;
}

}  // namespace clef2::head
