// SPDX-License-Identifier: MIT
// Joint schema head weights: joint_head.safetensors widened to F32 and checked
// against joint_head_config.json. Plain host vectors; the HIP head uploads them
// once, the CPU twin (tests only) computes from them directly.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "head/head.hpp"

namespace clef2::head {

struct Config {
  std::size_t hidden_size{0};
  std::size_t width{0};
  std::size_t routing_layers{0};
  std::size_t layers{0};
  std::size_t heads{0};
  std::size_t feedforward{0};
};

struct Norm {
  std::vector<float> weight, bias;  // [dim]
};
struct Linear {
  std::vector<float> weight;  // [out][in]
  std::vector<float> bias;    // [out]; empty for the bias-free projections
};
// nn.MultiheadAttention: packed in_proj [3 width][width] (q, k, v rows) and out_proj.
struct Attention {
  std::vector<float> in_weight, in_bias, out_weight, out_bias;
};
struct RoutingLayer {
  Norm query_norm, memory_norm, feedforward_norm;
  Attention attention;
  Linear ff1, ff2;
};
struct DecoderLayer {
  Attention self_attn, cross_attn;
  Linear ff1, ff2;
  Norm norm1, norm2, norm3;
};

struct Weights {
  Config config;
  Norm hidden_norm;
  Linear memory_projection, question_projection, option_question_projection, global_projection,
      option_context_projection, option_lexical_projection;  // [width][hidden], no bias
  std::vector<float> type_embedding;                           // [3][width]
  std::vector<RoutingLayer> routing;
  Norm option_summary_norm;
  std::vector<DecoderLayer> layers;
  Norm field_norm, option_norm;
  Linear scorer1, scorer2;  // residual_scorer.0 [width][4 width], residual_scorer.3 [1][width]
  float prior_logit_scale{0}, joint_logit_scale{0}, residual_gate{0};
};

// Reads model_dir/joint_head_config.json and joint_head.safetensors. Every tensor
// name, dtype and shape is checked against the config; a missing, unexpected or
// misshapen tensor is an error. Returns null and sets *error on failure.
std::unique_ptr<Weights> LoadWeights(const std::string& model_dir, std::string* error);

// Checks one request against the head's input contract: tokens > 0, at least one
// question, every span non-empty and inside [0, tokens), every question type 0..2,
// at least one option per question, and exactly one lexical row of `hidden_size`
// floats per option. Returns false and sets *error otherwise.
bool ValidateRequest(const Config& config, std::uint32_t tokens,
                     std::span<const QuestionSpans> questions,
                     std::span<const float> option_lexical_means, std::string* error);

}  // namespace clef2::head
