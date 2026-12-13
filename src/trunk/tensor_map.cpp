// SPDX-License-Identifier: MIT
// Owner: clef2-trunk. See tensor_map.hpp. The transforms follow the reading of
// a Hugging Face Flash-Next checkpoint in gufo-org/qwen38-flash-next-exl3-
// gufo-extension 0.1.3 (flash_next/bind.cpp, MIT), which converts the same
// layouts for the same engine; docs/TRUNK-DESIGN.md has the full table.
#include "trunk/tensor_map.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace clef2::trunk {
namespace {

[[noreturn]] void Fail(const std::string& message) {
  throw std::runtime_error("clef2 trunk config: " + message);
}

const gufo::json::Value& Need(const gufo::json::Value& object, const char* key) {
  const gufo::json::Value* v = object.find(key);
  if (v == nullptr) {
    Fail(std::string("config.json has no ") + key);
  }
  return *v;
}

std::uint32_t U32(const gufo::json::Value& object, const char* key) {
  const gufo::json::Value& v = Need(object, key);
  if (!v.is_number() || !std::isfinite(v.as_double()) || v.as_double() < 0 ||
      v.as_double() > 4294967295.0 || std::floor(v.as_double()) != v.as_double()) {
    Fail(std::string("config.json ") + key + " is not an unsigned integer");
  }
  return static_cast<std::uint32_t>(v.as_double());
}

double F64(const gufo::json::Value& object, const char* key) {
  const gufo::json::Value& v = Need(object, key);
  if (!v.is_number() || !std::isfinite(v.as_double())) {
    Fail(std::string("config.json ") + key + " is not a number");
  }
  return v.as_double();
}

std::vector<std::uint64_t> Shape(std::initializer_list<std::uint64_t> dims) { return dims; }

}  // namespace

TextConfig TextConfig::FromJson(const gufo::json::Value& root) {
  const gufo::json::Value* text = root.find("text_config");
  const gufo::json::Value& t = text != nullptr ? *text : root;
  TextConfig c;
  c.num_layers = U32(t, "num_hidden_layers");
  c.hidden = U32(t, "hidden_size");
  c.vocab = U32(t, "vocab_size");
  c.max_position = U32(t, "max_position_embeddings");
  c.rms_eps = F64(t, "rms_norm_eps");
  c.hc_count = U32(t, "hc_count");
  c.hc_low_rank = U32(t, "hc_lowrank");
  c.full_attention_interval = U32(t, "full_attention_interval");
  c.heads = U32(t, "num_attention_heads");
  c.kv_heads = U32(t, "num_key_value_heads");
  c.head_dim = U32(t, "head_dim");
  const gufo::json::Value& rope = Need(t, "rope_parameters");
  c.partial_rotary = rope.find("partial_rotary_factor") != nullptr
                         ? F64(rope, "partial_rotary_factor")
                         : F64(t, "partial_rotary_factor");
  c.rope_theta = F64(rope, "rope_theta");
  const gufo::json::Value& sections = Need(rope, "mrope_section");
  if (!sections.is_array() || sections.size() != 3) {
    Fail("rope_parameters.mrope_section must list three axes");
  }
  for (std::size_t i = 0; i < 3; ++i) {
    c.mrope_section[i] = static_cast<std::uint32_t>(sections.items()[i].as_size());
  }
  c.indexer_heads = U32(t, "indexer_n_heads");
  c.indexer_head_dim = U32(t, "indexer_head_dim");
  c.indexer_budget = U32(t, "indexer_budget");
  c.indexer_compress_ratio = U32(t, "indexer_compress_ratio");
  if (U32(t, "indexer_kv_heads") != 1) {
    Fail("indexer_kv_heads must be 1");
  }
  c.conv_kernel = U32(t, "linear_conv_kernel_dim");
  c.linear_key_head_dim = U32(t, "linear_key_head_dim");
  c.linear_value_head_dim = U32(t, "linear_value_head_dim");
  c.linear_k_heads = U32(t, "linear_num_key_heads");
  c.linear_v_heads = U32(t, "linear_num_value_heads");
  c.experts = U32(t, "num_experts");
  c.experts_used = U32(t, "num_experts_per_tok");
  c.expert_ff = U32(t, "moe_intermediate_size");
  c.shared_ff = U32(t, "shared_expert_intermediate_size");
  const gufo::json::Value& ple = Need(t, "ple_layer_ids");
  if (!ple.is_array()) {
    Fail("ple_layer_ids must be a list");
  }
  // ple_layer_ids counts layers from 1: the release stores the module of
  // ple_layer_ids [2] under layers.1.ple (model.safetensors.index.json), and
  // the engine's Config::ple_layer is the 0-based layer holding the module
  // (the exl3 Flash-Next binder finds it by its tensors the same way).
  for (const auto& id : ple.items()) {
    const std::size_t one_based = id.as_size();
    if (one_based == 0 || one_based > c.num_layers) {
      Fail("ple_layer_ids entry out of range");
    }
    c.ple_layers.push_back(static_cast<std::uint32_t>(one_based - 1));
  }
  c.ngram_size = U32(t, "ngram_size");
  c.heads_per_ngram = U32(t, "heads_per_ngram");
  c.ple_conv_kernel = U32(t, "ple_conv_kernel_size");
  c.ple_embed_dim = U32(t, "ple_embed_dim");
  c.split_ngram_parts = U32(t, "split_ngram_parts");
  c.eos_token = U32(t, "eos_token_id");
  const gufo::json::Value* tie = t.find("tie_word_embeddings");
  c.tie_word_embeddings = tie != nullptr && tie->as_bool(false);
  const gufo::json::Value& types = Need(t, "layer_types");
  if (!types.is_array() || types.size() != c.num_layers) {
    Fail("layer_types must describe every layer");
  }
  for (const auto& type : types.items()) {
    if (type.str() == "linear_attention") {
      c.linear.push_back(true);
    } else if (type.str() == "full_attention") {
      c.linear.push_back(false);
    } else {
      Fail("unknown layer type " + type.str());
    }
  }
  return c;
}

bool TextConfig::IsPleLayer(std::uint32_t layer) const noexcept {
  return std::find(ple_layers.begin(), ple_layers.end(), layer) != ple_layers.end();
}

std::string_view RoleName(Role role) noexcept {
  switch (role) {
    case Role::kBound:
      return "bound";
    case Role::kNgramPart:
      return "ngram-part";
    case Role::kNgramMeta:
      return "ngram-meta";
    case Role::kSkipped:
      return "skipped";
  }
  return "?";
}

std::string Names::Embed() { return std::string(kTrunk) + "embed_tokens.weight"; }
std::string Names::Head() { return "lm_head.weight"; }
std::string Names::HeadMixer(std::string_view leaf) {
  return std::string(kTrunk) + "hyper_connection_mixer." + std::string(leaf);
}
std::string Names::Layer(std::uint32_t layer, std::string_view leaf) {
  return std::string(kTrunk) + "layers." + std::to_string(layer) + "." + std::string(leaf);
}
std::string Names::NgramPart(std::uint32_t layer, std::uint32_t part) {
  return Layer(layer, "ple.ple_embedding.ngram_embedding.shard_" + std::to_string(part) +
                          ".weight");
}

TensorMap TensorMap::Build(const TextConfig& c) {
  if (c.hidden == 0 || c.num_layers == 0 || c.hc_count == 0 || c.linear.size() != c.num_layers) {
    Fail("incomplete configuration");
  }
  if (c.linear_key_head_dim != c.linear_value_head_dim) {
    Fail("gated DeltaNet key and value head widths differ");
  }
  if (c.linear_k_heads == 0 || c.linear_v_heads % c.linear_k_heads != 0) {
    Fail("value heads must be a multiple of key heads");
  }
  if (c.PleHeads() == 0 || c.ple_embed_dim % c.PleHeads() != 0) {
    Fail("PLE embedding width does not split over its heads");
  }
  TensorMap map;
  auto& e = map.entries_;
  const std::uint64_t H = c.hidden;
  const std::uint64_t HC = c.HcDim();
  const std::uint64_t R = c.hc_low_rank;
  const auto add = [&](std::string name, std::vector<std::uint64_t> shape, std::string target,
                       std::string transform, Role role = Role::kBound,
                       std::vector<std::uint64_t> alt = {}) {
    e.push_back(Entry{std::move(name), role, std::move(shape), std::move(alt), std::move(target),
                      std::move(transform)});
  };
  add(Names::Embed(), Shape({c.vocab, H}), "token_embd", "mapped BF16");
  add(Names::Head(), Shape({c.vocab, H}), "output",
      "format_state (hidden capture); rows read by Trunk::OutputRows");
  const auto mixer = [&](const std::string& target, auto&& name, bool inject) {
    add(name("hc_norm.weight"), Shape({HC}), target + ".norm", "F32, (1 + w) folded",
        Role::kBound, Shape({H}));
    add(name("input_mix_weight_down.weight"), Shape({R, HC}), target + ".down",
        "mapped BF16 (device re-encodes Q8_0)");
    add(name("input_mix_weight_up.weight"), Shape({HC, R}), target + ".up",
        "mapped BF16 (device re-encodes Q8_0)");
    if (inject) {
      add(name("block_inject_weight.weight"), Shape({c.hc_count, HC}), target + ".inject",
          "mapped BF16 (device widens to F32)");
    }
  };
  mixer("hc_head", [](std::string_view leaf) { return Names::HeadMixer(leaf); }, false);
  for (std::uint32_t i = 0; i < c.num_layers; ++i) {
    const std::string L = "layers[" + std::to_string(i) + "].";
    const auto n = [i](std::string_view leaf) { return Names::Layer(i, leaf); };
    mixer(L + "hc_attn",
          [i](std::string_view leaf) {
            return Names::Layer(i, "attn_hyper_connection." + std::string(leaf));
          },
          true);
    mixer(L + "hc_ffn",
          [i](std::string_view leaf) {
            return Names::Layer(i, "mlp_hyper_connection." + std::string(leaf));
          },
          true);
    if (c.linear[i]) {
      const std::uint64_t Vh = c.linear_v_heads;
      add(n("linear_attn.in_proj_qkv.weight"), Shape({c.ConvChannels(), H}), L + "ssm_qkv",
          "BF16 host copy, value rows in runtime head order (device stacks as F16)");
      add(n("linear_attn.in_proj_z.weight"), Shape({c.ValueDim(), H}), L + "ssm_gate",
          "BF16 host copy, rows in runtime head order (device stacks as F16)");
      add(n("linear_attn.out_proj.weight"), Shape({H, c.ValueDim()}), L + "ssm_out",
          "BF16 host copy, 128-wide input blocks in runtime head order (device F16)");
      add(n("linear_attn.conv1d.weight"), Shape({c.ConvChannels(), 1, c.conv_kernel}),
          L + "ssm_conv1d", "F32 [channels][kernel], value channels in runtime head order");
      add(n("linear_attn.A_log"), Shape({Vh}), L + "ssm_a", "F32 -exp(A_log), runtime head order");
      add(n("linear_attn.dt_bias"), Shape({Vh}), L + "ssm_dt", "F32, runtime head order");
      add(n("linear_attn.in_proj_a.weight"), Shape({Vh, H}), L + "ssm_alpha",
          "F32 rows in runtime head order");
      add(n("linear_attn.in_proj_b.weight"), Shape({Vh, H}), L + "ssm_beta",
          "F32 rows in runtime head order");
      add(n("linear_attn.norm.weight"), Shape({c.linear_value_head_dim}), L + "ssm_norm",
          "F32 as stored (no fold)");
    } else {
      add(n("self_attn.q_proj.weight"), Shape({2ULL * c.heads * c.head_dim, H}), L + "attn_q",
          "mapped BF16, q|gate per head (device stacks q,k,v as F16)");
      add(n("self_attn.k_proj.weight"), Shape({1ULL * c.kv_heads * c.head_dim, H}), L + "attn_k",
          "mapped BF16");
      add(n("self_attn.v_proj.weight"), Shape({1ULL * c.kv_heads * c.head_dim, H}), L + "attn_v",
          "mapped BF16");
      add(n("self_attn.o_proj.weight"), Shape({H, 1ULL * c.heads * c.head_dim}), L + "attn_out",
          "mapped BF16 (device F16)");
      add(n("self_attn.q_norm.weight"), Shape({c.head_dim}), L + "attn_q_norm",
          "F32, (1 + w) folded");
      add(n("self_attn.k_norm.weight"), Shape({c.head_dim}), L + "attn_k_norm",
          "F32, (1 + w) folded");
      add(n("self_attn.indexer.index_qk_proj.weight"),
          Shape({(1ULL + c.indexer_heads) * c.indexer_head_dim, H}),
          L + "indexer_q + indexer_k",
          "rows [0, heads*dim) -> indexer_q, last dim rows -> indexer_k; Q8_0 host");
      add(n("self_attn.indexer.q_layernorm.weight"), Shape({c.indexer_head_dim}),
          L + "indexer_q_norm", "F32, (1 + w) folded");
      add(n("self_attn.indexer.k_layernorm.weight"), Shape({c.indexer_head_dim}),
          L + "indexer_k_norm", "F32, (1 + w) folded");
    }
    if (c.IsPleLayer(i)) {
      add(n("ple.key_proj.weight"), Shape({HC, c.ple_embed_dim}), L + "ple_key", "Q8_0 host");
      add(n("ple.value_proj.weight"), Shape({H, c.ple_embed_dim}), L + "ple_value", "Q8_0 host");
      add(n("ple.norm_key.weight"), Shape({HC}), L + "ple_norm_key", "F32, (1 + w) folded");
      add(n("ple.norm_query.weight"), Shape({HC}), L + "ple_norm_query", "F32, (1 + w) folded");
      add(n("ple.norm_conv.weight"), Shape({HC}), L + "ple_norm_conv", "F32, (1 + w) folded");
      add(n("ple.conv1d.weight"), Shape({HC, 1, c.ple_conv_kernel}), L + "ple_conv1d",
          "F32 [channels][kernel]");
      add(n("ple.ple_embedding.layer_multipliers"), Shape({c.ngram_size}),
          "config.ple_multipliers", "integers", Role::kNgramMeta);
      add(n("ple.ple_embedding.ngram_heads_offsets"), Shape({c.PleHeads()}),
          "config.ple_head_offsets", "integers", Role::kNgramMeta);
      add(n("ple.ple_embedding.ngram_heads_vocab_sizes"), Shape({c.PleHeads()}),
          "config.ple_head_vocab", "integers", Role::kNgramMeta);
      for (std::uint32_t p = 0; p < c.split_ngram_parts; ++p) {
        add(Names::NgramPart(i, p), Shape({0, c.PleHeadDim()}), "ngram table rows",
            "BF16 rows read from disk per token (NgramTable::OpenEncoded)", Role::kNgramPart);
      }
    }
    add(n("mlp.gate.weight"), Shape({c.experts, H}), L + "router", "F32 (exact widening)");
    add(n("mlp.shared_expert_gate.weight"), Shape({1, H}), L + "shexp_gate_inp",
        "F32 (exact widening)");
    add(n("mlp.experts.gate_up_proj"), Shape({c.experts, 2ULL * c.expert_ff, H}),
        L + "ffn_gate_exps + ffn_up_exps",
        "rows [0, ff) of each expert -> gate, [ff, 2ff) -> up; Q8_0 host, parallel");
    add(n("mlp.experts.down_proj"), Shape({c.experts, H, c.expert_ff}), L + "ffn_down_exps",
        "mapped BF16 (device re-encodes Q8_0)");
    add(n("mlp.shared_expert.gate_proj.weight"), Shape({c.shared_ff, H}), L + "shexp_gate",
        "mapped BF16 (device F16)");
    add(n("mlp.shared_expert.up_proj.weight"), Shape({c.shared_ff, H}), L + "shexp_up",
        "mapped BF16 (device F16)");
    add(n("mlp.shared_expert.down_proj.weight"), Shape({H, c.shared_ff}), L + "shexp_down",
        "mapped BF16 (device F16)");
  }
  return map;
}

const Entry* TensorMap::Find(std::string_view name) const noexcept {
  for (const Entry& entry : entries_) {
    if (entry.name == name) {
      return &entry;
    }
  }
  return nullptr;
}

std::optional<Role> TensorMap::Classify(std::string_view name) const noexcept {
  if (const Entry* entry = Find(name)) {
    return entry->role;
  }
  for (const std::string_view prefix : kSkippedPrefixes) {
    if (name.starts_with(prefix)) {
      return Role::kSkipped;
    }
  }
  return std::nullopt;
}

std::vector<std::uint32_t> ValueHeadOrder(std::uint32_t k_heads, std::uint32_t v_heads) {
  std::vector<std::uint32_t> order(v_heads);
  if (k_heads == 0 || v_heads % k_heads != 0) {
    return {};
  }
  const std::uint32_t per = v_heads / k_heads;
  for (std::uint32_t r = 0; r < per; ++r) {
    for (std::uint32_t g = 0; g < k_heads; ++g) {
      order[r * k_heads + g] = g * per + r;
    }
  }
  return order;
}

bool ShapeMatches(std::span<const std::uint64_t> shape,
                  std::span<const std::uint64_t> expected) noexcept {
  if (shape.size() != expected.size()) {
    return false;
  }
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (expected[i] != 0 && expected[i] != shape[i]) {
      return false;
    }
  }
  return true;
}

std::string ShapeString(std::span<const std::uint64_t> shape) {
  std::string s = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    s += (i != 0 ? ", " : "") + (shape[i] == 0 ? std::string("*") : std::to_string(shape[i]));
  }
  return s + "]";
}

}  // namespace clef2::trunk
