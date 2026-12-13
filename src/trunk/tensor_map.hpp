// SPDX-License-Identifier: MIT
// Owner: clef2-trunk. The official Cloudflare/clef-2 safetensors names, read
// against the host's qwen4exp weight descriptors (ModelWeights, LayerWeights).
//
// One table drives both the weight source (which binds only names listed
// here) and the clef2.tensor_map test (which requires every name of
// model.safetensors.index.json to be listed or skipped). No engine header is
// included: the table is plain data built from config.json.
#pragma once

#include <cstddef>
#include <cstdint>
#include <gufo/ext/json.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace clef2::trunk {

/// The text_config fields of the official config.json the trunk reads.
struct TextConfig {
  std::uint32_t num_layers{0};
  std::uint32_t hidden{0};
  std::uint32_t vocab{0};
  std::uint64_t max_position{0};
  double rms_eps{1e-6};
  std::uint32_t hc_count{0};
  std::uint32_t hc_low_rank{0};
  std::uint32_t full_attention_interval{0};
  std::uint32_t heads{0};
  std::uint32_t kv_heads{0};
  std::uint32_t head_dim{0};
  double partial_rotary{0.0};
  double rope_theta{0.0};
  std::uint32_t mrope_section[3]{0, 0, 0};
  std::uint32_t indexer_heads{0};
  std::uint32_t indexer_head_dim{0};
  std::uint32_t indexer_budget{0};
  std::uint32_t indexer_compress_ratio{0};
  std::uint32_t conv_kernel{0};
  std::uint32_t linear_key_head_dim{0};
  std::uint32_t linear_value_head_dim{0};
  std::uint32_t linear_k_heads{0};
  std::uint32_t linear_v_heads{0};
  std::uint32_t experts{0};
  std::uint32_t experts_used{0};
  std::uint32_t expert_ff{0};
  std::uint32_t shared_ff{0};
  std::vector<std::uint32_t> ple_layers;  ///< 0-based (config.json ple_layer_ids - 1)
  std::uint32_t ngram_size{0};
  std::uint32_t heads_per_ngram{0};
  std::uint32_t ple_conv_kernel{0};
  std::uint32_t ple_embed_dim{0};
  std::uint32_t split_ngram_parts{0};
  std::uint32_t eos_token{0};
  bool tie_word_embeddings{false};
  /// layer_types: true for "linear_attention".
  std::vector<bool> linear;

  /// Reads config.json (the multimodal wrapper with text_config, or a bare
  /// text config). Throws std::runtime_error on a missing or invalid field.
  [[nodiscard]] static TextConfig FromJson(const gufo::json::Value& root);

  [[nodiscard]] std::uint32_t HcDim() const noexcept { return hc_count * hidden; }
  [[nodiscard]] std::uint32_t KeyDim() const noexcept {
    return linear_k_heads * linear_key_head_dim;
  }
  [[nodiscard]] std::uint32_t ValueDim() const noexcept {
    return linear_v_heads * linear_value_head_dim;
  }
  [[nodiscard]] std::uint32_t ConvChannels() const noexcept { return 2 * KeyDim() + ValueDim(); }
  [[nodiscard]] std::uint32_t PleHeads() const noexcept {
    return ngram_size > 1 ? (ngram_size - 1) * heads_per_ngram : 0;
  }
  [[nodiscard]] std::uint32_t PleHeadDim() const noexcept {
    return PleHeads() != 0 ? ple_embed_dim / PleHeads() : 0;
  }
  [[nodiscard]] bool IsPleLayer(std::uint32_t layer) const noexcept;
};

/// How a name of the release is used.
enum class Role : std::uint8_t {
  kBound,      ///< bound to an engine descriptor (possibly transformed)
  kNgramPart,  ///< one part of the PLE n-gram table (read from disk per token)
  kNgramMeta,  ///< PLE hash constants, read into the engine Config
  kSkipped,    ///< deliberately not loaded in 0.1.0 (vision tower, MTP block)
};

[[nodiscard]] std::string_view RoleName(Role role) noexcept;

/// One expected tensor. `shape` is outermost first, as safetensors spells
/// it; a zero entry matches any extent. `alt_shape`, when not empty, is a
/// second accepted shape (the binder handles both).
struct Entry {
  std::string name;
  Role role{Role::kBound};
  std::vector<std::uint64_t> shape;
  std::vector<std::uint64_t> alt_shape;
  std::string target;     ///< engine descriptor, e.g. "layers[3].attn_q"
  std::string transform;  ///< what the binder does to it
};

/// Name prefixes skipped as whole subtrees (not loaded in 0.1.0).
inline constexpr std::string_view kSkippedPrefixes[] = {"model.visual.", "mtp."};

/// The trunk tensor names, one function per name so the binder and the map
/// cannot drift apart.
struct Names {
  static constexpr std::string_view kTrunk = "model.language_model.";
  [[nodiscard]] static std::string Embed();
  [[nodiscard]] static std::string Head();
  [[nodiscard]] static std::string HeadMixer(std::string_view leaf);
  [[nodiscard]] static std::string Layer(std::uint32_t layer, std::string_view leaf);
  [[nodiscard]] static std::string NgramPart(std::uint32_t layer, std::uint32_t part);
};

class TensorMap {
 public:
  /// Every name the trunk reads for `config`. Throws std::runtime_error when
  /// the configuration is outside what the map describes.
  [[nodiscard]] static TensorMap Build(const TextConfig& config);

  [[nodiscard]] std::span<const Entry> Entries() const noexcept { return entries_; }
  [[nodiscard]] const Entry* Find(std::string_view name) const noexcept;
  /// The role of a release name, or nullopt when it is unknown (neither
  /// mapped nor under a skipped prefix).
  [[nodiscard]] std::optional<Role> Classify(std::string_view name) const noexcept;

 private:
  std::vector<Entry> entries_;
};

/// Gated DeltaNet value-head order: runtime head j reads checkpoint head
/// result[j]. The checkpoint groups value heads by key head (v = g * per + r);
/// the runtime tiles them (v = r * k_heads + g), so value head v reads key
/// head v % k_heads (qwen4exp_model/reference.cpp:284).
[[nodiscard]] std::vector<std::uint32_t> ValueHeadOrder(std::uint32_t k_heads,
                                                        std::uint32_t v_heads);

/// Whether `shape` (outermost first) matches `expected` (0 = any extent).
[[nodiscard]] bool ShapeMatches(std::span<const std::uint64_t> shape,
                                std::span<const std::uint64_t> expected) noexcept;

[[nodiscard]] std::string ShapeString(std::span<const std::uint64_t> shape);

}  // namespace clef2::trunk
