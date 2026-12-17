// SPDX-License-Identifier: MIT
// Owner: clef2-trunk. See weight_source.hpp and docs/TRUNK-DESIGN.md.
//
// The layout conversions (norm fold, value-head order, A = -exp(A_log),
// indexer split) follow gufo-org/qwen38-flash-next-exl3-gufo-extension 0.1.3
// flash_next/bind.cpp (MIT), which reads the same Hugging Face layout for
// the same engine; the Q8_0 rows are ggml's reference quantizer
// (common/q8_quantize.cpp).
#include "trunk/weight_source.hpp"

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <gufo/ext/platform/prefault.hpp>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

#include "common/q8_quantize.hpp"
#include "protocol/tokenizer.hpp"

namespace clef2::trunk {
namespace {

namespace st = ::gufo::safetensors;
using ::gufo::core::GgmlType;

constexpr std::size_t kQ8Block = 32;
constexpr std::size_t kQ8BlockBytes = 34;

const char kHeadState[] = "clef2-head-capture";

[[noreturn]] void Fail(const std::string& message) { throw std::runtime_error(message); }

std::size_t Q8Bytes(std::uint64_t rows, std::uint64_t cols) {
  return static_cast<std::size_t>(rows * (cols / kQ8Block) * kQ8BlockBytes);
}

std::vector<std::uint64_t> ShapeOf(const common::SafetensorsTensor& t) {
  return {t.shape.begin(), t.shape.end()};
}

/// Runs fn(i) for i in [0, n) on up to `threads` threads.
template <class Fn>
void Parallel(std::size_t n, std::uint32_t threads, Fn&& fn) {
  const std::size_t workers = std::max<std::size_t>(1, std::min<std::size_t>(threads, n));
  std::atomic<std::size_t> next{0};
  std::atomic<bool> failed{false};
  std::string failure;
  std::mutex failure_mutex;
  const auto work = [&] {
    for (;;) {
      const std::size_t i = next.fetch_add(1);
      if (i >= n || failed.load()) {
        return;
      }
      try {
        fn(i);
      } catch (const std::exception& e) {
        std::lock_guard<std::mutex> lock(failure_mutex);
        if (!failed.exchange(true)) {
          failure = e.what();
        }
      }
    }
  };
  std::vector<std::thread> pool;
  for (std::size_t w = 1; w < workers; ++w) {
    pool.emplace_back(work);
  }
  work();
  for (auto& t : pool) {
    t.join();
  }
  if (failed.load()) {
    Fail(failure);
  }
}

std::vector<std::uint64_t> Integers(const common::SafetensorsTensor& t) {
  std::vector<std::uint64_t> out(t.Elements());
  const auto* p = reinterpret_cast<const std::uint8_t*>(t.bytes.data());
  for (std::size_t i = 0; i < out.size(); ++i) {
    std::int64_t v = 0;
    switch (t.dtype) {
      case st::Dtype::kI64: {
        std::memcpy(&v, p + 8 * i, 8);
        break;
      }
      case st::Dtype::kI32: {
        std::int32_t x = 0;
        std::memcpy(&x, p + 4 * i, 4);
        v = x;
        break;
      }
      case st::Dtype::kU64: {
        std::uint64_t x = 0;
        std::memcpy(&x, p + 8 * i, 8);
        if (x > static_cast<std::uint64_t>(INT64_MAX)) {
          Fail("tensor " + std::string(t.name) + " holds an integer past 2^63");
        }
        v = static_cast<std::int64_t>(x);
        break;
      }
      default:
        Fail("tensor " + std::string(t.name) + " is " + t.Describe() + ", expected integers");
    }
    if (v < 0) {
      Fail("tensor " + std::string(t.name) + " holds a negative value");
    }
    out[i] = static_cast<std::uint64_t>(v);
  }
  return out;
}

}  // namespace

const void* HeadCaptureState() noexcept { return kHeadState; }

std::optional<qm::Config> EngineConfig(const TextConfig& t, const common::SafetensorsFiles* files,
                                       std::string* error) {
  qm::Config c;
  c.num_layers = t.num_layers;
  c.nextn_layers = 0;
  c.num_layers_all = t.num_layers;
  c.hidden_size = t.hidden;
  c.vocab_size = t.vocab;
  c.context_length = static_cast<std::uint32_t>(std::min<std::uint64_t>(t.max_position, INT32_MAX));
  c.rms_eps = static_cast<float>(t.rms_eps);
  c.hc_count = t.hc_count;
  c.hc_low_rank = t.hc_low_rank;
  c.full_attention_interval = t.full_attention_interval;
  c.num_heads = t.heads;
  c.num_kv_heads = t.kv_heads;
  c.head_dim = t.head_dim;
  c.rotary_dim = static_cast<std::uint32_t>(std::lround(t.head_dim * t.partial_rotary));
  c.rope_theta = static_cast<float>(t.rope_theta);
  c.rope_sections = {t.mrope_section[0], t.mrope_section[1], t.mrope_section[2], 0};
  c.indexer_heads = t.indexer_heads;
  c.indexer_head_dim = t.indexer_head_dim;
  c.indexer_top_k = t.indexer_budget;
  c.compress_ratio = t.indexer_compress_ratio;
  c.ssm_conv_kernel = t.conv_kernel;
  c.ssm_head_dim = t.linear_key_head_dim;
  c.ssm_num_k_heads = t.linear_k_heads;
  c.ssm_num_v_heads = t.linear_v_heads;
  c.ssm_inner_size = t.ValueDim();
  c.num_experts = t.experts;
  c.num_experts_used = t.experts_used;
  c.expert_ff = t.expert_ff;
  c.shared_expert_ff = t.shared_ff;
  const auto fail = [&](std::string message) -> std::optional<qm::Config> {
    if (error != nullptr) {
      *error = std::move(message);
    }
    return std::nullopt;
  };
  for (std::uint32_t i = 0; i < t.num_layers; ++i) {
    if (t.linear[i] != c.IsLinearLayer(i)) {
      return fail("config.json layer_types disagree with full_attention_interval");
    }
  }
  if (t.ple_layers.size() > 1) {
    return fail("the engine supports one PLE layer; config.json lists " +
                std::to_string(t.ple_layers.size()));
  }
  if (files == nullptr || t.ple_layers.empty()) {
    if (!t.ple_layers.empty()) {
      return c;  // tests without the release files: PLE meta unknown
    }
    return qm::Config::Validated(c, true, error);
  }
  const std::uint32_t layer = t.ple_layers.front();
  c.ple_layer = static_cast<std::int32_t>(layer);
  c.ple_ngram_size = t.ngram_size;
  c.ple_heads_per_ngram = t.heads_per_ngram;
  c.ple_heads = t.PleHeads();
  c.ple_head_dim = t.PleHeadDim();
  c.ple_conv_kernel = t.ple_conv_kernel;
  c.ple_eos_token = t.eos_token;
  if (c.ple_ngram_size < 2 || c.ple_ngram_size > qm::Config::kMaxPleNgram ||
      c.ple_heads > qm::Config::kMaxPleHeads) {
    return fail("unsupported PLE n-gram geometry");
  }
  try {
    const auto multipliers =
        Integers(files->Require(Names::Layer(layer, "ple.ple_embedding.layer_multipliers")));
    const auto offsets =
        Integers(files->Require(Names::Layer(layer, "ple.ple_embedding.ngram_heads_offsets")));
    const auto vocab =
        Integers(files->Require(Names::Layer(layer, "ple.ple_embedding.ngram_heads_vocab_sizes")));
    if (multipliers.size() != c.ple_ngram_size || offsets.size() != c.ple_heads ||
        vocab.size() != c.ple_heads) {
      return fail("PLE hash tables must match the head count");
    }
    std::copy_n(multipliers.begin(), c.ple_ngram_size, c.ple_multipliers.begin());
    c.ple_rows = 0;
    for (std::uint32_t h = 0; h < c.ple_heads; ++h) {
      if (vocab[h] == 0 || vocab[h] > UINT32_MAX || offsets[h] > UINT32_MAX - vocab[h]) {
        return fail("PLE head range does not fit a 32-bit row index");
      }
      c.ple_head_offsets[h] = static_cast<std::uint32_t>(offsets[h]);
      c.ple_head_vocab[h] = static_cast<std::uint32_t>(vocab[h]);
      c.ple_rows = std::max<std::uint64_t>(c.ple_rows, offsets[h] + vocab[h]);
    }
  } catch (const std::exception& e) {
    return fail(e.what());
  }
  return qm::Config::Validated(c, true, error);
}

// ---------------------------------------------------------------------------
// Binding

struct Clef2WeightSource::Binder {
  Clef2WeightSource& src;
  const common::SafetensorsFiles& files;
  const TensorMap& map;
  const TextConfig& t;

  /// Gate and up halves of one layer's experts.gate_up_proj, quantized later.
  struct ExpertJob {
    const common::SafetensorsTensor* gate_up;
    std::uint8_t* gate;
    std::uint8_t* up;
  };
  std::vector<ExpertJob> experts{};

  const common::SafetensorsTensor& T(const std::string& name) {
    const Entry* entry = map.Find(name);
    if (entry == nullptr || entry->role != Role::kBound) {
      Fail("clef2 binder: " + name + " is not a bound name of the tensor map");
    }
    const common::SafetensorsTensor& tensor = files.Require(name);
    const auto shape = ShapeOf(tensor);
    if (!ShapeMatches(shape, entry->shape) &&
        (entry->alt_shape.empty() || !ShapeMatches(shape, entry->alt_shape))) {
      Fail("clef2 binder: " + name + " is " + tensor.Describe() + ", expected shape " +
           ShapeString(entry->shape));
    }
    return tensor;
  }

  std::string_view Name(std::string name) {
    src.names_.push_back(std::move(name));
    return src.names_.back();
  }

  std::uint8_t* Host(std::size_t bytes) {
    src.host_.push_back(std::unique_ptr<std::uint8_t[]>(new std::uint8_t[bytes]));
    src.host_bytes_ += bytes;
    return src.host_.back().get();
  }

  qm::TensorRef HostRef(std::string_view name, GgmlType type, const void* data,
                        std::uint64_t cols, std::uint64_t rows, std::uint64_t experts_count = 1) {
    qm::TensorRef r;
    r.data = data;
    r.type = type;
    r.cols = cols;
    r.rows = rows;
    r.experts = experts_count;
    r.shard = qm::kHostShard;
    r.name = name;
    return r;
  }

  static GgmlType TypeOf(const common::SafetensorsTensor& t) {
    switch (t.dtype) {
      case st::Dtype::kBF16:
        return GgmlType::kBF16;
      case st::Dtype::kF16:
        return GgmlType::kF16;
      case st::Dtype::kF32:
        return GgmlType::kF32;
      default:
        Fail("clef2 binder: " + std::string(t.name) + " is " + t.Describe() +
             ", expected BF16, F16 or F32");
    }
  }

  /// The release bytes as they are: [rows][cols] or [experts][rows][cols].
  qm::TensorRef Mapped(const std::string& name) {
    const auto& tensor = T(name);
    qm::TensorRef r;
    r.data = tensor.bytes.data();
    r.type = TypeOf(tensor);
    r.cols = tensor.shape.back();
    if (tensor.shape.size() == 3) {
      r.experts = tensor.shape[0];
      r.rows = tensor.shape[1];
    } else {
      r.rows = tensor.Elements() / r.cols;
    }
    r.file_offset = tensor.file_offset;
    r.shard = tensor.shard;
    r.name = tensor.name;
    return r;
  }

  /// Exact widening of a float tensor of any of the three float dtypes.
  std::vector<float> Floats(const common::SafetensorsTensor& tensor) {
    std::vector<float> v(tensor.Elements());
    const auto* p = reinterpret_cast<const std::uint8_t*>(tensor.bytes.data());
    for (std::size_t i = 0; i < v.size(); ++i) {
      switch (tensor.dtype) {
        case st::Dtype::kBF16: {
          std::uint16_t b = 0;
          std::memcpy(&b, p + 2 * i, 2);
          v[i] = common::Bf16ToFloat(b);
          break;
        }
        case st::Dtype::kF16: {
          _Float16 h;
          std::memcpy(&h, p + 2 * i, 2);
          v[i] = static_cast<float>(h);
          break;
        }
        case st::Dtype::kF32:
          std::memcpy(&v[i], p + 4 * i, 4);
          break;
        default:
          Fail("clef2 binder: " + std::string(tensor.name) + " is not a float tensor");
      }
    }
    return v;
  }

  qm::TensorRef F32(std::string_view name, const std::vector<float>& v, std::uint64_t cols,
                    std::uint64_t rows) {
    auto* bytes = Host(v.size() * sizeof(float));
    std::memcpy(bytes, v.data(), v.size() * sizeof(float));
    return HostRef(name, GgmlType::kF32, bytes, cols, rows);
  }

  /// A float vector as F32, plus `bias` (the (1 + w) fold), tiled to
  /// `width` when the release stores one stream's worth.
  qm::TensorRef Vector(const std::string& name, float bias, std::uint64_t width = 0) {
    const auto& tensor = T(name);
    auto v = Floats(tensor);
    for (auto& x : v) {
      x += bias;
    }
    if (width != 0 && v.size() != width) {
      if (width % v.size() != 0) {
        Fail("clef2 binder: " + name + " cannot be tiled to " + std::to_string(width));
      }
      std::vector<float> tiled(width);
      for (std::size_t i = 0; i < width; ++i) {
        tiled[i] = v[i % v.size()];
      }
      v = std::move(tiled);
    }
    return F32(tensor.name, v, v.size(), 1);
  }

  /// Rows [row0, row0 + rows) of a 2-D float tensor quantized to Q8_0.
  qm::TensorRef Q8Rows(const std::string& name, std::uint64_t row0, std::uint64_t rows,
                       std::string_view label) {
    const auto& tensor = T(name);
    const std::uint64_t cols = tensor.shape.back();
    if (tensor.shape.size() != 2 || cols % kQ8Block != 0 || row0 + rows > tensor.shape[0]) {
      Fail("clef2 binder: Q8_0 rows of " + name + " out of range");
    }
    auto* out = Host(Q8Bytes(rows, cols));
    if (tensor.dtype == st::Dtype::kBF16) {
      const auto* base = reinterpret_cast<const std::uint16_t*>(tensor.bytes.data()) + row0 * cols;
      common::QuantizeQ8RowsFromBf16(base, rows * cols, out);
    } else {
      const auto all = Floats(tensor);
      common::QuantizeQ8Rows(all.data() + row0 * cols, rows * cols, out);
    }
    return HostRef(label.empty() ? std::string_view(tensor.name) : label, GgmlType::kQ8_0, out,
                   cols, rows);
  }

  /// One hyper-connection mixer; name(leaf) spells its tensor names.
  template <class NameFn>
  qm::HcMixer Mixer(NameFn&& name, bool inject) {
    qm::HcMixer m;
    m.norm = Vector(name("hc_norm.weight"), 1.0F, t.HcDim());
    m.down = Mapped(name("input_mix_weight_down.weight"));
    m.up = Mapped(name("input_mix_weight_up.weight"));
    if (inject) {
      m.inject = Mapped(name("block_inject_weight.weight"));
    }
    return m;
  }

  /// BF16 rows of a 2-D tensor copied in a new row order: output row block
  /// j (of `block` rows) is input block order[j]; rows before `skip` keep
  /// their place.
  qm::TensorRef ReorderRows(const std::string& name, std::uint64_t skip, std::uint64_t block,
                            const std::vector<std::uint32_t>& order) {
    const auto& tensor = T(name);
    if (tensor.dtype != st::Dtype::kBF16 || tensor.shape.size() != 2 ||
        skip + block * order.size() != tensor.shape[0]) {
      Fail("clef2 binder: " + name + " (" + tensor.Describe() + ") cannot be reordered by heads");
    }
    const std::uint64_t cols = tensor.shape[1];
    const std::size_t row_bytes = cols * 2;
    auto* out = Host(tensor.bytes.size());
    const auto* in = reinterpret_cast<const std::uint8_t*>(tensor.bytes.data());
    std::memcpy(out, in, skip * row_bytes);
    for (std::size_t j = 0; j < order.size(); ++j) {
      std::memcpy(out + (skip + j * block) * row_bytes, in + (skip + order[j] * block) * row_bytes,
                  block * row_bytes);
    }
    return HostRef(tensor.name, GgmlType::kBF16, out, cols, tensor.shape[0]);
  }

  /// BF16 [rows][cols] with 'block'-wide column blocks in a new order.
  qm::TensorRef ReorderCols(const std::string& name, std::uint64_t block,
                            const std::vector<std::uint32_t>& order) {
    const auto& tensor = T(name);
    if (tensor.dtype != st::Dtype::kBF16 || tensor.shape.size() != 2 ||
        block * order.size() != tensor.shape[1]) {
      Fail("clef2 binder: " + name + " (" + tensor.Describe() + ") cannot be reordered by heads");
    }
    const std::uint64_t rows = tensor.shape[0];
    const std::uint64_t cols = tensor.shape[1];
    auto* out = Host(tensor.bytes.size());
    const auto* in = reinterpret_cast<const std::uint8_t*>(tensor.bytes.data());
    for (std::uint64_t r = 0; r < rows; ++r) {
      for (std::size_t j = 0; j < order.size(); ++j) {
        std::memcpy(out + (r * cols + j * block) * 2, in + (r * cols + order[j] * block) * 2,
                    block * 2);
      }
    }
    return HostRef(tensor.name, GgmlType::kBF16, out, cols, rows);
  }

  void DeltaNet(std::uint32_t i, qm::LayerWeights& l) {
    const auto n = [i](std::string_view leaf) {
      return Names::Layer(i, "linear_attn." + std::string(leaf));
    };
    const auto order = ValueHeadOrder(t.linear_k_heads, t.linear_v_heads);
    const std::uint64_t hd = t.linear_value_head_dim;
    const std::uint64_t qk = 2ULL * t.KeyDim();
    l.ssm_qkv = ReorderRows(n("in_proj_qkv.weight"), qk, hd, order);
    l.ssm_gate = ReorderRows(n("in_proj_z.weight"), 0, hd, order);
    l.ssm_out = ReorderCols(n("out_proj.weight"), hd, order);
    // Per-head vectors and rows in runtime head order.
    const auto per_head = [&](const std::string& name, bool exp_neg) {
      const auto& tensor = T(name);
      const auto v = Floats(tensor);
      const std::size_t row = v.size() / order.size();
      std::vector<float> out(v.size());
      for (std::size_t j = 0; j < order.size(); ++j) {
        for (std::size_t k = 0; k < row; ++k) {
          const float x = v[order[j] * row + k];
          out[j * row + k] = exp_neg ? -std::exp(x) : x;
        }
      }
      return F32(tensor.name, out, row == 1 ? order.size() : row, row == 1 ? 1 : order.size());
    };
    l.ssm_a = per_head(n("A_log"), true);
    l.ssm_dt = per_head(n("dt_bias"), false);
    l.ssm_alpha = per_head(n("in_proj_a.weight"), false);
    l.ssm_beta = per_head(n("in_proj_b.weight"), false);
    l.ssm_norm = Vector(n("norm.weight"), 0.0F);
    // conv1d [channels][1][kernel]: q|k channels keep their order, value
    // channels move with their heads.
    {
      const auto& tensor = T(n("conv1d.weight"));
      const auto v = Floats(tensor);
      const std::uint64_t kernel = t.conv_kernel;
      const std::uint64_t channels = t.ConvChannels();
      std::vector<float> out(v.size());
      for (std::uint64_t ch = 0; ch < channels; ++ch) {
        std::uint64_t from = ch;
        if (ch >= qk) {
          const std::uint64_t head = (ch - qk) / hd;
          from = qk + order[head] * hd + (ch - qk) % hd;
        }
        std::copy_n(v.begin() + from * kernel, kernel, out.begin() + ch * kernel);
      }
      l.ssm_conv1d = F32(tensor.name, out, kernel, channels);
    }
  }

  void Attention(std::uint32_t i, qm::LayerWeights& l) {
    const auto n = [i](std::string_view leaf) {
      return Names::Layer(i, "self_attn." + std::string(leaf));
    };
    l.attn_q = Mapped(n("q_proj.weight"));
    l.attn_k = Mapped(n("k_proj.weight"));
    l.attn_v = Mapped(n("v_proj.weight"));
    l.attn_out = Mapped(n("o_proj.weight"));
    l.attn_q_norm = Vector(n("q_norm.weight"), 1.0F);
    l.attn_k_norm = Vector(n("k_norm.weight"), 1.0F);
    // The fused indexer projection is [q (heads * dim) | k (dim)].
    const std::uint64_t q_rows = 1ULL * t.indexer_heads * t.indexer_head_dim;
    const std::string qk = n("indexer.index_qk_proj.weight");
    l.indexer_q = Q8Rows(qk, 0, q_rows, Name(qk + "[q]"));
    l.indexer_k = Q8Rows(qk, q_rows, t.indexer_head_dim, Name(qk + "[k]"));
    l.indexer_q_norm = Vector(n("indexer.q_layernorm.weight"), 1.0F);
    l.indexer_k_norm = Vector(n("indexer.k_layernorm.weight"), 1.0F);
  }

  void Ple(std::uint32_t i, qm::LayerWeights& l) {
    const auto n = [i](std::string_view leaf) {
      return Names::Layer(i, "ple." + std::string(leaf));
    };
    const std::string key = n("key_proj.weight");
    const std::string value = n("value_proj.weight");
    l.ple_key = Q8Rows(key, 0, T(key).shape[0], {});
    l.ple_value = Q8Rows(value, 0, T(value).shape[0], {});
    l.ple_norm_key = Vector(n("norm_key.weight"), 1.0F);
    l.ple_norm_query = Vector(n("norm_query.weight"), 1.0F);
    l.ple_norm_conv = Vector(n("norm_conv.weight"), 1.0F);
    const auto& conv = T(n("conv1d.weight"));
    const auto v = Floats(conv);
    l.ple_conv1d = F32(conv.name, v, t.ple_conv_kernel, v.size() / t.ple_conv_kernel);
  }

  void Moe(std::uint32_t i, qm::LayerWeights& l) {
    const auto n = [i](std::string_view leaf) {
      return Names::Layer(i, "mlp." + std::string(leaf));
    };
    {
      const auto& router = T(n("gate.weight"));
      l.router = F32(router.name, Floats(router), t.hidden, t.experts);
      const auto& gate = T(n("shared_expert_gate.weight"));
      l.shexp_gate_inp = F32(gate.name, Floats(gate), t.hidden, 1);
    }
    {
      const auto& gate_up = T(n("experts.gate_up_proj"));
      if (gate_up.dtype != st::Dtype::kBF16) {
        Fail("clef2 binder: " + std::string(gate_up.name) + " is " + gate_up.Describe() +
             ", expected BF16");
      }
      std::uint8_t* gate = nullptr;
      std::uint8_t* up = nullptr;
      if (!src.options_.skip_routed_experts) {
        const std::size_t bytes = Q8Bytes(1ULL * t.experts * t.expert_ff, t.hidden);
        gate = Host(bytes);
        up = Host(bytes);
        experts.push_back({&gate_up, gate, up});
      }
      l.ffn_gate_exps = HostRef(Name(std::string(gate_up.name) + "[gate]"), GgmlType::kQ8_0, gate,
                                t.hidden, t.expert_ff, t.experts);
      l.ffn_up_exps = HostRef(Name(std::string(gate_up.name) + "[up]"), GgmlType::kQ8_0, up,
                              t.hidden, t.expert_ff, t.experts);
    }
    l.ffn_down_exps = Mapped(n("experts.down_proj"));
    l.shexp_gate = Mapped(n("shared_expert.gate_proj.weight"));
    l.shexp_up = Mapped(n("shared_expert.up_proj.weight"));
    l.shexp_down = Mapped(n("shared_expert.down_proj.weight"));
  }

  /// Quantizes every queued expert half, one (layer, expert) per task, and
  /// drops the release pages it read.
  void QuantizeExperts(std::uint32_t threads) {
    const std::size_t per_layer = t.experts;
    const std::uint64_t ff = t.expert_ff;
    const std::uint64_t cols = t.hidden;
    const std::size_t half_bytes = Q8Bytes(ff, cols);
    Parallel(experts.size() * per_layer, threads, [&](std::size_t task) {
      const ExpertJob& job = experts[task / per_layer];
      const std::size_t e = task % per_layer;
      const auto* src = reinterpret_cast<const std::uint16_t*>(job.gate_up->bytes.data()) +
                        e * 2 * ff * cols;
      common::QuantizeQ8RowsFromBf16(src, ff * cols, job.gate + e * half_bytes);
      common::QuantizeQ8RowsFromBf16(src + ff * cols, ff * cols, job.up + e * half_bytes);
      const auto shard = files.ShardAt(job.gate_up->shard);
      ::gufo::platform::ReleaseMappedRange(shard.data, shard.size, src, 2 * ff * cols * 2);
    });
  }
};

Clef2WeightSource::Clef2WeightSource(WeightSourceOptions options) : options_(options) {}
Clef2WeightSource::~Clef2WeightSource() = default;

bool Clef2WeightSource::Probe(const std::string& model_path) const {
  std::error_code ec;
  const std::filesystem::path dir(model_path);
  return std::filesystem::is_regular_file(dir / "config.json", ec) &&
         (std::filesystem::is_regular_file(dir / "model.safetensors.index.json", ec) ||
          std::filesystem::is_regular_file(dir / "clef2-q8.gguf", ec));
}

bool Clef2WeightSource::Open(const std::string& model_path, const std::string& mtp_path,
                             std::string* error) {
  if (!mtp_path.empty()) {
    if (error != nullptr) {
      *error = "clef2: the trunk runs without its MTP block";
    }
    return false;
  }
  try {
    dir_ = model_path;
    text_ = TextConfig::FromJson(common::ReadJsonFile(dir_ / "config.json", 1U << 20));
    map_ = TensorMap::Build(text_);
    const auto path = dir_ / "clef2-q8.gguf";
    if (std::filesystem::is_regular_file(path)) {
      if (std::filesystem::exists(dir_ / "model.safetensors.index.json")) {
        Fail("clef2: separate the Q8 and original weights into different directories");
      }
      gguf_ = fx::CreateGgufWeightSource("Clef-2");
      return gguf_->Open(path.string(), {}, error);
    }
    files_.emplace(common::SafetensorsFiles::FromIndex(dir_));
    regions_ = files_->MappedRegions();
  } catch (const std::exception& e) {
    if (error != nullptr) {
      *error = e.what();
    }
    return false;
  }
  return true;
}

bool Clef2WeightSource::BindTrunk(qm::ModelWeights* weights, std::string* error) {
  try {
    if (gguf_) {
      if (!gguf_->BindTrunk(weights, error)) return false;
      const auto& c = weights->config;
      q8_head_ = weights->output;
      if (c.hidden_size != 2048 || c.vocab_size != 248320 || c.ple_layer != 1 ||
          c.num_layers != 40 || c.nextn_layers != 0 || q8_head_.type != GgmlType::kQ8_0 ||
          q8_head_.data == nullptr || q8_head_.name != "output.weight" ||
          weights->ple_table.type != GgmlType::kIQ4_NL) {
        Fail("clef2: expected the prepared ggml-org Clef-2 Q8_0 trunk");
      }
      // The decoder captures hidden states. Only lexical scoring needs the
      // actual vocabulary projection, and it reads selected rows on the CPU.
      weights->output = {};
      weights->output.type = GgmlType::kI32;
      weights->output.cols = q8_head_.cols;
      weights->output.rows = q8_head_.rows;
      weights->output.name = q8_head_.name;
      weights->output.format_state = HeadCaptureState();
      return true;
    }
    auto config = EngineConfig(text_, &*files_, error);
    if (!config) {
      return false;
    }
    qm::ModelWeights w;
    w.config = *config;
    Binder b{*this, *files_, *map_, text_};
    w.token_embd = b.Mapped(Names::Embed());
    {
      // The head: a format_state and no payload. Its rows are never
      // uploaded; HeadRows reads them from the release file.
      const auto& head = b.T(Names::Head());
      qm::TensorRef r;
      r.type = GgmlType::kI32;
      r.cols = head.shape[1];
      r.rows = head.shape[0];
      r.name = head.name;
      r.format_state = HeadCaptureState();
      w.output = r;
    }
    // The model-level mixer is the output norm (weights.hpp: hc_head).
    w.hc_head = b.Mixer([](std::string_view leaf) { return Names::HeadMixer(leaf); }, false);
    w.layers.resize(text_.num_layers);
    for (std::uint32_t i = 0; i < text_.num_layers; ++i) {
      qm::LayerWeights& l = w.layers[i];
      l.linear = text_.linear[i];
      l.hc_attn = b.Mixer([i](std::string_view leaf) {
        return Names::Layer(i, "attn_hyper_connection." + std::string(leaf));
      }, true);
      l.hc_ffn = b.Mixer([i](std::string_view leaf) {
        return Names::Layer(i, "mlp_hyper_connection." + std::string(leaf));
      }, true);
      if (l.linear) {
        b.DeltaNet(i, l);
      } else {
        b.Attention(i, l);
      }
      if (text_.IsPleLayer(i)) {
        b.Ple(i, l);
      }
      b.Moe(i, l);
    }
    const std::uint32_t threads =
        options_.threads != 0
            ? options_.threads
            : std::clamp<std::uint32_t>(std::thread::hardware_concurrency(), 1, 32);
    b.QuantizeExperts(threads);
    if (w.config.ple_layer >= 0) {
      // The table rows the hash addresses must exist (checked again in Ngram).
      std::uint64_t rows = 0;
      for (std::uint32_t p = 0; p < text_.split_ngram_parts; ++p) {
        rows += files_->Require(Names::NgramPart(static_cast<std::uint32_t>(w.config.ple_layer), p))
                    .shape[0];
      }
      if (rows < w.config.ple_rows) {
        Fail("the n-gram table holds " + std::to_string(rows) + " rows; the hash addresses " +
             std::to_string(w.config.ple_rows));
      }
      // ModelWeights::ple_table is read only by the GGUF table; leave it empty.
    }
    *weights = std::move(w);
  } catch (const std::exception& e) {
    if (error != nullptr) {
      *error = e.what();
    }
    return false;
  }
  return true;
}

bool Clef2WeightSource::BindMtp(const qm::Config&, qm::MtpWeights*, std::string* error) {
  if (error != nullptr) {
    *error = "clef2: the MTP block is not loaded";
  }
  return false;
}

std::unique_ptr<::gufo::tokenization::QwenTokenizer> Clef2WeightSource::Tokenizer(
    const qm::Config&, std::string* error) {
  return BuildTokenizer(dir_.string(), error);
}

struct Clef2WeightSource::NgramState {
  std::unique_ptr<NgramRowReader> reader;
  std::atomic<std::uint64_t> failures{0};
};

std::unique_ptr<qm::NgramTable> Clef2WeightSource::Ngram(const qm::ModelWeights& weights,
                                                         std::string* error) {
  const auto fail = [&](std::string message) -> std::unique_ptr<qm::NgramTable> {
    if (error != nullptr) {
      *error = "clef2 n-gram table: " + message;
    }
    return nullptr;
  };
  if (gguf_) return gguf_->Ngram(weights, error);
  const qm::Config& c = weights.config;
  if (c.ple_layer < 0) {
    return fail("no PLE layer");
  }
  std::vector<NgramExtent> parts;
  try {
    for (std::uint32_t p = 0; p < text_.split_ngram_parts; ++p) {
      const auto& t = files_->Require(Names::NgramPart(static_cast<std::uint32_t>(c.ple_layer), p));
      if (t.dtype != st::Dtype::kBF16 || t.shape.size() != 2 || t.shape[1] != c.ple_head_dim) {
        return fail(std::string(t.name) + " is " + t.Describe() + ", expected BF16 rows of " +
                    std::to_string(c.ple_head_dim));
      }
      parts.push_back({0, t.shape[0], t.shard, t.file_offset});
    }
  } catch (const std::exception& e) {
    return fail(e.what());
  }
  std::string message;
  auto extents = NgramExtents::Make(std::move(parts), c.ple_head_dim, &message);
  if (!extents) {
    return fail(message);
  }
  if (extents->Rows() < c.ple_rows) {
    return fail("the table has fewer rows than its hash addresses");
  }
  std::vector<::gufo::platform::PlatformFile> fds(files_->ShardCount(),
                                                  ::gufo::platform::kInvalidFile);
  for (const NgramExtent& p : extents->Parts()) {
    if (!::gufo::platform::FileValid(fds[p.file])) {
      fds[p.file] = ::gufo::platform::ReopenCachedRandomReadFile(files_->ShardAt(p.file).file);
      if (!::gufo::platform::FileValid(fds[p.file])) {
        for (auto fd : fds) {
          if (::gufo::platform::FileValid(fd)) ::gufo::platform::CloseFile(fd);
        }
        return fail("cannot reopen " + files_->ShardAt(p.file).path.filename().string());
      }
    }
  }
  const std::uint64_t rows = extents->Rows();
  const std::size_t row_bytes = extents->RowBytes();
  auto state = std::make_shared<NgramState>();
  state->reader = std::make_unique<NgramRowReader>(std::move(*extents), std::move(fds));
  // The table reads `row_bytes` per row from one file; the rows live in ten.
  // It reads from a sparse anonymous file (holes read as zeros, nothing is
  // stored) and the decoder reads the real row from its part file.
  const int index = ::memfd_create("clef2-ngram-index", MFD_CLOEXEC);
  if (index < 0) {
    return fail("memfd_create failed");
  }
  if (::ftruncate(index, static_cast<off_t>(rows * row_bytes)) != 0) {
    ::close(index);
    return fail("cannot size the n-gram index file");
  }
  auto decode = [state](const std::uint8_t*, std::uint32_t row, float* dst) {
    if (!state->reader->ReadRow(row, dst)) {
      state->failures.fetch_add(1, std::memory_order_relaxed);
    }
  };
  auto table = qm::NgramTable::OpenEncoded(index, 0, rows, c.ple_head_dim, row_bytes,
                                           std::move(decode), error);
  // The table reopened its own descriptors.
  ::close(index);
  ngram_ = std::move(state);
  return table;
}

std::uint64_t Clef2WeightSource::TakeNgramReadFailures() noexcept {
  return ngram_ != nullptr ? ngram_->failures.exchange(0) : 0;
}

std::span<const ::gufo::core::GgufMappedRegion> Clef2WeightSource::Regions(bool mtp) const {
  if (gguf_) return gguf_->Regions(mtp);
  return regions_;
}

void Clef2WeightSource::UploadDone(bool measuring) {
  if (gguf_) gguf_->UploadDone(measuring);
  if (!measuring && !options_.keep_host_tensors) {
    host_.clear();
    host_bytes_ = 0;
  }
}

fx::Tensor Clef2WeightSource::Upload(const qm::TensorRef& tensor, const fx::UploadHint&,
                                     fx::UploadContext& upload) {
  if (tensor.format_state != HeadCaptureState()) {
    upload.Fail("clef2: no upload for encoded tensor " + std::string(tensor.name));
    return {};
  }
  // A token allocation: the head's matrix is never read on the device.
  void* token = nullptr;
  if (!upload.Allocate(&token, 256)) {
    upload.Fail("clef2: head placeholder allocation failed");
    return {};
  }
  if (upload.Measuring()) {
    return {};
  }
  return fx::Tensor(token, GgmlType::kI32, static_cast<std::uint32_t>(tensor.cols),
                    static_cast<std::uint32_t>(tensor.rows), 1, HeadCaptureState());
}

std::uint32_t Clef2WeightSource::NativeContextLength(const std::string& model_path) const {
  try {
    const auto t = TextConfig::FromJson(
        common::ReadJsonFile(std::filesystem::path(model_path) / "config.json", 1U << 20));
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(t.max_position, INT32_MAX));
  } catch (const std::exception&) {
    return 0;
  }
}

std::string Clef2WeightSource::VisionPath(const std::string& model_path) const {
  // The projector sidecar search starts inside the release directory and
  // finds none: the vision tower is not loaded.
  return (std::filesystem::path(model_path) / "config.json").string();
}

bool Clef2WeightSource::HeadRows(std::span<const std::int32_t> token_ids,
                                 std::vector<float>* rows, std::string* error) const {
  if (gguf_ && q8_head_.data != nullptr) {
    const auto width = q8_head_.cols;
    rows->resize(token_ids.size() * width);
    const auto* base = static_cast<const std::uint8_t*>(q8_head_.data);
    for (std::size_t i = 0; i < token_ids.size(); ++i) {
      const auto id = token_ids[i];
      if (id < 0 || static_cast<std::uint64_t>(id) >= q8_head_.rows) {
        if (error) *error = "clef2: token id out of range";
        return false;
      }
      const auto* block = base + id * q8_head_.RowBytes();
      for (std::size_t col = 0; col < width; col += kQ8Block, block += kQ8BlockBytes) {
        _Float16 scale;
        std::memcpy(&scale, block, sizeof(scale));
        for (std::size_t j = 0; j < kQ8Block; ++j) {
          (*rows)[i * width + col + j] =
              static_cast<float>(scale) * static_cast<std::int8_t>(block[2 + j]);
        }
      }
    }
    return true;
  }
  if (!files_) {
    if (error != nullptr) *error = "clef2: weight source not open";
    return false;
  }
  const auto* head = files_->Find(Names::Head());
  if (head == nullptr || head->dtype != st::Dtype::kBF16 || head->shape.size() != 2) {
    if (error != nullptr) *error = "clef2: lm_head.weight is missing or not BF16 [vocab, hidden]";
    return false;
  }
  const std::uint64_t vocab = head->shape[0];
  const std::uint64_t width = head->shape[1];
  rows->assign(token_ids.size() * width, 0.0F);
  const auto* base = reinterpret_cast<const std::uint8_t*>(head->bytes.data());
  for (std::size_t i = 0; i < token_ids.size(); ++i) {
    const std::int32_t id = token_ids[i];
    if (id < 0 || static_cast<std::uint64_t>(id) >= vocab) {
      if (error != nullptr) *error = "clef2: token id " + std::to_string(id) + " out of range";
      return false;
    }
    DecodeBf16Row(base + static_cast<std::uint64_t>(id) * width * 2,
                  static_cast<std::uint32_t>(width), rows->data() + i * width);
  }
  return true;
}

}  // namespace clef2::trunk
