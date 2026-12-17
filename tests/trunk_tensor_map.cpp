// SPDX-License-Identifier: MIT
// clef2.tensor_map: every tensor name of the official release's
// model.safetensors.index.json is bound to an engine descriptor, is a part or
// constant of the PLE n-gram table, or lies under a skipped prefix (vision
// tower, MTP block); none is unknown and no bound name is missing. When
// CLEF2_MODEL_DIR also holds the shard files, every mapped tensor's dtype and
// shape are checked against its safetensors header, the engine Config is
// built and validated, and the qwen4_35b_a3b traits accept it.
// Exit 77 (skipped) without CLEF2_MODEL_DIR.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <gufo/ext/families/qwen/models/qwen4_35b_a3b/traits.hpp>
#include <map>
#include <set>
#include <string>

#include "common/safetensors_files.hpp"
#include "trunk/tensor_map.hpp"
#include "trunk/weight_source.hpp"

namespace {

int failures = 0;

void Check(bool ok, const std::string& what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++failures;
  }
}

void ValueOrderChecks() {
  using clef2::trunk::ValueHeadOrder;
  // Flash-Next: 16 key heads, 48 value heads (grouped v = g*3 + r, tiled
  // v = r*16 + g), as the exl3 extension documents.
  const auto fn = ValueHeadOrder(16, 48);
  Check(fn.size() == 48 && fn[0] == 0 && fn[1] == 3 && fn[16] == 1 && fn[47] == 47,
        "value head order 16/48");
  // Qwen4 geometry: 16 key heads, 32 value heads.
  const auto q4 = ValueHeadOrder(16, 32);
  std::set<std::uint32_t> seen(q4.begin(), q4.end());
  Check(q4.size() == 32 && seen.size() == 32, "value head order 16/32 is a permutation");
  for (std::uint32_t j = 0; j < 32; ++j) {
    // Runtime head j reads key head j % 16; checkpoint head h reads h / 2.
    Check(q4[j] / 2 == j % 16, "runtime head " + std::to_string(j) + " keeps its key head");
  }
}

std::uint16_t Bf16At(const void* base, std::size_t i) {
  std::uint16_t v = 0;
  std::memcpy(&v, static_cast<const std::uint8_t*>(base) + 2 * i, 2);
  return v;
}

float F32At(const void* base, std::size_t i) {
  float v = 0;
  std::memcpy(&v, static_cast<const std::uint8_t*>(base) + 4 * i, 4);
  return v;
}

/// The weight source's BindTrunk against the release, without the routed
/// gate/up conversion: every descriptor binds, the traits accept the
/// weights, and the conversions (value-head order, norm fold, A) hold on
/// sampled elements.
void BindChecks(const std::filesystem::path& dir, const clef2::trunk::TextConfig& text,
                const clef2::common::SafetensorsFiles& st) {
  namespace tr = clef2::trunk;
  tr::WeightSourceOptions options;
  options.skip_routed_experts = true;
  tr::Clef2WeightSource source(options);
  std::string error;
  if (!source.Open(dir.string(), "", &error)) {
    Check(false, "weight source open: " + error);
    return;
  }
  gufo::models::qwen4exp::ModelWeights w;
  if (!source.BindTrunk(&w, &error)) {
    Check(false, "BindTrunk: " + error);
    return;
  }
  Check(w.layers.size() == text.num_layers, "layer count");
  Check(w.output.format_state == tr::HeadCaptureState() && w.output.data == nullptr,
        "the head carries only the capture state");
  Check(gufo::models::qwen4_35b_a3b::Traits().AcceptsConfig(w.config, &error),
        "traits reject the bound Config: " + error);
  Check(gufo::models::qwen4_35b_a3b::Traits().AcceptsWeights(w, nullptr, &error),
        "traits reject the bound weights: " + error);
  Check(w.config.ple_layer == 1 && w.layers[1].ple_key.type == gufo::core::GgmlType::kQ8_0,
        "PLE bound at layer 1");
  // Value-head order, layer 0 (linear): runtime head j of in_proj_z is
  // checkpoint head order[j]; the q|k rows of in_proj_qkv keep their place.
  const auto order = tr::ValueHeadOrder(text.linear_k_heads, text.linear_v_heads);
  const auto& z = st.Require(tr::Names::Layer(0, "linear_attn.in_proj_z.weight"));
  const auto& qkv = st.Require(tr::Names::Layer(0, "linear_attn.in_proj_qkv.weight"));
  const auto& l0 = w.layers[0];
  const std::size_t hd = text.linear_value_head_dim;
  const std::size_t cols = text.hidden;
  bool reordered = l0.linear && l0.ssm_gate.type == gufo::core::GgmlType::kBF16;
  for (std::size_t j = 0; j < order.size() && reordered; ++j) {
    for (std::size_t c : {std::size_t{0}, cols / 2, cols - 1}) {
      reordered = reordered && Bf16At(l0.ssm_gate.data, (j * hd + 3) * cols + c) ==
                                   Bf16At(z.bytes.data(), (order[j] * hd + 3) * cols + c);
      const std::size_t qk = 2ULL * text.KeyDim();
      reordered = reordered &&
                  Bf16At(l0.ssm_qkv.data, (qk + j * hd + 5) * cols + c) ==
                      Bf16At(qkv.bytes.data(), (qk + order[j] * hd + 5) * cols + c) &&
                  Bf16At(l0.ssm_qkv.data, (j * 7) * cols + c) ==
                      Bf16At(qkv.bytes.data(), (j * 7) * cols + c);
    }
  }
  Check(reordered, "DeltaNet value-head reorder (in_proj_z, in_proj_qkv)");
  // A = -exp(A_log) in runtime order; (1 + w) folds; linear_attn.norm as stored.
  const auto& a_log = st.Require(tr::Names::Layer(0, "linear_attn.A_log"));
  bool a_ok = l0.ssm_a.type == gufo::core::GgmlType::kF32;
  for (std::size_t j = 0; j < order.size() && a_ok; ++j) {
    const float want = -std::exp(clef2::common::Bf16ToFloat(Bf16At(a_log.bytes.data(), order[j])));
    a_ok = std::fabs(F32At(l0.ssm_a.data, j) - want) <= 1e-6F * std::fabs(want);
  }
  Check(a_ok, "A = -exp(A_log) in runtime head order");
  const auto& qn = st.Require(tr::Names::Layer(3, "self_attn.q_norm.weight"));
  Check(F32At(w.layers[3].attn_q_norm.data, 7) ==
            1.0F + clef2::common::Bf16ToFloat(Bf16At(qn.bytes.data(), 7)),
        "q_norm (1 + w) fold");
  const auto& gn = st.Require(tr::Names::Layer(0, "linear_attn.norm.weight"));
  Check(F32At(l0.ssm_norm.data, 9) == clef2::common::Bf16ToFloat(Bf16At(gn.bytes.data(), 9)),
        "linear_attn.norm not folded");
  Check(w.layers[0].ffn_gate_exps.experts == text.experts &&
            w.layers[0].ffn_down_exps.type == gufo::core::GgmlType::kBF16 &&
            w.layers[0].ffn_down_exps.experts == text.experts,
        "routed expert descriptors");
  std::printf("clef2.tensor_map: BindTrunk (routed gate/up skipped) bound %zu layers, %.2f GB host "
              "conversions; traits accept the weights\n",
              w.layers.size(), static_cast<double>(source.HostBytes()) / 1e9);
}

}  // namespace

int main() {
  ValueOrderChecks();
  const char* dir_env = std::getenv("CLEF2_MODEL_DIR");
  if (dir_env == nullptr || *dir_env == '\0') {
    std::printf("clef2.tensor_map: CLEF2_MODEL_DIR not set; value-order checks only: %s\n",
                failures == 0 ? "ok" : "FAILED");
    return failures != 0 ? 1 : 77;
  }
  const std::filesystem::path dir(dir_env);
  namespace tr = clef2::trunk;
  try {
    const auto text = tr::TextConfig::FromJson(clef2::common::ReadJsonFile(dir / "config.json", 1U << 20));
    const auto map = tr::TensorMap::Build(text);
    {
      // The kernel geometry needs no shard: config.json alone must map onto
      // a geometry the host's Qwen4-35B-A3B traits accept.
      std::string error;
      const auto config = tr::EngineConfig(text, nullptr, &error);
      Check(config.has_value(), "engine Config from config.json: " + error);
      if (config) {
        Check(gufo::models::qwen4_35b_a3b::Traits().AcceptsConfig(*config, &error),
              "qwen4_35b_a3b traits reject config.json: " + error);
        std::printf("clef2.tensor_map: config.json geometry accepted by the qwen4_35b_a3b traits\n");
      }
    }
    if (std::filesystem::is_regular_file(dir / "clef2-q8.gguf")) {
      std::string error;
      tr::Clef2WeightSource source;
      tr::qm::ModelWeights w;
      if (!source.Open(dir.string(), {}, &error) || !source.BindTrunk(&w, &error)) {
        std::fprintf(stderr, "FAIL: Q8 binding: %s\n", error.c_str());
        return 1;
      }
      Check(w.output.format_state == tr::HeadCaptureState(), "missing Q8 capture state");
      Check(w.ple_table.rows >= w.config.ple_rows, "short Q8 n-gram table");
      std::vector<float> rows;
      const std::int32_t ids[] = {0, 248319};
      Check(source.HeadRows(ids, &rows, &error) && rows.size() == 4096, "Q8 output rows");
      const std::int32_t bad[] = {-1, 248320};
      for (auto id : bad)
        Check(!source.HeadRows({&id, 1}, &rows, &error), "accepted out-of-range Q8 token");
      return failures ? 1 : 0;
    }
    const auto index =
        clef2::common::ReadJsonFile(dir / "model.safetensors.index.json", 64U << 20);
    const auto* weight_map = index.find("weight_map");
    if (weight_map == nullptr || !weight_map->is_object()) {
      std::fprintf(stderr, "FAIL: index has no weight_map\n");
      return 1;
    }
    std::map<std::string, std::size_t> roles;
    std::set<std::string> names;
    std::set<std::string> files;
    std::size_t unknown = 0;
    for (const auto& [name, file] : weight_map->members()) {
      names.insert(name);
      files.insert(file.str());
      const auto role = map.Classify(name);
      if (!role) {
        if (unknown < 20) std::fprintf(stderr, "unknown tensor: %s\n", name.c_str());
        ++unknown;
        continue;
      }
      ++roles[std::string(tr::RoleName(*role))];
    }
    Check(unknown == 0, std::to_string(unknown) + " unknown tensor names");
    std::size_t missing = 0;
    for (const auto& entry : map.Entries()) {
      if (names.count(entry.name) == 0) {
        if (missing < 20) std::fprintf(stderr, "missing tensor: %s\n", entry.name.c_str());
        ++missing;
      }
    }
    Check(missing == 0, std::to_string(missing) + " mapped names absent from the index");
    std::printf("clef2.tensor_map: %zu names, %zu files:", names.size(), files.size());
    for (const auto& [role, count] : roles) std::printf(" %s=%zu", role.c_str(), count);
    std::printf(" unknown=%zu missing=%zu\n", unknown, missing);

    bool all_files = true;
    for (const auto& f : files) all_files = all_files && std::filesystem::is_regular_file(dir / f);
    if (!all_files) {
      std::printf("clef2.tensor_map: shard files not present; headers not checked\n");
      return failures != 0 ? 1 : 0;
    }
    // Headers: dtype and shape of every mapped tensor.
    const auto st = clef2::common::SafetensorsFiles::FromIndex(dir);
    std::size_t checked = 0;
    for (const auto& entry : map.Entries()) {
      const auto* t = st.Find(entry.name);
      if (t == nullptr) continue;  // already reported as missing
      const std::vector<std::uint64_t> shape(t->shape.begin(), t->shape.end());
      const bool ok = tr::ShapeMatches(shape, entry.shape) ||
                      (!entry.alt_shape.empty() && tr::ShapeMatches(shape, entry.alt_shape));
      Check(ok, entry.name + " is " + t->Describe() + ", expected " + tr::ShapeString(entry.shape));
      ++checked;
    }
    std::printf("clef2.tensor_map: %zu headers checked\n", checked);
    // Zero-centred norm gammas are what the (1 + w) fold assumes: report means.
    for (const auto& name : {tr::Names::HeadMixer("hc_norm.weight"),
                             tr::Names::Layer(3, "self_attn.q_norm.weight"),
                             tr::Names::Layer(0, "linear_attn.norm.weight")}) {
      if (const auto* t = st.Find(name); t != nullptr && t->dtype == gufo::safetensors::Dtype::kBF16) {
        double sum = 0;
        const auto* p = reinterpret_cast<const std::uint16_t*>(t->bytes.data());
        for (std::uint64_t i = 0; i < t->Elements(); ++i) sum += clef2::common::Bf16ToFloat(p[i]);
        std::printf("clef2.tensor_map: mean(%s) = %.4f\n", name.c_str(), sum / t->Elements());
      }
    }
    std::string error;
    const auto config = tr::EngineConfig(text, &st, &error);
    Check(config.has_value(), "engine Config: " + error);
    if (config) {
      Check(gufo::models::qwen4_35b_a3b::Traits().AcceptsConfig(*config, &error),
            "qwen4_35b_a3b traits reject the Config: " + error);
      std::uint64_t rows = 0;
      for (std::uint32_t p = 0; p < text.split_ngram_parts; ++p) {
        rows += st.Require(tr::Names::NgramPart(text.ple_layers.front(), p)).shape[0];
      }
      Check(rows >= config->ple_rows, "n-gram table rows " + std::to_string(rows) +
                                          " < hashed rows " + std::to_string(config->ple_rows));
      std::printf("clef2.tensor_map: n-gram rows %llu, hashed rows %llu\n",
                  static_cast<unsigned long long>(rows),
                  static_cast<unsigned long long>(config->ple_rows));
    }
    BindChecks(dir, text, st);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
  std::printf("clef2.tensor_map: %s\n", failures == 0 ? "ok" : "FAILED");
  return failures != 0 ? 1 : 0;
}
