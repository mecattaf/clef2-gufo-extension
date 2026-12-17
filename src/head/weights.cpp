// SPDX-License-Identifier: MIT
#include "head/weights.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <set>
#include <stdexcept>
#include <utility>

#include "common/safetensors_files.hpp"

namespace clef2::head {
namespace {

using Shape = std::vector<std::uint64_t>;

struct Expected {
  std::string name;
  Shape shape;
};

std::string Join(const std::vector<std::string>& v) {
  std::string out;
  for (const auto& s : v) out += (out.empty() ? "" : ", ") + s;
  return out;
}


void ExpectNorm(std::vector<Expected>* out, const std::string& prefix, std::uint64_t dim) {
  out->push_back({prefix + ".weight", {dim}});
  out->push_back({prefix + ".bias", {dim}});
}
void ExpectLinear(std::vector<Expected>* out, const std::string& prefix, std::uint64_t o,
                  std::uint64_t i, bool bias = true) {
  out->push_back({prefix + ".weight", {o, i}});
  if (bias) out->push_back({prefix + ".bias", {o}});
}
void ExpectAttention(std::vector<Expected>* out, const std::string& prefix, std::uint64_t w) {
  out->push_back({prefix + ".in_proj_weight", {3 * w, w}});
  out->push_back({prefix + ".in_proj_bias", {3 * w}});
  ExpectLinear(out, prefix + ".out_proj", w, w);
}

std::vector<Expected> ExpectedTensors(const Config& c) {
  const std::uint64_t h = c.hidden_size, w = c.width, f = c.feedforward;
  std::vector<Expected> e;
  ExpectNorm(&e, "hidden_norm", h);
  for (const char* p : {"memory_projection", "question_projection", "option_question_projection",
                        "global_projection", "option_context_projection",
                        "option_lexical_projection"}) {
    ExpectLinear(&e, p, w, h, false);
  }
  e.push_back({"type_embedding.weight", {3, w}});
  for (std::size_t i = 0; i < c.routing_layers; ++i) {
    const std::string p = "evidence_layers." + std::to_string(i);
    ExpectNorm(&e, p + ".query_norm", w);
    ExpectNorm(&e, p + ".memory_norm", w);
    ExpectAttention(&e, p + ".attention", w);
    ExpectNorm(&e, p + ".feedforward_norm", w);
    ExpectLinear(&e, p + ".feedforward.0", f, w);
    ExpectLinear(&e, p + ".feedforward.3", w, f);
  }
  ExpectNorm(&e, "option_summary_norm", w);
  for (std::size_t i = 0; i < c.layers; ++i) {
    const std::string p = "layers." + std::to_string(i);
    ExpectAttention(&e, p + ".self_attn", w);
    ExpectAttention(&e, p + ".multihead_attn", w);
    ExpectLinear(&e, p + ".linear1", f, w);
    ExpectLinear(&e, p + ".linear2", w, f);
    ExpectNorm(&e, p + ".norm1", w);
    ExpectNorm(&e, p + ".norm2", w);
    ExpectNorm(&e, p + ".norm3", w);
  }
  ExpectNorm(&e, "field_norm", w);
  ExpectNorm(&e, "option_norm", w);
  ExpectLinear(&e, "residual_scorer.0", w, 4 * w);
  ExpectLinear(&e, "residual_scorer.3", 1, w);
  for (const char* s : {"prior_logit_scale", "joint_logit_scale", "residual_gate"}) {
    e.push_back({s, {}});
  }
  return e;
}

std::size_t ConfigValue(const gufo::json::Value& v, const char* key, const std::string& path) {
  const auto* m = v.find(key);
  if (m == nullptr || !m->is_number() || m->as_size(0) == 0) {
    throw std::runtime_error(path + ": missing or invalid \"" + key + "\"");
  }
  return m->as_size(0);
}

class Reader {
 public:
  explicit Reader(const common::SafetensorsFiles& files) : files_(files) {}
  std::vector<float> Floats(const std::string& name) const {
    const auto& t = files_.Require(name);
    const std::size_t n = static_cast<std::size_t>(t.Elements());
    std::vector<float> out(n);
    if (t.dtype == gufo::safetensors::Dtype::kF32) {
      std::memcpy(out.data(), t.bytes.data(), n * sizeof(float));
      return out;
    }
    const auto* p = reinterpret_cast<const std::uint8_t*>(t.bytes.data());
    for (std::size_t i = 0; i < n; ++i) {
      const std::uint16_t bits = static_cast<std::uint16_t>(p[2 * i] | (p[2 * i + 1] << 8));
      out[i] = common::Bf16ToFloat(bits);
    }
    return out;
  }
  Norm LoadNorm(const std::string& prefix) const {
    return {Floats(prefix + ".weight"), Floats(prefix + ".bias")};
  }
  Linear LoadLinear(const std::string& prefix, bool bias = true) const {
    Linear l;
    l.weight = Floats(prefix + ".weight");
    if (bias) l.bias = Floats(prefix + ".bias");
    return l;
  }
  Attention LoadAttention(const std::string& prefix) const {
    return {Floats(prefix + ".in_proj_weight"), Floats(prefix + ".in_proj_bias"),
            Floats(prefix + ".out_proj.weight"), Floats(prefix + ".out_proj.bias")};
  }
  float Scalar(const std::string& name) const { return Floats(name).at(0); }

 private:
  const common::SafetensorsFiles& files_;
};

}  // namespace

std::unique_ptr<Weights> LoadWeights(const std::string& model_dir, std::string* error) {
  try {
    const std::filesystem::path dir(model_dir);
    const std::string config_path = (dir / "joint_head_config.json").string();
    const auto json = common::ReadJsonFile(dir / "joint_head_config.json", std::size_t{1} << 16U);
    auto w = std::make_unique<Weights>();
    Config& c = w->config;
    c.hidden_size = ConfigValue(json, "hidden_size", config_path);
    c.width = ConfigValue(json, "width", config_path);
    c.routing_layers = ConfigValue(json, "routing_layers", config_path);
    c.layers = ConfigValue(json, "layers", config_path);
    c.heads = ConfigValue(json, "heads", config_path);
    c.feedforward = ConfigValue(json, "feedforward", config_path);
    if (c.width % c.heads != 0 || c.width / c.heads != 64) {
      throw std::runtime_error(config_path + ": the head kernels need head dimension 64 (width " +
                               std::to_string(c.width) + ", heads " + std::to_string(c.heads) + ")");
    }

    common::SafetensorsFiles files(dir, {"joint_head.safetensors"});
    const bool q8 = std::filesystem::is_regular_file(dir / "clef2-q8.gguf");
    const auto dtype = q8 ? gufo::safetensors::Dtype::kF32 : gufo::safetensors::Dtype::kBF16;
    const auto expected = ExpectedTensors(c);
    std::set<std::string> want;
    std::vector<std::string> bad;
    for (const auto& e : expected) {
      want.insert(e.name);
      const auto* t = files.Find(e.name);
      if (t == nullptr) {
        bad.push_back("missing " + e.name);
      } else if (t->dtype != dtype) {
        bad.push_back(e.name + " is " + t->Describe() + (q8 ? ", expected F32" : ", expected BF16"));
      } else if (!std::equal(t->shape.begin(), t->shape.end(), e.shape.begin(), e.shape.end())) {
        bad.push_back(e.name + " is " + t->Describe() + ", expected a different shape");
      }
    }
    for (const auto& t : files.Tensors()) {
      if (want.count(std::string(t.name)) == 0) bad.push_back("unexpected " + std::string(t.name));
    }
    if (!bad.empty()) {
      throw std::runtime_error("joint_head.safetensors does not match joint_head_config.json: " +
                               Join(bad));
    }

    const Reader r(files);
    w->hidden_norm = r.LoadNorm("hidden_norm");
    w->memory_projection = r.LoadLinear("memory_projection", false);
    w->question_projection = r.LoadLinear("question_projection", false);
    w->option_question_projection = r.LoadLinear("option_question_projection", false);
    w->global_projection = r.LoadLinear("global_projection", false);
    w->option_context_projection = r.LoadLinear("option_context_projection", false);
    w->option_lexical_projection = r.LoadLinear("option_lexical_projection", false);
    w->type_embedding = r.Floats("type_embedding.weight");
    for (std::size_t i = 0; i < c.routing_layers; ++i) {
      const std::string p = "evidence_layers." + std::to_string(i);
      RoutingLayer l;
      l.query_norm = r.LoadNorm(p + ".query_norm");
      l.memory_norm = r.LoadNorm(p + ".memory_norm");
      l.attention = r.LoadAttention(p + ".attention");
      l.feedforward_norm = r.LoadNorm(p + ".feedforward_norm");
      l.ff1 = r.LoadLinear(p + ".feedforward.0");
      l.ff2 = r.LoadLinear(p + ".feedforward.3");
      w->routing.push_back(std::move(l));
    }
    w->option_summary_norm = r.LoadNorm("option_summary_norm");
    for (std::size_t i = 0; i < c.layers; ++i) {
      const std::string p = "layers." + std::to_string(i);
      DecoderLayer l;
      l.self_attn = r.LoadAttention(p + ".self_attn");
      l.cross_attn = r.LoadAttention(p + ".multihead_attn");
      l.ff1 = r.LoadLinear(p + ".linear1");
      l.ff2 = r.LoadLinear(p + ".linear2");
      l.norm1 = r.LoadNorm(p + ".norm1");
      l.norm2 = r.LoadNorm(p + ".norm2");
      l.norm3 = r.LoadNorm(p + ".norm3");
      w->layers.push_back(std::move(l));
    }
    w->field_norm = r.LoadNorm("field_norm");
    w->option_norm = r.LoadNorm("option_norm");
    w->scorer1 = r.LoadLinear("residual_scorer.0");
    w->scorer2 = r.LoadLinear("residual_scorer.3");
    w->prior_logit_scale = r.Scalar("prior_logit_scale");
    w->joint_logit_scale = r.Scalar("joint_logit_scale");
    w->residual_gate = r.Scalar("residual_gate");
    return w;
  } catch (const std::exception& ex) {
    if (error != nullptr) *error = std::string("clef2 head weights: ") + ex.what();
    return nullptr;
  }
}

bool ValidateRequest(const Config& config, std::uint32_t tokens,
                     std::span<const QuestionSpans> questions,
                     std::span<const float> option_lexical_means, std::string* error) {
  auto fail = [&](const std::string& message) {
    if (error != nullptr) *error = "clef2 head: " + message;
    return false;
  };
  if (tokens == 0) return fail("no tokens");
  if (questions.empty()) return fail("no questions");
  auto span_ok = [&](const std::pair<std::uint32_t, std::uint32_t>& s) {
    return s.first < s.second && s.second <= tokens;
  };
  std::size_t options = 0;
  for (std::size_t q = 0; q < questions.size(); ++q) {
    const auto& question = questions[q];
    const std::string where = "question " + std::to_string(q);
    if (question.type < 0 || question.type > 2) return fail(where + ": type outside 0..2");
    if (!span_ok(question.question)) return fail(where + ": bad question span");
    if (question.options.empty()) return fail(where + ": no options");
    for (const auto& o : question.options) {
      if (!span_ok(o)) return fail(where + ": bad option span");
    }
    options += question.options.size();
  }
  if (option_lexical_means.size() != options * config.hidden_size) {
    return fail("expected " + std::to_string(options) + " lexical rows of " +
                std::to_string(config.hidden_size) + " floats, got " +
                std::to_string(option_lexical_means.size()) + " floats");
  }
  return true;
}

}  // namespace clef2::head
