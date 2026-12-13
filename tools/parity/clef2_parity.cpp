// SPDX-License-Identifier: MIT
// clef2_parity: runs the fixture requests through the provider's runner on the
// GPU and compares with the CPU reference. Test-role executable, run by hand
// by the hardware round (see tools/parity/README.md).
//
//   clef2_parity --model DIR --fixtures tests/fixtures/requests.json
//                --tokens tests/fixtures/tokens.json --reference DIR --out DIR
//                [--dump-hidden] [--context N] [--margin 0.10]
//                [--max-prob-diff 0.05] [--mean-prob-diff 0.015]
//
// Gates (plan section 1): G1 ids and spans equal; G3 argmax agreement on
// questions whose reference top-2 probability margin is >= --margin, max and
// mean absolute probability difference within the thresholds; G4 is reported
// only. Exit 0 when G1 and G3 hold, 1 when one fails, 2 on a usage or setup
// error, 77 (skipped) when --model is absent.
#include <gufo/ext/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "protocol/answers.hpp"
#include "runner.hpp"

namespace fs = std::filesystem;
using Value = gufo::json::Value;

namespace {
struct Args {
  std::string model, fixtures, tokens, reference, out;
  bool dump_hidden = false;
  std::uint32_t context = 16384;
  double margin = 0.10, max_prob_diff = 0.05, mean_prob_diff = 0.015;
};

bool ReadFile(const fs::path& path, std::string* text) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  std::stringstream buffer;
  buffer << in.rdbuf();
  *text = buffer.str();
  return true;
}
bool WriteFile(const fs::path& path, const std::string& bytes) {
  std::error_code ec;
  fs::create_directories(path.parent_path(), ec);
  std::ofstream out(path, std::ios::binary);
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  return static_cast<bool>(out);
}
bool ReadJson(const fs::path& path, Value* value, std::string* error) {
  std::string text;
  if (!ReadFile(path, &text)) {
    *error = "cannot read " + path.string();
    return false;
  }
  try {
    *value = gufo::json::parse(text);
    return true;
  } catch (const std::exception& exception) {
    *error = path.string() + ": " + exception.what();
    return false;
  }
}
Value Number(double x) { return Value(std::isfinite(x) ? x : 0.0); }

std::vector<float> ReadFloats(const fs::path& path) {
  std::string bytes;
  std::vector<float> out;
  if (!ReadFile(path, &bytes) || bytes.size() % sizeof(float) != 0) return out;
  out.resize(bytes.size() / sizeof(float));
  std::memcpy(out.data(), bytes.data(), bytes.size());
  return out;
}

// Reference logits: <reference>/<id>/logits.json = {"questions":[{"id","option_ids","logits"}]}
// (the per-record shape of tests/fixtures/answers.json); or, when absent,
// <reference>/answers.json in the fixture shape with a "records" array.
bool LoadReferenceQuestions(const fs::path& reference, const std::string& id, Value* questions) {
  std::string error;
  Value doc;
  if (ReadJson(reference / id / "logits.json", &doc, &error)) {
    if (const Value* q = doc.find("questions")) { *questions = *q; return true; }
  }
  if (ReadJson(reference / "answers.json", &doc, &error)) {
    if (const Value* records = doc.find("records"))
      for (const Value& record : records->items())
        if (record.member_str("id") == id)
          if (const Value* q = record.find("questions")) { *questions = *q; return true; }
  }
  return false;
}

std::vector<float> FloatsOf(const Value& array) {
  std::vector<float> out;
  for (const Value& x : array.items()) out.push_back(static_cast<float>(x.as_double()));
  return out;
}

bool SameSpan(const Value& span, std::pair<std::uint32_t, std::uint32_t> got) {
  return span.is_array() && span.size() == 2 && span.items()[0].as_size() == got.first &&
         span.items()[1].as_size() == got.second;
}
}  // namespace

int main(int argc, char** argv) {
  Args args;
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (flag == "--model") args.model = next();
    else if (flag == "--fixtures") args.fixtures = next();
    else if (flag == "--tokens") args.tokens = next();
    else if (flag == "--reference") args.reference = next();
    else if (flag == "--out") args.out = next();
    else if (flag == "--dump-hidden") args.dump_hidden = true;
    else if (flag == "--context") args.context = static_cast<std::uint32_t>(std::atoi(next().c_str()));
    else if (flag == "--margin") args.margin = std::atof(next().c_str());
    else if (flag == "--max-prob-diff") args.max_prob_diff = std::atof(next().c_str());
    else if (flag == "--mean-prob-diff") args.mean_prob_diff = std::atof(next().c_str());
    else { std::cerr << "clef2_parity: unknown argument " << flag << '\n'; return 2; }
  }
  if (args.model.empty()) {
    std::cout << "clef2_parity: no --model; skipped\n";
    return 77;
  }
  if (args.fixtures.empty() || args.tokens.empty() || args.out.empty()) {
    std::cerr << "clef2_parity: --fixtures, --tokens and --out are required\n";
    return 2;
  }

  std::string error;
  Value fixtures, tokens;
  if (!ReadJson(args.fixtures, &fixtures, &error) || !ReadJson(args.tokens, &tokens, &error)) {
    std::cerr << "clef2_parity: " << error << '\n';
    return 2;
  }
  const Value* token_records = tokens.find("records");
  if (!fixtures.is_array() || token_records == nullptr) {
    std::cerr << "clef2_parity: unexpected fixture layout\n";
    return 2;
  }

  clef2::RunnerOptions options;
  options.model_dir = args.model;
  options.context = args.context;
  auto runner = clef2::Runner::Create(options, &error);
  if (!runner) {
    std::cerr << "clef2_parity: load failed: " << error << '\n';
    return 2;
  }

  bool g1_ok = true;
  std::size_t g3_questions = 0, g3_agree = 0, g3_checked = 0, prob_count = 0;
  double max_diff = 0, sum_diff = 0, cos_sum = 0, cos_min = 2;
  struct {
    std::size_t questions = 0, checked = 0, agree = 0, count = 0;
    double max = 0, sum = 0;
  } f;  // against the reference's logits_f32_head (reported only)
  std::size_t cos_count = 0;
  Value per_request = Value::array(), table = Value::array();

  for (const Value& fixture : fixtures.items()) {
    const std::string id = fixture.member_str("id");
    Value row = Value::object();
    row["id"] = id;
    Value request = Value::object();
    for (const auto& [key, value] : fixture.members())
      if (key != "id") request[key] = value;
    const fs::path out_dir = fs::path(args.out) / id;

    const bool want_hidden = args.dump_hidden || (!args.reference.empty() &&
                                                  fs::exists(fs::path(args.reference) / id / "hidden.f32"));
    clef2::Outcome outcome;
    const auto failure = runner->Run(request, want_hidden, &outcome, &error);
    if (failure != clef2::Failure::kNone) {
      g1_ok = false;
      row["error"] = error;
      per_request.push_back(row);
      std::cerr << "clef2_parity: " << id << ": " << error << '\n';
      continue;
    }

    // G1: ids and spans against tokens.json.
    const Value* record = nullptr;
    for (const Value& r : token_records->items())
      if (r.member_str("id") == id) record = &r;
    bool ids_equal = false, spans_equal = false;
    if (record != nullptr) {
      const Value* ref_ids = record->find("input_ids");
      ids_equal = ref_ids != nullptr && ref_ids->size() == outcome.encoded.ids.size();
      if (ids_equal)
        for (std::size_t i = 0; i < ref_ids->size(); ++i)
          if (ref_ids->items()[i].as_double() != static_cast<double>(outcome.encoded.ids[i])) { ids_equal = false; break; }
      const Value* ref_questions = record->find("questions");
      spans_equal = ref_questions != nullptr && ref_questions->size() == outcome.encoded.spans.size();
      if (spans_equal)
        for (std::size_t q = 0; q < ref_questions->size() && spans_equal; ++q) {
          const Value& rq = ref_questions->items()[q];
          const auto& got = outcome.encoded.spans[q];
          const Value* option_spans = rq.find("option_spans");
          spans_equal = static_cast<int>(rq.member_double("type_id", -1)) == got.type &&
                        rq.find("question_span") && SameSpan(*rq.find("question_span"), got.question) &&
                        option_spans && option_spans->size() == got.options.size();
          for (std::size_t o = 0; spans_equal && o < got.options.size(); ++o)
            spans_equal = SameSpan(option_spans->items()[o], got.options[o]);
        }
    }
    row["ids_equal"] = ids_equal;
    row["spans_equal"] = spans_equal;
    row["tokens"] = static_cast<double>(outcome.stats.tokens);
    row["trunk_seconds"] = Number(outcome.stats.trunk_seconds);
    row["head_seconds"] = Number(outcome.stats.head_seconds);
    if (!ids_equal || !spans_equal) g1_ok = false;

    // Outputs.
    Value logits_doc = Value::object();
    Value questions_out = Value::array();
    for (std::size_t q = 0; q < outcome.logits.size(); ++q) {
      Value entry = Value::object();
      entry["id"] = outcome.encoded.question_ids[q];
      Value option_ids = Value::array(), logits = Value::array(), probs = Value::array();
      const auto probabilities = clef2::SoftmaxF32(outcome.logits[q]);
      for (std::size_t o = 0; o < outcome.logits[q].size(); ++o) {
        option_ids.push_back(outcome.encoded.option_ids[q][o]);
        logits.push_back(Number(outcome.logits[q][o]));
        probs.push_back(Number(probabilities[o]));
      }
      entry["option_ids"] = option_ids;
      entry["logits"] = logits;
      entry["probabilities"] = probs;
      questions_out.push_back(entry);
    }
    logits_doc["questions"] = questions_out;
    WriteFile(out_dir / "logits.json", logits_doc.dump() + "\n");
    WriteFile(out_dir / "answers.json", outcome.response + "\n");
    if (args.dump_hidden && !outcome.hidden.empty())
      WriteFile(out_dir / "hidden.f32",
                std::string(reinterpret_cast<const char*>(outcome.hidden.data()),
                            outcome.hidden.size() * sizeof(float)));

    // G3 against the reference logits.
    Value ref_questions;
    if (!args.reference.empty() && LoadReferenceQuestions(args.reference, id, &ref_questions) &&
        ref_questions.size() == outcome.logits.size()) {
      for (std::size_t q = 0; q < outcome.logits.size(); ++q) {
        const Value& rq = ref_questions.items()[q];
        const std::vector<float> ref_logits = FloatsOf(*rq.find("logits"));
        if (ref_logits.size() != outcome.logits[q].size()) { g1_ok = false; continue; }
        const auto ref_p = clef2::SoftmaxF32(ref_logits);
        const auto dev_p = clef2::SoftmaxF32(outcome.logits[q]);
        std::vector<double> sorted = ref_p;
        std::sort(sorted.rbegin(), sorted.rend());
        const double margin = sorted.size() > 1 ? sorted[0] - sorted[1] : 1.0;
        const auto ref_top = std::max_element(ref_p.begin(), ref_p.end()) - ref_p.begin();
        const auto dev_top = std::max_element(dev_p.begin(), dev_p.end()) - dev_p.begin();
        double q_max = 0, q_sum = 0;
        for (std::size_t o = 0; o < ref_p.size(); ++o) {
          const double d = std::abs(ref_p[o] - dev_p[o]);
          q_max = std::max(q_max, d);
          q_sum += d;
          max_diff = std::max(max_diff, d);
          sum_diff += d;
          ++prob_count;
        }
        const bool counted = margin >= args.margin;
        ++g3_questions;
        if (counted) { ++g3_checked; if (ref_top == dev_top) ++g3_agree; }
        Value line = Value::object();
        line["request"] = id;
        line["question"] = outcome.encoded.question_ids[q];
        line["reference_margin"] = Number(margin);
        line["counted_for_argmax"] = counted;
        line["argmax_agrees"] = ref_top == dev_top;
        line["max_abs_prob_diff"] = Number(q_max);
        line["mean_abs_prob_diff"] = Number(q_sum / static_cast<double>(ref_p.size()));
        // Reported only: the same comparison against the reference's float32 head on the
        // same reference hidden state (the head arithmetic the device runs).
        if (const Value* f32 = rq.find("logits_f32_head")) {
          const std::vector<float> f_logits = FloatsOf(*f32);
          if (f_logits.size() == outcome.logits[q].size()) {
            const auto f_p = clef2::SoftmaxF32(f_logits);
            std::vector<double> f_sorted = f_p;
            std::sort(f_sorted.rbegin(), f_sorted.rend());
            const double f_margin = f_sorted.size() > 1 ? f_sorted[0] - f_sorted[1] : 1.0;
            const auto f_top = std::max_element(f_p.begin(), f_p.end()) - f_p.begin();
            double fq_max = 0;
            for (std::size_t o = 0; o < f_p.size(); ++o) {
              const double d = std::abs(f_p[o] - dev_p[o]);
              fq_max = std::max(fq_max, d);
              f.max = std::max(f.max, d);
              f.sum += d;
              ++f.count;
            }
            ++f.questions;
            if (f_margin >= args.margin) { ++f.checked; if (f_top == dev_top) ++f.agree; }
            line["f32_head_argmax_agrees"] = f_top == dev_top;
            line["f32_head_max_abs_prob_diff"] = Number(fq_max);
          }
        }
        table.push_back(line);
      }
    }

    // G4: per-position cosine of final hidden states (reported only).
    if (!args.reference.empty() && !outcome.hidden.empty()) {
      const auto ref_hidden = ReadFloats(fs::path(args.reference) / id / "hidden.f32");
      if (ref_hidden.size() == outcome.hidden.size()) {
        const std::size_t tokens_n = outcome.stats.tokens;
        double req_sum = 0, req_min = 2;
        for (std::size_t t = 0; t < tokens_n; ++t) {
          double dot = 0, na = 0, nb = 0;
          for (std::size_t d = 0; d < 2048; ++d) {
            const double a = outcome.hidden[t * 2048 + d], b = ref_hidden[t * 2048 + d];
            dot += a * b; na += a * a; nb += b * b;
          }
          const double cosine = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
          req_sum += cosine; req_min = std::min(req_min, cosine);
          cos_sum += cosine; cos_min = std::min(cos_min, cosine); ++cos_count;
        }
        row["hidden_cosine_mean"] = Number(req_sum / static_cast<double>(tokens_n));
        row["hidden_cosine_min"] = Number(req_min);
      }
    }
    per_request.push_back(row);
  }

  const bool g3_have = g3_questions > 0;
  const double mean_diff = prob_count ? sum_diff / static_cast<double>(prob_count) : 0.0;
  const bool g3_ok = g3_have && g3_agree == g3_checked && max_diff <= args.max_prob_diff &&
                     mean_diff <= args.mean_prob_diff;
  Value g1 = Value::object();
  g1["pass"] = g1_ok;
  Value g3 = Value::object();
  g3["have_reference"] = g3_have;
  g3["pass"] = g3_ok;
  g3["questions"] = g3_questions;
  g3["questions_with_margin"] = g3_checked;
  g3["argmax_agree"] = g3_agree;
  g3["max_abs_prob_diff"] = Number(max_diff);
  g3["mean_abs_prob_diff"] = Number(mean_diff);
  g3["thresholds"] = Value::object();
  g3["thresholds"]["margin"] = args.margin;
  g3["thresholds"]["max_abs_prob_diff"] = args.max_prob_diff;
  g3["thresholds"]["mean_abs_prob_diff"] = args.mean_prob_diff;
  g3["table"] = table;
  Value g3f = Value::object();
  g3f["note"] = "reported only: same comparison against the reference float32 head (logits_f32_head)";
  g3f["questions"] = f.questions;
  g3f["questions_with_margin"] = f.checked;
  g3f["argmax_agree"] = f.agree;
  g3f["max_abs_prob_diff"] = Number(f.max);
  g3f["mean_abs_prob_diff"] = Number(f.count ? f.sum / static_cast<double>(f.count) : 0.0);
  Value g4 = Value::object();
  g4["positions"] = cos_count;
  if (cos_count) {
    g4["cosine_mean"] = Number(cos_sum / static_cast<double>(cos_count));
    g4["cosine_min"] = Number(cos_min);
  }
  Value metrics = Value::object();
  metrics["model"] = args.model;
  metrics["context"] = static_cast<double>(args.context);
  metrics["G1"] = g1;
  metrics["G3"] = g3;
  metrics["G3_f32_head"] = g3f;
  metrics["G4"] = g4;
  metrics["requests"] = per_request;
  WriteFile(fs::path(args.out) / "metrics.json", metrics.dump() + "\n");
  std::cout << "clef2_parity: G1 " << (g1_ok ? "pass" : "FAIL") << ", G3 "
            << (g3_have ? (g3_ok ? "pass" : "FAIL") : "no reference") << " (" << g3_agree << "/"
            << g3_checked << " argmax, max " << max_diff << ", mean " << mean_diff << "), G4 "
            << (cos_count ? "reported" : "not computed") << "; metrics in " << args.out << "/metrics.json\n";
  return (g1_ok && (args.reference.empty() || g3_ok)) ? 0 : 1;
}
