// SPDX-License-Identifier: MIT
#include "protocol/answers.hpp"

#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>

namespace clef2 {

double PythonRound4(double x) {
  if (!std::isfinite(x)) return x;
  // printf rounds the exact binary value correctly (ties to even), as Python's
  // dtoa-based round() does.
  char buffer[400];
  std::snprintf(buffer, sizeof(buffer), "%.4f", x);
  return std::strtod(buffer, nullptr);
}

std::string PythonFloat(double x) {
  if (std::isnan(x)) return "NaN";
  if (std::isinf(x)) return x < 0 ? "-Infinity" : "Infinity";
  char buffer[128];
  const auto result = std::to_chars(buffer, buffer + sizeof(buffer), x, std::chars_format::scientific);
  std::string text(buffer, result.ptr);
  const auto marker = text.find('e');
  const int exponent = std::stoi(text.substr(marker + 1));
  std::string mantissa = text.substr(0, marker);
  const bool negative = !mantissa.empty() && mantissa.front() == '-';
  if (negative) mantissa.erase(0, 1);
  const std::string sign = negative ? "-" : "";
  if (exponent < -4 || exponent >= 16) {
    std::string digits = std::to_string(std::abs(exponent));
    if (digits.size() < 2) digits.insert(0, 2 - digits.size(), '0');
    return sign + mantissa + "e" + (exponent < 0 ? "-" : "+") + digits;
  }
  const auto point = mantissa.find('.');
  if (point != std::string::npos) mantissa.erase(point, 1);
  const int decimal = exponent + 1;
  if (decimal <= 0) return sign + "0." + std::string(static_cast<std::size_t>(-decimal), '0') + mantissa;
  if (static_cast<std::size_t>(decimal) >= mantissa.size()) {
    return sign + mantissa + std::string(static_cast<std::size_t>(decimal) - mantissa.size(), '0') + ".0";
  }
  mantissa.insert(static_cast<std::size_t>(decimal), 1, '.');
  return sign + mantissa;
}

std::vector<double> SoftmaxF32(std::span<const float> logits) {
  // torch's CPU softmax on float32: subtract the maximum, exponentiate in float
  // (its Sleef expf is within one ulp of the correctly rounded value, which
  // is what a double exp rounded to float gives), sum in eight lanes, then
  // multiply by the float reciprocal of the sum. On the goldens this is bit
  // exact for 22 of 23 questions; the rest differ by one float ulp, far below
  // the four decimals the response keeps.
  std::vector<double> out(logits.size());
  if (logits.empty()) return out;
  float peak = logits[0];
  for (const float v : logits) peak = v > peak ? v : peak;
  std::vector<float> e(logits.size());
  float lanes[8] = {};
  for (std::size_t i = 0; i < logits.size(); ++i) {
    e[i] = static_cast<float>(std::exp(static_cast<double>(logits[i] - peak)));
    lanes[i % 8] += e[i];
  }
  float sum = 0.0F;
  for (const float lane : lanes) sum += lane;
  const float inverse = 1.0F / sum;
  for (std::size_t i = 0; i < logits.size(); ++i) out[i] = static_cast<double>(e[i] * inverse);
  return out;
}

namespace {

std::string Quote(const std::string& text) { return Value(text).dump(); }

}  // namespace

bool BuildResponse(const Request& request, const EncodedRecord& encoded,
                   std::span<const std::vector<float>> logits, std::string* body,
                   std::string* error) {
  if (logits.size() != request.questions.size() || encoded.option_ids.size() != logits.size()) {
    *error = "logits do not match the questions";
    return false;
  }
  std::string out = "{\"model\":" + Quote(request.model) + ",\"answers\":{";
  for (std::size_t q = 0; q < request.questions.size(); ++q) {
    const Question& question = request.questions[q];
    const auto& option_ids = encoded.option_ids[q];
    if (logits[q].size() != option_ids.size()) {
      *error = question.id + ": expected " + std::to_string(option_ids.size()) + " logits";
      return false;
    }
    const std::vector<double> probs = SoftmaxF32(logits[q]);
    std::unordered_map<std::string, double> by_option;
    for (std::size_t i = 0; i < option_ids.size(); ++i) by_option[option_ids[i]] = probs[i];
    const Value* criteria = question.json.find("criteria");

    if (q != 0) out.push_back(',');
    out += Quote(question.id) + ":";
    if (question.type == QuestionType::kNoul) {
      out += "{\"type\":\"noul\",\"noul\":" + PythonFloat(PythonRound4(by_option.at("true"))) + "}";
    } else if (question.type == QuestionType::kChoice) {
      // Options in request order; the first maximal one wins, as max() does.
      std::vector<std::string> options;
      for (const auto& [key, unused] : criteria->members()) {
        bool seen = false;
        for (const auto& o : options) seen = seen || o == key;
        if (!seen) options.push_back(key);
      }
      std::string choice = options.front();
      for (const auto& o : options) {
        if (by_option.at(o) > by_option.at(choice)) choice = o;
      }
      out += "{\"type\":\"choice\",\"choice\":" + Quote(choice) +
             ",\"confidence\":" + PythonFloat(PythonRound4(by_option.at(choice))) +
             ",\"probabilities\":{";
      for (std::size_t i = 0; i < options.size(); ++i) {
        if (i != 0) out.push_back(',');
        out += Quote(options[i]) + ":" + PythonFloat(PythonRound4(by_option.at(options[i])));
      }
      out += "}}";
    } else {
      const std::size_t count = criteria->size();
      double expected = 0.0;
      double top = by_option.at("0");
      for (std::size_t i = 0; i < count; ++i) {
        const double p = by_option.at(std::to_string(i));
        expected += static_cast<double>(i) * p;
        if (p > top) top = p;
      }
      out += "{\"type\":\"score\",\"score\":" + PythonFloat(PythonRound4(expected)) +
             ",\"confidence\":" + PythonFloat(PythonRound4(top)) + ",\"legend\":{";
      for (std::size_t i = 0; i < count; ++i) {
        if (i != 0) out.push_back(',');
        out += Quote(std::to_string(i)) + ":" + PythonJson(criteria->items()[i]);
      }
      out += "},\"probabilities\":{";
      for (std::size_t i = 0; i < count; ++i) {
        if (i != 0) out.push_back(',');
        out += Quote(std::to_string(i)) + ":" +
               PythonFloat(PythonRound4(by_option.at(std::to_string(i))));
      }
      out += "}}";
    }
  }
  out += "},\"usage\":{\"input_tokens\":" + std::to_string(encoded.ids.size()) +
         ",\"output_tokens\":0}}";
  *body = std::move(out);
  return true;
}

}  // namespace clef2
