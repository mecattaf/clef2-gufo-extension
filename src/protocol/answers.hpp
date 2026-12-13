// SPDX-License-Identifier: MIT
// systemone_answer and the response body of systemone().
#pragma once

#include "protocol/encode.hpp"
#include "protocol/request.hpp"

#include <cstddef>
#include <span>
#include <string>
#include <vector>

namespace clef2 {

// Python round(x, 4) of a double.
double PythonRound4(double x);
// Python repr(float) (shortest round-trip, 1.0 not 1).
std::string PythonFloat(double x);
// float32 softmax of one question's logits, widened to double as .tolist() does.
std::vector<double> SoftmaxF32(std::span<const float> logits);

// Builds the response body as compact JSON text:
// {"model":..., "answers":{id: answer...}, "usage":{"input_tokens":n,"output_tokens":0}}.
// logits holds one vector per question, in request order, one value per option in
// prompt order (encoded.option_ids).
bool BuildResponse(const Request& request, const EncodedRecord& encoded,
                   std::span<const std::vector<float>> logits, std::string* body,
                   std::string* error);

}  // namespace clef2
