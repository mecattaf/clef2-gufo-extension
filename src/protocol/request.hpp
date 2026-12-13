// SPDX-License-Identifier: MIT
// SystemOne request parsing and validation, as systemone() in
// joint_schema_model.py does it.
#pragma once

#include "json_python.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace clef2 {

enum class QuestionType : int { kNoul = 0, kChoice = 1, kScore = 2 };

struct Question {
  std::string id;
  QuestionType type = QuestionType::kNoul;
  std::string type_name;
  // The question object as sent: "instructions" and "criteria" are read from it
  // with insertion order preserved.
  Value json;
};

struct Request {
  std::string model;
  Value state;
  std::vector<Question> questions;  // request order
};

// Parses a request body. On failure returns false and sets *error to the
// message of the ValueError systemone() would raise (or, for media, the
// unsupported-input message).
bool ParseRequest(std::string_view body, Request* out, std::string* error);
bool ParseRequestValue(const Value& root, Request* out, std::string* error);

// Python truthiness of a parsed JSON value.
bool Truthy(const Value& value);

inline constexpr const char* kMediaUnsupported =
    "image and video input are not supported in clef2 0.1.0";

}  // namespace clef2
