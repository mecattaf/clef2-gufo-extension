// SPDX-License-Identifier: MIT
#include "protocol/request.hpp"

#include <exception>

namespace clef2 {

bool Truthy(const Value& value) {
  if (value.is_null()) return false;
  if (value.is_bool()) return value.as_bool();
  if (value.is_number()) return value.as_double() != 0.0;
  if (value.is_string()) return !value.str().empty();
  return !value.empty();
}

bool ParseRequest(std::string_view body, Request* out, std::string* error) {
  Value root;
  try {
    root = gufo::json::parse(body);
  } catch (const std::exception& e) {
    *error = std::string("invalid JSON request: ") + e.what();
    return false;
  }
  return ParseRequestValue(root, out, error);
}

bool ParseRequestValue(const Value& root, Request* out, std::string* error) {
  if (!root.is_object()) {
    *error = "request must be a JSON object";
    return false;
  }
  for (const char* key : {"images", "videos", "media_kwargs"}) {
    const Value* media = root.find(key);
    if (media != nullptr && Truthy(*media)) {
      *error = kMediaUnsupported;
      return false;
    }
  }
  const Value* model = root.find("model");
  const Value* state = root.find("state");
  if (model == nullptr || !model->is_string() || state == nullptr) {
    *error = "model and state are required";
    return false;
  }
  const Value* questions = root.find("questions");
  if (questions == nullptr || !questions->is_object() || questions->empty()) {
    *error = "at least one question is required";
    return false;
  }
  Request request;
  request.model = model->str();
  request.state = *state;
  for (const auto& [id, question] : questions->members()) {
    if (!question.is_object()) {
      *error = id + ": question must be an object";
      return false;
    }
    const Value* type = question.find("type");
    QuestionType parsed = QuestionType::kNoul;
    if (type != nullptr && type->is_string() && type->str() == "noul") {
      parsed = QuestionType::kNoul;
    } else if (type != nullptr && type->is_string() && type->str() == "choice") {
      parsed = QuestionType::kChoice;
    } else if (type != nullptr && type->is_string() && type->str() == "score") {
      parsed = QuestionType::kScore;
    } else {
      *error = id + ": type must be noul, choice, or score";
      return false;
    }
    const Value* criteria = question.find("criteria");
    if (parsed != QuestionType::kNoul && (criteria == nullptr || !Truthy(*criteria))) {
      *error = id + ": criteria must not be empty";
      return false;
    }
    // The official code iterates choice criteria as a mapping and score criteria
    // as a sequence, and merges noul criteria into a mapping.
    const bool shape_ok =
        parsed == QuestionType::kChoice ? criteria->is_object()
        : parsed == QuestionType::kScore ? criteria->is_array()
        : (criteria == nullptr || !Truthy(*criteria) || criteria->is_object());
    if (!shape_ok) {
      *error = id + (parsed == QuestionType::kChoice
                         ? ": criteria must be an object for a choice question"
                     : parsed == QuestionType::kScore
                         ? ": criteria must be a list for a score question"
                         : ": criteria must be an object");
      return false;
    }
    request.questions.push_back({id, parsed, type->str(), question});
  }
  *out = std::move(request);
  return true;
}

}  // namespace clef2
