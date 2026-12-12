// SPDX-License-Identifier: MIT
#pragma once
#include <gufo/ext/json.hpp>

#include <string>

namespace clef2 {
using Value = gufo::json::Value;
// Match json.dumps(ensure_ascii=False) for parsed request values, including
// integer-versus-float spelling. PythonDescribe leaves top-level strings verbatim.
std::string PythonJson(const Value& value);
std::string PythonDescribe(const Value& value);
}  // namespace clef2
