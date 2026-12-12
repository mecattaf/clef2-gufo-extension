// SPDX-License-Identifier: MIT
//
// Builds the host QwenTokenizer from the official Cloudflare/clef-2 files:
// tiktoken.model (ranked byte strings) and tokenizer_config.json (names of the
// special tokens above the base vocabulary). The host reads tokenizer.json, so
// the files are first rewritten in memory into the equivalent Qwen4 pipeline
// (no normalizer, the Qwen3.5 split, byte-level BPE with ignore_merges); the
// merges are derived from the ranks the way tiktoken's own converters do.
#include "protocol/tokenizer.hpp"

#include <gufo/ext/json.hpp>

#include <array>
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace clef2 {
namespace {

constexpr std::size_t kBaseTokens = 248044;
constexpr std::size_t kReservedTokens = 276;
constexpr std::size_t kVocabSize = kBaseTokens + kReservedTokens;
constexpr std::size_t kMaxFileBytes = std::size_t{64} << 20U;

bool ReadFile(const std::string& path, std::string* out, std::string* error) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    *error = "cannot open " + path;
    return false;
  }
  std::ostringstream buffer;
  buffer << in.rdbuf();
  *out = buffer.str();
  if (out->size() > kMaxFileBytes) {
    *error = path + " is unexpectedly large";
    return false;
  }
  return true;
}

int Base64Value(unsigned char c) {
  if (c >= 'A' && c <= 'Z') return c - 'A';
  if (c >= 'a' && c <= 'z') return c - 'a' + 26;
  if (c >= '0' && c <= '9') return c - '0' + 52;
  if (c == '+') return 62;
  if (c == '/') return 63;
  return -1;
}

bool Base64Decode(std::string_view text, std::string* out) {
  out->clear();
  std::uint32_t acc = 0;
  int bits = 0;
  for (const char ch : text) {
    if (ch == '=') break;
    const int v = Base64Value(static_cast<unsigned char>(ch));
    if (v < 0) return false;
    acc = (acc << 6U) | static_cast<std::uint32_t>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out->push_back(static_cast<char>((acc >> static_cast<unsigned>(bits)) & 0xFFU));
    }
  }
  return true;
}

// GPT-2 bytes_to_unicode: each byte has one printable code point.
std::array<std::string, 256> ByteSurfaces() {
  std::array<std::string, 256> table;
  std::vector<int> printable;
  const auto in = [](int b, int lo, int hi) { return b >= lo && b <= hi; };
  std::array<bool, 256> direct{};
  for (int b = 0; b < 256; ++b) {
    direct[b] = in(b, '!', '~') || in(b, 0xA1, 0xAC) || in(b, 0xAE, 0xFF);
  }
  int next = 0;
  for (int b = 0; b < 256; ++b) {
    const int cp = direct[b] ? b : 256 + next++;
    std::string s;
    if (cp < 0x80) {
      s.push_back(static_cast<char>(cp));
    } else {
      s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    table[static_cast<std::size_t>(b)] = std::move(s);
  }
  return table;
}

void AppendJsonString(std::string* out, std::string_view text) {
  out->push_back('"');
  for (const char c : text) {
    const auto u = static_cast<unsigned char>(c);
    if (c == '"' || c == '\\') {
      out->push_back('\\');
      out->push_back(c);
    } else if (u < 0x20) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "\\u%04x", u);
      out->append(buf);
    } else {
      out->push_back(c);
    }
  }
  out->push_back('"');
}

// tiktoken's bpe(): merge the cheapest adjacent pair until none ranks below
// max_rank. A token's own merge is the two parts left when max_rank is its rank.
std::vector<std::string_view> SplitToken(
    const std::unordered_map<std::string_view, std::uint32_t>& ranks,
    std::string_view token, std::uint32_t max_rank) {
  std::vector<std::string_view> parts;
  parts.reserve(token.size());
  for (std::size_t i = 0; i < token.size(); ++i) parts.push_back(token.substr(i, 1));
  while (parts.size() > 1) {
    std::size_t best = 0;
    std::uint32_t best_rank = UINT32_MAX;
    std::size_t offset = 0;
    for (std::size_t i = 0; i + 1 < parts.size(); ++i) {
      const std::string_view joined = token.substr(offset, parts[i].size() + parts[i + 1].size());
      const auto it = ranks.find(joined);
      if (it != ranks.end() && it->second < best_rank) {
        best_rank = it->second;
        best = i;
      }
      offset += parts[i].size();
    }
    if (best_rank == UINT32_MAX || best_rank >= max_rank) break;
    std::size_t start = 0;
    for (std::size_t i = 0; i < best; ++i) start += parts[i].size();
    parts[best] = token.substr(start, parts[best].size() + parts[best + 1].size());
    parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(best) + 1);
  }
  return parts;
}

}  // namespace

std::unique_ptr<gufo::tokenization::QwenTokenizer> BuildTokenizer(
    const std::string& model_dir, std::string* error) {
  std::string scratch;
  std::string& err = error != nullptr ? *error : scratch;
  const std::string dir = model_dir.empty() || model_dir.back() == '/' ? model_dir : model_dir + "/";

  std::string model_text;
  std::string config_text;
  if (!ReadFile(dir + "tiktoken.model", &model_text, &err) ||
      !ReadFile(dir + "tokenizer_config.json", &config_text, &err)) {
    return nullptr;
  }

  // Ranked byte strings, one "<base64> <rank>" line each.
  std::vector<std::string> bytes_by_rank;
  {
    std::size_t pos = 0;
    while (pos < model_text.size()) {
      std::size_t end = model_text.find('\n', pos);
      if (end == std::string::npos) end = model_text.size();
      std::string_view line(model_text.data() + pos, end - pos);
      pos = end + 1;
      while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.remove_suffix(1);
      if (line.empty()) continue;
      const auto space = line.find(' ');
      if (space == std::string_view::npos) {
        err = "tiktoken.model has a line without a rank";
        return nullptr;
      }
      std::string decoded;
      if (!Base64Decode(line.substr(0, space), &decoded)) {
        err = "tiktoken.model has invalid base64";
        return nullptr;
      }
      std::size_t rank = 0;
      for (const char c : line.substr(space + 1)) {
        if (c < '0' || c > '9') {
          err = "tiktoken.model has an invalid rank";
          return nullptr;
        }
        rank = rank * 10 + static_cast<std::size_t>(c - '0');
      }
      if (rank != bytes_by_rank.size()) {
        err = "tiktoken.model ranks are not dense and in order";
        return nullptr;
      }
      bytes_by_rank.push_back(std::move(decoded));
    }
  }
  if (bytes_by_rank.size() != kBaseTokens) {
    err = "unexpected Qwen4 base vocabulary size: " + std::to_string(bytes_by_rank.size());
    return nullptr;
  }

  // Special tokens: names from added_tokens_decoder, the rest are reserved slots.
  std::vector<std::string> special_names(kReservedTokens);
  std::string split_regex;
  try {
    const auto config = gufo::json::parse(config_text);
    const auto* decoder = config.find("added_tokens_decoder");
    if (decoder != nullptr && decoder->is_object()) {
      for (const auto& [id_text, entry] : decoder->members()) {
        std::size_t id = 0;
        for (const char c : id_text) {
          if (c < '0' || c > '9') {
            err = "tokenizer_config.json has a non-numeric token id";
            return nullptr;
          }
          id = id * 10 + static_cast<std::size_t>(c - '0');
        }
        const auto* content = entry.find("content");
        if (id < kBaseTokens || id >= kVocabSize || content == nullptr || !content->is_string()) {
          err = "tokenizer_config.json has an added token outside the reserved range: " + id_text;
          return nullptr;
        }
        special_names[id - kBaseTokens] = content->str();
      }
    }
    const auto* regex = config.find("pretokenize_regex");
    if (regex == nullptr || !regex->is_string()) {
      err = "tokenizer_config.json has no pretokenize_regex";
      return nullptr;
    }
    split_regex = regex->str();
  } catch (const std::exception& e) {
    err = std::string("invalid tokenizer_config.json: ") + e.what();
    return nullptr;
  }
  for (std::size_t i = 0; i < kReservedTokens; ++i) {
    if (special_names[i].empty()) {
      special_names[i] = "<|reserved_token_" + std::to_string(kBaseTokens + i) + "|>";
    }
  }

  std::unordered_map<std::string_view, std::uint32_t> ranks;
  ranks.reserve(bytes_by_rank.size() * 2);
  for (std::size_t i = 0; i < bytes_by_rank.size(); ++i) {
    if (!ranks.emplace(bytes_by_rank[i], static_cast<std::uint32_t>(i)).second) {
      err = "tiktoken.model repeats a token";
      return nullptr;
    }
  }

  const auto surfaces = ByteSurfaces();
  std::vector<std::string> surface_by_rank(bytes_by_rank.size());
  for (std::size_t i = 0; i < bytes_by_rank.size(); ++i) {
    for (const char c : bytes_by_rank[i]) surface_by_rank[i] += surfaces[static_cast<unsigned char>(c)];
  }

  std::string json;
  json.reserve(std::size_t{24} << 20U);
  json += R"({"normalizer":null,"pre_tokenizer":{"type":"Sequence","pretokenizers":[)"
          R"({"type":"Split","pattern":{"Regex":)";
  AppendJsonString(&json, split_regex);
  json += R"(},"behavior":"Isolated","invert":false},)"
          R"({"type":"ByteLevel","add_prefix_space":false,"use_regex":false}]},)"
          R"("post_processor":null,"decoder":null,)"
          R"("model":{"type":"BPE","ignore_merges":true,"dropout":null,"unk_token":null,)"
          R"("continuing_subword_prefix":"","end_of_word_suffix":"","byte_fallback":false,"vocab":{)";
  for (std::size_t i = 0; i < surface_by_rank.size(); ++i) {
    if (i != 0) json.push_back(',');
    AppendJsonString(&json, surface_by_rank[i]);
    json.push_back(':');
    json += std::to_string(i);
  }
  for (std::size_t i = 0; i < kReservedTokens; ++i) {
    json.push_back(',');
    AppendJsonString(&json, special_names[i]);
    json.push_back(':');
    json += std::to_string(kBaseTokens + i);
  }
  json += R"(},"merges":[)";
  bool first = true;
  for (std::size_t i = 0; i < bytes_by_rank.size(); ++i) {
    if (bytes_by_rank[i].size() < 2) continue;
    const auto parts = SplitToken(ranks, bytes_by_rank[i], static_cast<std::uint32_t>(i));
    if (parts.size() != 2) continue;
    const auto left = ranks.find(parts[0]);
    const auto right = ranks.find(parts[1]);
    if (left == ranks.end() || right == ranks.end()) continue;
    if (!first) json.push_back(',');
    first = false;
    json.push_back('"');
    json += surface_by_rank[left->second];
    json.push_back(' ');
    json += surface_by_rank[right->second];
    json.push_back('"');
  }
  json += "]}}";

  std::string host_error;
  auto tokenizer =
      gufo::tokenization::QwenTokenizer::CreateFromTokenizerJson(json, kVocabSize, &host_error);
  if (tokenizer == nullptr) {
    err = "host tokenizer rejected the Clef-2 vocabulary: " + host_error;
  }
  return tokenizer;
}
}  // namespace clef2
