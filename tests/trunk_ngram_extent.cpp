// SPDX-License-Identifier: MIT
// clef2.ngram_extent: the n-gram row -> (file, byte offset) arithmetic over
// parts spread across files, the exact BF16 row widening, and positional
// reads from small files this test writes in its working directory. When
// CLEF2_MODEL_DIR holds the shard files, the extents of the real table are
// built from the safetensors headers and the first and last row of every
// part are read and checked to be finite.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "common/safetensors_files.hpp"
#include "trunk/ngram_extents.hpp"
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

std::uint16_t Bf16(float f) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &f, 4);
  return static_cast<std::uint16_t>(bits >> 16);
}

void Arithmetic() {
  using clef2::trunk::NgramExtents;
  std::string error;
  Check(!NgramExtents::Make({}, 4, &error).has_value(), "no parts is rejected");
  Check(!NgramExtents::Make({{0, 0, 0, 0}}, 4, &error).has_value(), "an empty part is rejected");
  // row_dim 4: 8 bytes per row. first_row is recomputed from the order.
  auto e = NgramExtents::Make({{99, 3, 0, 100}, {0, 5, 1, 8}, {0, 2, 0, 1000}}, 4, &error);
  Check(e.has_value(), "three parts: " + error);
  if (!e) return;
  Check(e->Rows() == 10 && e->RowBytes() == 8, "rows and row bytes");
  struct Case {
    std::uint64_t row;
    std::uint32_t file;
    std::uint64_t offset;
  };
  for (const Case c : {Case{0, 0, 100}, Case{2, 0, 116}, Case{3, 1, 8}, Case{7, 1, 40},
                       Case{8, 0, 1000}, Case{9, 0, 1008}}) {
    NgramExtents::Location at;
    const bool ok = e->Locate(c.row, &at);
    Check(ok && at.file == c.file && at.offset == c.offset,
          "row " + std::to_string(c.row) + " -> file " + std::to_string(at.file) + " offset " +
              std::to_string(at.offset));
  }
  NgramExtents::Location at;
  Check(!e->Locate(10, &at), "row past the table");
  // 128 equal parts of the release's shape: row r of part p.
  std::vector<clef2::trunk::NgramExtent> parts;
  for (std::uint32_t p = 0; p < 128; ++p) {
    parts.push_back({0, 1250000, p / 13, 4096 + std::uint64_t{p % 13} * 1250000 * 256});
  }
  auto big = NgramExtents::Make(std::move(parts), 128, &error);
  Check(big.has_value() && big->Rows() == 160000000ULL, "release-sized table");
  if (big) {
    const std::uint64_t row = 1250000ULL * 77 + 4321;
    Check(big->Locate(row, &at) && at.file == 77 / 13 &&
              at.offset == 4096 + std::uint64_t{77 % 13} * 1250000 * 256 + 4321ULL * 256,
          "row of part 77");
  }
}

void Decode() {
  const float values[] = {1.0F, -2.0F, 0.0F, 0.33203125F, -0.0F, 65536.0F, 1e-20F};
  std::vector<std::uint8_t> bytes;
  for (float v : values) {
    const std::uint16_t b = Bf16(v);
    bytes.push_back(static_cast<std::uint8_t>(b & 0xFF));
    bytes.push_back(static_cast<std::uint8_t>(b >> 8));
  }
  std::vector<float> out(std::size(values));
  clef2::trunk::DecodeBf16Row(bytes.data(), static_cast<std::uint32_t>(out.size()), out.data());
  for (std::size_t i = 0; i < out.size(); ++i) {
    std::uint32_t want = static_cast<std::uint32_t>(Bf16(values[i])) << 16;
    std::uint32_t got = 0;
    std::memcpy(&got, &out[i], 4);
    Check(got == want, "BF16 value " + std::to_string(i) + " widens exactly");
  }
  const std::uint8_t inf[] = {0x80, 0x7F};
  float f = 0;
  clef2::trunk::DecodeBf16Row(inf, 1, &f);
  Check(std::isinf(f) && f > 0, "0x7F80 is +inf");
}

void Reads() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::current_path() / "clef2_ngram_extent_files";
  fs::create_directories(dir);
  // File a: 16 bytes of header, then rows 0..2; file b: rows 3..4 at 0.
  const std::uint32_t dim = 4;
  const auto value = [](std::uint64_t row, std::uint32_t i) {
    return static_cast<float>(row) + 0.25F * static_cast<float>(i);
  };
  const auto write = [&](const fs::path& path, std::uint64_t pad, std::uint64_t first,
                         std::uint64_t rows) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    std::vector<char> zero(pad, 0);
    out.write(zero.data(), static_cast<std::streamsize>(zero.size()));
    for (std::uint64_t r = first; r < first + rows; ++r) {
      for (std::uint32_t i = 0; i < dim; ++i) {
        const std::uint16_t b = Bf16(value(r, i));
        out.put(static_cast<char>(b & 0xFF));
        out.put(static_cast<char>(b >> 8));
      }
    }
  };
  write(dir / "a.bin", 16, 0, 3);
  write(dir / "b.bin", 0, 3, 2);
  std::string error;
  auto e = clef2::trunk::NgramExtents::Make({{0, 3, 0, 16}, {0, 2, 1, 0}}, dim, &error);
  Check(e.has_value(), "extents: " + error);
  if (!e) return;
  std::vector<gufo::platform::PlatformFile> files{
      gufo::platform::OpenReadFile(dir / "a.bin"), gufo::platform::OpenReadFile(dir / "b.bin")};
  clef2::trunk::NgramRowReader reader(std::move(*e), std::move(files));
  std::vector<float> row(dim);
  for (std::uint64_t r = 0; r < 5; ++r) {
    const bool ok = reader.ReadRow(r, row.data());
    bool same = ok;
    for (std::uint32_t i = 0; i < dim; ++i) same = same && row[i] == value(r, i);
    Check(same, "row " + std::to_string(r) + " reads back");
  }
  Check(!reader.ReadRow(5, row.data()) && row[0] == 0.0F, "a row past the table fails, zeroed");
  fs::remove_all(dir);
}

void Release(const std::filesystem::path& dir) {
  namespace tr = clef2::trunk;
  const auto text = tr::TextConfig::FromJson(clef2::common::ReadJsonFile(dir / "config.json", 1U << 20));
  if (std::filesystem::is_regular_file(dir / "clef2-q8.gguf")) {
    tr::Clef2WeightSource source;
    tr::qm::ModelWeights w;
    std::string error;
    if (!source.Open(dir.string(), {}, &error) || !source.BindTrunk(&w, &error)) {
      Check(false, "Q8 binding: " + error);
      return;
    }
    auto table = source.Ngram(w, &error);
    Check(table != nullptr, "Q8 n-gram table: " + error);
    if (!table) return;
    const auto dim = w.config.ple_head_dim;
    const std::uint32_t rows[] = {0, static_cast<std::uint32_t>(w.config.ple_rows - 1), 0};
    std::vector<float> output(3 * dim);
    Check(table->Read(rows, output), "IQ4_NL boundary row reads");
    for (float v : output) Check(std::isfinite(v), "non-finite IQ4_NL value");
    for (std::size_t i = 0; i < dim; ++i)
      Check(output[i] == output[2 * dim + i], "non-identical duplicate IQ4_NL row");
    return;
  }
  const auto index = clef2::common::ReadJsonFile(dir / "model.safetensors.index.json", 64U << 20);
  for (const auto& [name, file] : index.find("weight_map")->members()) {
    if (!std::filesystem::is_regular_file(dir / file.str())) {
      std::printf("clef2.ngram_extent: shard files not present; release table not read\n");
      return;
    }
  }
  const auto st = clef2::common::SafetensorsFiles::FromIndex(dir);
  std::vector<tr::NgramExtent> parts;
  const std::uint32_t layer = text.ple_layers.front();
  for (std::uint32_t p = 0; p < text.split_ngram_parts; ++p) {
    const auto& t = st.Require(tr::Names::NgramPart(layer, p));
    Check(t.dtype == gufo::safetensors::Dtype::kBF16 && t.shape.size() == 2 &&
              t.shape[1] == text.PleHeadDim(),
          std::string(t.name) + " is " + t.Describe());
    parts.push_back({0, t.shape[0], t.shard, t.file_offset});
  }
  std::string error;
  auto e = tr::NgramExtents::Make(parts, text.PleHeadDim(), &error);
  Check(e.has_value(), "release extents: " + error);
  if (!e) return;
  std::vector<gufo::platform::PlatformFile> files(st.ShardCount(), gufo::platform::kInvalidFile);
  for (const auto& p : e->Parts()) {
    if (!gufo::platform::FileValid(files[p.file])) {
      files[p.file] = gufo::platform::ReopenCachedRandomReadFile(st.ShardAt(p.file).file);
    }
  }
  const auto extents = *e;
  tr::NgramRowReader reader(std::move(*e), std::move(files));
  std::vector<float> row(text.PleHeadDim());
  std::size_t read = 0;
  for (const auto& p : extents.Parts()) {
    for (const std::uint64_t r : {p.first_row, p.first_row + p.rows - 1}) {
      bool ok = reader.ReadRow(r, row.data());
      // The same row through the mapping: the reader must agree byte for byte.
      {
        tr::NgramExtents::Location at;
        ok = ok && extents.Locate(r, &at);
        const auto shard = st.ShardAt(at.file);
        std::vector<float> mapped(row.size());
        tr::DecodeBf16Row(shard.data + at.offset, static_cast<std::uint32_t>(row.size()), mapped.data());
        ok = ok && std::memcmp(mapped.data(), row.data(), row.size() * 4) == 0;
      }
      for (float v : row) ok = ok && std::isfinite(v);
      Check(ok, "release row " + std::to_string(r));
      ++read;
    }
  }
  std::printf("clef2.ngram_extent: release table %llu rows in %zu parts; %zu rows read\n",
              static_cast<unsigned long long>(extents.Rows()), extents.Parts().size(), read);

  // The engine's own table over the weight source's sparse index file:
  // NgramTable::OpenEncoded reads row_bytes from the memfd (zeros) and the
  // decoder reads the real row from its part file. Rows through the table
  // must equal rows through the mapping, and no read may fail.
  tr::Clef2WeightSource source;
  Check(source.Open(dir.string(), "", &error), "weight source open: " + error);
  const auto config = tr::EngineConfig(text, &st, &error);
  Check(config.has_value(), "engine Config: " + error);
  if (!config) return;
  gufo::models::qwen4exp::ModelWeights weights;
  weights.config = *config;
  auto table = source.Ngram(weights, &error);
  Check(table != nullptr, "NgramTable::OpenEncoded: " + error);
  if (!table) return;
  std::vector<std::uint32_t> rows;
  for (const auto& p : extents.Parts()) {
    rows.push_back(static_cast<std::uint32_t>(p.first_row));
    rows.push_back(static_cast<std::uint32_t>(p.first_row + p.rows / 2));
    rows.push_back(static_cast<std::uint32_t>(p.first_row + p.rows - 1));
  }
  rows.push_back(static_cast<std::uint32_t>(config->ple_rows - 1));
  const std::uint32_t dim = text.PleHeadDim();
  for (int pass = 0; pass < 2; ++pass) {  // the second pass hits the table's cache
    std::vector<float> out(rows.size() * dim, -1.0F);
    Check(table->Read(rows, out), "NgramTable::Read pass " + std::to_string(pass));
    std::size_t same = 0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
      tr::NgramExtents::Location at;
      if (!extents.Locate(rows[i], &at)) continue;
      std::vector<float> mapped(dim);
      tr::DecodeBf16Row(st.ShardAt(at.file).data + at.offset, dim, mapped.data());
      same += std::memcmp(mapped.data(), out.data() + i * dim, dim * 4) == 0 ? 1 : 0;
    }
    Check(same == rows.size(), "table rows equal mapped rows (" + std::to_string(same) + "/" +
                                   std::to_string(rows.size()) + ", pass " + std::to_string(pass) + ")");
  }
  Check(source.TakeNgramReadFailures() == 0, "n-gram decoder read failures");
  std::printf("clef2.ngram_extent: NgramTable::OpenEncoded over the sparse index: %zu rows x 2 passes match\n",
              rows.size());
}

}  // namespace

int main() {
  Arithmetic();
  Decode();
  Reads();
  if (const char* dir = std::getenv("CLEF2_MODEL_DIR"); dir != nullptr && *dir != '\0') {
    try {
      Release(dir);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "FAIL: %s\n", e.what());
      ++failures;
    }
  }
  std::printf("clef2.ngram_extent: %s\n", failures == 0 ? "ok" : "FAILED");
  return failures != 0 ? 1 : 0;
}
