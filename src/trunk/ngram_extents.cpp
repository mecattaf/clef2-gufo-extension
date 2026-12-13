// SPDX-License-Identifier: MIT
// Owner: clef2-trunk. See ngram_extents.hpp.
#include "trunk/ngram_extents.hpp"

#include <algorithm>
#include <cstring>
#include <utility>

namespace clef2::trunk {

std::optional<NgramExtents> NgramExtents::Make(std::vector<NgramExtent> parts,
                                               std::uint32_t row_dim, std::string* error) {
  const auto fail = [&](std::string message) -> std::optional<NgramExtents> {
    if (error != nullptr) {
      *error = std::move(message);
    }
    return std::nullopt;
  };
  if (parts.empty() || row_dim == 0) {
    return fail("n-gram table has no parts");
  }
  NgramExtents e;
  e.row_dim_ = row_dim;
  std::uint64_t next = 0;
  for (std::size_t i = 0; i < parts.size(); ++i) {
    NgramExtent& p = parts[i];
    if (p.rows == 0) {
      return fail("n-gram table part " + std::to_string(i) + " is empty");
    }
    if (p.rows > (UINT64_MAX - next)) {
      return fail("n-gram table row count overflows");
    }
    p.first_row = next;
    next += p.rows;
  }
  e.parts_ = std::move(parts);
  e.rows_ = next;
  return e;
}

bool NgramExtents::Locate(std::uint64_t row, Location* where) const noexcept {
  if (row >= rows_ || parts_.empty()) {
    return false;
  }
  // Parts are in ascending first_row: the last part starting at or before row.
  const auto it = std::upper_bound(
      parts_.begin(), parts_.end(), row,
      [](std::uint64_t r, const NgramExtent& p) { return r < p.first_row; });
  const NgramExtent& p = *(it - 1);
  where->file = p.file;
  where->offset = p.offset + (row - p.first_row) * RowBytes();
  return true;
}

void DecodeBf16Row(const std::uint8_t* src, std::uint32_t dim, float* dst) noexcept {
  for (std::uint32_t i = 0; i < dim; ++i) {
    const std::uint32_t bits =
        static_cast<std::uint32_t>(src[2 * i]) | (static_cast<std::uint32_t>(src[2 * i + 1]) << 8);
    const std::uint32_t wide = bits << 16;
    std::memcpy(dst + i, &wide, sizeof(float));
  }
}

NgramRowReader::NgramRowReader(NgramExtents extents,
                               std::vector<gufo::platform::PlatformFile> files)
    : extents_(std::move(extents)), files_(std::move(files)) {}

NgramRowReader::~NgramRowReader() {
  for (auto file : files_) {
    if (gufo::platform::FileValid(file)) {
      gufo::platform::CloseFile(file);
    }
  }
}

bool NgramRowReader::ReadRow(std::uint64_t row, float* dst) const noexcept {
  const std::uint32_t dim = extents_.RowDim();
  NgramExtents::Location at;
  // One BF16 row is at most a few hundred bytes: a stack buffer.
  std::uint8_t buffer[4096];
  const std::size_t bytes = extents_.RowBytes();
  if (bytes > sizeof(buffer) || !extents_.Locate(row, &at) || at.file >= files_.size() ||
      !gufo::platform::FileValid(files_[at.file])) {
    std::fill_n(dst, dim, 0.0F);
    return false;
  }
  std::size_t got = 0;
  while (got < bytes) {
    const std::size_t n =
        gufo::platform::ReadFileAt(files_[at.file], buffer + got, bytes - got, at.offset + got);
    if (n == 0) {
      std::fill_n(dst, dim, 0.0F);
      return false;
    }
    got += n;
  }
  DecodeBf16Row(buffer, dim, dst);
  return true;
}

}  // namespace clef2::trunk
