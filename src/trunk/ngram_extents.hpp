// SPDX-License-Identifier: MIT
// Owner: clef2-trunk. The PLE n-gram table of the official release is split
// into split_ngram_parts BF16 tensors (ngram_embedding.shard_<k>.weight)
// spread over ten safetensors files, while the host's NgramTable reads rows
// of one file. NgramExtents maps a table row to (file, byte offset) from the
// safetensors headers; NgramRowReader reads and widens one row with a
// positional read, so it is safe to call from the table's reader threads.
#pragma once

#include <cstddef>
#include <cstdint>
#include <gufo/ext/platform/mapped_file.hpp>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace clef2::trunk {

/// Rows [first_row, first_row + rows) of the table, stored contiguously in
/// `file` from byte `offset`, row_dim BF16 values per row.
struct NgramExtent {
  std::uint64_t first_row{0};
  std::uint64_t rows{0};
  std::uint32_t file{0};
  std::uint64_t offset{0};
};

class NgramExtents {
 public:
  struct Location {
    std::uint32_t file{0};
    std::uint64_t offset{0};
  };

  /// `parts` in table order (part 0 first). Validates that the parts are
  /// non-empty and contiguous in row space; first_row is recomputed.
  [[nodiscard]] static std::optional<NgramExtents> Make(std::vector<NgramExtent> parts,
                                                        std::uint32_t row_dim, std::string* error);

  /// Where row `row` starts; false when it lies past the table.
  [[nodiscard]] bool Locate(std::uint64_t row, Location* where) const noexcept;
  [[nodiscard]] std::uint64_t Rows() const noexcept { return rows_; }
  [[nodiscard]] std::uint32_t RowDim() const noexcept { return row_dim_; }
  [[nodiscard]] std::size_t RowBytes() const noexcept { return std::size_t{row_dim_} * 2; }
  [[nodiscard]] std::span<const NgramExtent> Parts() const noexcept { return parts_; }

 private:
  std::vector<NgramExtent> parts_;
  std::uint64_t rows_{0};
  std::uint32_t row_dim_{0};
};

/// Exact widening of `dim` little-endian BF16 values.
void DecodeBf16Row(const std::uint8_t* src, std::uint32_t dim, float* dst) noexcept;

/// Reads table rows from the files the extents name. Owns `files` (closes
/// them); a file the extents do not name may be invalid.
class NgramRowReader {
 public:
  NgramRowReader(NgramExtents extents, std::vector<gufo::platform::PlatformFile> files);
  ~NgramRowReader();
  NgramRowReader(const NgramRowReader&) = delete;
  NgramRowReader& operator=(const NgramRowReader&) = delete;

  /// Reads row `row` into `dst` (RowDim() floats). Thread-safe; false on a
  /// short read or a row past the table, in which case dst is zeroed.
  [[nodiscard]] bool ReadRow(std::uint64_t row, float* dst) const noexcept;
  [[nodiscard]] const NgramExtents& Extents() const noexcept { return extents_; }

 private:
  NgramExtents extents_;
  std::vector<gufo::platform::PlatformFile> files_;
};

}  // namespace clef2::trunk
