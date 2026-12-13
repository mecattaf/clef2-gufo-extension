// SPDX-License-Identifier: MIT
// clef2.q8: the Q8_0 quantizer the trunk uses for the routed gate/up halves,
// the indexer and the PLE projections, on unit vectors whose bytes are known
// in advance (ggml's quantize_row_q8_0_ref: d = amax / 127 stored as F16 by
// round-to-nearest-even, q = roundf(x / d) half away from zero), plus the
// BF16 entry point against the F32 one and a dequantization bound.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "common/q8_quantize.hpp"

namespace {

int failures = 0;

void Check(bool ok, const std::string& what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++failures;
  }
}

std::uint16_t Scale(const std::uint8_t* block) {
  std::uint16_t d = 0;
  std::memcpy(&d, block, 2);
  return d;
}

float HalfToFloat(std::uint16_t h) {
  _Float16 v;
  std::memcpy(&v, &h, 2);
  return static_cast<float>(v);
}

std::int8_t Q(const std::uint8_t* block, int i) {
  return static_cast<std::int8_t>(block[2 + i]);
}

std::uint16_t Bf16(float f) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &f, 4);
  return static_cast<std::uint16_t>(bits >> 16);  // exact for these inputs
}

}  // namespace

int main() {
  using clef2::common::QuantizeQ8Rows;
  using clef2::common::QuantizeQ8RowsFromBf16;
  {
    // All zeros: scale 0, codes 0.
    std::vector<float> x(32, 0.0F);
    std::uint8_t out[34];
    std::memset(out, 0xAB, sizeof(out));
    QuantizeQ8Rows(x.data(), x.size(), out);
    Check(Scale(out) == 0, "zero block scale");
    bool zero = true;
    for (int i = 0; i < 32; ++i) zero = zero && Q(out, i) == 0;
    Check(zero, "zero block codes");
  }
  {
    // Unit vector e_5 (and -e_7 in the next block): d = 1/127, code +-127 at
    // the unit position, 0 elsewhere. F16(1/127) = 0x2008.
    std::vector<float> x(64, 0.0F);
    x[5] = 1.0F;
    x[32 + 7] = -1.0F;
    std::vector<std::uint8_t> out(68);
    QuantizeQ8Rows(x.data(), x.size(), out.data());
    Check(Scale(out.data()) == 0x2008, "scale of a unit block is F16(1/127) = 0x2008, got " +
                                           std::to_string(Scale(out.data())));
    Check(Q(out.data(), 5) == 127, "code at the unit position");
    Check(Scale(out.data() + 34) == 0x2008, "scale of a negative unit block");
    Check(Q(out.data() + 34, 7) == -127, "code at the negative unit position");
    int nonzero = 0;
    for (int i = 0; i < 32; ++i) nonzero += Q(out.data(), i) != 0;
    for (int i = 0; i < 32; ++i) nonzero += Q(out.data() + 34, i) != 0;
    Check(nonzero == 2, "only the unit positions are non-zero");
  }
  {
    // Halves round away from zero: 0.5 * 127 = 63.5 -> 64; 0.25 * 127 = 31.75 -> 32.
    std::vector<float> x(32, 0.0F);
    x[0] = 1.0F;
    x[1] = 0.5F;
    x[2] = -0.5F;
    x[3] = 0.25F;
    x[4] = -0.75F;  // -95.25 -> -95
    std::uint8_t out[34];
    QuantizeQ8Rows(x.data(), x.size(), out);
    Check(Q(out, 1) == 64 && Q(out, 2) == -64, "0.5 rounds away from zero");
    Check(Q(out, 3) == 32, "0.25 -> 32");
    Check(Q(out, 4) == -95, "-0.75 -> -95");
  }
  {
    // BF16 entry point equals the F32 one on BF16-exact inputs, and the
    // dequantized values lie within half a step of the inputs.
    std::vector<float> x(256);
    std::vector<std::uint16_t> b(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
      const float v = std::ldexp(static_cast<float>(static_cast<int>(i % 37) - 18), -3 - static_cast<int>(i % 5));
      b[i] = Bf16(v);
      std::uint32_t bits = static_cast<std::uint32_t>(b[i]) << 16;
      std::memcpy(&x[i], &bits, 4);
    }
    std::vector<std::uint8_t> a(x.size() / 32 * 34);
    std::vector<std::uint8_t> c(a.size());
    QuantizeQ8Rows(x.data(), x.size(), a.data());
    QuantizeQ8RowsFromBf16(b.data(), b.size(), c.data());
    Check(a == c, "BF16 and F32 entry points give identical bytes");
    float worst = 0.0F;
    for (std::size_t blk = 0; blk < x.size() / 32; ++blk) {
      const float d = HalfToFloat(Scale(a.data() + blk * 34));
      for (int i = 0; i < 32; ++i) {
        const float back = d * Q(a.data() + blk * 34, i);
        const float err = std::fabs(back - x[blk * 32 + i]);
        // Half a step, plus the F16 rounding of d over at most 127 steps.
        worst = std::max(worst, err / (0.5F * d + 127.0F * d * 0x1p-11F));
      }
    }
    Check(worst <= 1.0F, "dequantization error within half a step (ratio " + std::to_string(worst) + ")");
  }
  std::printf("clef2.q8: %s\n", failures == 0 ? "ok" : "FAILED");
  return failures != 0 ? 1 : 0;
}
