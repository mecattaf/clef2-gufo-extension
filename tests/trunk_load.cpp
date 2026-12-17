// SPDX-License-Identifier: MIT
// clef2.trunk_load (GPU; never run in the coding round): loads clef2::Trunk
// from CLEF2_MODEL_DIR (or argv[1]) on the HIP device, runs a short id
// sequence, and prints, per position, the L2 norm and first values of the
// captured hidden row, the load and per-token times, and the lm_head row
// norms of the inputs. It is the hardware round's first smoke test: a clean
// load, finite rows, and norms of the size a final RMSNorm output has
// (about sqrt(2048) times the gamma scale) are what to look for.
//
//   clef2_trunk_load_test [MODEL_DIR [MAX_CONTEXT [ID ...]]]
//
// Exit 77 (skipped) without a model directory holding the shard files.
#include <hip/hip_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include "common/safetensors_files.hpp"
#include "trunk/trunk.hpp"

int main(int argc, char** argv) {
  std::string dir = argc > 1 ? argv[1] : "";
  if (dir.empty()) {
    const char* env = std::getenv("CLEF2_MODEL_DIR");
    dir = env != nullptr ? env : "";
  }
  if (dir.empty() || (!std::filesystem::is_regular_file(std::filesystem::path(dir) / "model-00001-of-00033.safetensors") &&
       !std::filesystem::is_regular_file(std::filesystem::path(dir) / "clef2-q8.gguf"))) {
    std::printf("clef2.trunk_load: no release shards in '%s'; skipped\n", dir.c_str());
    return 77;
  }
  const std::uint32_t max_context = argc > 2 ? static_cast<std::uint32_t>(std::atoi(argv[2])) : 4096;
  std::vector<std::int32_t> ids;
  for (int i = 3; i < argc; ++i) ids.push_back(std::atoi(argv[i]));
  if (ids.empty()) ids = {9707, 11, 1879, 0, 248044};  // arbitrary in-vocabulary ids

  std::string error;
  const auto t0 = std::chrono::steady_clock::now();
  auto trunk = clef2::Trunk::Load(dir, max_context, &error);
  const auto t1 = std::chrono::steady_clock::now();
  if (!trunk) {
    std::fprintf(stderr, "FAIL: load: %s\n", error.c_str());
    return 1;
  }
  std::printf("clef2.trunk_load: loaded in %.1f s\n", std::chrono::duration<double>(t1 - t0).count());
  if (!trunk->Run(ids, &error)) {
    std::fprintf(stderr, "FAIL: run: %s\n", error.c_str());
    return 1;
  }
  const auto t2 = std::chrono::steady_clock::now();
  std::printf("clef2.trunk_load: %zu tokens in %.3f s (%.1f ms/token)\n", ids.size(),
              std::chrono::duration<double>(t2 - t1).count(),
              1e3 * std::chrono::duration<double>(t2 - t1).count() / static_cast<double>(ids.size()));
  constexpr std::size_t kWidth = 2048;
  std::vector<float> host(ids.size() * kWidth);
  if (hipMemcpy(host.data(), trunk->hidden(), host.size() * sizeof(float), hipMemcpyDeviceToHost) !=
      hipSuccess) {
    std::fprintf(stderr, "FAIL: hidden-state download\n");
    return 1;
  }
  bool finite = true;
  for (std::size_t t = 0; t < ids.size(); ++t) {
    double sum = 0;
    for (std::size_t i = 0; i < kWidth; ++i) {
      const float v = host[t * kWidth + i];
      finite = finite && std::isfinite(v);
      sum += static_cast<double>(v) * v;
    }
    const float* r = host.data() + t * kWidth;
    std::printf("  t=%zu id=%d |h|=%.4f h[0..3]=%.5f %.5f %.5f %.5f\n", t, ids[t], std::sqrt(sum),
                r[0], r[1], r[2], r[3]);
  }
  std::vector<float> rows;
  if (!trunk->OutputRows(ids, &rows, &error)) {
    std::fprintf(stderr, "FAIL: output rows: %s\n", error.c_str());
    return 1;
  }
  for (std::size_t t = 0; t < ids.size(); ++t) {
    double dot = 0;
    for (std::size_t i = 0; i < kWidth; ++i) dot += static_cast<double>(rows[t * kWidth + i]) * host[t * kWidth + i];
    std::printf("  t=%zu logit(id)=%.4f\n", t, dot);
  }
  if (!finite) {
    std::fprintf(stderr, "FAIL: non-finite hidden values\n");
    return 1;
  }
  std::printf("clef2.trunk_load: ok\n");
  return 0;
}
