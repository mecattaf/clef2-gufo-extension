// SPDX-License-Identifier: MIT
// Owner: clef2-trunk. The host qwen4exp engine's WeightSource over the
// official Cloudflare/clef-2 safetensors (BF16) or the prepared Q8_0 GGUF.
// The latter delegates the trunk and IQ4_NL n-grams to Gufo. Both paths
// capture hidden rows and gather only the lexical vocabulary rows needed.
//
// Experimental surface (docs/HEADERS.md): <gufo/ext/families/qwen/models/
// flash_next/{weight_source,config,weights,ngram}.hpp>, which forward to the
// shared qwen4exp engine. See docs/Q8.md for the Q8_0 input.
//
// What it binds (docs/TRUNK-DESIGN.md has the per-name table):
// - most matrices as mapped BF16 regions of the release files; the host's
//   upload re-encodes routed experts and hyper-connection projections as
//   Q8_0 and narrows dense BF16 projections to F16 tensor by tensor;
// - converted tensors in host memory (TensorRef::shard == kHostShard): the
//   routed gate/up halves of experts.gate_up_proj quantized to Q8_0 in
//   parallel, gated DeltaNet tensors in the runtime's value-head order,
//   folded norms, F32 router rows; all freed in UploadDone;
// - the output head with a format_state (HeadCaptureState) and a token
//   allocation only: clef2::trunk::CaptureStages reads its input rows, the
//   final hidden states; the vocabulary logits are never computed;
// - the PLE n-gram table as NgramTable::OpenEncoded over a sparse index
//   file whose decoder reads each BF16 row from its own part file.
#pragma once

#include <atomic>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <gufo/ext/families/qwen/models/flash_next/config.hpp>
#include <gufo/ext/families/qwen/models/flash_next/ngram.hpp>
#include <gufo/ext/families/qwen/models/flash_next/weight_source.hpp>
#include <gufo/ext/families/qwen/models/flash_next/weights.hpp>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "common/safetensors_files.hpp"
#include "trunk/ngram_extents.hpp"
#include "trunk/tensor_map.hpp"

namespace clef2::trunk {

namespace fx = ::gufo::ext::qwen::qwen4exp;
namespace qm = ::gufo::models::qwen4exp;

/// The format_state of the output head: the address identifies it.
[[nodiscard]] const void* HeadCaptureState() noexcept;

struct WeightSourceOptions {
  /// Quantization threads; 0 uses the host's cores (at most 32).
  std::uint32_t threads{0};
  /// Keep the host-memory conversions after the upload (the CPU reference
  /// tool reads them); the device path frees them in UploadDone.
  bool keep_host_tensors{false};
  /// Bind and check every tensor but leave the routed gate/up halves
  /// unconverted (null data): CPU validation of the binding without the
  /// 22.8 GB of Q8_0 rows. Weights bound this way cannot be uploaded.
  bool skip_routed_experts{false};
};

class Clef2WeightSource final : public fx::WeightSource {
 public:
  explicit Clef2WeightSource(WeightSourceOptions options = {});
  ~Clef2WeightSource() override;

  [[nodiscard]] bool Probe(const std::string& model_path) const override;
  bool Open(const std::string& model_path, const std::string& mtp_path,
            std::string* error) override;
  bool BindTrunk(qm::ModelWeights* weights, std::string* error) override;
  bool BindMtp(const qm::Config& trunk, qm::MtpWeights* mtp, std::string* error) override;
  std::unique_ptr<::gufo::tokenization::QwenTokenizer> Tokenizer(const qm::Config& config,
                                                                 std::string* error) override;
  std::unique_ptr<qm::NgramTable> Ngram(const qm::ModelWeights& weights,
                                        std::string* error) override;
  [[nodiscard]] std::span<const ::gufo::core::GgufMappedRegion> Regions(bool mtp) const override;
  void UploadDone(bool measuring) override;
  fx::Tensor Upload(const qm::TensorRef& tensor, const fx::UploadHint& hint,
                    fx::UploadContext& upload) override;
  [[nodiscard]] std::uint32_t NativeContextLength(const std::string& model_path) const override;
  [[nodiscard]] std::string ModelName() const override { return "Clef-2"; }
  [[nodiscard]] std::string VisionPath(const std::string& model_path) const override;

  /// lm_head rows of `token_ids` as F32 [n][hidden], read from the mapped
  /// release file (BF16) or dequantized from the prepared GGUF (Q8_0).
  bool HeadRows(std::span<const std::int32_t> token_ids, std::vector<float>* rows,
                std::string* error) const;
  /// Rows the n-gram decoder failed to read since the last call (a failed
  /// read yields zeros, since NgramTable decoders cannot report errors).
  [[nodiscard]] std::uint64_t TakeNgramReadFailures() noexcept;
  [[nodiscard]] const TextConfig& Text() const noexcept { return text_; }
  [[nodiscard]] const TensorMap& Map() const noexcept { return *map_; }
  /// Host bytes held for the upload (conversions), for the memory plan.
  [[nodiscard]] std::size_t HostBytes() const noexcept { return host_bytes_; }

 private:
  struct Binder;
  struct NgramState;

  WeightSourceOptions options_;
  std::filesystem::path dir_;
  std::optional<common::SafetensorsFiles> files_;
  std::unique_ptr<fx::WeightSource> gguf_;
  qm::TensorRef q8_head_;
  std::vector<::gufo::core::GgufMappedRegion> regions_;
  TextConfig text_;
  std::optional<TensorMap> map_;
  std::deque<std::unique_ptr<std::uint8_t[]>> host_;
  std::deque<std::string> names_;
  std::size_t host_bytes_{0};
  std::shared_ptr<NgramState> ngram_;
};

/// Builds the engine Config from the release: config.json plus the PLE hash
/// constants stored as integer tensors. `files` may be null (no PLE meta: the
/// result then has ple_layer -1 and is not validated), for tests.
[[nodiscard]] std::optional<qm::Config> EngineConfig(const TextConfig& text,
                                                     const common::SafetensorsFiles* files,
                                                     std::string* error);

}  // namespace clef2::trunk
