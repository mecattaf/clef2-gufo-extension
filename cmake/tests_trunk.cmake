# SPDX-License-Identifier: MIT
# Owner: clef2-trunk. Test targets and ctest entries of this area (see clef2_tests.cmake for the helpers).
#
#   clef2.tensor_map    every name of model.safetensors.index.json is bound, an
#                       n-gram part or meta, or skipped; shapes against the
#                       safetensors headers when CLEF2_MODEL_DIR holds the shards
#   clef2.q8            Q8_0 quantizer unit vectors
#   clef2.ngram_extent  n-gram row -> (file, offset) arithmetic and BF16 rows
set(_clef2_trunk_test_libs gufo_clef2 gufo::qwen_family gufo::qwen4_35b_a3b gufo_ext_runtime gufo_ext_core)

clef2_add_test_target(clef2_trunk_tensor_map_test
  SOURCES tests/trunk_tensor_map.cpp
  LINK ${_clef2_trunk_test_libs})
clef2_add_ctest(clef2.tensor_map clef2_trunk_tensor_map_test LABELS "clef2;cpu;trunk")

clef2_add_test_target(clef2_trunk_q8_test
  SOURCES tests/trunk_q8.cpp
  LINK ${_clef2_trunk_test_libs})
clef2_add_ctest(clef2.q8 clef2_trunk_q8_test LABELS "clef2;cpu;trunk")

clef2_add_test_target(clef2_trunk_ngram_extent_test
  SOURCES tests/trunk_ngram_extent.cpp
  LINK ${_clef2_trunk_test_libs})
clef2_add_ctest(clef2.ngram_extent clef2_trunk_ngram_extent_test LABELS "clef2;cpu;trunk")

# GPU smoke tool for the hardware round (label gpu: never run by the CPU ctest
# selection). Linking it is also the link check of gufo_clef2_hip, a static
# library: it resolves the host's qwen4_35b_a3b Traits() and rocm::Ops().
if(TARGET gufo_clef2_hip)
  clef2_add_test_target(clef2_trunk_load_test
    SOURCES tests/trunk_load.cpp
    LINK gufo_clef2_hip gufo_clef2 gufo::qwen_family gufo::qwen4_35b_a3b gufo::qwen4_35b_a3b_hip
      gufo_ext_runtime gufo_ext_core gufo_ext_hip roc::hipblas hip::host Threads::Threads)
  clef2_add_ctest(clef2.trunk_load clef2_trunk_load_test LABELS "clef2;gpu;trunk" GPU)
endif()
