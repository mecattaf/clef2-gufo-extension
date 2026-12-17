# SPDX-License-Identifier: MIT
# Owner: clef2-provider. Test targets and ctest entries of this area (see clef2_tests.cmake for the helpers).
# Gufo checks all declared targets, including disabled ones. The manifest's
# hip requirement gates both executables and clef2_add_ctest skips absent targets.
set(_clef2_provider_libs gufo_clef2_hip gufo_clef2 gufo::qwen_family gufo::qwen4_35b_a3b
  gufo::qwen4_35b_a3b_hip gufo_ext_runtime gufo_ext_core gufo_ext_hip roc::hipblas hip::host Threads::Threads)

clef2_add_test_target(clef2_gpu_smoke_test
  SOURCES tests/gpu/smoke_test.cpp
  LINK ${_clef2_provider_libs})
clef2_add_ctest(clef2.gpu.smoke clef2_gpu_smoke_test GPU LABELS "clef2;gpu;provider;gfx1151")

# The parity tool is a test-role executable run by hand (see its header); the ctest entry only
# checks that it starts: without --model it exits 77 (skipped).
clef2_add_test_target(clef2_parity
  SOURCES tools/parity/clef2_parity.cpp
  LINK ${_clef2_provider_libs})
clef2_add_ctest(clef2.gpu.parity clef2_parity GPU LABELS "clef2;gpu;provider;gfx1151")
