# SPDX-License-Identifier: MIT
# Owner: clef2-head. Test targets and ctest entries of this area (see clef2_tests.cmake for the helpers).
set(_clef2_head_runtime gufo_ext_runtime gufo_ext_core)

# CPU: the float32 twin against the official head's goldens (needs CLEF2_MODEL_DIR).
clef2_add_test_target(clef2_head_test
  SOURCES tests/head_test.cpp src/head/math_cpu.cpp
  LINK gufo_clef2 ${_clef2_head_runtime})
clef2_add_ctest(clef2.head clef2_head_test LABELS "clef2;cpu;head")

# GPU (never run in the coding round): the HIP head against the same goldens.
clef2_add_test_target(clef2_head_gpu_test
  SOURCES tests/gpu/head_gpu_test.cpp
  LINK gufo_clef2_hip gufo_clef2 ${_clef2_head_runtime} gufo_ext_hip hip::host)
clef2_add_ctest(clef2.gpu.head clef2_head_gpu_test GPU LABELS "clef2;gpu;head;gfx1151")
