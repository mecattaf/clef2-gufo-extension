# SPDX-License-Identifier: MIT
# Owner: clef2-head. Host sources (loader) go in CLEF2_HEAD_SOURCES,
# HIP-side C++ in CLEF2_HEAD_HIP_SOURCES, .hip kernel files in CLEF2_HEAD_HIP_KERNELS.
# src/head/math_cpu.cpp (the float32 CPU twin) is in no shipped list: only the test target compiles it.
list(APPEND CLEF2_HEAD_SOURCES src/head/weights.cpp)
list(APPEND CLEF2_HEAD_HIP_SOURCES src/head/head.cpp)
list(APPEND CLEF2_HEAD_HIP_KERNELS src/head/kernels.hip.cpp)
