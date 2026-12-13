# SPDX-License-Identifier: MIT
# Owner: clef2-trunk. Host sources in CLEF2_TRUNK_SOURCES, HIP-side C++ in
# CLEF2_TRUNK_HIP_SOURCES, .hip kernel files in CLEF2_TRUNK_HIP_KERNELS.
#
# Host library (gufo_clef2): the tensor map, the n-gram extents and the
# weight source (engine headers without HIP). HIP library (gufo_clef2_hip):
# the capture stages and clef2::Trunk, which load the shared qwen4exp engine.
list(APPEND CLEF2_TRUNK_SOURCES
  src/trunk/tensor_map.cpp
  src/trunk/ngram_extents.cpp
  src/trunk/weight_source.cpp)
list(APPEND CLEF2_TRUNK_HIP_SOURCES
  src/trunk/stages.cpp
  src/trunk/trunk.cpp)
