# SPDX-License-Identifier: MIT
# Owner: clef2-protocol. Test targets and ctest entries of this area (see clef2_tests.cmake for the helpers).
get_property(_clef2_protocol_test_declared GLOBAL PROPERTY GUFO_EXT_TARGET_clef2_protocol_test_OWNER SET)
if(NOT _clef2_protocol_test_declared)
  return()
endif()
clef2_add_test_target(clef2_protocol_test
  SOURCES tests/protocol_test.cpp
  LINK gufo_clef2 gufo_ext_runtime gufo_ext_core)
clef2_add_ctest(clef2.protocol clef2_protocol_test LABELS "clef2;cpu;protocol")
