# SPDX-License-Identifier: MIT
# Clef-2 tests: extension targets with role "test", registered with ctest.
#
#   ctest -L clef2 -LE gpu      every CPU test
#   ctest -L gpu                GPU tests (never run in the coding round)
#
# Labels: clef2;cpu;<area> for CPU tests, clef2;gpu;<area> for GPU tests.
# Model-dependent tests take the model directory from CLEF2_MODEL_DIR (cache
# variable, passed to the test as environment) and exit 77 (skipped) when empty.
#
# Test targets exist only when extension.json declares them, so a package that
# adds a test target also adds it to "targets" and "tests" in extension.json.
if(NOT DEFINED GUFO_EXTENSION_BUILD_ROOT)
  return()
endif()

set(CLEF2_MODEL_DIR "" CACHE PATH
  "Directory of the official Cloudflare/clef-2 files for tests that read them (empty: they skip)")

# clef2_add_test_target(<target> SOURCES <files> LINK <libs> [INCLUDES <dirs>])
function(clef2_add_test_target target)
  cmake_parse_arguments(ARG "" "" "SOURCES;LINK;INCLUDES" ${ARGN})
  gufo_extension_target(NAME ${target} SOURCES ${ARG_SOURCES} LINK_LIBRARIES ${ARG_LINK})
  if(TARGET ${target})
    target_include_directories(${target} PRIVATE
      "${GUFO_EXTENSION_BUILD_ROOT}/src" ${ARG_INCLUDES})
  endif()
endfunction()

# clef2_add_ctest(<name> <target> LABELS <labels> [ARGS <args>] [GPU])
function(clef2_add_ctest name target)
  cmake_parse_arguments(ARG "GPU" "" "LABELS;ARGS" ${ARGN})
  if(NOT TARGET ${target})
    return()
  endif()
  add_test(NAME ${name} COMMAND ${target} ${ARG_ARGS})
  set_tests_properties(${name} PROPERTIES LABELS "${ARG_LABELS}" SKIP_RETURN_CODE 77)
  # CLEF2_FIXTURES defaults to the checkout; CLEF2_MODEL_DIR comes from the cmake variable when given,
  # otherwise from the environment ctest runs in (an empty value would hide it and skip every test).
  set(_clef2_env "CLEF2_FIXTURES=${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures")
  if(CLEF2_MODEL_DIR)
    list(APPEND _clef2_env "CLEF2_MODEL_DIR=${CLEF2_MODEL_DIR}")
  endif()
  set_tests_properties(${name} PROPERTIES ENVIRONMENT "${_clef2_env}")
  if(ARG_GPU)
    set_tests_properties(${name} PROPERTIES RESOURCE_LOCK gpu TIMEOUT 1800)
  endif()
endfunction()

include("${GUFO_EXTENSION_BUILD_ROOT}/cmake/tests_protocol.cmake" OPTIONAL)
include("${GUFO_EXTENSION_BUILD_ROOT}/cmake/tests_head.cmake" OPTIONAL)
include("${GUFO_EXTENSION_BUILD_ROOT}/cmake/tests_trunk.cmake" OPTIONAL)
include("${GUFO_EXTENSION_BUILD_ROOT}/cmake/tests_provider.cmake" OPTIONAL)
