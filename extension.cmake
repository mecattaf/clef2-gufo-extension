# SPDX-License-Identifier: MIT
# Native Gufo decision extension. No model bytes or downloads in this build.
#
# Source and test lists live in per-area files, each edited by one package:
#   cmake/sources_protocol.cmake   CLEF2_PROTOCOL_SOURCES
#   cmake/sources_head.cmake       CLEF2_HEAD_SOURCES (host) and CLEF2_HEAD_HIP_SOURCES,
#                                  CLEF2_HEAD_HIP_KERNELS (.hip files)
#   cmake/sources_trunk.cmake      CLEF2_TRUNK_SOURCES (host) and CLEF2_TRUNK_HIP_SOURCES,
#                                  CLEF2_TRUNK_HIP_KERNELS
#   cmake/tests_<area>.cmake       test targets of that area (included by clef2_tests.cmake)

# The trunk binds to the experimental Qwen model headers of the Gufo SDK.
if(NOT EXISTS "${GUFO_EXTENSION_BUILD_ROOT}/extension.json")
  message(FATAL_ERROR "clef2: GUFO_EXTENSION_BUILD_ROOT does not hold extension.json")
endif()
set(_clef2_probe_found FALSE)
set(_clef2_probe_dirs "")
if(TARGET gufo_ext_runtime)
  get_target_property(_clef2_rt_dirs gufo_ext_runtime INTERFACE_INCLUDE_DIRECTORIES)
  if(_clef2_rt_dirs)
    list(APPEND _clef2_probe_dirs ${_clef2_rt_dirs})
  endif()
endif()
foreach(_clef2_dir IN LISTS _clef2_probe_dirs CMAKE_INCLUDE_PATH GUFO_SDK_INCLUDE_DIRS GUFO_INCLUDE_DIRS
                         GUFO_SDK_DIR)
  if(EXISTS "${_clef2_dir}/gufo/ext/families/qwen/models/qwen4_35b_a3b/traits.hpp")
    set(_clef2_probe_found TRUE)
  endif()
endforeach()
if(NOT _clef2_probe_found AND DEFINED PROJECT_SOURCE_DIR AND
   EXISTS "${PROJECT_SOURCE_DIR}/include/gufo/ext/families/qwen/models/qwen4_35b_a3b/traits.hpp")
  set(_clef2_probe_found TRUE)
endif()
if(NOT _clef2_probe_found AND DEFINED GUFO_SDK_ROOT AND
   EXISTS "${GUFO_SDK_ROOT}/include/gufo/ext/families/qwen/models/qwen4_35b_a3b/traits.hpp")
  set(_clef2_probe_found TRUE)
endif()
if(NOT _clef2_probe_found)
  message(FATAL_ERROR "clef2: this Gufo SDK does not provide "
    "gufo/ext/families/qwen/models/qwen4_35b_a3b/traits.hpp. Clef-2 needs a Gufo "
    "build (API 0.3.111 or newer) that exports the qwen4 shared-engine headers to extensions.")
endif()

set(CLEF2_PROTOCOL_SOURCES "")
set(CLEF2_HEAD_SOURCES "")
set(CLEF2_HEAD_HIP_SOURCES "")
set(CLEF2_HEAD_HIP_KERNELS "")
set(CLEF2_TRUNK_SOURCES "")
set(CLEF2_TRUNK_HIP_SOURCES "")
set(CLEF2_TRUNK_HIP_KERNELS "")
include("${GUFO_EXTENSION_BUILD_ROOT}/cmake/sources_protocol.cmake")
include("${GUFO_EXTENSION_BUILD_ROOT}/cmake/sources_head.cmake")
include("${GUFO_EXTENSION_BUILD_ROOT}/cmake/sources_trunk.cmake")

gufo_extension_target(
  NAME gufo_clef2
  SOURCES src/extension.cpp src/json_python.cpp
    src/common/q8_quantize.cpp src/common/safetensors_files.cpp
    ${CLEF2_PROTOCOL_SOURCES} ${CLEF2_HEAD_SOURCES} ${CLEF2_TRUNK_SOURCES}
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core gufo::qwen_family gufo::qwen4_35b_a3b
)
if(TARGET gufo_clef2)
  target_include_directories(gufo_clef2 PUBLIC "${GUFO_EXTENSION_BUILD_ROOT}/src")
  if(ENGINE_ENABLE_HIP)
    target_compile_definitions(gufo_clef2 PRIVATE ENGINE_ENABLE_HIP=1)
  endif()
endif()

gufo_extension_target(
  NAME gufo_clef2_hip
  SOURCES src/provider.cpp src/runner.cpp ${CLEF2_HEAD_HIP_SOURCES} ${CLEF2_TRUNK_HIP_SOURCES}
  LINK_LIBRARIES gufo_clef2 gufo::qwen_family gufo::qwen4_35b_a3b gufo::qwen4_35b_a3b_hip
    gufo_ext_runtime gufo_ext_core gufo_ext_hip roc::hipblas hip::host Threads::Threads
)
if(TARGET gufo_clef2_hip)
  target_include_directories(gufo_clef2_hip PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  if(CLEF2_HEAD_HIP_KERNELS OR CLEF2_TRUNK_HIP_KERNELS)
    gufo_extension_hip_sources(gufo_clef2_hip
      SOURCES ${CLEF2_HEAD_HIP_KERNELS} ${CLEF2_TRUNK_HIP_KERNELS}
      OPTIONS -O3 -fno-fast-math -ffp-contract=off -Wno-unused-command-line-argument)
  endif()
endif()

# ROCm imported targets: checked here so a missing one fails with a clear message.
if(TARGET gufo_clef2_hip)
  foreach(_clef2_rocm IN ITEMS hip::host roc::hipblas)
    if(NOT TARGET ${_clef2_rocm})
      message(FATAL_ERROR "clef2: gufo_clef2_hip links ${_clef2_rocm}, which this "
        "Gufo SDK did not provide. Install ROCm HIP and hipBLAS and use a Gufo SDK "
        "whose HIP build found them.")
    endif()
  endforeach()
endif()

include("${GUFO_EXTENSION_BUILD_ROOT}/cmake/clef2_tests.cmake")
install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  "${GUFO_EXTENSION_BUILD_ROOT}/NOTICE"
  DESTINATION share/licenses/gufo/extensions/clef2)
install(DIRECTORY "${GUFO_EXTENSION_BUILD_ROOT}/LICENSES/"
  DESTINATION share/licenses/gufo/extensions/clef2/third-party)
