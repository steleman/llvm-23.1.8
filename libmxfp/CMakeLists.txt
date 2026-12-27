# CMake build for libmxfp: block-scaled low-precision floating point
# (MXFP8, MXFP4, NVFP4, FP8) and bfloat16 conversions.
#
# The library is plain C and depends on the C library only, so it can be
# built with any compiler, either on its own:
#
#   cmake -S libmxfp -B build
#
# or as one of the LLVM runtimes:
#
#   cmake -S runtimes -B build -DLLVM_ENABLE_RUNTIMES=libmxfp

cmake_minimum_required(VERSION 3.20.0)

set(LLVM_COMMON_CMAKE_UTILS ${CMAKE_CURRENT_SOURCE_DIR}/../cmake)
include(${LLVM_COMMON_CMAKE_UTILS}/Modules/CMakePolicy.cmake
  NO_POLICY_SCOPE)

project(libmxfp VERSION 0.1.0 LANGUAGES C)

include(GNUInstallDirs)

set(CMAKE_FOLDER "libmxfp")
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED YES)
set(CMAKE_C_EXTENSIONS NO)

option(LIBMXFP_ENABLE_SHARED "Build libmxfp as a shared library." ON)
option(LIBMXFP_ENABLE_STATIC "Build libmxfp as a static library." ON)
option(LIBMXFP_INCLUDE_TESTS "Build the libmxfp tests." ON)
set(LIBMXFP_INSTALL_LIBRARY_DIR "${CMAKE_INSTALL_LIBDIR}" CACHE STRING
  "Directory, relative to the install prefix, for the libraries.")

# Each kernel file is empty except on its own architecture, where it defines
# mxfp_kernels_native(); kernels_generic.c defines it everywhere else.
set(LIBMXFP_SOURCES
  src/mxfp.c
  src/kernels_aarch64.c
  src/kernels_generic.c
  src/kernels_riscv.c
  src/kernels_x86.c)

# The results are defined bit for bit: keep the compiler from contracting
# or reassociating floating-point operations.
set(LIBMXFP_COMPILE_OPTIONS -Wall -Wextra -ffp-contract=off -fno-fast-math
  -fvisibility=hidden)

set(LIBMXFP_TARGETS)
if(LIBMXFP_ENABLE_SHARED)
  add_library(mxfp_shared SHARED ${LIBMXFP_SOURCES})
  set_target_properties(mxfp_shared PROPERTIES
    OUTPUT_NAME mxfp
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR})
  list(APPEND LIBMXFP_TARGETS mxfp_shared)
endif()
if(LIBMXFP_ENABLE_STATIC)
  add_library(mxfp_static STATIC ${LIBMXFP_SOURCES})
  set_target_properties(mxfp_static PROPERTIES
    OUTPUT_NAME mxfp
    POSITION_INDEPENDENT_CODE ON)
  list(APPEND LIBMXFP_TARGETS mxfp_static)
endif()
if(NOT LIBMXFP_TARGETS)
  message(FATAL_ERROR
    "libmxfp: enable LIBMXFP_ENABLE_SHARED or LIBMXFP_ENABLE_STATIC")
endif()

foreach(target IN LISTS LIBMXFP_TARGETS)
  target_include_directories(${target} PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
  target_compile_options(${target} PRIVATE ${LIBMXFP_COMPILE_OPTIONS})
endforeach()

install(TARGETS ${LIBMXFP_TARGETS}
  LIBRARY DESTINATION ${LIBMXFP_INSTALL_LIBRARY_DIR} COMPONENT mxfp
  ARCHIVE DESTINATION ${LIBMXFP_INSTALL_LIBRARY_DIR} COMPONENT mxfp
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT mxfp)
install(DIRECTORY include/mxfp
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR} COMPONENT mxfp
  FILES_MATCHING PATTERN "*.h")

if(LIBMXFP_INCLUDE_TESTS)
  add_subdirectory(test)
endif()

# The GPU library is separate, so that libmxfp itself depends on nothing but
# the C library.
option(LIBMXFP_ENABLE_CUDA
  "Build libmxfp_cuda, the matrix product on an NVIDIA GPU with CUTLASS." OFF)
if(LIBMXFP_ENABLE_CUDA)
  add_subdirectory(cuda)
endif()
