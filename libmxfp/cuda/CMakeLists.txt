# libmxfp_cuda: the matrix product of libmxfp on an NVIDIA GPU, with the
# block-scaled tensor-core kernels of CUTLASS.  Built only with
# -DLIBMXFP_ENABLE_CUDA=ON; needs the CUDA toolkit and CUTLASS 4.x.
#
#   cmake -S libmxfp -B build -DLIBMXFP_ENABLE_CUDA=ON \
#     -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
#   ninja -C build check-mxfp-cuda       # needs a GPU

enable_language(CUDA)

set(LIBMXFP_CUDA_ARCH "sm_120a" CACHE STRING
  "The -arch value for nvcc. The kernels use instructions that are specific \
to an architecture, so it must be one of the forms with a suffix, such as \
sm_120a.")
set(LIBMXFP_CUTLASS_INCLUDE_DIR "" CACHE PATH
  "The directory that holds cutlass/ and cute/, if they are not among the \
headers of the CUDA toolkit.")

add_library(mxfp_cuda SHARED mxfp_cuda.cu)
set_target_properties(mxfp_cuda PROPERTIES
  VERSION ${PROJECT_VERSION}
  SOVERSION ${PROJECT_VERSION_MAJOR}
  CUDA_STANDARD 17
  CUDA_STANDARD_REQUIRED YES
  CUDA_ARCHITECTURES OFF # -arch is given below
  CUDA_VISIBILITY_PRESET hidden)
# CUTLASS is built with relaxed constexpr rules, and needs them.
target_compile_options(mxfp_cuda PRIVATE
  -arch=${LIBMXFP_CUDA_ARCH} --expt-relaxed-constexpr)
target_include_directories(mxfp_cuda PUBLIC
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
if(LIBMXFP_CUTLASS_INCLUDE_DIR)
  target_include_directories(mxfp_cuda PRIVATE ${LIBMXFP_CUTLASS_INCLUDE_DIR})
endif()
list(GET LIBMXFP_TARGETS 0 LIBMXFP_CUDA_BASE)
target_link_libraries(mxfp_cuda PUBLIC ${LIBMXFP_CUDA_BASE})

install(TARGETS mxfp_cuda
  LIBRARY DESTINATION ${LIBMXFP_INSTALL_LIBRARY_DIR} COMPONENT mxfp)

if(LIBMXFP_INCLUDE_TESTS)
  add_executable(mxfp-cuda-test EXCLUDE_FROM_ALL ../test/gpu/gpu_backend.cu)
  set_target_properties(mxfp-cuda-test PROPERTIES
    CUDA_STANDARD 17 CUDA_ARCHITECTURES OFF)
  target_compile_options(mxfp-cuda-test PRIVATE -arch=${LIBMXFP_CUDA_ARCH})
  target_link_libraries(mxfp-cuda-test PRIVATE mxfp_cuda)
  add_custom_target(check-mxfp-cuda
    COMMAND $<TARGET_FILE:mxfp-cuda-test>
    DEPENDS mxfp-cuda-test
    COMMENT "Running the libmxfp_cuda test on the GPU"
    USES_TERMINAL)
endif()
