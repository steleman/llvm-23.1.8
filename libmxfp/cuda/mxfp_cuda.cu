//===-- mxfp_cuda.cu - libmxfp products on a GPU with CUTLASS -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The kernels are CUTLASS's block-scaled tensor-core products for
// Blackwell, built here as in its example 79_blackwell_geforce_gemm, with a
// float result.
//
// How the buffers map.  CUTLASS takes A as M x K row-major, which is a
// matrix of libmxfp as it is.  It takes B as K x N column-major: N columns
// of K contiguous elements, which is our N rows of K.  D is M x N row-major,
// as c is.  The scale factors are in the tiled layout that
// mxfp_swizzle_scales() produces, with the rows of each operand as the outer
// dimension.
//
//===----------------------------------------------------------------------===//

#include "mxfp/mxfp_cuda.h"

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/kernel/tile_scheduler_params.h"
#include "cutlass/util/packed_stride.hpp"

#include <cuda_runtime.h>

#include <mutex>
#include <vector>

namespace {

using namespace cute;

/// One block-scaled product kernel, for a pair of element types.
template <class ElementA, class ElementB, int AlignmentA, int AlignmentB>
struct BlockScaledGemm {
  using ElementD = float;
  using ElementC = float;
  using ElementAccumulator = float;
  using ArchTag = cutlass::arch::Sm120;
  using OperatorClass = cutlass::arch::OpClassBlockScaledTensorOp;
  using ThreadBlockShape = Shape<_128, _128, _128>;
  using ClusterShape = Shape<_1, _1, _1>;
  static constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;

  using CollectiveEpilogue =
      typename cutlass::epilogue::collective::CollectiveBuilder<
          ArchTag, OperatorClass, ThreadBlockShape, ClusterShape,
          cutlass::epilogue::collective::EpilogueTileAuto, ElementAccumulator,
          ElementAccumulator, ElementC, cutlass::layout::RowMajor, AlignmentD,
          ElementD, cutlass::layout::RowMajor, AlignmentD,
          cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;

  using CollectiveMainloop =
      typename cutlass::gemm::collective::CollectiveBuilder<
          ArchTag, OperatorClass, ElementA, cutlass::layout::RowMajor,
          AlignmentA, ElementB, cutlass::layout::ColumnMajor, AlignmentB,
          ElementAccumulator, ThreadBlockShape, ClusterShape,
          cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
              sizeof(typename CollectiveEpilogue::SharedStorage))>,
          cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;

  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
      Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue, void>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
  using Config = typename CollectiveMainloop::Sm1xxBlkScaledConfig;

  /// All pointers are device memory.  Returns an MXFP_ status.
  static int run(int M, int N, int K, const void *A, const void *B,
                 const void *ScalesA, size_t ScalesABytes, const void *ScalesB,
                 size_t ScalesBBytes, float Alpha, float *D) {
    auto StrideA = cutlass::make_cute_packed_stride(
        typename GemmKernel::StrideA{}, {M, K, 1});
    auto StrideB = cutlass::make_cute_packed_stride(
        typename GemmKernel::StrideB{}, {N, K, 1});
    auto StrideD = cutlass::make_cute_packed_stride(
        typename GemmKernel::StrideD{}, {M, N, 1});
    auto LayoutSFA =
        Config::tile_atom_to_shape_SFA(cute::make_shape(M, N, K, 1));
    auto LayoutSFB =
        Config::tile_atom_to_shape_SFB(cute::make_shape(M, N, K, 1));
    // The kernel reads this many scales; they must be what was prepared.
    if ((size_t)size(filter_zeros(LayoutSFA)) != ScalesABytes ||
        (size_t)size(filter_zeros(LayoutSFB)) != ScalesBBytes)
      return MXFP_ERR_UNSUPPORTED;

    typename Gemm::Arguments Arguments{
        cutlass::gemm::GemmUniversalMode::kGemm,
        {M, N, K, 1},
        {static_cast<const typename ElementA::DataType *>(A), StrideA,
         static_cast<const typename ElementB::DataType *>(B), StrideB,
         static_cast<const typename ElementA::ScaleFactorType *>(ScalesA),
         LayoutSFA,
         static_cast<const typename ElementB::ScaleFactorType *>(ScalesB),
         LayoutSFB},
        {{Alpha, 0.0f}, D, StrideD, D, StrideD}};

    Gemm Op;
    if (Op.can_implement(Arguments) != cutlass::Status::kSuccess)
      return MXFP_ERR_UNSUPPORTED;
    void *Workspace = nullptr;
    size_t WorkspaceBytes = Gemm::get_workspace_size(Arguments);
    if (WorkspaceBytes && cudaMalloc(&Workspace, WorkspaceBytes) != cudaSuccess)
      return MXFP_ERR_MEMORY;
    int Result = MXFP_OK;
    if (Op.initialize(Arguments, Workspace) != cutlass::Status::kSuccess ||
        Op.run() != cutlass::Status::kSuccess ||
        cudaDeviceSynchronize() != cudaSuccess)
      Result = MXFP_ERR_DEVICE;
    cudaFree(Workspace);
    return Result;
  }
};

using Nvfp4Gemm = BlockScaledGemm<cutlass::nv_float4_t<cutlass::float_e2m1_t>,
                                  cutlass::nv_float4_t<cutlass::float_e2m1_t>,
                                  32, 32>;
using Mxfp8E4M3Gemm =
    BlockScaledGemm<cutlass::mx_float8_t<cutlass::float_e4m3_t>,
                    cutlass::mx_float8_t<cutlass::float_e4m3_t>, 16, 16>;

/// The first GPU, if it has block-scaled products.
struct Device {
  bool Usable = false;
  char Name[256] = {0};
};

const Device &device() {
  static Device D;
  static std::once_flag Once;
  std::call_once(Once, [] {
    cudaDeviceProp Prop;
    if (cudaGetDeviceProperties(&Prop, 0) != cudaSuccess || Prop.major < 10)
      return;
    snprintf(D.Name, sizeof(D.Name), "%s", Prop.name);
    D.Usable = true;
  });
  return D;
}

/// Device memory that is freed when it goes out of scope.
struct DeviceBuffer {
  void *Ptr = nullptr;
  ~DeviceBuffer() { cudaFree(Ptr); }
  bool alloc(size_t Bytes) {
    return cudaMalloc(&Ptr, Bytes ? Bytes : 1) == cudaSuccess;
  }
  bool upload(const void *Host, size_t Bytes) {
    return alloc(Bytes) &&
           (!Bytes || cudaMemcpy(Ptr, Host, Bytes, cudaMemcpyHostToDevice) ==
                          cudaSuccess);
  }
};

} // namespace

extern "C" const char *mxfp_cuda_device_name(void) {
  return device().Usable ? device().Name : nullptr;
}

extern "C" int mxfp_cuda_gemm_f32(const mxfp_tensor *A, const mxfp_tensor *B,
                                  float *C) {
  if (!A || !B || !C)
    return MXFP_ERR_ARGUMENT;
  const mxfp_format_info *IA = mxfp_get_format_info(A->format);
  const mxfp_format_info *IB = mxfp_get_format_info(B->format);
  if (!IA || !IB)
    return MXFP_ERR_FORMAT;
  if (A->cols != B->cols || !A->data || !B->data || !A->scales || !B->scales)
    return MXFP_ERR_ARGUMENT;
  if (!device().Usable)
    return MXFP_ERR_UNSUPPORTED;

  bool IsNvfp4 = A->format == MXFP_FMT_NVFP4 && B->format == MXFP_FMT_NVFP4;
  bool IsMxfp8 = A->format == MXFP_FMT_MXFP8_E4M3 &&
                 B->format == MXFP_FMT_MXFP8_E4M3;
  size_t M = A->rows, N = B->rows, K = A->cols;
  if ((!IsNvfp4 && !IsMxfp8) || !M || !N || !K || K % IA->block_size != 0 ||
      M > INT32_MAX || N > INT32_MAX || K > INT32_MAX)
    return MXFP_ERR_UNSUPPORTED;

  // The kernels write the result four floats at a time, so they want the
  // number of rows of B, which is the number of columns of the result, to
  // be a multiple of four.  Rows of zeros with zero scales make it one; the
  // columns that they produce are not copied back.
  size_t NPadded = (N + 3) / 4 * 4;

  // The scales in the layout of the kernels, rows outermost.  The padding
  // that the layout has anyway covers the added rows.
  size_t RowScales = K / IA->block_size;
  std::vector<uint8_t> ScalesA(mxfp_swizzled_scale_bytes(M, RowScales));
  std::vector<uint8_t> ScalesB(mxfp_swizzled_scale_bytes(NPadded, RowScales));
  mxfp_swizzle_scales(A->scales, M, RowScales, ScalesA.data());
  mxfp_swizzle_scales(B->scales, N, RowScales, ScalesB.data());

  size_t RowBytes = mxfp_data_bytes(A->format, K);
  DeviceBuffer DA, DB, DSA, DSB, DD;
  if (!DA.upload(A->data, M * RowBytes) || !DB.alloc(NPadded * RowBytes) ||
      !DSA.upload(ScalesA.data(), ScalesA.size()) ||
      !DSB.upload(ScalesB.data(), ScalesB.size()) ||
      !DD.alloc(M * NPadded * sizeof(float)))
    return MXFP_ERR_MEMORY;
  if (cudaMemset(DB.Ptr, 0, NPadded * RowBytes) != cudaSuccess ||
      cudaMemcpy(DB.Ptr, B->data, N * RowBytes, cudaMemcpyHostToDevice) !=
          cudaSuccess)
    return MXFP_ERR_DEVICE;

  int Result;
  if (IsNvfp4) // the global scales multiply the whole product
    Result = Nvfp4Gemm::run((int)M, (int)NPadded, (int)K, DA.Ptr, DB.Ptr,
                            DSA.Ptr, ScalesA.size(), DSB.Ptr, ScalesB.size(),
                            A->global * B->global,
                            static_cast<float *>(DD.Ptr));
  else
    Result = Mxfp8E4M3Gemm::run((int)M, (int)NPadded, (int)K, DA.Ptr, DB.Ptr,
                                DSA.Ptr, ScalesA.size(), DSB.Ptr,
                                ScalesB.size(), 1.0f,
                                static_cast<float *>(DD.Ptr));
  if (Result != MXFP_OK)
    return Result;
  // Rows of N floats out of rows of NPadded.
  if (cudaMemcpy2D(C, N * sizeof(float), DD.Ptr, NPadded * sizeof(float),
                   N * sizeof(float), M, cudaMemcpyDeviceToHost) != cudaSuccess)
    return MXFP_ERR_DEVICE;
  return MXFP_OK;
}
