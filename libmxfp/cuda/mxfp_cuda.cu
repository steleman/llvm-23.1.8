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

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <new>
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

using E2M1 = cutlass::float_e2m1_t;
using E4M3 = cutlass::float_e4m3_t;
using E5M2 = cutlass::float_e5m2_t;

using RunFn = int (*)(int, int, int, const void *, const void *, const void *,
                      size_t, const void *, size_t, float, float *);

/// The kernels, by the formats of the two operands.  The alignments are
/// those of CUTLASS's examples: 16 bytes of elements.
struct KernelEntry {
  mxfp_format A, B;
  RunFn Run;
};

const KernelEntry Kernels[] = {
    {MXFP_FMT_NVFP4, MXFP_FMT_NVFP4,
     BlockScaledGemm<cutlass::nv_float4_t<E2M1>, cutlass::nv_float4_t<E2M1>,
                     32, 32>::run},
    {MXFP_FMT_MXFP4, MXFP_FMT_MXFP4,
     BlockScaledGemm<cutlass::mx_float4_t<E2M1>, cutlass::mx_float4_t<E2M1>,
                     32, 32>::run},
    {MXFP_FMT_MXFP8_E4M3, MXFP_FMT_MXFP8_E4M3,
     BlockScaledGemm<cutlass::mx_float8_t<E4M3>, cutlass::mx_float8_t<E4M3>,
                     16, 16>::run},
    {MXFP_FMT_MXFP8_E5M2, MXFP_FMT_MXFP8_E5M2,
     BlockScaledGemm<cutlass::mx_float8_t<E5M2>, cutlass::mx_float8_t<E5M2>,
                     16, 16>::run},
    {MXFP_FMT_MXFP8_E4M3, MXFP_FMT_MXFP8_E5M2,
     BlockScaledGemm<cutlass::mx_float8_t<E4M3>, cutlass::mx_float8_t<E5M2>,
                     16, 16>::run},
    {MXFP_FMT_MXFP8_E5M2, MXFP_FMT_MXFP8_E4M3,
     BlockScaledGemm<cutlass::mx_float8_t<E5M2>, cutlass::mx_float8_t<E4M3>,
                     16, 16>::run},
};

RunFn kernelFor(mxfp_format A, mxfp_format B) {
  for (const KernelEntry &E : Kernels)
    if (E.A == A && E.B == B)
      return E.Run;
  return nullptr;
}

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

/// The kernels write the result four floats at a time, so they want the
/// number of rows of B, which is the number of columns of the result, to be
/// a multiple of four.
size_t padRows(size_t N) { return (N + 3) / 4 * 4; }

} // namespace

/// A matrix on the device.  The element data has room for padRows(Rows)
/// rows, the ones beyond Rows being zero, unless it was wrapped.
struct mxfp_cuda_matrix {
  mxfp_format Format;
  size_t Rows, Cols;
  float Global;
  void *Data;        // device: element data
  void *Scales;      // device: block scales in the tiled layout
  size_t ScaleBytes; // mxfp_swizzled_scale_bytes(Rows, scales per row)
  bool Owned;        // Data and Scales are freed with the matrix
  bool Padded;       // Data has padRows(Rows) rows
};

namespace {

/// Checks that a matrix can be an operand at all.
int checkShape(mxfp_format Format, size_t Rows, size_t Cols) {
  const mxfp_format_info *I = mxfp_get_format_info(Format);
  if (!I)
    return MXFP_ERR_FORMAT;
  if (!device().Usable || !I->block_size || !Rows || !Cols || Cols % 32 != 0 ||
      Rows > INT32_MAX - 4 || Cols > INT32_MAX)
    return MXFP_ERR_UNSUPPORTED;
  return MXFP_OK;
}

/// c = a * transpose(b), everything on the device.
int gemmOnDevice(const mxfp_cuda_matrix &A, const mxfp_cuda_matrix &B,
                 float *C) {
  RunFn Run = kernelFor(A.Format, B.Format);
  if (!Run || A.Cols != B.Cols)
    return Run ? MXFP_ERR_ARGUMENT : MXFP_ERR_UNSUPPORTED;
  size_t M = A.Rows, N = B.Rows, K = A.Cols, NPadded = padRows(N);
  size_t RowBytes = mxfp_data_bytes(B.Format, K);

  // A second operand without the padding rows gets a padded copy, and a
  // result that is narrower than the padded one is computed aside.
  const void *BData = B.Data;
  DeviceBuffer BCopy, DPadded;
  if (NPadded != N && !B.Padded) {
    if (!BCopy.alloc(NPadded * RowBytes))
      return MXFP_ERR_MEMORY;
    if (cudaMemset(BCopy.Ptr, 0, NPadded * RowBytes) != cudaSuccess ||
        cudaMemcpy(BCopy.Ptr, B.Data, N * RowBytes,
                   cudaMemcpyDeviceToDevice) != cudaSuccess)
      return MXFP_ERR_DEVICE;
    BData = BCopy.Ptr;
  }
  float *D = C;
  if (NPadded != N) {
    if (!DPadded.alloc(M * NPadded * sizeof(float)))
      return MXFP_ERR_MEMORY;
    D = static_cast<float *>(DPadded.Ptr);
  }

  // The global scales of the two operands multiply the whole product.
  float Alpha = 1.0f;
  if (mxfp_get_format_info(A.Format)->has_global_scale)
    Alpha *= A.Global;
  if (mxfp_get_format_info(B.Format)->has_global_scale)
    Alpha *= B.Global;
  int Result = Run((int)M, (int)NPadded, (int)K, A.Data, BData, A.Scales,
                   A.ScaleBytes, B.Scales, B.ScaleBytes, Alpha, D);
  if (Result != MXFP_OK)
    return Result;
  // Rows of N floats out of rows of NPadded.
  if (D != C &&
      cudaMemcpy2D(C, N * sizeof(float), D, NPadded * sizeof(float),
                   N * sizeof(float), M, cudaMemcpyDeviceToDevice) !=
          cudaSuccess)
    return MXFP_ERR_DEVICE;
  return MXFP_OK;
}

} // namespace

// The accelerator of mxfp_rt_gemm_f32: products that are large enough to
// be worth the copies go to the GPU; the others, and whatever the GPU has
// no kernel for, are declined and computed by libmxfp.
static int acceleratedGemm(const mxfp_tensor *A, const mxfp_tensor *B,
                           float *C) {
  // Element products below which the processor is at least as fast,
  // copies included.
  const double Threshold = 4.0 * 1024 * 1024;
  if ((double)A->rows * (double)B->rows * (double)A->cols < Threshold)
    return MXFP_ERR_UNSUPPORTED;
  int Result = mxfp_cuda_gemm_f32(A, B, C);
  static const bool Verbose = getenv("MXFP_RT_VERBOSE") != nullptr;
  if (Verbose)
    fprintf(stderr, "libmxfp_cuda: %zu x %zu x %zu product of %s and %s: %s\n",
            A->rows, B->rows, A->cols, mxfp_get_format_info(A->format)->name,
            mxfp_get_format_info(B->format)->name,
            Result == MXFP_OK ? device().Name : "left to the processor");
  return Result;
}

// Matrices that stay on the device, for mxfp_rt_matrix_to_device.
static void *acceleratedCreate(const mxfp_tensor *Host) {
  mxfp_cuda_matrix *Matrix = nullptr;
  return mxfp_cuda_matrix_create(Host, &Matrix) == MXFP_OK ? Matrix : nullptr;
}

static void acceleratedDestroy(void *Matrix) {
  mxfp_cuda_matrix_destroy(static_cast<mxfp_cuda_matrix *>(Matrix));
}

// The operands are on the device already; only the result is copied.
static int acceleratedMatrixGemm(const void *AMatrix, const void *BMatrix,
                                 float *C) {
  auto *A = static_cast<const mxfp_cuda_matrix *>(AMatrix);
  auto *B = static_cast<const mxfp_cuda_matrix *>(BMatrix);
  DeviceBuffer DC;
  size_t Bytes = A->Rows * B->Rows * sizeof(float);
  if (!DC.alloc(Bytes))
    return MXFP_ERR_MEMORY;
  int Result = mxfp_cuda_gemm_f32_device(A, B, static_cast<float *>(DC.Ptr));
  if (Result == MXFP_OK &&
      cudaMemcpy(C, DC.Ptr, Bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
    Result = MXFP_ERR_DEVICE;
  static const bool Verbose = getenv("MXFP_RT_VERBOSE") != nullptr;
  if (Verbose)
    fprintf(stderr,
            "libmxfp_cuda: %zu x %zu x %zu product of %s and %s on the "
            "device: %s\n",
            A->Rows, B->Rows, A->Cols, mxfp_get_format_info(A->Format)->name,
            mxfp_get_format_info(B->Format)->name,
            Result == MXFP_OK ? device().Name : "left to the processor");
  return Result;
}

static const mxfp_rt_accelerator CudaAccelerator = {
    acceleratedGemm, acceleratedCreate, acceleratedDestroy,
    acceleratedMatrixGemm};

// Loading the library is enough: nothing has to be compiled for it.
__attribute__((constructor)) static void installAccelerator() {
  mxfp_rt_set_accelerator(&CudaAccelerator);
}

extern "C" void mxfp_cuda_rt_enable(int Enable) {
  mxfp_rt_set_accelerator(Enable ? &CudaAccelerator : nullptr);
}

extern "C" const char *mxfp_cuda_device_name(void) {
  return device().Usable ? device().Name : nullptr;
}

extern "C" int mxfp_cuda_matrix_create(const mxfp_tensor *Host,
                                       mxfp_cuda_matrix **Out) {
  if (!Host || !Out || !Host->data || !Host->scales)
    return MXFP_ERR_ARGUMENT;
  if (int Status = checkShape(Host->format, Host->rows, Host->cols))
    return Status;
  size_t Rows = Host->rows, Padded = padRows(Rows);
  size_t RowBytes = mxfp_data_bytes(Host->format, Host->cols);
  size_t RowScales = mxfp_scale_count(Host->format, Host->cols);
  std::vector<uint8_t> Scales(mxfp_swizzled_scale_bytes(Rows, RowScales));
  mxfp_swizzle_scales(Host->scales, Rows, RowScales, Scales.data());

  DeviceBuffer Data, DeviceScales;
  if (!Data.alloc(Padded * RowBytes) ||
      !DeviceScales.upload(Scales.data(), Scales.size()))
    return MXFP_ERR_MEMORY;
  if (cudaMemset(Data.Ptr, 0, Padded * RowBytes) != cudaSuccess ||
      cudaMemcpy(Data.Ptr, Host->data, Rows * RowBytes,
                 cudaMemcpyHostToDevice) != cudaSuccess)
    return MXFP_ERR_DEVICE;
  mxfp_cuda_matrix *Matrix = new (std::nothrow) mxfp_cuda_matrix{
      Host->format, Rows,         Host->cols, Host->global, Data.Ptr,
      DeviceScales.Ptr, Scales.size(), true,       true};
  if (!Matrix)
    return MXFP_ERR_MEMORY;
  Data.Ptr = DeviceScales.Ptr = nullptr; // the matrix owns them now
  *Out = Matrix;
  return MXFP_OK;
}

extern "C" int mxfp_cuda_matrix_wrap(mxfp_format Format, const void *Data,
                                     const void *Scales, float Global,
                                     size_t Rows, size_t Cols,
                                     mxfp_cuda_matrix **Out) {
  if (!Data || !Scales || !Out)
    return MXFP_ERR_ARGUMENT;
  if (int Status = checkShape(Format, Rows, Cols))
    return Status;
  mxfp_cuda_matrix *Matrix = new (std::nothrow) mxfp_cuda_matrix{
      Format,
      Rows,
      Cols,
      Global,
      const_cast<void *>(Data),
      const_cast<void *>(Scales),
      mxfp_swizzled_scale_bytes(Rows, mxfp_scale_count(Format, Cols)),
      false,
      false};
  if (!Matrix)
    return MXFP_ERR_MEMORY;
  *Out = Matrix;
  return MXFP_OK;
}

extern "C" void mxfp_cuda_matrix_destroy(mxfp_cuda_matrix *Matrix) {
  if (!Matrix)
    return;
  if (Matrix->Owned) {
    cudaFree(Matrix->Data);
    cudaFree(Matrix->Scales);
  }
  delete Matrix;
}

extern "C" int mxfp_cuda_gemm_f32_device(const mxfp_cuda_matrix *A,
                                         const mxfp_cuda_matrix *B, float *C) {
  if (!A || !B || !C)
    return MXFP_ERR_ARGUMENT;
  return gemmOnDevice(*A, *B, C);
}

extern "C" int mxfp_cuda_gemm_f32(const mxfp_tensor *A, const mxfp_tensor *B,
                                  float *C) {
  if (!A || !B || !C)
    return MXFP_ERR_ARGUMENT;
  if (!mxfp_get_format_info(A->format) || !mxfp_get_format_info(B->format))
    return MXFP_ERR_FORMAT;
  if (A->cols != B->cols)
    return MXFP_ERR_ARGUMENT;
  if (!kernelFor(A->format, B->format))
    return MXFP_ERR_UNSUPPORTED;
  mxfp_cuda_matrix *DA = nullptr, *DB = nullptr;
  int Result = mxfp_cuda_matrix_create(A, &DA);
  if (Result == MXFP_OK)
    Result = mxfp_cuda_matrix_create(B, &DB);
  DeviceBuffer DC;
  size_t Bytes = A->rows * B->rows * sizeof(float);
  if (Result == MXFP_OK && !DC.alloc(Bytes))
    Result = MXFP_ERR_MEMORY;
  if (Result == MXFP_OK)
    Result = gemmOnDevice(*DA, *DB, static_cast<float *>(DC.Ptr));
  if (Result == MXFP_OK &&
      cudaMemcpy(C, DC.Ptr, Bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
    Result = MXFP_ERR_DEVICE;
  mxfp_cuda_matrix_destroy(DA);
  mxfp_cuda_matrix_destroy(DB);
  return Result;
}
