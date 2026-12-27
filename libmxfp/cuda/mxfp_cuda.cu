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
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/kernel/tile_scheduler_params.h"
#include "cutlass/util/packed_stride.hpp"

#include <cuda_fp4.h>
#include <cuda_fp8.h>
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

/// The product of bfloat16 matrices, with CUTLASS's general tensor-core
/// kernel: the Blackwell builders of CUTLASS only cover the 8-, 6- and
/// 4-bit formats on this class of GPU.  The tile sizes are given because
/// the default configuration for these types asks for more shared memory
/// than such a GPU has.
struct Bf16Gemm {
  using Element = cutlass::bfloat16_t;
  using Gemm = cutlass::gemm::device::Gemm<
      Element, cutlass::layout::RowMajor, Element, cutlass::layout::ColumnMajor,
      float, cutlass::layout::RowMajor, float, cutlass::arch::OpClassTensorOp,
      cutlass::arch::Sm80, cutlass::gemm::GemmShape<128, 128, 32>,
      cutlass::gemm::GemmShape<64, 64, 32>, cutlass::gemm::GemmShape<16, 8, 16>,
      cutlass::epilogue::thread::LinearCombination<float, 4, float, float>,
      cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 3>;

  /// All pointers are device memory.  Returns an MXFP_ status.
  static int run(int M, int N, int K, const void *A, const void *B, float *D) {
    typename Gemm::Arguments Arguments{{M, N, K},
                                       {static_cast<const Element *>(A), K},
                                       {static_cast<const Element *>(B), K},
                                       {D, N},
                                       {D, N},
                                       {1.0f, 0.0f}};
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

/// The format whose kernel multiplies a format.  FP8 with one scale per
/// tensor is MXFP8 with every block scale one, the tensor's scale applying
/// to the whole product; FP8 in blocks of 128 is MXFP8 with each scale
/// repeated for the four blocks of 32 that it covers.
mxfp_format kernelFormat(mxfp_format Format) {
  switch (Format) {
  case MXFP_FMT_FP8_E4M3:
  case MXFP_FMT_FP8_B128_E4M3:
    return MXFP_FMT_MXFP8_E4M3;
  case MXFP_FMT_FP8_E5M2:
  case MXFP_FMT_FP8_B128_E5M2:
    return MXFP_FMT_MXFP8_E5M2;
  default:
    return Format;
  }
}

/// The kernel for two operands, which must have the same block size, as in
/// libmxfp.
RunFn kernelFor(mxfp_format A, mxfp_format B) {
  const mxfp_format_info *IA = mxfp_get_format_info(A);
  const mxfp_format_info *IB = mxfp_get_format_info(B);
  if (!IA || !IB || IA->block_size != IB->block_size)
    return nullptr;
  for (const KernelEntry &E : Kernels)
    if (E.A == kernelFormat(A) && E.B == kernelFormat(B))
      return E.Run;
  return nullptr;
}

/// The number of scales that the kernels read for a row.
size_t kernelRowScales(mxfp_format Format, size_t Cols) {
  return Cols / (mxfp_get_format_info(Format)->block_size == 16 ? 16 : 32);
}

/// The scales of a matrix, given as libmxfp keeps them, as the kernels read
/// them: one for each of their blocks, in the tiled layout.
std::vector<uint8_t> kernelScales(mxfp_format Format, const uint8_t *Scales,
                                  size_t Rows, size_t Cols) {
  size_t Block = mxfp_get_format_info(Format)->block_size;
  size_t Per = kernelRowScales(Format, Cols);
  size_t HostPer = mxfp_scale_count(Format, Cols);
  std::vector<uint8_t> Flat(Rows * Per);
  for (size_t R = 0; R < Rows; ++R)
    for (size_t J = 0; J < Per; ++J)
      Flat[R * Per + J] = Block == 0     ? 127 // E8M0 for one
                          : Block == 128 ? Scales[R * HostPer + J / 4]
                                         : Scales[R * HostPer + J];
  std::vector<uint8_t> Tiled(mxfp_swizzled_scale_bytes(Rows, Per));
  mxfp_swizzle_scales(Flat.data(), Rows, Per, Tiled.data());
  return Tiled;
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
  if (!device().Usable || !Rows || !Cols || Cols % 32 != 0 ||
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

//--- Quantization on the device ---------------------------------------------//
//
// The largest magnitude of each block is found on the device and the
// elements are encoded there.  In between, the scales are computed by
// libmxfp on the host from those magnitudes, which are a small fraction of
// the data, so that they are the ones that mxfp_quantize_f32 chooses.  The
// encodings are the device's own conversions, which the tests in test/gpu
// show to agree with libmxfp's.
//
// The kernels are static rather than in the unnamed namespace, which nvcc
// does not accept for kernels when that namespace is opened more than once.

/// Out[b] = the largest magnitude in block b, ignoring NaNs.
static __global__ void blockAmaxKernel(const float *X, size_t Cols, size_t Block,
                                size_t BlocksPerRow, size_t NBlocks,
                                float *Out) {
  size_t B = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (B >= NBlocks)
    return;
  size_t First = (B % BlocksPerRow) * Block;
  const float *P = X + (B / BlocksPerRow) * Cols + First;
  size_t N = Cols - First < (size_t)Block ? Cols - First : (size_t)Block;
  float Max = 0.0f;
  for (size_t I = 0; I < N; ++I) {
    float A = fabsf(P[I]);
    if (A > Max)
      Max = A;
  }
  Out[B] = Max;
}

/// One element, scaled and encoded as mxfp_encode_element does to nearest
/// even.  A NaN keeps its sign in the 8-bit formats, as in libmxfp on a
/// processor whose multiplication keeps it; the sign is taken from the
/// element itself because the device's multiplication does not.
static __device__ inline uint8_t encodeElement(float X, float Factor,
                                               int Element) {
  float V = X * Factor;
  if (Element == MXFP_ELEM_E2M1)
    return __nv_cvt_float_to_fp4(V, __NV_E2M1, cudaRoundNearest);
  if (V != V)
    return (uint8_t)((signbit(X) ? 0x80 : 0) |
                     (Element == MXFP_ELEM_E4M3 ? 0x7f : 0x7e));
  return __nv_cvt_float_to_fp8(V, __NV_SATFINITE,
                               Element == MXFP_ELEM_E4M3 ? __NV_E4M3
                                                         : __NV_E5M2);
}

/// The same with stochastic rounding: mxfp_encode_element's own steps, since
/// they define which way an element goes for given random bits.  RBits are
/// the eight random bits of this element.
static __device__ inline uint8_t encodeStochastic(float X, float Factor,
                                                  int Element, uint32_t RBits) {
  // Exponent bits, mantissa bits, bias, largest finite code, NaN code.
  const int ExpBits = Element == MXFP_ELEM_E2M1   ? 2
                      : Element == MXFP_ELEM_E4M3 ? 4
                                                  : 5;
  const int MantBits = Element == MXFP_ELEM_E2M1   ? 1
                       : Element == MXFP_ELEM_E4M3 ? 3
                                                   : 2;
  const int Bias = Element == MXFP_ELEM_E2M1   ? 1
                   : Element == MXFP_ELEM_E4M3 ? 7
                                               : 15;
  const uint32_t MaxCode = Element == MXFP_ELEM_E2M1   ? 0x7
                           : Element == MXFP_ELEM_E4M3 ? 0x7e
                                                       : 0x7b;
  const uint32_t NaNCode = Element == MXFP_ELEM_E2M1   ? 0
                           : Element == MXFP_ELEM_E4M3 ? 0x7f
                                                       : 0x7e;
  float V = X * Factor;
  uint32_t SignBit = 1u << (ExpBits + MantBits);
  uint32_t Bits = __float_as_uint(V);
  uint32_t Abs = Bits & 0x7fffffffu;
  if (Abs > 0x7f800000u) // NaN: the sign of the element, see encodeElement
    return (uint8_t)(NaNCode ? ((signbit(X) ? SignBit : 0) | NaNCode)
                             : MaxCode);
  uint32_t Sign = (Bits >> 31) ? SignBit : 0;
  if (Abs == 0)
    return (uint8_t)Sign;
  if (Abs == 0x7f800000u)
    return (uint8_t)(Sign | MaxCode);
  int EMin = 1 - Bias;
  int Exp = (int)(Abs >> 23) - 127;
  if (Exp < EMin)
    Exp = EMin;
  if (Exp > 64)
    return (uint8_t)(Sign | MaxCode);
  // The significand in units of the last place; exact.
  double Q = scalbn((double)__uint_as_float(Abs), MantBits - Exp);
  uint32_t N = (uint32_t)Q;
  double Frac = Q - (double)N;
  if ((uint32_t)(Frac * 256.0) + RBits >= 256u)
    ++N;
  uint32_t Implicit = 1u << MantBits;
  if (N == 2 * Implicit) {
    N = Implicit;
    ++Exp;
  }
  uint32_t Code = N < Implicit
                      ? N
                      : (((uint32_t)(Exp + Bias) << MantBits) | (N - Implicit));
  if (Code > MaxCode)
    Code = MaxCode;
  return (uint8_t)(Sign | Code);
}

/// The random bits of element Index for a seed: libmxfp draws one byte for
/// each element in order from the 64-bit outputs of a counter-based
/// generator, low byte first, so they can be computed for any element.
static __device__ inline uint32_t randomBits(uint64_t Seed, size_t Index) {
  uint64_t Z = Seed + (uint64_t)(Index / 8 + 1) * 0x9e3779b97f4a7c15ull;
  Z = (Z ^ (Z >> 30)) * 0xbf58476d1ce4e5b9ull;
  Z = (Z ^ (Z >> 27)) * 0x94d049bb133111ebull;
  Z ^= Z >> 31;
  return (uint32_t)(Z >> (8 * (Index % 8))) & 0xff;
}

static __device__ inline uint8_t encodeAt(const float *XRow,
                                          const float *FRow, size_t Row,
                                          size_t Col, size_t Cols, size_t Block,
                                          int Element, int Stochastic,
                                          uint64_t Seed) {
  float X = XRow[Col], Factor = FRow[Col / Block];
  if (!Stochastic)
    return encodeElement(X, Factor, Element);
  return encodeStochastic(X, Factor, Element,
                          randomBits(Seed, Row * Cols + Col));
}

/// One byte of element data per thread: an 8-bit element, or two 4-bit ones
/// with the first in the low four bits.
static __global__ void encodeKernel(const float *X, const float *Factors,
                                    size_t Cols, size_t Block,
                                    size_t BlocksPerRow, size_t RowBytes,
                                    size_t NBytes, int Element,
                                    int Stochastic, uint64_t Seed,
                                    uint8_t *Out) {
  size_t I = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (I >= NBytes)
    return;
  size_t Row = I / RowBytes, Byte = I % RowBytes;
  const float *XRow = X + Row * Cols;
  const float *FRow = Factors + Row * BlocksPerRow;
  if (Element != MXFP_ELEM_E2M1) {
    Out[I] = encodeAt(XRow, FRow, Row, Byte, Cols, Block, Element, Stochastic,
                      Seed);
    return;
  }
  size_t Col = 2 * Byte; // the number of columns is even
  uint8_t Lo = encodeAt(XRow, FRow, Row, Col, Cols, Block, Element,
                        Stochastic, Seed);
  uint8_t Hi = encodeAt(XRow, FRow, Row, Col + 1, Cols, Block, Element,
                        Stochastic, Seed);
  Out[I] = (uint8_t)(Lo | (Hi << 4));
}

static unsigned gridFor(size_t N) { return (unsigned)((N + 255) / 256); }

extern "C" int
mxfp_cuda_quantize_f32_device(mxfp_format Format, const float *Values,
                              size_t Rows, size_t Cols,
                              const mxfp_quantize_options *Options,
                              mxfp_cuda_matrix **Out) {
  if (!Values || !Out)
    return MXFP_ERR_ARGUMENT;
  mxfp_rounding Rounding =
      Options ? Options->rounding : MXFP_ROUND_NEAREST_EVEN;
  if (Rounding != MXFP_ROUND_NEAREST_EVEN && Rounding != MXFP_ROUND_STOCHASTIC)
    return MXFP_ERR_ARGUMENT;
  size_t Tile = Options ? Options->tile_rows : 0;
  if (int Status = checkShape(Format, Rows, Cols))
    return Status;
  const mxfp_format_info *I = mxfp_get_format_info(Format);
  // A format without block scales is handled as one block per row, which
  // gives the largest magnitude of the tensor and one factor for all.
  size_t Block = I->block_size ? I->block_size : Cols;
  size_t BlocksPerRow = (Cols + Block - 1) / Block;
  size_t NBlocks = Rows * BlocksPerRow;
  size_t RowBytes = mxfp_data_bytes(Format, Cols), Padded = padRows(Rows);

  // The largest magnitudes, to the host; the scales and factors, back.
  DeviceBuffer DAMax, DFactors, DData, DScales;
  if (!DAMax.alloc(NBlocks * sizeof(float)))
    return MXFP_ERR_MEMORY;
  blockAmaxKernel<<<gridFor(NBlocks), 256>>>(
      Values, Cols, Block, BlocksPerRow, NBlocks,
      static_cast<float *>(DAMax.Ptr));
  std::vector<float> AMax(NBlocks), Factors(NBlocks);
  if (cudaMemcpy(AMax.data(), DAMax.Ptr, NBlocks * sizeof(float),
                 cudaMemcpyDeviceToHost) != cudaSuccess)
    return MXFP_ERR_DEVICE;
  float TensorAMax = 0.0f, Global = 1.0f;
  for (float A : AMax)
    if (A > TensorAMax)
      TensorAMax = A;
  // Scales shared down the rows: every block takes the largest magnitude of
  // its group of rows.  The magnitudes are here anyway.
  if (Tile > 1 && I->block_size)
    for (size_t R0 = 0; R0 < Rows; R0 += Tile) {
      size_t RN = Rows - R0 < Tile ? Rows - R0 : Tile;
      for (size_t B = 0; B < BlocksPerRow; ++B) {
        float Max = 0.0f;
        for (size_t R = R0; R < R0 + RN; ++R)
          if (AMax[R * BlocksPerRow + B] > Max)
            Max = AMax[R * BlocksPerRow + B];
        for (size_t R = R0; R < R0 + RN; ++R)
          AMax[R * BlocksPerRow + B] = Max;
      }
    }
  std::vector<uint8_t> Scales(NBlocks);
  if (int Status =
          mxfp_scales_from_amax(Format, AMax.data(), NBlocks, TensorAMax,
                                Scales.data(), Factors.data(), &Global))
    return Status;
  if (!I->block_size) // one factor: the same for every row
    for (float &F : Factors)
      F = Factors[0];
  std::vector<uint8_t> Tiled = kernelScales(Format, Scales.data(), Rows, Cols);

  if (!DFactors.upload(Factors.data(), NBlocks * sizeof(float)) ||
      !DScales.upload(Tiled.data(), Tiled.size()) ||
      !DData.alloc(Padded * RowBytes))
    return MXFP_ERR_MEMORY;
  if (cudaMemset(DData.Ptr, 0, Padded * RowBytes) != cudaSuccess)
    return MXFP_ERR_DEVICE;
  encodeKernel<<<gridFor(Rows * RowBytes), 256>>>(
      Values, static_cast<const float *>(DFactors.Ptr), Cols, Block,
      BlocksPerRow, RowBytes, Rows * RowBytes, (int)I->element,
      Rounding == MXFP_ROUND_STOCHASTIC, Options ? Options->seed : 0,
      static_cast<uint8_t *>(DData.Ptr));
  if (cudaDeviceSynchronize() != cudaSuccess)
    return MXFP_ERR_DEVICE;

  mxfp_cuda_matrix *Matrix = new (std::nothrow) mxfp_cuda_matrix{
      Format,      Rows,         Cols, I->has_global_scale ? Global : 1.0f,
      DData.Ptr,   DScales.Ptr,  Tiled.size(), true, true};
  if (!Matrix)
    return MXFP_ERR_MEMORY;
  DData.Ptr = DScales.Ptr = nullptr; // the matrix owns them now
  *Out = Matrix;
  return MXFP_OK;
}

extern "C" int mxfp_cuda_matrix_download(const mxfp_cuda_matrix *Matrix,
                                         uint8_t *Data, uint8_t *Scales,
                                         float *Global) {
  if (!Matrix || !Data)
    return MXFP_ERR_ARGUMENT;
  size_t RowBytes = mxfp_data_bytes(Matrix->Format, Matrix->Cols);
  size_t RowScales = mxfp_scale_count(Matrix->Format, Matrix->Cols);
  if (RowScales && !Scales)
    return MXFP_ERR_ARGUMENT;
  size_t Per = kernelRowScales(Matrix->Format, Matrix->Cols);
  std::vector<uint8_t> Tiled(Matrix->ScaleBytes), Flat(Matrix->Rows * Per);
  if (cudaMemcpy(Data, Matrix->Data, Matrix->Rows * RowBytes,
                 cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaMemcpy(Tiled.data(), Matrix->Scales, Tiled.size(),
                 cudaMemcpyDeviceToHost) != cudaSuccess)
    return MXFP_ERR_DEVICE;
  mxfp_unswizzle_scales(Tiled.data(), Matrix->Rows, Per, Flat.data());
  // Back to one scale per block of the format (none if it has no blocks).
  size_t Every = RowScales ? (Per + RowScales - 1) / RowScales : 1;
  for (size_t R = 0; R < Matrix->Rows; ++R)
    for (size_t B = 0; B < RowScales; ++B)
      Scales[R * RowScales + B] = Flat[R * Per + B * Every];
  if (Global)
    *Global = Matrix->Global;
  return MXFP_OK;
}

//--- The accelerator of the mxfp_rt_ functions ------------------------------//

/// A product that stays on the device.
struct CudaValues {
  float *Ptr;
  size_t Rows, Cols;
};

static void *acceleratedValuesGemm(const void *AMatrix, const void *BMatrix) {
  auto *A = static_cast<const mxfp_cuda_matrix *>(AMatrix);
  auto *B = static_cast<const mxfp_cuda_matrix *>(BMatrix);
  DeviceBuffer DC;
  if (!DC.alloc(A->Rows * B->Rows * sizeof(float)) ||
      mxfp_cuda_gemm_f32_device(A, B, static_cast<float *>(DC.Ptr)) != MXFP_OK)
    return nullptr;
  CudaValues *V = new (std::nothrow)
      CudaValues{static_cast<float *>(DC.Ptr), A->Rows, B->Rows};
  if (V)
    DC.Ptr = nullptr;
  static const bool Verbose = getenv("MXFP_RT_VERBOSE") != nullptr;
  if (V && Verbose)
    fprintf(stderr,
            "libmxfp_cuda: %zu x %zu x %zu product of %s and %s kept on the "
            "device: %s\n",
            A->Rows, B->Rows, A->Cols, mxfp_get_format_info(A->Format)->name,
            mxfp_get_format_info(B->Format)->name, device().Name);
  return V;
}

static int acceleratedValuesDownload(const void *Values, float *Dst) {
  auto *V = static_cast<const CudaValues *>(Values);
  return cudaMemcpy(Dst, V->Ptr, V->Rows * V->Cols * sizeof(float),
                    cudaMemcpyDeviceToHost) == cudaSuccess
             ? MXFP_OK
             : MXFP_ERR_DEVICE;
}

static void acceleratedValuesDestroy(void *Values) {
  auto *V = static_cast<CudaValues *>(Values);
  cudaFree(V->Ptr);
  delete V;
}

static void *acceleratedValuesQuantize(const void *Values, mxfp_format Format,
                                       const mxfp_quantize_options *Options,
                                       float *Global) {
  auto *V = static_cast<const CudaValues *>(Values);
  mxfp_cuda_matrix *Matrix = nullptr;
  if (mxfp_cuda_quantize_f32_device(Format, V->Ptr, V->Rows, V->Cols, Options,
                                    &Matrix) != MXFP_OK)
    return nullptr;
  *Global = Matrix->Global;
  static const bool Verbose = getenv("MXFP_RT_VERBOSE") != nullptr;
  if (Verbose)
    fprintf(stderr, "libmxfp_cuda: %zu x %zu quantized to %s on the device\n",
            V->Rows, V->Cols, mxfp_get_format_info(Format)->name);
  return Matrix;
}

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

extern "C" int mxfp_cuda_bf16_gemm_f32(const uint16_t *A, size_t ARows,
                                       const uint16_t *B, size_t BRows,
                                       size_t Cols, float *C) {
  if (!A || !B || !C)
    return MXFP_ERR_ARGUMENT;
  if (!device().Usable || !ARows || !BRows || !Cols || Cols % 8 != 0 ||
      ARows > INT32_MAX || BRows > INT32_MAX - 4 || Cols > INT32_MAX)
    return MXFP_ERR_UNSUPPORTED;
  // As for the block formats: rows of zeros make the number of rows of b a
  // multiple of four, and the columns that they produce are not copied back.
  size_t NPadded = padRows(BRows), RowBytes = Cols * sizeof(uint16_t);
  DeviceBuffer DA, DB, DD;
  if (!DA.upload(A, ARows * RowBytes) || !DB.alloc(NPadded * RowBytes) ||
      !DD.alloc(ARows * NPadded * sizeof(float)))
    return MXFP_ERR_MEMORY;
  if (cudaMemset(DB.Ptr, 0, NPadded * RowBytes) != cudaSuccess ||
      cudaMemcpy(DB.Ptr, B, BRows * RowBytes, cudaMemcpyHostToDevice) !=
          cudaSuccess)
    return MXFP_ERR_DEVICE;
  int Result = Bf16Gemm::run((int)ARows, (int)NPadded, (int)Cols, DA.Ptr,
                             DB.Ptr, static_cast<float *>(DD.Ptr));
  if (Result != MXFP_OK)
    return Result;
  if (cudaMemcpy2D(C, BRows * sizeof(float), DD.Ptr, NPadded * sizeof(float),
                   BRows * sizeof(float), ARows, cudaMemcpyDeviceToHost) !=
      cudaSuccess)
    return MXFP_ERR_DEVICE;
  return MXFP_OK;
}

//--- bfloat16 matrices that stay on the device ------------------------------//

/// A bfloat16 matrix on the device, with room for padRows(Rows) rows, the
/// ones beyond Rows being zero.
struct CudaBf16 {
  uint16_t *Ptr;
  size_t Rows, Cols;
};

static bool bf16Fits(size_t Rows, size_t Cols) {
  return device().Usable && Rows && Cols && Cols % 8 == 0 &&
         Rows <= INT32_MAX - 4 && Cols <= INT32_MAX;
}

static void *acceleratedBf16Create(const uint16_t *Host, size_t Rows,
                                   size_t Cols) {
  if (!Host || !bf16Fits(Rows, Cols))
    return nullptr;
  size_t RowBytes = Cols * sizeof(uint16_t), Padded = padRows(Rows);
  DeviceBuffer D;
  if (!D.alloc(Padded * RowBytes) ||
      cudaMemset(D.Ptr, 0, Padded * RowBytes) != cudaSuccess ||
      cudaMemcpy(D.Ptr, Host, Rows * RowBytes, cudaMemcpyHostToDevice) !=
          cudaSuccess)
    return nullptr;
  CudaBf16 *M =
      new (std::nothrow) CudaBf16{static_cast<uint16_t *>(D.Ptr), Rows, Cols};
  if (M)
    D.Ptr = nullptr;
  return M;
}

static void acceleratedBf16Destroy(void *Matrix) {
  auto *M = static_cast<CudaBf16 *>(Matrix);
  cudaFree(M->Ptr);
  delete M;
}

// The operands are on the device and the result stays there.
static void *acceleratedBf16ValuesGemm(const void *AMatrix,
                                       const void *BMatrix) {
  auto *A = static_cast<const CudaBf16 *>(AMatrix);
  auto *B = static_cast<const CudaBf16 *>(BMatrix);
  size_t M = A->Rows, N = B->Rows, NPadded = padRows(N);
  DeviceBuffer DC, DPadded;
  if (A->Cols != B->Cols || !DC.alloc(M * N * sizeof(float)))
    return nullptr;
  float *D = static_cast<float *>(DC.Ptr);
  if (NPadded != N) { // computed aside, then narrowed
    if (!DPadded.alloc(M * NPadded * sizeof(float)))
      return nullptr;
    D = static_cast<float *>(DPadded.Ptr);
  }
  if (Bf16Gemm::run((int)M, (int)NPadded, (int)A->Cols, A->Ptr, B->Ptr, D) !=
      MXFP_OK)
    return nullptr;
  if (D != DC.Ptr &&
      cudaMemcpy2D(DC.Ptr, N * sizeof(float), D, NPadded * sizeof(float),
                   N * sizeof(float), M, cudaMemcpyDeviceToDevice) !=
          cudaSuccess)
    return nullptr;
  CudaValues *V =
      new (std::nothrow) CudaValues{static_cast<float *>(DC.Ptr), M, N};
  if (V)
    DC.Ptr = nullptr;
  static const bool Verbose = getenv("MXFP_RT_VERBOSE") != nullptr;
  if (V && Verbose)
    fprintf(stderr,
            "libmxfp_cuda: %zu x %zu x %zu product of bfloat16 kept on the "
            "device: %s\n",
            M, N, A->Cols, device().Name);
  return V;
}

/// float to bfloat16, to nearest even, as mxfp_bf16_from_f32 does it.
static __global__ void toBf16Kernel(const float *X, size_t N, uint16_t *Out) {
  size_t I = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (I >= N)
    return;
  uint32_t Bits = __float_as_uint(X[I]);
  if ((Bits & 0x7fffffffu) > 0x7f800000u) {
    Out[I] = (uint16_t)((Bits >> 16) | 0x0040u); // quiet the NaN
    return;
  }
  Bits += 0x7fffu + ((Bits >> 16) & 1);
  Out[I] = (uint16_t)(Bits >> 16);
}

static void *acceleratedValuesToBf16(const void *Values) {
  auto *V = static_cast<const CudaValues *>(Values);
  if (!bf16Fits(V->Rows, V->Cols))
    return nullptr;
  size_t RowBytes = V->Cols * sizeof(uint16_t), Padded = padRows(V->Rows);
  DeviceBuffer D;
  if (!D.alloc(Padded * RowBytes) ||
      cudaMemset(D.Ptr, 0, Padded * RowBytes) != cudaSuccess)
    return nullptr;
  size_t N = V->Rows * V->Cols;
  toBf16Kernel<<<gridFor(N), 256>>>(V->Ptr, N, static_cast<uint16_t *>(D.Ptr));
  if (cudaDeviceSynchronize() != cudaSuccess)
    return nullptr;
  CudaBf16 *M = new (std::nothrow)
      CudaBf16{static_cast<uint16_t *>(D.Ptr), V->Rows, V->Cols};
  if (M)
    D.Ptr = nullptr;
  static const bool Verbose = getenv("MXFP_RT_VERBOSE") != nullptr;
  if (M && Verbose)
    fprintf(stderr, "libmxfp_cuda: %zu x %zu rounded to bfloat16 on the device\n",
            V->Rows, V->Cols);
  return M;
}

// The accelerator's bfloat16 product: as for the block formats, only what
// is large enough to be worth the copies.
static int acceleratedBf16Gemm(const uint16_t *A, size_t ARows,
                               const uint16_t *B, size_t BRows, size_t Cols,
                               float *C) {
  const double Threshold = 4.0 * 1024 * 1024;
  if ((double)ARows * (double)BRows * (double)Cols < Threshold)
    return MXFP_ERR_UNSUPPORTED;
  int Result = mxfp_cuda_bf16_gemm_f32(A, ARows, B, BRows, Cols, C);
  static const bool Verbose = getenv("MXFP_RT_VERBOSE") != nullptr;
  if (Verbose)
    fprintf(stderr, "libmxfp_cuda: %zu x %zu x %zu product of bfloat16: %s\n",
            ARows, BRows, Cols,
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
    acceleratedGemm,           acceleratedCreate,
    acceleratedDestroy,        acceleratedMatrixGemm,
    acceleratedValuesGemm,     acceleratedValuesDownload,
    acceleratedValuesDestroy,  acceleratedValuesQuantize,
    acceleratedBf16Gemm,       acceleratedBf16Create,
    acceleratedBf16Destroy,    acceleratedBf16ValuesGemm,
    acceleratedValuesToBf16};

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
  if (!Host || !Out || !Host->data)
    return MXFP_ERR_ARGUMENT;
  if (int Status = checkShape(Host->format, Host->rows, Host->cols))
    return Status;
  if (mxfp_get_format_info(Host->format)->block_size && !Host->scales)
    return MXFP_ERR_ARGUMENT;
  size_t Rows = Host->rows, Padded = padRows(Rows);
  size_t RowBytes = mxfp_data_bytes(Host->format, Host->cols);
  std::vector<uint8_t> Scales =
      kernelScales(Host->format, Host->scales, Rows, Host->cols);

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
  // Only where the caller's scales are the kernels' scales.
  size_t Block = mxfp_get_format_info(Format)->block_size;
  if (Block != 16 && Block != 32)
    return MXFP_ERR_UNSUPPORTED;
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
