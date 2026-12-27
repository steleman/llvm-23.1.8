//===-- gpu_products.cu - libmxfp against cuBLASLt on a GPU ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Quantizes matrices with libmxfp, gives the very same bytes to the
// block-scaled matrix product of cuBLASLt on a GPU, and compares the result
// with mxfp_gemm_f32.  This checks, against NVIDIA's implementation, the
// things that a product depends on together: the element codes and their
// packing, the block scales, the tiled layout that mxfp_swizzle_scales()
// produces, and the way block sums and scales combine.
//
// The scales are made to differ wildly from block to block and from row to
// row, so that a scale in the wrong place shows as a gross error and not as
// noise.  The results cannot be expected to agree to the last bit: tensor
// cores do not define the order of their additions.
//
// How the buffers map: cuBLASLt is column-major.  A matrix of libmxfp with
// R rows of K elements, row-major, is a K x R column-major matrix, each of
// its columns one of our rows.  With A transposed and B not, the product is
// D = transpose(A') * B', D[m][n] = sum over k of a[m][k] * b[n][k], which is
// c = a * transpose(b) of mxfp_gemm_f32.
//
// Not part of check-mxfp: it needs the CUDA toolkit and a GPU that has
// block-scaled products.  See test/gpu/README.md.
//
//===----------------------------------------------------------------------===//

#include "mxfp/mxfp.h"

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static uint64_t State = 0x243f6a8885a308d3ull;
static uint32_t rnd() {
  State = State * 6364136223846793005ull + 1442695040888963407ull;
  return (uint32_t)(State >> 32);
}
static float rnd_normal() {
  double s = 0;
  for (int i = 0; i < 12; ++i)
    s += rnd() / 4294967296.0;
  return (float)(s - 6.0);
}

struct Case {
  const char *name;
  mxfp_format format;
  cudaDataType_t type;
  cublasLtMatmulMatrixScale_t scaleMode;
};

static const char *status_name(cublasStatus_t s) {
  switch (s) {
  case CUBLAS_STATUS_SUCCESS:
    return "success";
  case CUBLAS_STATUS_NOT_SUPPORTED:
    return "not supported";
  case CUBLAS_STATUS_INVALID_VALUE:
    return "invalid value";
  case CUBLAS_STATUS_ARCH_MISMATCH:
    return "architecture mismatch";
  case CUBLAS_STATUS_EXECUTION_FAILED:
    return "execution failed";
  default:
    return "other error";
  }
}

// Returns 0 if the GPU agrees, 1 if it does not, 2 if it cannot do this.
static int run(cublasLtHandle_t handle, const Case &c, size_t M, size_t N,
               size_t K, bool verbose) {
  // Magnitudes that change by orders of magnitude between blocks and rows.
  std::vector<float> a(M * K), b(N * K);
  size_t block = mxfp_get_format_info(c.format)->block_size;
  for (size_t i = 0; i < M * K; ++i)
    a[i] = rnd_normal() * std::ldexp(1.0f, (int)((i / K * 7 + i % K / block * 5) % 13) - 6);
  for (size_t i = 0; i < N * K; ++i)
    b[i] = rnd_normal() * std::ldexp(1.0f, (int)((i / K * 3 + i % K / block * 11) % 9) - 4);

  size_t rowBytes = mxfp_data_bytes(c.format, K);
  size_t rowScales = mxfp_scale_count(c.format, K);
  std::vector<uint8_t> ad(M * rowBytes), bd(N * rowBytes);
  std::vector<uint8_t> as(M * rowScales), bs(N * rowScales);
  float ag = 1, bg = 1;
  mxfp_quantize_f32(c.format, a.data(), M, K, ad.data(), as.data(), &ag, NULL);
  mxfp_quantize_f32(c.format, b.data(), N, K, bd.data(), bs.data(), &bg, NULL);

  // What libmxfp computes.
  std::vector<float> want(M * N);
  mxfp_tensor ta = {c.format, ad.data(), as.data(), ag, M, K};
  mxfp_tensor tb = {c.format, bd.data(), bs.data(), bg, N, K};
  if (mxfp_gemm_f32(&ta, &tb, want.data()) != MXFP_OK)
    return 2;

  // The scales in the tiled layout, with the rows as the outer dimension.
  std::vector<uint8_t> asw(mxfp_swizzled_scale_bytes(M, rowScales));
  std::vector<uint8_t> bsw(mxfp_swizzled_scale_bytes(N, rowScales));
  mxfp_swizzle_scales(as.data(), M, rowScales, asw.data());
  mxfp_swizzle_scales(bs.data(), N, rowScales, bsw.data());

  uint8_t *dA, *dB, *dAS, *dBS;
  float *dD;
  void *work;
  size_t workSize = 64 << 20;
  cudaMalloc(&dA, ad.size());
  cudaMalloc(&dB, bd.size());
  cudaMalloc(&dAS, asw.size());
  cudaMalloc(&dBS, bsw.size());
  cudaMalloc(&dD, M * N * sizeof(float));
  cudaMalloc(&work, workSize);
  cudaMemcpy(dA, ad.data(), ad.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(dB, bd.data(), bd.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(dAS, asw.data(), asw.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(dBS, bsw.data(), bsw.size(), cudaMemcpyHostToDevice);
  cudaMemset(dD, 0, M * N * sizeof(float));

  cublasLtMatmulDesc_t op = NULL;
  cublasLtMatrixLayout_t la = NULL, lb = NULL, ld = NULL;
  cublasLtMatmulPreference_t pref = NULL;
  cublasOperation_t transA = CUBLAS_OP_T, transB = CUBLAS_OP_N;
  cublasStatus_t st = cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F,
                                               CUDA_R_32F);
  auto set = [&](cublasLtMatmulDescAttributes_t attr, const void *v, size_t n) {
    if (st == CUBLAS_STATUS_SUCCESS)
      st = cublasLtMatmulDescSetAttribute(op, attr, v, n);
  };
  set(CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
  set(CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));
  set(CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &c.scaleMode, sizeof(c.scaleMode));
  set(CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &c.scaleMode, sizeof(c.scaleMode));
  set(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dAS, sizeof(dAS));
  set(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dBS, sizeof(dBS));
  if (st == CUBLAS_STATUS_SUCCESS)
    st = cublasLtMatrixLayoutCreate(&la, c.type, K, M, K);
  if (st == CUBLAS_STATUS_SUCCESS)
    st = cublasLtMatrixLayoutCreate(&lb, c.type, K, N, K);
  if (st == CUBLAS_STATUS_SUCCESS)
    st = cublasLtMatrixLayoutCreate(&ld, CUDA_R_32F, M, N, M);
  if (st == CUBLAS_STATUS_SUCCESS)
    st = cublasLtMatmulPreferenceCreate(&pref);
  if (st == CUBLAS_STATUS_SUCCESS)
    st = cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workSize,
        sizeof(workSize));
  cublasLtMatmulHeuristicResult_t heuristic = {};
  int found = 0;
  if (st == CUBLAS_STATUS_SUCCESS)
    st = cublasLtMatmulAlgoGetHeuristic(handle, op, la, lb, ld, ld, pref, 1,
                                        &heuristic, &found);
  if (st == CUBLAS_STATUS_SUCCESS && !found)
    st = CUBLAS_STATUS_NOT_SUPPORTED;
  // The global scales of the two operands multiply the whole product.
  float alpha = ag * bg, beta = 0;
  if (st == CUBLAS_STATUS_SUCCESS)
    st = cublasLtMatmul(handle, op, &alpha, dA, la, dB, lb, &beta, dD, ld, dD,
                        ld, &heuristic.algo, work, workSize, 0);
  std::vector<float> got(M * N);
  if (st == CUBLAS_STATUS_SUCCESS &&
      (cudaDeviceSynchronize() != cudaSuccess ||
       cudaMemcpy(got.data(), dD, M * N * sizeof(float),
                  cudaMemcpyDeviceToHost) != cudaSuccess))
    st = CUBLAS_STATUS_EXECUTION_FAILED;

  if (pref)
    cublasLtMatmulPreferenceDestroy(pref);
  if (la)
    cublasLtMatrixLayoutDestroy(la);
  if (lb)
    cublasLtMatrixLayoutDestroy(lb);
  if (ld)
    cublasLtMatrixLayoutDestroy(ld);
  if (op)
    cublasLtMatmulDescDestroy(op);
  cudaFree(dA);
  cudaFree(dB);
  cudaFree(dAS);
  cudaFree(dBS);
  cudaFree(dD);
  cudaFree(work);

  if (st != CUBLAS_STATUS_SUCCESS) {
    printf("%-12s %4zu x %4zu x %5zu  cuBLASLt: %s\n", c.name, M, N, K,
           status_name(st));
    return 2;
  }

  // D is column-major.  The error is taken relative to the sum of the
  // magnitudes of the terms, which is what rounding scales with.
  size_t same = 0;
  double worst = 0;
  std::vector<float> da(M * K), db(N * K);
  mxfp_dequantize_f32(c.format, ad.data(), as.data(), ag, M, K, da.data());
  mxfp_dequantize_f32(c.format, bd.data(), bs.data(), bg, N, K, db.data());
  for (size_t m = 0; m < M; ++m)
    for (size_t n = 0; n < N; ++n) {
      float g = got[m + n * M], w = want[m * N + n];
      same += std::memcmp(&g, &w, 4) == 0;
      double mag = 0;
      for (size_t k = 0; k < K; ++k)
        mag += std::fabs((double)da[m * K + k] * db[n * K + k]);
      double err = std::fabs((double)g - w) / (mag > 0 ? mag : 1);
      if (err > worst)
        worst = err;
    }
  bool ok = worst < 1e-5;
  if (verbose || !ok)
    printf("%-12s %4zu x %4zu x %5zu  largest relative error %.2e, %zu of "
           "%zu results bit-identical  %s\n",
           c.name, M, N, K, worst, same, M * N, ok ? "ok" : "MISMATCH");
  return ok ? 0 : 1;
}

int main() {
  cudaDeviceProp prop;
  if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
    printf("no GPU\n");
    return 2;
  }
  printf("GPU: %s, compute capability %d.%d\n", prop.name, prop.major,
         prop.minor);
  cublasLtHandle_t handle;
  if (cublasLtCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
    printf("cublasLtCreate failed\n");
    return 2;
  }
  static const Case cases[] = {
      {"nvfp4", MXFP_FMT_NVFP4, CUDA_R_4F_E2M1,
       CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3},
      {"mxfp8-e4m3", MXFP_FMT_MXFP8_E4M3, CUDA_R_8F_E4M3,
       CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0},
      {"mxfp8-e5m2", MXFP_FMT_MXFP8_E5M2, CUDA_R_8F_E5M2,
       CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0},
      {"mxfp4", MXFP_FMT_MXFP4, CUDA_R_4F_E2M1,
       CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0},
  };
  // Whole tiles of scales, several tiles, and sizes that leave the tiles of
  // both dimensions partly filled (the padding must be zeros in the right
  // places).
  static const size_t shapes[][3] = {{128, 128, 128},  {256, 128, 512},
                                     {128, 384, 1024}, {100, 60, 192},
                                     {1, 1, 64},       {300, 130, 4096}};
  int failures = 0, unsupported = 0;
  for (const Case &c : cases)
    for (const auto &s : shapes) {
      int r = run(handle, c, s[0], s[1], s[2], true);
      failures += r == 1;
      unsupported += r == 2;
    }
  cublasLtDestroy(handle);
  printf("%d mismatches, %d cases that this GPU or cuBLASLt cannot do\n",
         failures, unsupported);
  return failures != 0;
}
