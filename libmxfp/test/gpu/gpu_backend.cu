//===-- gpu_backend.cu - libmxfp_cuda against libmxfp ---------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// mxfp_cuda_gemm_f32 against mxfp_gemm_f32 on the same operands, with
// scales that differ by orders of magnitude between blocks and rows, and
// the cases that the GPU library must decline.
//
//===----------------------------------------------------------------------===//

#include "mxfp/mxfp_cuda.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static uint64_t State = 0x243f6a8885a308d3ull;
static float rnd_normal() {
  double s = 0;
  for (int i = 0; i < 12; ++i) {
    State = State * 6364136223846793005ull + 1442695040888963407ull;
    s += (uint32_t)(State >> 32) / 4294967296.0;
  }
  return (float)(s - 6.0);
}

static double seconds() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

struct Operands {
  std::vector<float> a, b;
  std::vector<uint8_t> ad, bd, as, bs;
  mxfp_tensor ta, tb;
};

static void make(Operands &o, mxfp_format f, size_t M, size_t N, size_t K) {
  size_t block = mxfp_get_format_info(f)->block_size;
  if (!block)
    block = 32;
  o.a.resize(M * K);
  o.b.resize(N * K);
  for (size_t i = 0; i < M * K; ++i)
    o.a[i] = rnd_normal() *
             std::ldexp(1.0f, (int)((i / K * 7 + i % K / block * 5) % 13) - 6);
  for (size_t i = 0; i < N * K; ++i)
    o.b[i] = rnd_normal() *
             std::ldexp(1.0f, (int)((i / K * 3 + i % K / block * 11) % 9) - 4);
  o.ad.resize(M * mxfp_data_bytes(f, K));
  o.bd.resize(N * mxfp_data_bytes(f, K));
  o.as.resize(M * mxfp_scale_count(f, K) + 1);
  o.bs.resize(N * mxfp_scale_count(f, K) + 1);
  float ag = 1, bg = 1;
  mxfp_quantize_f32(f, o.a.data(), M, K, o.ad.data(), o.as.data(), &ag, NULL);
  mxfp_quantize_f32(f, o.b.data(), N, K, o.bd.data(), o.bs.data(), &bg, NULL);
  o.ta = {f, o.ad.data(), o.as.data(), ag, M, K};
  o.tb = {f, o.bd.data(), o.bs.data(), bg, N, K};
}

int main() {
  const char *name = mxfp_cuda_device_name();
  if (!name) {
    printf("no GPU with block-scaled products\n");
    return 2;
  }
  printf("GPU: %s\n", name);
  int failures = 0;

  static const mxfp_format formats[] = {MXFP_FMT_NVFP4, MXFP_FMT_MXFP8_E4M3};
  static const size_t shapes[][3] = {{128, 128, 128}, {256, 128, 512},
                                     {100, 60, 192},  {1, 1, 64},
                                     {3, 517, 96},    {300, 130, 4096},
                                     {129, 5, 32},    {7, 2, 1024},
                                     {2048, 2048, 4096}};
  for (mxfp_format f : formats)
    for (const auto &s : shapes) {
      size_t M = s[0], N = s[1], K = s[2];
      Operands o;
      make(o, f, M, N, K);
      std::vector<float> want(M * N), got(M * N, -1.0f);
      double t0 = seconds();
      mxfp_gemm_f32(&o.ta, &o.tb, want.data());
      double t1 = seconds();
      int r = mxfp_cuda_gemm_f32(&o.ta, &o.tb, got.data());
      double t2 = seconds();
      if (r != MXFP_OK) {
        printf("%-11s %4zu x %4zu x %4zu  GPU status %d\n",
               mxfp_get_format_info(f)->name, M, N, K, r);
        ++failures;
        continue;
      }
      // The error relative to the sum of the magnitudes of the terms,
      // for a sample of the results when there are many.
      std::vector<float> da(M * K), db(N * K);
      mxfp_dequantize_f32(f, o.ad.data(), o.as.data(), o.ta.global, M, K,
                          da.data());
      mxfp_dequantize_f32(f, o.bd.data(), o.bs.data(), o.tb.global, N, K,
                          db.data());
      size_t step = M * N > 50000 ? M * N / 50000 : 1, same = 0, count = 0;
      double worst = 0;
      for (size_t x = 0; x < M * N; x += step) {
        size_t m = x / N, n = x % N;
        double mag = 0;
        for (size_t k = 0; k < K; ++k)
          mag += std::fabs((double)da[m * K + k] * db[n * K + k]);
        double err = std::fabs((double)got[x] - want[x]) / (mag > 0 ? mag : 1);
        worst = err > worst ? err : worst;
        same += std::memcmp(&got[x], &want[x], 4) == 0;
        ++count;
      }
      bool ok = worst < 1e-5;
      failures += !ok;
      printf("%-11s %4zu x %4zu x %4zu  largest relative error %.2e, %zu of "
             "%zu bit-identical; CPU %.3f s, GPU %.3f s with transfers  %s\n",
             mxfp_get_format_info(f)->name, M, N, K, worst, same, count,
             t1 - t0, t2 - t1, ok ? "ok" : "MISMATCH");
    }

  // What the GPU library declines, leaving the result untouched.
  struct {
    const char *what;
    mxfp_format fa, fb;
    size_t K;
  } declined[] = {
      {"mxfp8 with e5m2", MXFP_FMT_MXFP8_E5M2, MXFP_FMT_MXFP8_E5M2, 64},
      {"mxfp4", MXFP_FMT_MXFP4, MXFP_FMT_MXFP4, 64},
      {"per-tensor fp8", MXFP_FMT_FP8_E4M3, MXFP_FMT_FP8_E4M3, 64},
      {"a short last block", MXFP_FMT_NVFP4, MXFP_FMT_NVFP4, 40},
      {"columns not in 32s", MXFP_FMT_NVFP4, MXFP_FMT_NVFP4, 48},
  };
  for (const auto &d : declined) {
    Operands oa, ob;
    make(oa, d.fa, 4, 4, d.K);
    make(ob, d.fb, 4, 4, d.K);
    float c[16];
    for (float &x : c)
      x = 42.0f;
    int r = mxfp_cuda_gemm_f32(&oa.ta, &ob.tb, c);
    bool untouched = true;
    for (float x : c)
      untouched &= x == 42.0f;
    bool ok = r == MXFP_ERR_UNSUPPORTED && untouched;
    failures += !ok;
    printf("%-22s status %d%s  %s\n", d.what, r,
           untouched ? "" : ", result modified", ok ? "ok" : "WRONG");
  }
  float c;
  failures += mxfp_cuda_gemm_f32(NULL, NULL, &c) != MXFP_ERR_ARGUMENT;
  printf("%d failures\n", failures);
  return failures != 0;
}
