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

#include <cuda_runtime.h>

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

static void make(Operands &o, mxfp_format fa, mxfp_format f, size_t M,
                 size_t N, size_t K) {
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
  o.ad.resize(M * mxfp_data_bytes(fa, K));
  o.bd.resize(N * mxfp_data_bytes(f, K));
  o.as.resize(M * mxfp_scale_count(fa, K) + 1);
  o.bs.resize(N * mxfp_scale_count(f, K) + 1);
  float ag = 1, bg = 1;
  mxfp_quantize_f32(fa, o.a.data(), M, K, o.ad.data(), o.as.data(), &ag, NULL);
  mxfp_quantize_f32(f, o.b.data(), N, K, o.bd.data(), o.bs.data(), &bg, NULL);
  o.ta = {fa, o.ad.data(), o.as.data(), ag, M, K};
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

  static const mxfp_format formats[][2] = {
      {MXFP_FMT_NVFP4, MXFP_FMT_NVFP4},
      {MXFP_FMT_MXFP4, MXFP_FMT_MXFP4},
      {MXFP_FMT_MXFP8_E4M3, MXFP_FMT_MXFP8_E4M3},
      {MXFP_FMT_MXFP8_E5M2, MXFP_FMT_MXFP8_E5M2},
      {MXFP_FMT_MXFP8_E4M3, MXFP_FMT_MXFP8_E5M2},
      {MXFP_FMT_MXFP8_E5M2, MXFP_FMT_MXFP8_E4M3},
      {MXFP_FMT_FP8_E4M3, MXFP_FMT_FP8_E4M3},
      {MXFP_FMT_FP8_E5M2, MXFP_FMT_FP8_E4M3},
      {MXFP_FMT_FP8_B128_E4M3, MXFP_FMT_FP8_B128_E4M3},
      {MXFP_FMT_FP8_B128_E4M3, MXFP_FMT_FP8_B128_E5M2},
  };
  static const size_t shapes[][3] = {{128, 128, 128}, {256, 128, 512},
                                     {100, 60, 192},  {1, 1, 64},
                                     {3, 517, 96},    {300, 130, 4096},
                                     {129, 5, 32},    {7, 2, 1024},
                                     {2048, 2048, 4096}};
  for (const auto &pair : formats)
    for (const auto &s : shapes) {
      size_t M = s[0], N = s[1], K = s[2];
      mxfp_format fa = pair[0], f = pair[1];
      char label[64];
      snprintf(label, sizeof(label), "%s x %s", mxfp_get_format_info(fa)->name,
               mxfp_get_format_info(f)->name);
      Operands o;
      make(o, fa, f, M, N, K);
      std::vector<float> want(M * N), got(M * N, -1.0f);
      double t0 = seconds();
      mxfp_gemm_f32(&o.ta, &o.tb, want.data());
      double t1 = seconds();
      int r = mxfp_cuda_gemm_f32(&o.ta, &o.tb, got.data());
      double t2 = seconds();
      if (r != MXFP_OK) {
        printf("%-23s %4zu x %4zu x %4zu  GPU status %d\n", label, M, N, K, r);
        ++failures;
        continue;
      }
      // The error relative to the sum of the magnitudes of the terms,
      // for a sample of the results when there are many.
      std::vector<float> da(M * K), db(N * K);
      mxfp_dequantize_f32(fa, o.ad.data(), o.as.data(), o.ta.global, M, K,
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
      // The same on the device: the operands created once, the result
      // fetched afterwards.  It must give the bits of the host interface.
      std::vector<float> dev(M * N, -2.0f);
      mxfp_cuda_matrix *ma = nullptr, *mb = nullptr;
      float *dc = nullptr;
      bool devOk =
          mxfp_cuda_matrix_create(&o.ta, &ma) == MXFP_OK &&
          mxfp_cuda_matrix_create(&o.tb, &mb) == MXFP_OK &&
          cudaMalloc(&dc, M * N * sizeof(float)) == cudaSuccess;
      // Timed over several runs: one is too short to measure.
      enum { Runs = 20 };
      double t3 = seconds();
      for (int run = 0; run < Runs; ++run)
        devOk = devOk && mxfp_cuda_gemm_f32_device(ma, mb, dc) == MXFP_OK;
      double t4 = t3 + (seconds() - t3) / Runs;
      devOk = devOk &&
              cudaMemcpy(dev.data(), dc, M * N * sizeof(float),
                         cudaMemcpyDeviceToHost) == cudaSuccess &&
              !std::memcmp(dev.data(), got.data(), M * N * sizeof(float));
      mxfp_cuda_matrix_destroy(ma);
      mxfp_cuda_matrix_destroy(mb);
      cudaFree(dc);
      failures += !devOk;
      printf("%-23s %4zu x %4zu x %4zu  error %.2e, %zu of %zu identical; "
             "CPU %.4f s, GPU %.4f s with copies, %.1f us on the device  %s%s\n",
             label, M, N, K, worst, same, count, t1 - t0, t2 - t1,
             (t4 - t3) * 1e6,
             ok ? "ok" : "MISMATCH", devOk ? "" : "  DEVICE INTERFACE WRONG");
    }

  // Buffers that are on the device already, wrapped without a copy; the
  // second operand has a number of rows that is not a multiple of four, so
  // the library has to pad a copy of it.
  {
    size_t M = 37, N = 6, K = 256;
    Operands o;
    make(o, MXFP_FMT_NVFP4, MXFP_FMT_NVFP4, M, N, K);
    std::vector<float> want(M * N), got(M * N, -3.0f);
    mxfp_gemm_f32(&o.ta, &o.tb, want.data());
    mxfp_cuda_gemm_f32(&o.ta, &o.tb, want.data()); // the GPU's own bits
    size_t rowScales = mxfp_scale_count(MXFP_FMT_NVFP4, K);
    std::vector<uint8_t> sa(mxfp_swizzled_scale_bytes(M, rowScales));
    std::vector<uint8_t> sb(mxfp_swizzled_scale_bytes(N, rowScales));
    mxfp_swizzle_scales(o.as.data(), M, rowScales, sa.data());
    mxfp_swizzle_scales(o.bs.data(), N, rowScales, sb.data());
    void *da, *db, *dsa, *dsb;
    float *dc;
    cudaMalloc(&da, o.ad.size());
    cudaMalloc(&db, o.bd.size());
    cudaMalloc(&dsa, sa.size());
    cudaMalloc(&dsb, sb.size());
    cudaMalloc(&dc, M * N * sizeof(float));
    cudaMemcpy(da, o.ad.data(), o.ad.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(db, o.bd.data(), o.bd.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dsa, sa.data(), sa.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dsb, sb.data(), sb.size(), cudaMemcpyHostToDevice);
    mxfp_cuda_matrix *ma = nullptr, *mb = nullptr;
    bool ok = mxfp_cuda_matrix_wrap(MXFP_FMT_NVFP4, da, dsa, o.ta.global, M, K,
                                    &ma) == MXFP_OK &&
              mxfp_cuda_matrix_wrap(MXFP_FMT_NVFP4, db, dsb, o.tb.global, N, K,
                                    &mb) == MXFP_OK &&
              mxfp_cuda_gemm_f32_device(ma, mb, dc) == MXFP_OK &&
              cudaMemcpy(got.data(), dc, M * N * sizeof(float),
                         cudaMemcpyDeviceToHost) == cudaSuccess &&
              !std::memcmp(got.data(), want.data(), M * N * sizeof(float));
    // Destroying a wrapped matrix leaves the buffers alone.
    mxfp_cuda_matrix_destroy(ma);
    mxfp_cuda_matrix_destroy(mb);
    uint8_t first = 0;
    ok = ok && cudaMemcpy(&first, da, 1, cudaMemcpyDeviceToHost) == cudaSuccess &&
         first == o.ad[0];
    cudaFree(da);
    cudaFree(db);
    cudaFree(dsa);
    cudaFree(dsb);
    cudaFree(dc);
    mxfp_cuda_matrix_destroy(nullptr);
    failures += !ok;
    printf("wrapped device buffers, %zu x %zu x %zu  %s\n", M, N, K,
           ok ? "ok" : "WRONG");
  }

  // Quantization on the device: the bytes of mxfp_quantize_f32, for every
  // format that has a kernel, with special values among the inputs.
  {
    size_t M = 37, N = 96;
    std::vector<float> v(M * N);
    for (size_t i = 0; i < M * N; ++i)
      v[i] = rnd_normal() *
             std::ldexp(1.0f, (int)((i / N * 5 + i % N / 16 * 3) % 15) - 7);
    v[5] = 0.0f;
    v[6] = -0.0f;
    v[40] = INFINITY;
    v[200] = -INFINITY;
    v[300] = NAN;
    v[301] = -NAN;
    for (size_t i = 16 * 3; i < 16 * 4; ++i)
      v[i] = 0.0f; // a block of zeros
    float *dv;
    cudaMalloc(&dv, M * N * sizeof(float));
    cudaMemcpy(dv, v.data(), M * N * sizeof(float), cudaMemcpyHostToDevice);
    // 96 columns: the 128-element blocks are short ones.
    static const mxfp_format fmts[] = {
        MXFP_FMT_NVFP4,         MXFP_FMT_MXFP4,     MXFP_FMT_MXFP8_E4M3,
        MXFP_FMT_MXFP8_E5M2,    MXFP_FMT_FP8_E4M3,  MXFP_FMT_FP8_E5M2,
        MXFP_FMT_FP8_B128_E4M3, MXFP_FMT_FP8_B128_E5M2};
    // To nearest; stochastic with two seeds; scales shared down 16 rows;
    // and both.
    static const mxfp_quantize_options options[] = {
        {MXFP_ROUND_NEAREST_EVEN, 0, 0},
        {MXFP_ROUND_STOCHASTIC, 0, 0},
        {MXFP_ROUND_STOCHASTIC, 0x1234567887654321ull, 0},
        {MXFP_ROUND_NEAREST_EVEN, 0, 16},
        {MXFP_ROUND_STOCHASTIC, 77, 16},
    };
    for (mxfp_format f : fmts)
      for (const mxfp_quantize_options &opt : options) {
        size_t bytes = M * mxfp_data_bytes(f, N);
        size_t ns = M * mxfp_scale_count(f, N);
        std::vector<uint8_t> wd(bytes), ws(ns), gd(bytes, 0xee), gs(ns, 0xee);
        std::vector<uint8_t> nd(bytes), nsc(ns);
        float wg = 1, gg = 1, ng = 1;
        mxfp_quantize_f32(f, v.data(), M, N, wd.data(), ws.data(), &wg, &opt);
        mxfp_quantize_f32(f, v.data(), M, N, nd.data(), nsc.data(), &ng, NULL);
        mxfp_cuda_matrix *q = nullptr;
        int r = mxfp_cuda_quantize_f32_device(f, dv, M, N, &opt, &q);
        bool ok;
        size_t diff = 0;
        {
          bool blocks = mxfp_get_format_info(f)->block_size != 0;
          ok = r == MXFP_OK &&
               mxfp_cuda_matrix_download(q, gd.data(), gs.data(), &gg) ==
                   MXFP_OK &&
               gd == wd && (!blocks || gs == ws) &&
               (!mxfp_get_format_info(f)->has_global_scale || gg == wg);
          for (size_t i = 0; i < bytes; ++i)
            diff += gd[i] != wd[i];
          // The options must have had an effect to be tested at all; the
          // rows only share scales in a format that has block scales.
          if (opt.rounding == MXFP_ROUND_STOCHASTIC ||
              (opt.tile_rows > 1 && blocks))
            ok = ok && (wd != nd || ws != nsc);
        }
        mxfp_cuda_matrix_destroy(q);
        failures += !ok;
        printf("device quantization to %-13s %s%s  status %d, %zu of %zu "
               "bytes differ  %s\n",
               mxfp_get_format_info(f)->name,
               opt.rounding == MXFP_ROUND_STOCHASTIC ? "stochastic" : "nearest",
               opt.tile_rows > 1 ? ", 16-row tiles" : "", r, diff, bytes,
               ok ? "ok" : "WRONG");
      }
    cudaFree(dv);
  }

  // The runtime's handles, with this library as their accelerator: a
  // product kept on the device, quantized there, and multiplied again.
  {
    size_t M = 64, N = 96, K = 128;
    Operands o;
    make(o, MXFP_FMT_MXFP8_E4M3, MXFP_FMT_MXFP8_E4M3, M, N, K);
    std::vector<float> want(M * N), got(M * N), again(M * M), againWant(M * M);
    mxfp_cuda_gemm_f32(&o.ta, &o.tb, want.data());
    void *ha = mxfp_rt_matrix_to_device(MXFP_FMT_MXFP8_E4M3, o.ad.data(),
                                        o.as.data(), 1, M, K);
    void *hb = mxfp_rt_matrix_to_device(MXFP_FMT_MXFP8_E4M3, o.bd.data(),
                                        o.bs.data(), 1, N, K);
    void *hv = mxfp_rt_device_gemm(ha, hb);
    mxfp_rt_values_to_host(hv, got.data());
    bool ok = !std::memcmp(got.data(), want.data(), M * N * sizeof(float));
    // M x N floats quantized to NVFP4, times itself transposed: M x M.
    void *hq = mxfp_rt_values_quantize(hv, MXFP_FMT_NVFP4, 0, 0, 0);
    mxfp_rt_device_gemm_f32(hq, hq, again.data());
    std::vector<uint8_t> qd(M * N / 2), qs(M * N / 16);
    float qg = 1;
    mxfp_quantize_f32(MXFP_FMT_NVFP4, want.data(), M, N, qd.data(), qs.data(),
                      &qg, NULL);
    mxfp_tensor tq = {MXFP_FMT_NVFP4, qd.data(), qs.data(), qg, M, N};
    mxfp_cuda_gemm_f32(&tq, &tq, againWant.data());
    ok = ok &&
         !std::memcmp(again.data(), againWant.data(), M * M * sizeof(float));
    mxfp_rt_values_release(hv);
    mxfp_rt_matrix_release(hq);
    mxfp_rt_matrix_release(ha);
    mxfp_rt_matrix_release(hb);
    failures += !ok;
    printf("chained products through the runtime handles  %s\n",
           ok ? "ok" : "WRONG");
  }

  // bfloat16 against the processor, through the library and through the
  // runtime entry points with this library as their accelerator.
  {
    static const size_t bshapes[][3] = {{128, 64, 256}, {100, 37, 96},
                                        {1, 1, 8},      {2048, 2048, 4096}};
    for (const auto &s : bshapes) {
      size_t M = s[0], N = s[1], K = s[2];
      std::vector<uint16_t> a(M * K), b(N * K);
      std::vector<float> fa(M * K), fb(N * K), want(M * N), got(M * N, -1.0f);
      for (size_t i = 0; i < M * K; ++i) {
        a[i] = mxfp_bf16_from_f32(rnd_normal());
        fa[i] = mxfp_bf16_to_f32(a[i]);
      }
      for (size_t i = 0; i < N * K; ++i) {
        b[i] = mxfp_bf16_from_f32(rnd_normal() * 5.0f);
        fb[i] = mxfp_bf16_to_f32(b[i]);
      }
      double t0 = seconds();
      mxfp_bf16_gemm_f32(a.data(), M, b.data(), N, K, want.data());
      double t1 = seconds();
      int r = mxfp_cuda_bf16_gemm_f32(a.data(), M, b.data(), N, K, got.data());
      double t2 = seconds();
      size_t step = M * N > 20000 ? M * N / 20000 : 1;
      double worst = 0;
      for (size_t x = 0; x < M * N; x += step) {
        size_t m = x / N, n = x % N;
        double mag = 0;
        for (size_t k = 0; k < K; ++k)
          mag += std::fabs((double)fa[m * K + k] * fb[n * K + k]);
        double err = std::fabs((double)got[x] - want[x]) / (mag > 0 ? mag : 1);
        worst = err > worst ? err : worst;
      }
      // The runtime entry point takes the GPU for the large one only, and
      // then gives the GPU's bits; otherwise the processor's.
      std::vector<float> rt(M * N);
      mxfp_rt_bf16_gemm_f32(a.data(), M, b.data(), N, K, rt.data());
      bool large = (double)M * N * K >= 4.0 * 1024 * 1024;
      bool rtOk = !std::memcmp(rt.data(), large ? got.data() : want.data(),
                               M * N * sizeof(float));
      bool ok = r == MXFP_OK && worst < 1e-5 && rtOk;
      failures += !ok;
      printf("bf16 x bf16             %4zu x %4zu x %4zu  error %.2e; CPU "
             "%.4f s, GPU %.4f s with copies  %s%s\n",
             M, N, K, worst, t1 - t0, t2 - t1, ok ? "ok" : "WRONG",
             rtOk ? "" : "  RUNTIME ENTRY WRONG");
    }
    // Kept on the device: the product has the bits of the host interface,
    // rounding its result to bfloat16 there those of the processor, and a
    // second product of that the bits of the host interface again.  The
    // second operand has a number of rows that is not a multiple of four.
    {
      size_t M = 64, N = 30, K = 96;
      std::vector<uint16_t> a(M * K), b(N * K), r(M * N), rdev(M * N);
      std::vector<float> want(M * N), got(M * N), w2(M * M), g2(M * M);
      for (auto &v : a)
        v = mxfp_bf16_from_f32(rnd_normal());
      for (auto &v : b)
        v = mxfp_bf16_from_f32(rnd_normal() * 3.0f);
      mxfp_cuda_bf16_gemm_f32(a.data(), M, b.data(), N, K, want.data());
      void *ha = mxfp_rt_bf16_to_device(a.data(), M, K);
      void *hb = mxfp_rt_bf16_to_device(b.data(), N, K);
      void *hv = mxfp_rt_device_bf16_gemm(ha, hb);
      mxfp_rt_values_to_host(hv, got.data());
      bool ok = !std::memcmp(got.data(), want.data(), M * N * sizeof(float));
      void *hr = mxfp_rt_values_to_bf16(hv); // M rows of N: 30 is not in 8s
      mxfp_bf16_from_f32_n(want.data(), M * N, r.data());
      // 30 columns cannot go to the GPU, so this one is the processor's.
      void *hv2 = mxfp_rt_device_bf16_gemm(hr, hr);
      mxfp_rt_values_to_host(hv2, g2.data());
      mxfp_bf16_gemm_f32(r.data(), M, r.data(), M, N, w2.data());
      ok = ok && !std::memcmp(g2.data(), w2.data(), M * M * sizeof(float));
      mxfp_rt_values_release(hv);
      mxfp_rt_values_release(hv2);
      mxfp_rt_bf16_release(hr);
      mxfp_rt_bf16_release(ha);
      mxfp_rt_bf16_release(hb);

      // And with 32 columns in the result, everything stays on the device.
      size_t N2 = 32;
      std::vector<uint16_t> b2(N2 * K);
      for (auto &v : b2)
        v = mxfp_bf16_from_f32(rnd_normal() * 3.0f);
      std::vector<float> want3(M * N2), w4(M * M), g4(M * M);
      std::vector<uint16_t> r3(M * N2);
      mxfp_cuda_bf16_gemm_f32(a.data(), M, b2.data(), N2, K, want3.data());
      mxfp_bf16_from_f32_n(want3.data(), M * N2, r3.data());
      mxfp_cuda_bf16_gemm_f32(r3.data(), M, r3.data(), M, N2, w4.data());
      ha = mxfp_rt_bf16_to_device(a.data(), M, K);
      hb = mxfp_rt_bf16_to_device(b2.data(), N2, K);
      hv = mxfp_rt_device_bf16_gemm(ha, hb);
      hr = mxfp_rt_values_to_bf16(hv);
      hv2 = mxfp_rt_device_bf16_gemm(hr, hr);
      mxfp_rt_values_to_host(hv2, g4.data());
      ok = ok && !std::memcmp(g4.data(), w4.data(), M * M * sizeof(float));
      // A kept bfloat16 result can also become a block-format operand.
      void *hq = mxfp_rt_values_quantize(hv, MXFP_FMT_NVFP4, 0, 0, 0);
      std::vector<float> q(M * M), qw(M * M);
      mxfp_rt_device_gemm_f32(hq, hq, q.data());
      std::vector<uint8_t> qd(M * N2 / 2), qs(M * N2 / 16);
      float qg = 1;
      mxfp_quantize_f32(MXFP_FMT_NVFP4, want3.data(), M, N2, qd.data(),
                        qs.data(), &qg, NULL);
      mxfp_tensor tq = {MXFP_FMT_NVFP4, qd.data(), qs.data(), qg, M, N2};
      mxfp_cuda_gemm_f32(&tq, &tq, qw.data());
      ok = ok && !std::memcmp(q.data(), qw.data(), M * M * sizeof(float));
      mxfp_rt_matrix_release(hq);
      mxfp_rt_values_release(hv);
      mxfp_rt_values_release(hv2);
      mxfp_rt_bf16_release(hr);
      mxfp_rt_bf16_release(ha);
      mxfp_rt_bf16_release(hb);
      failures += !ok;
      printf("bf16 kept on the device, chained  %s\n", ok ? "ok" : "WRONG");
    }

    uint16_t x[12] = {0};
    float c = 42.0f;
    bool declined =
        mxfp_cuda_bf16_gemm_f32(x, 1, x, 1, 12, &c) == MXFP_ERR_UNSUPPORTED &&
        c == 42.0f;
    failures += !declined;
    printf("bf16 with columns not in 8s  %s\n", declined ? "ok" : "WRONG");
  }

  // What the GPU library declines, leaving the result untouched.
  struct {
    const char *what;
    mxfp_format fa, fb;
    size_t K;
  } declined[] = {
      {"nvfp4 with mxfp8", MXFP_FMT_NVFP4, MXFP_FMT_MXFP8_E4M3, 64},
      {"fp8 with fp8 in blocks", MXFP_FMT_FP8_E4M3, MXFP_FMT_FP8_B128_E4M3,
       128},
      {"mxfp8 with per-tensor", MXFP_FMT_MXFP8_E4M3, MXFP_FMT_FP8_E4M3, 64},
      {"a short last block", MXFP_FMT_NVFP4, MXFP_FMT_NVFP4, 40},
      {"columns not in 32s", MXFP_FMT_NVFP4, MXFP_FMT_NVFP4, 48},
  };
  for (const auto &d : declined) {
    Operands oa, ob;
    make(oa, d.fa, d.fa, 4, 4, d.K);
    make(ob, d.fb, d.fb, 4, 4, d.K);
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
