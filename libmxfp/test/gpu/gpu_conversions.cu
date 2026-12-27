//===-- gpu_conversions.cu - libmxfp against a GPU's conversions ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Compares the element encodings, their decoding, the packing of 4-bit
// elements and the power-of-two scale of libmxfp with what an NVIDIA GPU
// computes for the same inputs, using the conversions of the CUDA headers
// <cuda_fp4.h> and <cuda_fp8.h>.  On a GPU that has the instructions for
// these formats (compute capability 10.0 and later) those are the hardware
// conversions; the header's own software conversions are compared on the
// host as well.
//
// Not part of check-mxfp: it needs the CUDA toolkit and a GPU.  See
// test/gpu/README.md.
//
//===----------------------------------------------------------------------===//

#include "mxfp/mxfp.h"

#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

struct Encoded {
  uint8_t e2m1, e4m3, e5m2, e8m0, pair;
};

struct Decoded {
  float e2m1, e4m3, e5m2;
};

// The conversions under test.  `y` is the neighbour that x is packed with.
__host__ __device__ inline Encoded encode(float x, float y) {
  Encoded r;
  r.e2m1 = __nv_cvt_float_to_fp4(x, __NV_E2M1, cudaRoundNearest);
  r.e4m3 = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
  r.e5m2 = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E5M2);
  r.e8m0 = __nv_cvt_float_to_e8m0(x, __NV_SATFINITE, cudaRoundPosInf);
  float2 xy;
  xy.x = x;
  xy.y = y;
  r.pair = (uint8_t)__nv_cvt_float2_to_fp4x2(xy, __NV_E2M1, cudaRoundNearest);
  return r;
}

__host__ __device__ inline Decoded decode(uint8_t code) {
  Decoded r;
  r.e2m1 = __half2float(__half(__nv_cvt_fp4_to_halfraw(code & 0xf, __NV_E2M1)));
  r.e4m3 = __half2float(__half(__nv_cvt_fp8_to_halfraw(code, __NV_E4M3)));
  r.e5m2 = __half2float(__half(__nv_cvt_fp8_to_halfraw(code, __NV_E5M2)));
  return r;
}

__global__ void encode_kernel(const float *x, Encoded *out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = encode(x[i], x[i ^ 1]);
}

__global__ void decode_kernel(Decoded *out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 256)
    out[i] = decode((uint8_t)i);
}

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t e = (call);                                                    \
    if (e != cudaSuccess) {                                                    \
      printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__,      \
             __LINE__);                                                        \
      return 2;                                                                \
    }                                                                          \
  } while (0)

static bool same(float a, float b) {
  return std::memcmp(&a, &b, 4) == 0 || (std::isnan(a) && std::isnan(b));
}

struct Tally {
  const char *what;
  long checked = 0, different = 0;
  void check(bool ok, const char *fmt, double a, long got, long want) {
    ++checked;
    if (!ok && ++different <= 5) {
      printf("  %s: ", what);
      printf(fmt, a, got, want);
      printf("\n");
    }
  }
};

int main() {
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("GPU: %s, compute capability %d.%d\n", prop.name, prop.major,
         prop.minor);

  // Inputs: special values, everything near the ranges of the formats in
  // fine steps, and random bit patterns over the whole float range.
  std::vector<float> x;
  const uint32_t special[] = {0x00000000, 0x80000000, 0x7f800000, 0xff800000,
                              0x7fc00000, 0xffc00000, 0x7f800001, 0x00000001,
                              0x007fffff, 0x00800000, 0x7f7fffff, 0x00400000,
                              0x00400001, 0x003fffff};
  for (uint32_t u : special) {
    float f;
    std::memcpy(&f, &u, 4);
    x.push_back(f);
  }
  for (int e = -20; e <= 18; ++e)
    for (int m = 0; m < 4096; ++m) {
      float f = std::ldexp(1.0f + m / 4096.0f, e);
      x.push_back(f);
      x.push_back(-f);
    }
  uint64_t state = 0x9e3779b97f4a7c15ull;
  for (int i = 0; i < (1 << 22); ++i) {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    uint32_t u = (uint32_t)(state >> 32);
    float f;
    std::memcpy(&f, &u, 4);
    x.push_back(f);
  }
  if (x.size() & 1)
    x.push_back(1.0f);
  int n = (int)x.size();

  float *dx;
  Encoded *denc;
  Decoded *ddec;
  CUDA_CHECK(cudaMalloc(&dx, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&denc, n * sizeof(Encoded)));
  CUDA_CHECK(cudaMalloc(&ddec, 256 * sizeof(Decoded)));
  CUDA_CHECK(cudaMemcpy(dx, x.data(), n * sizeof(float),
                        cudaMemcpyHostToDevice));
  encode_kernel<<<(n + 255) / 256, 256>>>(dx, denc, n);
  decode_kernel<<<1, 256>>>(ddec);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<Encoded> gpu(n);
  Decoded gpudec[256];
  CUDA_CHECK(cudaMemcpy(gpu.data(), denc, n * sizeof(Encoded),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(gpudec, ddec, sizeof(gpudec), cudaMemcpyDeviceToHost));

  Tally e2m1{"E2M1 encode"}, e4m3{"E4M3 encode"}, e5m2{"E5M2 encode"},
      e8m0{"E8M0 scale"}, pair{"4-bit pair packing"}, host{"CUDA host vs GPU"};
  for (int i = 0; i < n; ++i) {
    float v = x[i];
    const Encoded &g = gpu[i];
    e2m1.check(mxfp_encode_element(MXFP_ELEM_E2M1, v, MXFP_ROUND_NEAREST_EVEN,
                                   0) == g.e2m1,
               "x = %a: GPU 0x%lx, libmxfp 0x%lx", v, g.e2m1,
               mxfp_encode_element(MXFP_ELEM_E2M1, v, MXFP_ROUND_NEAREST_EVEN,
                                   0));
    // The sign of a NaN is not compared: libmxfp keeps it, the GPU may not.
    uint8_t m4 = mxfp_encode_element(MXFP_ELEM_E4M3, v, MXFP_ROUND_NEAREST_EVEN,
                                     0);
    uint8_t m5 = mxfp_encode_element(MXFP_ELEM_E5M2, v, MXFP_ROUND_NEAREST_EVEN,
                                     0);
    bool nan = std::isnan(v);
    e4m3.check(nan ? (m4 & 0x7f) == (g.e4m3 & 0x7f) : m4 == g.e4m3,
               "x = %a: GPU 0x%lx, libmxfp 0x%lx", v, g.e4m3, m4);
    e5m2.check(nan ? std::isnan(mxfp_decode_element(MXFP_ELEM_E5M2, g.e5m2))
                   : m5 == g.e5m2,
               "x = %a: GPU 0x%lx, libmxfp 0x%lx", v, g.e5m2, m5);
    // The scale of a magnitude; libmxfp takes |x|.
    uint8_t s = mxfp_e8m0_from_f32(std::fabs(v));
    Encoded pos = encode(std::fabs(v), 0.0f);
    e8m0.check(s == pos.e8m0 && (std::signbit(v) || s == g.e8m0),
               "x = %a: CUDA 0x%lx, libmxfp 0x%lx", v, pos.e8m0, s);
    // Two elements in a byte: the first in the low four bits.
    uint8_t lo = mxfp_encode_element(MXFP_ELEM_E2M1, v, MXFP_ROUND_NEAREST_EVEN,
                                     0);
    uint8_t hi = mxfp_encode_element(MXFP_ELEM_E2M1, x[i ^ 1],
                                     MXFP_ROUND_NEAREST_EVEN, 0);
    pair.check((uint8_t)(lo | (hi << 4)) == g.pair,
               "x = %a: GPU 0x%lx, libmxfp 0x%lx", v, g.pair, lo | (hi << 4));
    // The header's software conversions against the GPU's.
    Encoded h = encode(v, x[i ^ 1]);
    host.check(h.e2m1 == g.e2m1 && h.e4m3 == g.e4m3 && h.e5m2 == g.e5m2 &&
                   h.e8m0 == g.e8m0 && h.pair == g.pair,
               "x = %a: GPU e4m3 0x%lx, host e4m3 0x%lx", v, g.e4m3, h.e4m3);
  }

  Tally d2{"E2M1 decode"}, d4{"E4M3 decode"}, d5{"E5M2 decode"};
  for (int c = 0; c < 256; ++c) {
    d2.check(c >= 16 || same(mxfp_decode_element(MXFP_ELEM_E2M1, (uint8_t)c),
                             gpudec[c].e2m1),
             "code 0x%02lx%.0s: differs", 0.0, c, 0);
    d4.check(same(mxfp_decode_element(MXFP_ELEM_E4M3, (uint8_t)c),
                  gpudec[c].e4m3),
             "%.0scode 0x%02lx: differs", 0.0, c, 0);
    d5.check(same(mxfp_decode_element(MXFP_ELEM_E5M2, (uint8_t)c),
                  gpudec[c].e5m2),
             "%.0scode 0x%02lx: differs", 0.0, c, 0);
  }

  long different = 0;
  for (const Tally *t : {&e2m1, &e4m3, &e5m2, &e8m0, &pair, &d2, &d4, &d5,
                         &host}) {
    printf("%-22s %9ld compared, %ld different\n", t->what, t->checked,
           t->different);
    if (t != &host)
      different += t->different;
  }
  cudaFree(dx);
  cudaFree(denc);
  cudaFree(ddec);
  return different != 0;
}
