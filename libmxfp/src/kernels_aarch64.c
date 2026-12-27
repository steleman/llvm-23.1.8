//===-- kernels_aarch64.c - NEON kernels ----------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Advanced SIMD is part of the AArch64 baseline, so there is nothing to
// detect.  See kernels_x86.c for the E4M3 decoding.
//
//===----------------------------------------------------------------------===//

#include "mxfp_internal.h"

#if defined(__aarch64__)

#include <arm_neon.h>

static void neon_fp4_block_sums(const uint8_t *A, const uint8_t *B,
                                size_t NBlocks, size_t BlockBytes,
                                int32_t *Out) {
  const int8x16_t Table = vld1q_s8(mxfp_e2m1_x2);
  const uint8x16_t Low = vdupq_n_u8(0x0f);
  size_t Bytes = NBlocks * BlockBytes, I = 0;
  for (; I + 16 <= Bytes; I += 16) {
    uint8x16_t VA = vld1q_u8(A + I), VB = vld1q_u8(B + I);
    int8x16_t ALo = vqtbl1q_s8(Table, vandq_u8(VA, Low));
    int8x16_t AHi = vqtbl1q_s8(Table, vshrq_n_u8(VA, 4));
    int8x16_t BLo = vqtbl1q_s8(Table, vandq_u8(VB, Low));
    int8x16_t BHi = vqtbl1q_s8(Table, vshrq_n_u8(VB, 4));
    // One 16-bit lane per byte: at most 2 * 144.
    int16x8_t S0 = vmull_s8(vget_low_s8(ALo), vget_low_s8(BLo));
    S0 = vmlal_s8(S0, vget_low_s8(AHi), vget_low_s8(BHi));
    int16x8_t S1 = vmull_high_s8(ALo, BLo);
    S1 = vmlal_high_s8(S1, AHi, BHi);
    if (BlockBytes == 8) {
      Out[I / 8] = vaddlvq_s16(S0);
      Out[I / 8 + 1] = vaddlvq_s16(S1);
    } else {
      Out[I / 16] = vaddlvq_s16(S0) + vaddlvq_s16(S1);
    }
  }
  if (I < Bytes) // an odd block of eight bytes
    mxfp_kernels_reference.fp4_block_sums(A + I, B + I, (Bytes - I) / BlockBytes,
                                          BlockBytes, Out + I / BlockBytes);
}

// Four E4M3 codes, already widened, to floats.
static float32x4_t e4m3_decode(uint32x4_t C) {
  uint32x4_t Mag = vandq_u32(C, vdupq_n_u32(0x7f));
  uint32x4_t Normal = vshlq_n_u32(vaddq_u32(Mag, vdupq_n_u32(960)), 20);
  uint32x4_t Sub =
      vreinterpretq_u32_f32(vmulq_n_f32(vcvtq_f32_u32(Mag), 0x1p-9f));
  uint32x4_t Bits = vbslq_u32(vcltq_u32(Mag, vdupq_n_u32(8)), Sub, Normal);
  Bits = vbslq_u32(vceqq_u32(Mag, vdupq_n_u32(0x7f)), vdupq_n_u32(0x7fc00000),
                   Bits);
  uint32x4_t Sign = vandq_u32(vshlq_n_u32(C, 24), vdupq_n_u32(0x80000000u));
  return vreinterpretq_f32_u32(vorrq_u32(Bits, Sign));
}

static void neon_e4m3_block_sums(const uint8_t *A, const uint8_t *B,
                                 size_t NBlocks, double *Out) {
  for (size_t Blk = 0; Blk < NBlocks; ++Blk, A += 32, B += 32) {
    float64x2_t Acc = vdupq_n_f64(0.0);
    for (int I = 0; I < 32; I += 8) {
      uint16x8_t CA = vmovl_u8(vld1_u8(A + I)), CB = vmovl_u8(vld1_u8(B + I));
      // The product of two E4M3 values is exact in a float.
      float32x4_t P0 = vmulq_f32(e4m3_decode(vmovl_u16(vget_low_u16(CA))),
                                 e4m3_decode(vmovl_u16(vget_low_u16(CB))));
      float32x4_t P1 = vmulq_f32(e4m3_decode(vmovl_high_u16(CA)),
                                 e4m3_decode(vmovl_high_u16(CB)));
      Acc = vaddq_f64(Acc, vcvt_f64_f32(vget_low_f32(P0)));
      Acc = vaddq_f64(Acc, vcvt_high_f64_f32(P0));
      Acc = vaddq_f64(Acc, vcvt_f64_f32(vget_low_f32(P1)));
      Acc = vaddq_f64(Acc, vcvt_high_f64_f32(P1));
    }
    Out[Blk] = vaddvq_f64(Acc);
  }
}

static void neon_f64_block_sums(const double *A, const double *B,
                                size_t NBlocks, double *Out) {
  for (size_t Blk = 0; Blk < NBlocks; ++Blk, A += 32, B += 32) {
    float64x2_t Acc0 = vdupq_n_f64(0.0), Acc1 = Acc0, Acc2 = Acc0, Acc3 = Acc0;
    for (int I = 0; I < 32; I += 8) {
      Acc0 = vfmaq_f64(Acc0, vld1q_f64(A + I), vld1q_f64(B + I));
      Acc1 = vfmaq_f64(Acc1, vld1q_f64(A + I + 2), vld1q_f64(B + I + 2));
      Acc2 = vfmaq_f64(Acc2, vld1q_f64(A + I + 4), vld1q_f64(B + I + 4));
      Acc3 = vfmaq_f64(Acc3, vld1q_f64(A + I + 6), vld1q_f64(B + I + 6));
    }
    // Acc0..Acc3 hold partial sums 0-1, 2-3, 4-5 and 6-7.
    Out[Blk] =
        vaddvq_f64(vaddq_f64(vaddq_f64(Acc0, Acc2), vaddq_f64(Acc1, Acc3)));
  }
}

static const mxfp_kernels NeonKernels = {"neon", neon_fp4_block_sums,
                                         neon_e4m3_block_sums,
                                         neon_f64_block_sums};

const mxfp_kernels *mxfp_kernels_native(void) { return &NeonKernels; }

#endif // __aarch64__
