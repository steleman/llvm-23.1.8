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

//--- Conversions: see kernels_x86.c for the method --------------------------//

static void neon_amax_f32(const float *X, size_t NBlocks, size_t Block,
                          float *Out) {
  for (size_t B = 0; B < NBlocks; ++B, X += Block) {
    float32x4_t Max = vdupq_n_f32(0.0f);
    size_t I = 0;
    for (; I + 4 <= Block; I += 4) {
      float32x4_t A = vabsq_f32(vld1q_f32(X + I));
      // A comparison with a NaN is false: NaNs are ignored.
      Max = vbslq_f32(vcgtq_f32(A, Max), A, Max);
    }
    float Result = vmaxvq_f32(Max);
    if (I < Block) {
      float Tail;
      mxfp_kernels_reference.amax_f32(X + I, 1, Block - I, &Tail);
      if (Tail > Result)
        Result = Tail;
    }
    Out[B] = Result;
  }
}

typedef struct EncodeConsts {
  int32x4_t DropShift, Drop8Shift, SignShift; // negative counts shift right
  uint32x4_t HalfLess1, BiasDiff, MinNormal, MaxCode, NaNCode;
  float32x4_t ToSteps, StepsLimit, Scale;
  int HasNaN;
} EncodeConsts;

// Four floats to four codes in 32-bit lanes.  R holds the random bits and
// is used only if Stochastic.
static uint32x4_t encode4(const EncodeConsts *K, float32x4_t X, int Stochastic,
                          uint32x4_t R) {
  uint32x4_t Bits = vreinterpretq_u32_f32(vmulq_f32(X, K->Scale));
  uint32x4_t Abs = vandq_u32(Bits, vdupq_n_u32(0x7fffffff));
  uint32x4_t Sign = vshlq_u32(vshrq_n_u32(Bits, 31), K->SignShift);
  float32x4_t Steps = vminq_f32(
      vmulq_f32(vreinterpretq_f32_u32(Abs), K->ToSteps), K->StepsLimit);
  uint32x4_t IsNaN = vcgtq_u32(Abs, vdupq_n_u32(0x7f800000));
  // vminq_f32 gives a NaN for a NaN; keep it out of the conversions.
  Steps = vbslq_f32(IsNaN, K->StepsLimit, Steps);

  uint32x4_t Normal, Sub;
  if (!Stochastic) {
    uint32x4_t Odd = vandq_u32(vshlq_u32(Abs, K->DropShift), vdupq_n_u32(1));
    Normal =
        vshlq_u32(vaddq_u32(vaddq_u32(Abs, K->HalfLess1), Odd), K->DropShift);
    Sub = vreinterpretq_u32_s32(vcvtnq_s32_f32(Steps));
  } else {
    uint32x4_t Frac =
        vandq_u32(vshlq_u32(Abs, K->Drop8Shift), vdupq_n_u32(0xff));
    Normal = vaddq_u32(vshlq_u32(Abs, K->DropShift),
                       vshrq_n_u32(vaddq_u32(Frac, R), 8));
    uint32x4_t Whole = vcvtq_u32_f32(Steps);
    uint32x4_t SubFrac = vcvtq_u32_f32(
        vmulq_n_f32(vsubq_f32(Steps, vcvtq_f32_u32(Whole)), 256.0f));
    Sub = vaddq_u32(Whole, vshrq_n_u32(vaddq_u32(SubFrac, R), 8));
  }
  Normal = vsubq_u32(Normal, K->BiasDiff);
  uint32x4_t Code = vbslq_u32(vcltq_u32(Abs, K->MinNormal), Sub, Normal);
  Code = vminq_u32(Code, K->MaxCode); // also Inf
  Code = vbslq_u32(IsNaN, K->NaNCode, Code);
  if (!K->HasNaN) // no NaN in this format: the largest positive value
    Sign = vbicq_u32(Sign, IsNaN);
  return vorrq_u32(Code, Sign);
}

static void neon_encode_f32(mxfp_element E, const float *X, size_t NBlocks,
                            size_t Block, const float *Scales,
                            const uint8_t *RBits, uint8_t *Codes) {
  const mxfp_elem_desc *D = &mxfp_elem_descs[E];
  int Drop = 23 - D->MantBits; // fraction bits that the code does not keep
  int EMin = 1 - D->Bias;
  EncodeConsts K;
  K.DropShift = vdupq_n_s32(-Drop);
  K.Drop8Shift = vdupq_n_s32(-(Drop - 8));
  K.SignShift = vdupq_n_s32(D->ExpBits + D->MantBits);
  K.HalfLess1 = vdupq_n_u32((1u << (Drop - 1)) - 1);
  K.BiasDiff = vdupq_n_u32((uint32_t)(127 - D->Bias) << D->MantBits);
  K.MinNormal = vdupq_n_u32((uint32_t)(EMin + 127) << 23);
  K.MaxCode = vdupq_n_u32(D->MaxCode);
  K.NaNCode = vdupq_n_u32(D->NaNCode ? D->NaNCode : D->MaxCode);
  // |x| in units of the smallest step; at most 2^MantBits where it is used.
  K.ToSteps = vreinterpretq_f32_u32(
      vdupq_n_u32((uint32_t)(D->MantBits - EMin + 127) << 23));
  K.StepsLimit = vdupq_n_f32((float)(1 << D->MantBits));
  K.HasNaN = D->NaNCode != 0;

  for (size_t B = 0, I = 0; B < NBlocks; ++B) {
    K.Scale = vdupq_n_f32(Scales[B]);
    size_t End = I + Block;
    for (; I + 8 <= End; I += 8) {
      uint32x4_t R0 = vdupq_n_u32(0), R1 = R0;
      if (RBits) {
        uint16x8_t R = vmovl_u8(vld1_u8(RBits + I));
        R0 = vmovl_u16(vget_low_u16(R));
        R1 = vmovl_high_u16(R);
      }
      uint32x4_t C0 = encode4(&K, vld1q_f32(X + I), RBits != NULL, R0);
      uint32x4_t C1 = encode4(&K, vld1q_f32(X + I + 4), RBits != NULL, R1);
      vst1_u8(Codes + I, vmovn_u16(vcombine_u16(vmovn_u32(C0), vmovn_u32(C1))));
    }
    if (I < End) {
      mxfp_kernels_reference.encode_f32(E, X + I, 1, End - I, Scales + B,
                                        RBits ? RBits + I : NULL, Codes + I);
      I = End;
    }
  }
}

static void neon_decode_f32(mxfp_element E, const uint8_t *Codes,
                            size_t NBlocks, size_t Block, const float *Scales,
                            float *Out) {
  const mxfp_elem_desc *D = &mxfp_elem_descs[E];
  uint32_t SignBit = 1u << (D->ExpBits + D->MantBits);
  const int32x4_t RaiseShift = vdupq_n_s32(23 - D->MantBits);
  const int32x4_t SignShift = vdupq_n_s32(31 - D->ExpBits - D->MantBits);
  const uint32x4_t MagMask = vdupq_n_u32(SignBit - 1);
  const uint32x4_t BiasDiff =
      vdupq_n_u32((uint32_t)(127 - D->Bias) << D->MantBits);
  const uint32x4_t MinNormal = vdupq_n_u32(1u << D->MantBits);
  const uint32x4_t SpecialMin = vdupq_n_u32(D->SpecialMin);
  const uint32x4_t InfCode = vdupq_n_u32(D->InfCode);
  // The smallest step: 2^(1 - Bias - MantBits).
  const float32x4_t Step = vreinterpretq_f32_u32(
      vdupq_n_u32((uint32_t)(1 - D->Bias - D->MantBits + 127) << 23));

  for (size_t B = 0, I = 0; B < NBlocks; ++B) {
    float Scale = Scales[B];
    size_t End = I + Block;
    for (; I + 8 <= End; I += 8) {
      uint16x8_t C16 = vmovl_u8(vld1_u8(Codes + I));
      for (int Half = 0; Half < 2; ++Half) {
        uint32x4_t C =
            Half ? vmovl_high_u16(C16) : vmovl_u16(vget_low_u16(C16));
        uint32x4_t Mag = vandq_u32(C, MagMask);
        uint32x4_t Normal = vshlq_u32(vaddq_u32(Mag, BiasDiff), RaiseShift);
        uint32x4_t Sub =
            vreinterpretq_u32_f32(vmulq_f32(vcvtq_f32_u32(Mag), Step));
        uint32x4_t Bits = vbslq_u32(vcltq_u32(Mag, MinNormal), Sub, Normal);
        // Inf, or a NaN above it.
        uint32x4_t Special = vorrq_u32(
            vdupq_n_u32(0x7f800000),
            vandq_u32(vcgtq_u32(Mag, InfCode), vdupq_n_u32(0x00400000)));
        Bits = vbslq_u32(vcltq_u32(Mag, SpecialMin), Bits, Special);
        Bits = vorrq_u32(
            Bits, vandq_u32(vshlq_u32(C, SignShift), vdupq_n_u32(0x80000000u)));
        vst1q_f32(Out + I + Half * 4,
                  vmulq_n_f32(vreinterpretq_f32_u32(Bits), Scale));
      }
    }
    if (I < End) {
      mxfp_kernels_reference.decode_f32(E, Codes + I, 1, End - I, Scales + B,
                                        Out + I);
      I = End;
    }
  }
}

//--- Products ---------------------------------------------------------------//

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
    mxfp_kernels_reference.fp4_block_sums(A + I, B + I,
                                          (Bytes - I) / BlockBytes, BlockBytes,
                                          Out + I / BlockBytes);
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

static const mxfp_kernels NeonKernels = {"neon",
                                         neon_amax_f32,
                                         neon_encode_f32,
                                         neon_decode_f32,
                                         neon_fp4_block_sums,
                                         neon_e4m3_block_sums,
                                         neon_f64_block_sums,
                                         NULL,
                                         NULL};

const mxfp_kernels *mxfp_kernels_native(void) { return &NeonKernels; }

//--- SME --------------------------------------------------------------------//
//
// The ZA array accumulates outer products of vectors of signed bytes taken
// four at a time: with the bytes of four columns of every row of A in one
// vector and those of every row of B in another, one instruction adds the
// products of those four columns to all the dot products at once.

#if defined(__linux__)

#include <arm_sme.h>
#include <string.h>
#include <sys/auxv.h>

#ifndef HWCAP2_SME
#define HWCAP2_SME (1UL << 23)
#endif

// Clang and GCC spell the feature differently in the attribute.
#if defined(__clang__)
#define SME __attribute__((target("sme")))
#else
#define SME __attribute__((target("+sme")))
#endif

// A 32-bit tile of ZA has one row and one column for each 32 bits of the
// streaming vector length.
SME static size_t sme_fp4_tile_rows(void) {
  size_t Rows = svcntsw();
  return Rows > 16 ? 16 : Rows;
}

__arm_locally_streaming __arm_new("za") SME
    static void sme_fp4_tile_sums(const int8_t *A, size_t AStride, size_t ARows,
                                  const int8_t *B, size_t BStride, size_t BRows,
                                  size_t Block, int32_t *Out) {
  int8_t QA[16 * 4], QB[16 * 4];
  svbool_t PA = svwhilelt_b8_u64(0, ARows * 4);
  svbool_t PB = svwhilelt_b8_u64(0, BRows * 4);
  svzero_za();
  for (size_t Col = 0; Col < Block; Col += 4) {
    for (size_t I = 0; I < ARows; ++I)
      memcpy(QA + 4 * I, A + I * AStride + Col, 4);
    for (size_t J = 0; J < BRows; ++J)
      memcpy(QB + 4 * J, B + J * BStride + Col, 4);
    svmopa_za32_s8_m(0, PA, PB, svld1_s8(PA, QA), svld1_s8(PB, QB));
  }
  svbool_t PO = svwhilelt_b32_u64(0, BRows);
  for (size_t I = 0; I < ARows; ++I)
    svst1_hor_za32(0, (uint32_t)I, PO, Out + I * BRows);
}

static const mxfp_kernels SmeKernels = {"sme",
                                        neon_amax_f32,
                                        neon_encode_f32,
                                        neon_decode_f32,
                                        neon_fp4_block_sums,
                                        neon_e4m3_block_sums,
                                        neon_f64_block_sums,
                                        sme_fp4_tile_rows,
                                        sme_fp4_tile_sums};

const mxfp_kernels *mxfp_kernels_optional(size_t Index) {
  if (Index == 0 && (getauxval(AT_HWCAP2) & HWCAP2_SME))
    return &SmeKernels;
  return NULL;
}

#else // !__linux__

const mxfp_kernels *mxfp_kernels_optional(size_t Index) {
  (void)Index;
  return NULL;
}

#endif

#endif // __aarch64__
