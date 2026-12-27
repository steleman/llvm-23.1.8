//===-- kernels_riscv.c - RISC-V vector kernels and their detection -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The kernels are compiled for the V extension through a target attribute
// and used only when the system reports it.  They work for any vector
// length.  See kernels_x86.c for the E4M3 decoding.
//
//===----------------------------------------------------------------------===//

#include "mxfp_internal.h"

#if defined(__riscv) && __riscv_xlen == 64

#if defined(__linux__)

#include <riscv_vector.h>
#include <sys/auxv.h>

#define RVV __attribute__((target("arch=+v")))

//--- Conversions: see kernels_x86.c for the method --------------------------//

RVV static void rvv_amax_f32(const float *X, size_t NBlocks, size_t Block,
                             float *Out) {
  size_t VLMax = __riscv_vsetvlmax_e32m4();
  const vfloat32m1_t Zero = __riscv_vfmv_s_f_f32m1(0.0f, 1);
  for (size_t B = 0; B < NBlocks; ++B) {
    vfloat32m4_t Max = __riscv_vfmv_v_f_f32m4(0.0f, VLMax);
    for (size_t Left = Block, VL; Left; Left -= VL, X += VL) {
      VL = __riscv_vsetvl_e32m4(Left);
      // vfmax returns the other operand if one is a NaN: NaNs are ignored.
      Max = __riscv_vfmax_vv_f32m4_tu(
          Max, Max, __riscv_vfabs_v_f32m4(__riscv_vle32_v_f32m4(X, VL), VL),
          VL);
    }
    Out[B] = __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredmax_vs_f32m4_f32m1(Max, Zero, VLMax));
  }
}

RVV static void rvv_encode_f32(mxfp_element E, const float *X, size_t NBlocks,
                               size_t Block, const float *Scales,
                               const uint8_t *RBits, uint8_t *Codes) {
  const mxfp_elem_desc *D = &mxfp_elem_descs[E];
  unsigned Drop = 23 - D->MantBits; // fraction bits the code does not keep
  int EMin = 1 - D->Bias;
  uint32_t BiasDiff = (uint32_t)(127 - D->Bias) << D->MantBits;
  uint32_t MinNormal = (uint32_t)(EMin + 127) << 23;
  // |x| in units of the smallest step; at most 2^MantBits where it is used.
  uint32_t ToStepsBits = (uint32_t)(D->MantBits - EMin + 127) << 23;
  float ToSteps;
  __builtin_memcpy(&ToSteps, &ToStepsBits, sizeof(ToSteps));
  float StepsLimit = (float)(1 << D->MantBits);

  for (size_t B = 0; B < NBlocks; ++B) {
    float Scale = Scales[B];
    for (size_t Left = Block, VL; Left; Left -= VL, X += VL, Codes += VL) {
      VL = __riscv_vsetvl_e32m4(Left);
      vuint32m4_t Bits = __riscv_vreinterpret_v_f32m4_u32m4(
          __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(X, VL), Scale, VL));
      vuint32m4_t Abs = __riscv_vand_vx_u32m4(Bits, 0x7fffffff, VL);
      vuint32m4_t Sign = __riscv_vsll_vx_u32m4(
          __riscv_vsrl_vx_u32m4(Bits, 31, VL), D->ExpBits + D->MantBits, VL);
      vbool8_t IsNaN = __riscv_vmsgtu_vx_u32m4_b8(Abs, 0x7f800000, VL);
      vfloat32m4_t Steps = __riscv_vfmin_vf_f32m4(
          __riscv_vfmul_vf_f32m4(__riscv_vreinterpret_v_u32m4_f32m4(Abs),
                                 ToSteps, VL),
          StepsLimit, VL);

      vuint32m4_t Normal, Sub;
      if (!RBits) {
        // To nearest, ties to even; the conversion uses the dynamic rounding
        // mode, which is to nearest even by default.
        vuint32m4_t Odd =
            __riscv_vand_vx_u32m4(__riscv_vsrl_vx_u32m4(Abs, Drop, VL), 1, VL);
        Normal = __riscv_vsrl_vx_u32m4(
            __riscv_vadd_vv_u32m4(
                __riscv_vadd_vx_u32m4(Abs, (1u << (Drop - 1)) - 1, VL), Odd,
                VL),
            Drop, VL);
        Sub = __riscv_vfcvt_xu_f_v_u32m4(Steps, VL);
      } else {
        // Add eight random bits below the last place and truncate.
        vuint32m4_t R =
            __riscv_vzext_vf4_u32m4(__riscv_vle8_v_u8m1(RBits, VL), VL);
        RBits += VL;
        vuint32m4_t Frac = __riscv_vand_vx_u32m4(
            __riscv_vsrl_vx_u32m4(Abs, Drop - 8, VL), 0xff, VL);
        Normal = __riscv_vadd_vv_u32m4(
            __riscv_vsrl_vx_u32m4(Abs, Drop, VL),
            __riscv_vsrl_vx_u32m4(__riscv_vadd_vv_u32m4(Frac, R, VL), 8, VL),
            VL);
        vuint32m4_t Whole = __riscv_vfcvt_rtz_xu_f_v_u32m4(Steps, VL);
        vuint32m4_t SubFrac = __riscv_vfcvt_rtz_xu_f_v_u32m4(
            __riscv_vfmul_vf_f32m4(
                __riscv_vfsub_vv_f32m4(
                    Steps, __riscv_vfcvt_f_xu_v_f32m4(Whole, VL), VL),
                256.0f, VL),
            VL);
        Sub = __riscv_vadd_vv_u32m4(
            Whole,
            __riscv_vsrl_vx_u32m4(__riscv_vadd_vv_u32m4(SubFrac, R, VL), 8, VL),
            VL);
      }
      Normal = __riscv_vsub_vx_u32m4(Normal, BiasDiff, VL);
      vuint32m4_t Code = __riscv_vmerge_vvm_u32m4(
          Normal, Sub, __riscv_vmsltu_vx_u32m4_b8(Abs, MinNormal, VL), VL);
      Code = __riscv_vminu_vx_u32m4(Code, D->MaxCode, VL); // also Inf
      Code = __riscv_vmerge_vxm_u32m4(
          Code, D->NaNCode ? D->NaNCode : D->MaxCode, IsNaN, VL);
      if (!D->NaNCode) // no NaN in this format: the largest positive value
        Sign = __riscv_vmerge_vxm_u32m4(Sign, 0, IsNaN, VL);
      Code = __riscv_vor_vv_u32m4(Code, Sign, VL);
      __riscv_vse8_v_u8m1(
          Codes,
          __riscv_vnsrl_wx_u8m1(__riscv_vnsrl_wx_u16m2(Code, 0, VL), 0, VL),
          VL);
    }
  }
}

RVV static void rvv_decode_f32(mxfp_element E, const uint8_t *Codes,
                               size_t NBlocks, size_t Block,
                               const float *Scales, float *Out) {
  const mxfp_elem_desc *D = &mxfp_elem_descs[E];
  uint32_t SignBit = 1u << (D->ExpBits + D->MantBits);
  uint32_t BiasDiff = (uint32_t)(127 - D->Bias) << D->MantBits;
  // The smallest step: 2^(1 - Bias - MantBits).
  uint32_t StepBits = (uint32_t)(1 - D->Bias - D->MantBits + 127) << 23;
  float Step;
  __builtin_memcpy(&Step, &StepBits, sizeof(Step));

  for (size_t B = 0; B < NBlocks; ++B) {
    float Scale = Scales[B];
    for (size_t Left = Block, VL; Left; Left -= VL, Codes += VL, Out += VL) {
      VL = __riscv_vsetvl_e32m4(Left);
      vuint32m4_t C =
          __riscv_vzext_vf4_u32m4(__riscv_vle8_v_u8m1(Codes, VL), VL);
      vuint32m4_t Mag = __riscv_vand_vx_u32m4(C, SignBit - 1, VL);
      vuint32m4_t Normal = __riscv_vsll_vx_u32m4(
          __riscv_vadd_vx_u32m4(Mag, BiasDiff, VL), 23 - D->MantBits, VL);
      vuint32m4_t Sub =
          __riscv_vreinterpret_v_f32m4_u32m4(__riscv_vfmul_vf_f32m4(
              __riscv_vfcvt_f_xu_v_f32m4(Mag, VL), Step, VL));
      vuint32m4_t Bits = __riscv_vmerge_vvm_u32m4(
          Normal, Sub, __riscv_vmsltu_vx_u32m4_b8(Mag, 1u << D->MantBits, VL),
          VL);
      // Inf, or a NaN above it.
      vuint32m4_t Special = __riscv_vmerge_vxm_u32m4(
          __riscv_vmv_v_x_u32m4(0x7f800000u, VL), 0x7fc00000u,
          __riscv_vmsgtu_vx_u32m4_b8(Mag, D->InfCode, VL), VL);
      Bits = __riscv_vmerge_vvm_u32m4(
          Bits, Special, __riscv_vmsgeu_vx_u32m4_b8(Mag, D->SpecialMin, VL),
          VL);
      Bits = __riscv_vor_vv_u32m4(
          Bits,
          __riscv_vand_vx_u32m4(
              __riscv_vsll_vx_u32m4(C, 31 - D->ExpBits - D->MantBits, VL),
              0x80000000u, VL),
          VL);
      __riscv_vse32_v_f32m4(
          Out,
          __riscv_vfmul_vf_f32m4(__riscv_vreinterpret_v_u32m4_f32m4(Bits),
                                 Scale, VL),
          VL);
    }
  }
}

//--- Products ---------------------------------------------------------------//

RVV static void rvv_fp4_block_sums(const uint8_t *A, const uint8_t *B,
                                   size_t NBlocks, size_t BlockBytes,
                                   int32_t *Out) {
  // A vector register holds at least 16 bytes, so a block always fits.
  const vint8m1_t Table = __riscv_vle8_v_i8m1(mxfp_e2m1_x2, 16);
  size_t VL = __riscv_vsetvl_e8m1(BlockBytes);
  const vint32m1_t Zero = __riscv_vmv_s_x_i32m1(0, 1);
  for (size_t Blk = 0; Blk < NBlocks; ++Blk, A += BlockBytes, B += BlockBytes) {
    vuint8m1_t VA = __riscv_vle8_v_u8m1(A, VL);
    vuint8m1_t VB = __riscv_vle8_v_u8m1(B, VL);
    vint8m1_t ALo =
        __riscv_vrgather_vv_i8m1(Table, __riscv_vand_vx_u8m1(VA, 15, VL), VL);
    vint8m1_t AHi =
        __riscv_vrgather_vv_i8m1(Table, __riscv_vsrl_vx_u8m1(VA, 4, VL), VL);
    vint8m1_t BLo =
        __riscv_vrgather_vv_i8m1(Table, __riscv_vand_vx_u8m1(VB, 15, VL), VL);
    vint8m1_t BHi =
        __riscv_vrgather_vv_i8m1(Table, __riscv_vsrl_vx_u8m1(VB, 4, VL), VL);
    // One 16-bit element per byte: at most 2 * 144.
    vint16m2_t S = __riscv_vwmul_vv_i16m2(ALo, BLo, VL);
    S = __riscv_vwmacc_vv_i16m2(S, AHi, BHi, VL);
    Out[Blk] =
        __riscv_vmv_x_s_i32m1_i32(__riscv_vwredsum_vs_i16m2_i32m1(S, Zero, VL));
  }
}

RVV static vfloat32m2_t e4m3_decode(const uint8_t *P, size_t VL) {
  vuint32m2_t C = __riscv_vzext_vf4_u32m2(__riscv_vle8_v_u8mf2(P, VL), VL);
  vuint32m2_t Mag = __riscv_vand_vx_u32m2(C, 0x7f, VL);
  vuint32m2_t Normal =
      __riscv_vsll_vx_u32m2(__riscv_vadd_vx_u32m2(Mag, 960, VL), 20, VL);
  vuint32m2_t Sub = __riscv_vreinterpret_v_f32m2_u32m2(
      __riscv_vfmul_vf_f32m2(__riscv_vfcvt_f_xu_v_f32m2(Mag, VL), 0x1p-9f, VL));
  vuint32m2_t Bits = __riscv_vmerge_vvm_u32m2(
      Normal, Sub, __riscv_vmsltu_vx_u32m2_b16(Mag, 8, VL), VL);
  Bits = __riscv_vmerge_vxm_u32m2(
      Bits, 0x7fc00000u, __riscv_vmseq_vx_u32m2_b16(Mag, 0x7f, VL), VL);
  vuint32m2_t Sign =
      __riscv_vand_vx_u32m2(__riscv_vsll_vx_u32m2(C, 24, VL), 0x80000000u, VL);
  return __riscv_vreinterpret_v_u32m2_f32m2(
      __riscv_vor_vv_u32m2(Bits, Sign, VL));
}

RVV static void rvv_e4m3_block_sums(const uint8_t *A, const uint8_t *B,
                                    size_t NBlocks, double *Out) {
  size_t VLMax = __riscv_vsetvlmax_e64m4();
  const vfloat64m1_t Zero = __riscv_vfmv_s_f_f64m1(0.0, 1);
  for (size_t Blk = 0; Blk < NBlocks; ++Blk) {
    vfloat64m4_t Acc = __riscv_vfmv_v_f_f64m4(0.0, VLMax);
    for (size_t Left = 32, VL; Left; Left -= VL, A += VL, B += VL) {
      VL = __riscv_vsetvl_e32m2(Left);
      // The product of two E4M3 values is exact in a float.
      vfloat32m2_t P =
          __riscv_vfmul_vv_f32m2(e4m3_decode(A, VL), e4m3_decode(B, VL), VL);
      Acc = __riscv_vfadd_vv_f64m4_tu(Acc, Acc,
                                      __riscv_vfwcvt_f_f_v_f64m4(P, VL), VL);
    }
    Out[Blk] = __riscv_vfmv_f_s_f64m1_f64(
        __riscv_vfredusum_vs_f64m4_f64m1(Acc, Zero, VLMax));
  }
}

RVV static void rvv_f64_block_sums(const double *A, const double *B,
                                   size_t NBlocks, double *Out) {
  // Eight partial sums whatever the vector length: four registers hold at
  // least eight doubles.
  size_t VL = __riscv_vsetvl_e64m4(8);
  for (size_t Blk = 0; Blk < NBlocks; ++Blk, A += 32, B += 32) {
    vfloat64m4_t Acc = __riscv_vfmv_v_f_f64m4(0.0, VL);
    for (int I = 0; I < 32; I += 8)
      Acc = __riscv_vfmacc_vv_f64m4(Acc, __riscv_vle64_v_f64m4(A + I, VL),
                                    __riscv_vle64_v_f64m4(B + I, VL), VL);
    double L[8];
    __riscv_vse64_v_f64m4(L, Acc, VL);
    Out[Blk] = mxfp_combine8(L);
  }
}

static const mxfp_kernels RvvKernels = {"rvv",
                                        rvv_amax_f32,
                                        rvv_encode_f32,
                                        rvv_decode_f32,
                                        rvv_fp4_block_sums,
                                        rvv_e4m3_block_sums,
                                        rvv_f64_block_sums,
                                        NULL,
                                        NULL};

const mxfp_kernels *mxfp_kernels_native(void) {
  // Bit 'V' of the ISA extension word: the vector extension, version 1.0.
  if (getauxval(AT_HWCAP) & (1ul << ('v' - 'a')))
    return &RvvKernels;
  return NULL;
}

#else // !__linux__

const mxfp_kernels *mxfp_kernels_native(void) { return NULL; }

#endif

const mxfp_kernels *mxfp_kernels_optional(size_t Index) {
  (void)Index;
  return NULL;
}

#endif // __riscv
