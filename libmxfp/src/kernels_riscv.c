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
    Out[Blk] = __riscv_vmv_x_s_i32m1_i32(
        __riscv_vwredsum_vs_i16m2_i32m1(S, Zero, VL));
  }
}

RVV static vfloat32m2_t e4m3_decode(const uint8_t *P, size_t VL) {
  vuint32m2_t C = __riscv_vzext_vf4_u32m2(__riscv_vle8_v_u8mf2(P, VL), VL);
  vuint32m2_t Mag = __riscv_vand_vx_u32m2(C, 0x7f, VL);
  vuint32m2_t Normal =
      __riscv_vsll_vx_u32m2(__riscv_vadd_vx_u32m2(Mag, 960, VL), 20, VL);
  vuint32m2_t Sub = __riscv_vreinterpret_v_f32m2_u32m2(__riscv_vfmul_vf_f32m2(
      __riscv_vfcvt_f_xu_v_f32m2(Mag, VL), 0x1p-9f, VL));
  vuint32m2_t Bits = __riscv_vmerge_vvm_u32m2(
      Normal, Sub, __riscv_vmsltu_vx_u32m2_b16(Mag, 8, VL), VL);
  Bits = __riscv_vmerge_vxm_u32m2(
      Bits, 0x7fc00000u, __riscv_vmseq_vx_u32m2_b16(Mag, 0x7f, VL), VL);
  vuint32m2_t Sign = __riscv_vand_vx_u32m2(__riscv_vsll_vx_u32m2(C, 24, VL),
                                           0x80000000u, VL);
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
      vfloat32m2_t P = __riscv_vfmul_vv_f32m2(e4m3_decode(A, VL),
                                              e4m3_decode(B, VL), VL);
      Acc = __riscv_vfadd_vv_f64m4_tu(Acc, Acc,
                                      __riscv_vfwcvt_f_f_v_f64m4(P, VL), VL);
    }
    Out[Blk] = __riscv_vfmv_f_s_f64m1_f64(
        __riscv_vfredusum_vs_f64m4_f64m1(Acc, Zero, VLMax));
  }
}

RVV static void rvv_f64_block_sums(const double *A, const double *B,
                                   size_t NBlocks, double *Out) {
  size_t VLMax = __riscv_vsetvlmax_e64m4();
  const vfloat64m1_t Zero = __riscv_vfmv_s_f_f64m1(0.0, 1);
  for (size_t Blk = 0; Blk < NBlocks; ++Blk) {
    vfloat64m4_t Acc = __riscv_vfmv_v_f_f64m4(0.0, VLMax);
    for (size_t Left = 32, VL; Left; Left -= VL, A += VL, B += VL) {
      VL = __riscv_vsetvl_e64m4(Left);
      Acc = __riscv_vfmacc_vv_f64m4_tu(Acc, __riscv_vle64_v_f64m4(A, VL),
                                       __riscv_vle64_v_f64m4(B, VL), VL);
    }
    Out[Blk] = __riscv_vfmv_f_s_f64m1_f64(
        __riscv_vfredusum_vs_f64m4_f64m1(Acc, Zero, VLMax));
  }
}

static const mxfp_kernels RvvKernels = {"rvv", rvv_fp4_block_sums,
                                        rvv_e4m3_block_sums,
                                        rvv_f64_block_sums};

const mxfp_kernels *mxfp_kernels_native(void) {
  // Bit 'V' of the ISA extension word: the vector extension, version 1.0.
  if (getauxval(AT_HWCAP) & (1ul << ('v' - 'a')))
    return &RvvKernels;
  return NULL;
}

#else // !__linux__

const mxfp_kernels *mxfp_kernels_native(void) { return NULL; }

#endif

#endif // __riscv
