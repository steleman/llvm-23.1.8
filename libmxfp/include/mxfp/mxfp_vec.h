/*===-- mxfp/mxfp_vec.h - Elements in one vector register ----------*- C
-*-===*\
|*
|* Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
|* See https://llvm.org/LICENSE.txt for license information.
|* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
|*
|*===----------------------------------------------------------------------===*|
|*
|* mxfp_vec_t is a value that holds as many elements of a block-scaled format
|* as one vector register does, and that functions take and return in a
|* vector register: a piece of a row that small kernels can pass around
|* without going through memory.
|*
|* Its size is that of the vector registers that the translation unit is
|* compiled for:
|*
|*   x86-64    512 bits with AVX-512 (F and BW), 256 with AVX2, else 128 (SSE2)
|*   AArch64   the SVE vector length given with -msve-vector-bits=<n>;
|*             else 128 (Advanced SIMD), also for SVE of unknown length
|*   RISC-V    the vector length given with -mrvv-vector-bits=<n> (or =zvl
|*             with a zvl<n>b extension); without it 128 bits that are NOT
|*             in a vector register (MXFP_VEC_IN_REGISTER is 0)
|*
|* A scalable vector type has no fixed size, which is why SVE and the RISC-V
|* V extension need their length on the command line to give one.
|*
|* The size is part of the calling convention, so everything here is
|* `static inline` and compiled with the caller's flags: translation units
|* that exchange mxfp_vec_t values must be compiled for the same size.
|*
|* Only the elements travel in the register.  The scales of the blocks that
|* they belong to are passed next to them: by the calling conventions a
|* structure of a vector and anything else goes through memory, which would
|* defeat the purpose.  A register holds this many elements and needs this
|* many scales, MXFP_VEC_BYTES being the size of the register in bytes:
|*
|*   4-bit formats          2 * MXFP_VEC_BYTES elements
|*   8-bit formats          MXFP_VEC_BYTES elements
|*   scales                 one for each block or part of a block:
|*                          mxfp_vec_scales(format) of them
|*
|* For example, 256 bits hold four NVFP4 blocks, two MXFP4 blocks, or one
|* MXFP8 block; 128 bits hold half an MXFP8 block, with its one scale.
|*
|* The operations give the same bits as the library does for a row of that
|* many columns.
|*
\*===----------------------------------------------------------------------===*/

#ifndef MXFP_MXFP_VEC_H
#define MXFP_MXFP_VEC_H

#include "mxfp/mxfp.h"

#include <string.h>

#if defined(__x86_64__) && defined(__AVX512F__) && defined(__AVX512BW__)
#define MXFP_VEC_BITS 512
#define MXFP_VEC_IN_REGISTER 1
#elif defined(__x86_64__) && defined(__AVX2__)
#define MXFP_VEC_BITS 256
#define MXFP_VEC_IN_REGISTER 1
#elif defined(__x86_64__)
#define MXFP_VEC_BITS 128
#define MXFP_VEC_IN_REGISTER 1
#elif defined(__aarch64__) && defined(__ARM_FEATURE_SVE_BITS) &&               \
    __ARM_FEATURE_SVE_BITS > 0
#define MXFP_VEC_BITS __ARM_FEATURE_SVE_BITS
#define MXFP_VEC_IN_REGISTER 1
#define MXFP_VEC_KIND_SVE 1
#elif defined(__aarch64__)
#define MXFP_VEC_BITS 128
#define MXFP_VEC_IN_REGISTER 1
#elif defined(__riscv) && defined(__riscv_v_fixed_vlen)
#define MXFP_VEC_BITS __riscv_v_fixed_vlen
#define MXFP_VEC_IN_REGISTER 1
#define MXFP_VEC_KIND_RVV 1
#else
#define MXFP_VEC_BITS 128
#define MXFP_VEC_IN_REGISTER 0
#endif

#define MXFP_VEC_BYTES (MXFP_VEC_BITS / 8)

#if defined(MXFP_VEC_KIND_SVE)
#include <arm_sve.h>
typedef svuint8_t mxfp_vec_t
    __attribute__((arm_sve_vector_bits(__ARM_FEATURE_SVE_BITS)));
#elif defined(MXFP_VEC_KIND_RVV)
#include <riscv_vector.h>
typedef vuint8m1_t mxfp_vec_t
    __attribute__((riscv_rvv_vector_bits(__riscv_v_fixed_vlen)));
#else
typedef uint8_t mxfp_vec_t __attribute__((vector_size(MXFP_VEC_BYTES)));
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* The number of elements of a format that a register holds, and the number
   of scales that go with them.  0 for an unknown format. */
static inline size_t mxfp_vec_elements(mxfp_format fmt) {
  const mxfp_format_info *info = mxfp_get_format_info(fmt);
  return info ? (size_t)MXFP_VEC_BYTES * 8 / info->element_bits : 0;
}

static inline size_t mxfp_vec_scales(mxfp_format fmt) {
  return mxfp_scale_count(fmt, mxfp_vec_elements(fmt));
}

/* Reads and writes MXFP_VEC_BYTES bytes of element data; no alignment is
   needed. */
static inline mxfp_vec_t mxfp_vec_load(const uint8_t *data) {
  mxfp_vec_t v;
  memcpy(&v, data, sizeof(v));
  return v;
}

static inline void mxfp_vec_store(uint8_t *data, mxfp_vec_t v) {
  memcpy(data, &v, sizeof(v));
}

/* Decodes the elements to mxfp_vec_elements(fmt) floats.  `scales` points to
   mxfp_vec_scales(fmt) block scales and may be NULL for a format without
   them; `global` is the global scale of the tensor that the elements come
   from, ignored by formats without one. */
static inline void mxfp_vec_dequantize_f32(mxfp_format fmt, mxfp_vec_t v,
                                           const uint8_t *scales, float global,
                                           float *dst) {
  uint8_t data[MXFP_VEC_BYTES];
  mxfp_vec_store(data, v);
  mxfp_rt_dequantize_f32((int32_t)fmt, data, scales, global, 1,
                         mxfp_vec_elements(fmt), dst);
}

/* The dot product of the elements of two registers, which must hold the same
   number of elements in blocks of the same size, as mxfp_dot computes it for
   two rows of that many columns.

   A long row is multiplied a register at a time by adding these up.  That
   sum is rounded to float once for each register, so it can differ in the
   last bits from mxfp_dot on the whole row, which rounds once. */
static inline float mxfp_vec_dot(mxfp_format afmt, mxfp_vec_t a,
                                 const uint8_t *ascales, float aglobal,
                                 mxfp_format bfmt, mxfp_vec_t b,
                                 const uint8_t *bscales, float bglobal) {
  uint8_t adata[MXFP_VEC_BYTES], bdata[MXFP_VEC_BYTES];
  mxfp_vec_store(adata, a);
  mxfp_vec_store(bdata, b);
  return mxfp_rt_dot((int32_t)afmt, adata, ascales, aglobal, 1, 0,
                     (int32_t)bfmt, bdata, bscales, bglobal, 1, 0,
                     mxfp_vec_elements(afmt));
}

#ifdef __cplusplus
}
#endif

#endif /* MXFP_MXFP_VEC_H */
