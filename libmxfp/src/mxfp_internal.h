//===-- mxfp_internal.h - Kernel interface of libmxfp ---------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A kernel set computes the sum of the element products of whole blocks.
// The sums are either exact or have a defined order (see below), and the
// conversions are defined bit for bit, so every kernel set returns the same
// values as the portable one, and the results of the library do not depend
// on which set runs.  All of this assumes the default floating-point
// environment: rounding to nearest.
//
//===----------------------------------------------------------------------===//

#ifndef MXFP_INTERNAL_H
#define MXFP_INTERNAL_H

#include "mxfp/mxfp.h"

#include <stddef.h>
#include <stdint.h>

// An element encoding: one sign bit above ExpBits exponent bits above
// MantBits mantissa bits.
typedef struct mxfp_elem_desc {
  int ExpBits;
  int MantBits;
  int Bias;
  uint8_t MaxCode;     // largest finite magnitude
  uint8_t NaNCode;     // the NaN that encoding produces; 0 if there is none
  uint16_t SpecialMin; // magnitudes from here up are Inf or NaN
  uint8_t InfCode;     // among those, magnitudes above this one are NaN
} mxfp_elem_desc;

extern const mxfp_elem_desc mxfp_elem_descs[3]; // indexed by mxfp_element

typedef struct mxfp_kernels {
  const char *name;

  // The conversions work on NBlocks runs of Block elements each, so that a
  // row is handled by one call.  Block can be any size.

  // Out[b] = the largest magnitude in run b, ignoring NaNs; 0 if there is
  // none.
  void (*amax_f32)(const float *X, size_t NBlocks, size_t Block, float *Out);

  // Encodes X[i] * Scales[b] for the elements of each run b, one code per
  // byte, as mxfp_encode_element does: to nearest even if RBits is NULL,
  // and otherwise stochastically with RBits[i] as the random bits of
  // element i.
  void (*encode_f32)(mxfp_element E, const float *X, size_t NBlocks,
                     size_t Block, const float *Scales, const uint8_t *RBits,
                     uint8_t *Codes);

  // Out[i] = value of Codes[i] times Scales[b].  The bits of a code above
  // its sign bit are ignored.
  void (*decode_f32)(mxfp_element E, const uint8_t *Codes, size_t NBlocks,
                     size_t Block, const float *Scales, float *Out);

  // E2M1 x E2M1.  A and B hold NBlocks blocks of BlockBytes bytes (8 or
  // 16), two elements per byte.  Out[i] is four times the sum of products
  // of block i: E2M1 values are multiples of one half, so this is an
  // integer, of magnitude at most 32 * 144.
  void (*fp4_block_sums)(const uint8_t *A, const uint8_t *B, size_t NBlocks,
                         size_t BlockBytes, int32_t *Out);

  // E4M3 x E4M3.  A and B hold NBlocks blocks of 32 elements.  Out[i] is
  // the sum of products of block i.  Every product is a multiple of 2^-18
  // below 2^18 and there are 32 of them, so the sum is exact in a double
  // whatever the order of the additions.  A NaN element gives a NaN.
  void (*e4m3_block_sums)(const uint8_t *A, const uint8_t *B, size_t NBlocks,
                          double *Out);

  // Rows of 8-bit elements that were decoded to doubles beforehand, which
  // is what a matrix product uses: each row takes part in many products,
  // and decoding costs more than multiplying.  A and B hold NBlocks blocks
  // of 32 values, and Out[i] is the sum of products of block i.
  //
  // With E5M2 elements that sum is not exact, so its order is part of the
  // definition and every kernel follows it: eight partial sums, element k
  // going to partial sum k mod 8 in increasing k, combined by
  // mxfp_combine8().  Each product is exact, so a fused multiply-add gives
  // the same result as a multiplication followed by an addition.
  void (*f64_block_sums)(const double *A, const double *B, size_t NBlocks,
                         double *Out);

  // E2M1 x E2M1 for several rows of each operand at once, for hardware that
  // multiplies matrices (AMX tiles, the SME ZA array); NULL in the other
  // sets.  A and B hold ARows and BRows rows of Block (16 or 32) values,
  // which are E2M1 values times two as signed bytes, the rows AStride and
  // BStride bytes apart.  Out[i * BRows + j] is the dot product of row i of
  // A and row j of B: four times the block sum, as for fp4_block_sums.
  // Neither ARows nor BRows exceeds what fp4_tile_rows() returns, which is
  // at most 16.
  size_t (*fp4_tile_rows)(void);
  void (*fp4_tile_sums)(const int8_t *A, size_t AStride, size_t ARows,
                        const int8_t *B, size_t BStride, size_t BRows,
                        size_t Block, int32_t *Out);
} mxfp_kernels;

extern const mxfp_kernels mxfp_kernels_reference;

// The kernel set for this processor, or NULL if it has none that this
// build supports.  Defined once, by the file for the target architecture.
const mxfp_kernels *mxfp_kernels_native(void);

// Further sets that this processor can run but that are only used on
// request (mxfp_select_kernel): the ones for which no measurement shows
// that they are faster, or that could not be run where they were written.
// Index 0, 1, ... until NULL.  Defined next to mxfp_kernels_native().
const mxfp_kernels *mxfp_kernels_optional(size_t Index);

// The combination of the eight partial sums of a block.
static inline double mxfp_combine8(const double L[8]) {
  return ((L[0] + L[4]) + (L[2] + L[6])) + ((L[1] + L[5]) + (L[3] + L[7]));
}

// E2M1 values times two, indexed by code.
extern const int8_t mxfp_e2m1_x2[16];

#endif // MXFP_INTERNAL_H
