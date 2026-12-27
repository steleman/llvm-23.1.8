//===-- mxfp_internal.h - Kernel interface of libmxfp ---------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A kernel set computes the sum of the element products of whole blocks.
// Both sums are exact (see below), so every kernel set returns the same
// values as the portable one, and the results of the library do not depend
// on which set runs.
//
//===----------------------------------------------------------------------===//

#ifndef MXFP_INTERNAL_H
#define MXFP_INTERNAL_H

#include <stddef.h>
#include <stdint.h>

typedef struct mxfp_kernels {
  const char *name;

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

  // Rows that were decoded to doubles beforehand, which is what a matrix
  // product uses: each row takes part in many products, and decoding costs
  // more than multiplying.  A and B hold NBlocks blocks of 32 values, and
  // Out[i] is the sum of products of block i.  Only used where that sum is
  // exact (E4M3 x E4M3, see above), so the order of the additions and the
  // use of fused multiply-add do not matter.
  void (*f64_block_sums)(const double *A, const double *B, size_t NBlocks,
                         double *Out);
} mxfp_kernels;

extern const mxfp_kernels mxfp_kernels_reference;

// The kernel set for this processor, or NULL if it has none that this
// build supports.  Defined once, by the file for the target architecture.
const mxfp_kernels *mxfp_kernels_native(void);

// E2M1 values times two, indexed by code.
extern const int8_t mxfp_e2m1_x2[16];

#endif // MXFP_INTERNAL_H
