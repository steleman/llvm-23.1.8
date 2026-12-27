//===-- mxfp_kernel_test.c - Tests of the libmxfp kernels -----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Compares the kernels of this processor with the portable ones on their
// own outputs.  The public interface rounds a sum of block sums to float,
// which hides nearly every difference in the last bit of a block sum, so
// the order of additions that the kernels must share is checked here.
// This program is built from the library's sources to reach them.
//
//===----------------------------------------------------------------------===//

#include "mxfp/mxfp.h"
#include "mxfp_internal.h"

#include <stdio.h>
#include <string.h>

static uint64_t State = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void) {
  State = State * 6364136223846793005ull + 1442695040888963407ull;
  return (uint32_t)(State >> 32);
}

static int same(double X, double Y) {
  return memcmp(&X, &Y, sizeof(X)) == 0 || (X != X && Y != Y);
}

int main(void) {
  const mxfp_kernels *Ref = &mxfp_kernels_reference;
  const mxfp_kernels *Nat = mxfp_kernels_native();
  if (!Nat) {
    printf("kernel test: no vector kernels on this processor\n");
    return 0;
  }
  enum { Blocks = 37, N = Blocks * 32, Rounds = 2000 };
  static uint8_t CA[N], CB[N];
  static double DA[N], DB[N], WantD[Blocks], GotD[Blocks];
  static int32_t WantI[Blocks * 4], GotI[Blocks * 4];
  int Failures = 0, Sensitive = 0;

  for (int Round = 0; Round < Rounds; ++Round) {
    for (int I = 0; I < N; ++I) {
      CA[I] = (uint8_t)rnd();
      CB[I] = (uint8_t)rnd();
    }

    // E2M1: blocks of 8 and of 16 bytes.
    for (size_t Bytes = 8; Bytes <= 16; Bytes += 8) {
      size_t NB = N / Bytes - Round % 3; // also counts that leave a remainder
      Ref->fp4_block_sums(CA, CB, NB, Bytes, WantI);
      Nat->fp4_block_sums(CA, CB, NB, Bytes, GotI);
      Failures += memcmp(WantI, GotI, NB * sizeof(int32_t)) != 0;
    }

    // E4M3 on the encoded bytes.
    Ref->e4m3_block_sums(CA, CB, Blocks, WantD);
    Nat->e4m3_block_sums(CA, CB, Blocks, GotD);
    for (int B = 0; B < Blocks; ++B)
      Failures += !same(WantD[B], GotD[B]);

    // Decoded values: E5M2, whose sums depend on the order, including Inf
    // and NaN in every fourth round.
    for (int I = 0; I < N; ++I) {
      if (Round % 4) {
        if ((CA[I] & 0x7c) == 0x7c)
          CA[I] &= 0xbf;
        if ((CB[I] & 0x7c) == 0x7c)
          CB[I] &= 0xbf;
      }
      DA[I] = mxfp_decode_element(MXFP_ELEM_E5M2, CA[I]);
      DB[I] = mxfp_decode_element(MXFP_ELEM_E5M2, CB[I]);
    }
    Ref->f64_block_sums(DA, DB, Blocks, WantD);
    Nat->f64_block_sums(DA, DB, Blocks, GotD);
    for (int B = 0; B < Blocks; ++B) {
      Failures += !same(WantD[B], GotD[B]);
      // How often a plain left-to-right sum would have differed: shows that
      // this comparison can tell orders apart.
      double Seq = 0.0;
      for (int I = B * 32; I < (B + 1) * 32; ++I)
        Seq += DA[I] * DB[I];
      Sensitive += !same(Seq, WantD[B]);
    }
  }
  if (Sensitive < Rounds * Blocks / 100) {
    printf("kernel test: only %d sums depend on the order\n", Sensitive);
    ++Failures;
  }
  printf("kernel test (%s): %d failed; %d of %d sums depend on the order\n",
         Nat->name, Failures, Sensitive, Rounds * Blocks);
  return Failures != 0;
}
