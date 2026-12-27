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

static int samef(float X, float Y) {
  return memcmp(&X, &Y, sizeof(X)) == 0 || (X != X && Y != Y);
}

// The conversion kernels against the portable ones.  Returns the number of
// differences.
static int test_conversions(const mxfp_kernels *Ref, const mxfp_kernels *Nat) {
  enum { N = 67 }; // several vectors and a remainder
  static const uint32_t Special[] = {
      0x00000000, 0x80000000, 0x7f800000, 0xff800000, 0x7fc00000, 0xffc00000,
      0x7f800001, 0x00000001, 0x007fffff, 0x00800000, 0x7f7fffff, 0x3f800000,
      0x3f400000, 0x3fa00000, 0x3fe00000, 0x40c00000, 0x40c00001, 0x43e00000,
      0x43e80000, 0x47600000, 0x3b800000, 0x3b000000, 0x37800000, 0x37000000};
  static const float Scales[] = {1.0f,       0.5f,   3.0f,          0x1p-20f,
                                 0x1p20f,    1e-38f, 3.4028235e38f, 0.0f,
                                 0.3333333f, 448.0f, 0x1p-9f,       0x1p-16f};
  float X[N], WantF[N], GotF[N];
  uint8_t RB[N], Want[N], Got[N], Codes[N];
  int Failures = 0;

  for (int Round = 0; Round < 30000; ++Round) {
    // Any bit pattern; then values near the range of the formats, where the
    // rounding and the subnormal boundaries are; and special values.
    for (int I = 0; I < N; ++I) {
      uint32_t U = rnd();
      if (Round % 3 == 1)
        U = (U & 0x807fffffu) | ((100 + (rnd() >> 8) % 50) << 23);
      if (Round % 3 == 2 && I % 5 == 0)
        U = Special[rnd() % (sizeof(Special) / sizeof(Special[0]))];
      memcpy(&X[I], &U, 4);
      RB[I] = (uint8_t)rnd();
      Codes[I] = (uint8_t)rnd();
    }
    // One run of any length, or several blocks with a scale each.
    size_t Block = Round % 7 ? (size_t)(N - Round % 11) : (size_t)(Round % 9);
    size_t NB = 1;
    if (Round % 4 == 3) {
      Block = Round % 8 == 3 ? 16 : 5 + Round % 13;
      NB = (N - 3) / Block;
    }
    size_t Len = NB * Block;
    float BS[N];
    for (size_t B = 0; B < NB; ++B)
      BS[B] = Round % 2 ? Scales[(Round / 2 + B) % 12] : 1.0f;

    float WantM[N], GotM[N];
    Ref->amax_f32(X, NB, Block, WantM);
    Nat->amax_f32(X, NB, Block, GotM);
    for (size_t B = 0; B < NB; ++B)
      Failures += !samef(WantM[B], GotM[B]);
    for (int E = 0; E < 3; ++E) {
      for (int Stochastic = 0; Stochastic < 2; ++Stochastic) {
        memset(Want, 0xa5, N);
        memset(Got, 0xa5, N); // also catches writes past Len
        Ref->encode_f32((mxfp_element)E, X, NB, Block, BS,
                        Stochastic ? RB : NULL, Want);
        Nat->encode_f32((mxfp_element)E, X, NB, Block, BS,
                        Stochastic ? RB : NULL, Got);
        if (memcmp(Want, Got, N) != 0 && ++Failures <= 5)
          for (size_t I = 0; I < N; ++I)
            if (Want[I] != Got[I]) {
              printf("encode: element %d, x %a, scale %a, %s: 0x%x, want "
                     "0x%x\n",
                     E, X[I], BS[I / (Block ? Block : 1)],
                     Stochastic ? "stochastic" : "nearest", Got[I], Want[I]);
              break;
            }
      }
      Ref->decode_f32((mxfp_element)E, Codes, NB, Block, BS, WantF);
      Nat->decode_f32((mxfp_element)E, Codes, NB, Block, BS, GotF);
      for (size_t I = 0; I < Len; ++I)
        if (!samef(WantF[I], GotF[I]) && ++Failures <= 5)
          printf("decode: element %d, code 0x%x, scale %a: %a, want %a\n", E,
                 Codes[I], BS[I / Block], GotF[I], WantF[I]);
    }
  }
  return Failures;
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
  int Failures = test_conversions(Ref, Nat), Sensitive = 0;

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
