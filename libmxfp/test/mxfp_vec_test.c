//===-- mxfp_vec_test.c - Tests for <mxfp/mxfp_vec.h> ---------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Checks that a row handled one register at a time gives what the library
// gives for the same pieces.  The size of mxfp_vec_t follows the flags that
// this file is compiled with; the build compiles it with the default ones,
// and it is meant to be compiled by hand with others (-mavx2, -mavx512bw,
// -msve-vector-bits=, -mrvv-vector-bits=).
//
//===----------------------------------------------------------------------===//

#include "mxfp/mxfp_vec.h"

#include <stdio.h>
#include <stdlib.h>

static int Failures;

#define CHECK(Cond, ...)                                                       \
  do {                                                                         \
    if (!(Cond) && ++Failures <= 10) {                                         \
      printf("FAIL %s:%d: %s: ", __FILE__, __LINE__, #Cond);                   \
      printf(__VA_ARGS__);                                                     \
      printf("\n");                                                            \
    }                                                                          \
  } while (0)

static uint64_t State = 0x853c49e6748fea9bull;
static float rnd(void) {
  State = State * 6364136223846793005ull + 1442695040888963407ull;
  return (float)((int32_t)(State >> 40) - (1 << 23)) / (float)(1 << 20);
}

static uint32_t bits_of(float F) {
  uint32_t U;
  memcpy(&U, &F, 4);
  return U;
}

// Functions that take and return the value, kept out of line so that the
// calls really pass it.
__attribute__((noinline)) static mxfp_vec_t pass_through(mxfp_vec_t Skipped,
                                                         mxfp_vec_t V) {
  (void)Skipped;
  return V;
}

__attribute__((noinline)) static float
dot_out_of_line(mxfp_format FA, mxfp_vec_t A, const uint8_t *AS, float AG,
                mxfp_format FB, mxfp_vec_t B, const uint8_t *BS, float BG) {
  return mxfp_vec_dot(FA, A, AS, AG, FB, B, BS, BG);
}

int main(void) {
  printf("mxfp_vec_t: %d bits, %s\n", MXFP_VEC_BITS,
         MXFP_VEC_IN_REGISTER ? "in a vector register"
                              : "not in a vector register");
  CHECK(sizeof(mxfp_vec_t) == MXFP_VEC_BYTES, "size %zu", sizeof(mxfp_vec_t));
  CHECK(mxfp_vec_elements(MXFP_FMT_NVFP4) == 2 * MXFP_VEC_BYTES, "nvfp4");
  CHECK(mxfp_vec_elements(MXFP_FMT_MXFP8_E4M3) == MXFP_VEC_BYTES, "mxfp8");
  CHECK(mxfp_vec_scales(MXFP_FMT_NVFP4) == MXFP_VEC_BYTES / 8, "nvfp4 scales");
  CHECK(mxfp_vec_scales(MXFP_FMT_MXFP8_E4M3) == (MXFP_VEC_BYTES + 31) / 32,
        "mxfp8 scales");
  CHECK(mxfp_vec_scales(MXFP_FMT_FP8_E4M3) == 0, "fp8 scales");
  CHECK(mxfp_vec_elements((mxfp_format)99) == 0, "unknown format");

  // Load, pass and store keep the bytes.
  uint8_t In[MXFP_VEC_BYTES], Out[MXFP_VEC_BYTES], Other[MXFP_VEC_BYTES];
  for (int I = 0; I < MXFP_VEC_BYTES; ++I) {
    In[I] = (uint8_t)(I * 7 + 3);
    Other[I] = 0xee;
  }
  mxfp_vec_store(Out, pass_through(mxfp_vec_load(Other), mxfp_vec_load(In)));
  CHECK(!memcmp(In, Out, MXFP_VEC_BYTES), "load, pass, store");

  // Rows of several registers, quantized as a whole; then each register's
  // worth against the library on the same piece.
  enum { Pieces = 5 };
  static const mxfp_format Pairs[][2] = {
      {MXFP_FMT_NVFP4, MXFP_FMT_NVFP4},
      {MXFP_FMT_MXFP4, MXFP_FMT_MXFP4},
      {MXFP_FMT_MXFP8_E4M3, MXFP_FMT_MXFP8_E5M2},
      {MXFP_FMT_FP8_E4M3, MXFP_FMT_FP8_E5M2},
      {MXFP_FMT_FP8_B128_E4M3, MXFP_FMT_FP8_B128_E4M3},
  };
  for (size_t P = 0; P < sizeof(Pairs) / sizeof(Pairs[0]); ++P) {
    mxfp_format FA = Pairs[P][0], FB = Pairs[P][1];
    const char *Name = mxfp_get_format_info(FA)->name;
    size_t PerReg = mxfp_vec_elements(FA), Cols = Pieces * PerReg;
    CHECK(PerReg == mxfp_vec_elements(FB), "%s: element counts", Name);
    size_t Block = mxfp_get_format_info(FA)->block_size;
    // A register must start on a block boundary for its scales to be a
    // plain part of the row's; skip the formats where one does not (a
    // 128-element block spans several registers).
    if (Block && PerReg % Block != 0) {
      printf("  %s: a block is larger than a register, not tested\n", Name);
      continue;
    }
    float *A = malloc(Cols * sizeof(float)), *B = malloc(Cols * sizeof(float));
    float *Want = malloc(PerReg * sizeof(float));
    float *Got = malloc(PerReg * sizeof(float));
    uint8_t *AD = malloc(Cols), *BD = malloc(Cols);
    uint8_t *AS = malloc(Cols), *BS = malloc(Cols);
    for (size_t I = 0; I < Cols; ++I) {
      A[I] = rnd();
      B[I] = rnd() * 30.0f;
    }
    float AG = 1, BG = 1;
    mxfp_quantize_f32(FA, A, 1, Cols, AD, AS, &AG, NULL);
    mxfp_quantize_f32(FB, B, 1, Cols, BD, BS, &BG, NULL);
    size_t RegScales = mxfp_vec_scales(FA);

    for (size_t Piece = 0; Piece < Pieces; ++Piece) {
      const uint8_t *APiece = AD + Piece * MXFP_VEC_BYTES;
      const uint8_t *BPiece = BD + Piece * MXFP_VEC_BYTES;
      const uint8_t *AScales = AS + Piece * RegScales;
      const uint8_t *BScales = BS + Piece * RegScales;
      mxfp_vec_t VA = mxfp_vec_load(APiece), VB = mxfp_vec_load(BPiece);

      mxfp_tensor TA = {FA, APiece, AScales, AG, 1, PerReg};
      mxfp_tensor TB = {FB, BPiece, BScales, BG, 1, PerReg};
      float WantDot = 0;
      CHECK(mxfp_dot(&TA, 0, &TB, 0, &WantDot) == MXFP_OK, "%s: dot", Name);
      float GotDot = dot_out_of_line(FA, VA, AScales, AG, FB, VB, BScales, BG);
      CHECK(bits_of(GotDot) == bits_of(WantDot),
            "%s piece %zu: dot %a, want %a", Name, Piece, GotDot, WantDot);

      mxfp_dequantize_f32(FA, APiece, AScales, AG, 1, PerReg, Want);
      mxfp_vec_dequantize_f32(FA, VA, AScales, AG, Got);
      CHECK(!memcmp(Want, Got, PerReg * sizeof(float)), "%s piece %zu: decode",
            Name, Piece);
      // The decoded piece is the piece of the decoded row.
      for (size_t I = 0; I < PerReg; ++I) {
        float X = A[Piece * PerReg + I];
        float Err = Got[I] - X;
        CHECK(Err * Err <= 4.0f * 4.0f, "%s: element off: %g vs %g", Name,
              Got[I], X);
      }
    }
    free(A);
    free(B);
    free(Want);
    free(Got);
    free(AD);
    free(BD);
    free(AS);
    free(BS);
  }
  printf("vec test: %d failed\n", Failures);
  return Failures != 0;
}
