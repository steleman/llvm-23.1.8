//===-- mxfp_test.c - Tests for libmxfp -----------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A self-checking program: prints one line per failed check and exits with a
// nonzero status if there was any.
//
//===----------------------------------------------------------------------===//

#include "mxfp/mxfp.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int Failures;
static int Checks;

#define CHECK(Cond, ...)                                                       \
  do {                                                                         \
    ++Checks;                                                                  \
    if (!(Cond)) {                                                             \
      if (++Failures <= 15) {                                                  \
        printf("FAIL %s:%d: %s: ", __FILE__, __LINE__, #Cond);                 \
        printf(__VA_ARGS__);                                                   \
        printf("\n");                                                          \
      }                                                                        \
    }                                                                          \
  } while (0)

static uint64_t RngState = 0x243f6a8885a308d3ull;
static uint32_t rnd(void) {
  RngState = RngState * 6364136223846793005ull + 1442695040888963407ull;
  return (uint32_t)(RngState >> 32);
}
// Roughly normal, then scaled: the shape of real weights and activations.
static float rnd_normal(void) {
  double S = 0;
  for (int I = 0; I < 12; ++I)
    S += rnd() / 4294967296.0;
  return (float)(S - 6.0);
}

static uint32_t bits_of(float F) {
  uint32_t U;
  memcpy(&U, &F, 4);
  return U;
}
static float float_of(uint32_t U) {
  float F;
  memcpy(&F, &U, 4);
  return F;
}

//===----------------------------------------------------------------------===//
// Element encodings, against a table built independently with ldexp
//===----------------------------------------------------------------------===//

typedef struct Desc {
  mxfp_element Elem;
  const char *Name;
  int ExpBits, MantBits, Bias;
  int MaxCode; // largest finite magnitude code
} Desc;

static const Desc Descs[] = {
    {MXFP_ELEM_E2M1, "e2m1", 2, 1, 1, 0x7},
    {MXFP_ELEM_E4M3, "e4m3", 4, 3, 7, 0x7e},
    {MXFP_ELEM_E5M2, "e5m2", 5, 2, 15, 0x7b},
};

static double code_value(const Desc *D, int Mag) {
  int E = Mag >> D->MantBits, M = Mag & ((1 << D->MantBits) - 1);
  if (E == 0)
    return ldexp(M, 1 - D->Bias - D->MantBits);
  return ldexp(M + (1 << D->MantBits), E - D->Bias - D->MantBits);
}

// Nearest finite code to |X|, ties to the even code, by exhaustive search.
static int nearest_code(const Desc *D, double X) {
  if (X >= code_value(D, D->MaxCode))
    return D->MaxCode; // saturates
  int Best = 0;
  double BestErr = fabs(X - code_value(D, 0));
  for (int C = 1; C <= D->MaxCode; ++C) {
    double Err = fabs(X - code_value(D, C));
    if (Err < BestErr || (Err == BestErr && !(C & 1))) {
      Best = C;
      BestErr = Err;
    }
  }
  return Best;
}

static void check_encode(const Desc *D, float X) {
  int SignBit = 1 << (D->ExpBits + D->MantBits);
  int Want = nearest_code(D, fabs((double)X)) | (signbit(X) ? SignBit : 0);
  int Got = mxfp_encode_element(D->Elem, X, MXFP_ROUND_NEAREST_EVEN, 0);
  CHECK(Got == Want, "%s: encode(%a) = 0x%x, want 0x%x", D->Name, X, Got, Want);
}

static void test_elements(void) {
  for (size_t DI = 0; DI < sizeof(Descs) / sizeof(Descs[0]); ++DI) {
    const Desc *D = &Descs[DI];
    int SignBit = 1 << (D->ExpBits + D->MantBits);

    // Decoding, and encoding of every representable value and its
    // neighbours in float (which straddle each rounding boundary).
    for (int C = 0; C <= D->MaxCode; ++C) {
      float V = (float)code_value(D, C);
      CHECK(mxfp_decode_element(D->Elem, (uint8_t)C) == V, "%s: decode(0x%x)",
            D->Name, C);
      CHECK(mxfp_decode_element(D->Elem, (uint8_t)(C | SignBit)) == -V,
            "%s: decode(-0x%x)", D->Name, C);
      check_encode(D, V);
      check_encode(D, -V);
      if (C < D->MaxCode) {
        float Mid = (float)((code_value(D, C) + code_value(D, C + 1)) / 2);
        check_encode(D, Mid);
        check_encode(D, -Mid);
        check_encode(D, nextafterf(Mid, 0));
        check_encode(D, nextafterf(Mid, INFINITY));
      }
    }
    // Random bit patterns over the whole float range.
    for (int I = 0; I < 200000; ++I) {
      float X = float_of(rnd());
      if (!isnan(X))
        check_encode(D, X);
    }
    // Saturation and special values.
    float Max = (float)code_value(D, D->MaxCode);
    CHECK(mxfp_encode_element(D->Elem, INFINITY, 0, 0) == D->MaxCode, "%s inf",
          D->Name);
    CHECK(mxfp_encode_element(D->Elem, -INFINITY, 0, 0) ==
              (D->MaxCode | SignBit),
          "%s -inf", D->Name);
    CHECK(mxfp_encode_element(D->Elem, Max * 4, 0, 0) == D->MaxCode, "%s big",
          D->Name);
    CHECK(mxfp_encode_element(D->Elem, -0.0f, 0, 0) == SignBit, "%s -0",
          D->Name);
    CHECK(mxfp_encode_element(D->Elem, 1e-30f, 0, 0) == 0, "%s tiny", D->Name);
  }

  // The eight E2M1 magnitudes, as the format defines them.
  static const float E2M1[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
  for (int C = 0; C < 8; ++C)
    CHECK(mxfp_decode_element(MXFP_ELEM_E2M1, (uint8_t)C) == E2M1[C],
          "e2m1 value %d", C);

  // NaN: +6 in E2M1 (no NaN there), a NaN in the 8-bit formats.
  CHECK(mxfp_encode_element(MXFP_ELEM_E2M1, NAN, 0, 0) == 0x7, "e2m1 nan");
  CHECK(mxfp_encode_element(MXFP_ELEM_E4M3, NAN, 0, 0) == 0x7f, "e4m3 nan");
  CHECK(isnan(mxfp_decode_element(MXFP_ELEM_E4M3, 0x7f)), "e4m3 nan decode");
  CHECK(isnan(mxfp_decode_element(
            MXFP_ELEM_E5M2, mxfp_encode_element(MXFP_ELEM_E5M2, NAN, 0, 0))),
        "e5m2 nan");
  CHECK(mxfp_decode_element(MXFP_ELEM_E5M2, 0x7c) == INFINITY, "e5m2 inf");
  CHECK(mxfp_decode_element(MXFP_ELEM_E4M3, 0x7e) == 448.0f, "e4m3 max");
  CHECK(mxfp_decode_element(MXFP_ELEM_E5M2, 0x7b) == 57344.0f, "e5m2 max");
}

static void test_stochastic(void) {
  // 1.125 lies a quarter of the way from 1 (code 2) to 1.5 (code 3).
  int Up = 0;
  for (int R = 0; R < 256; ++R) {
    int C = mxfp_encode_element(MXFP_ELEM_E2M1, 1.125f, MXFP_ROUND_STOCHASTIC,
                                (uint8_t)R);
    CHECK(C == 2 || C == 3, "stochastic result 0x%x", C);
    Up += C == 3;
  }
  CHECK(Up == 64, "1.125 rounded up %d times of 256", Up);
  // Representable values never move, and nothing leaves the range.
  for (int R = 0; R < 256; ++R) {
    CHECK(mxfp_encode_element(MXFP_ELEM_E2M1, 3.0f, MXFP_ROUND_STOCHASTIC,
                              (uint8_t)R) == 5,
          "exact value moved");
    CHECK(mxfp_encode_element(MXFP_ELEM_E2M1, 5.9f, MXFP_ROUND_STOCHASTIC,
                              (uint8_t)R) <= 7,
          "left the range");
  }

  // Over a tensor the mean error tends to zero, unlike round-to-nearest of
  // a constant that sits off the grid.
  enum { N = 16 * 4096 };
  static float Src[N], Out[N];
  static uint8_t Data[N / 2], Scales[N / 16];
  for (int I = 0; I < N; ++I)
    Src[I] = (I % 16 == 0) ? 6.0f : 1.2f;
  float Global;
  mxfp_quantize_options Opt = {MXFP_ROUND_STOCHASTIC, 42, 0};
  CHECK(mxfp_quantize_f32(MXFP_FMT_NVFP4, Src, 1, N, Data, Scales, &Global,
                          &Opt) == MXFP_OK,
        "quantize");
  mxfp_dequantize_f32(MXFP_FMT_NVFP4, Data, Scales, Global, 1, N, Out);
  double Mean = 0;
  for (int I = 0; I < N; ++I)
    if (I % 16)
      Mean += Out[I];
  Mean /= N / 16 * 15;
  CHECK(fabs(Mean - 1.2) < 0.01, "stochastic mean %f, want 1.2", Mean);
}

//===----------------------------------------------------------------------===//
// Scales and bfloat16
//===----------------------------------------------------------------------===//

static void test_e8m0(void) {
  CHECK(mxfp_e8m0_from_f32(1.0f) == 127, "1");
  CHECK(mxfp_e8m0_from_f32(1.0000001f) == 128, "just above 1");
  CHECK(mxfp_e8m0_from_f32(0.99999994f) == 127, "just below 1");
  CHECK(mxfp_e8m0_from_f32(2.0f) == 128, "2");
  CHECK(mxfp_e8m0_from_f32(0.0f) == 0, "0");
  CHECK(mxfp_e8m0_from_f32(INFINITY) == 254, "inf");
  CHECK(mxfp_e8m0_from_f32(3e38f) == 254, "huge");
  CHECK(mxfp_e8m0_from_f32(NAN) == 255, "nan");
  CHECK(mxfp_e8m0_from_f32(1e-45f) == 0, "smallest subnormal");
  CHECK(mxfp_e8m0_from_f32(ldexpf(1.0f, -127)) == 0, "2^-127");
  CHECK(mxfp_e8m0_from_f32(ldexpf(1.5f, -127)) == 1, "1.5 * 2^-127");
  for (int C = 0; C < 255; ++C) {
    float V = mxfp_e8m0_to_f32((uint8_t)C);
    CHECK(V == ldexpf(1.0f, C - 127), "e8m0 decode %d", C);
    CHECK(mxfp_e8m0_from_f32(V) == C, "e8m0 round trip %d", C);
  }
  CHECK(isnan(mxfp_e8m0_to_f32(255)), "e8m0 nan");
}

static void test_bf16(void) {
  CHECK(mxfp_bf16_from_f32(1.0f) == 0x3f80, "1");
  CHECK(mxfp_bf16_from_f32(-2.0f) == 0xc000, "-2");
  CHECK(mxfp_bf16_from_f32(INFINITY) == 0x7f80, "inf");
  CHECK(mxfp_bf16_from_f32(3.4e38f) == 0x7f80, "overflow rounds to inf");
  CHECK((mxfp_bf16_from_f32(NAN) & 0x7fff) > 0x7f80, "nan");
  // Ties to even: 1 + 2^-8 is halfway between 1 and 1 + 2^-7.
  CHECK(mxfp_bf16_from_f32(1.0f + ldexpf(1.0f, -8)) == 0x3f80, "tie down");
  CHECK(mxfp_bf16_from_f32(1.0f + 3 * ldexpf(1.0f, -8)) == 0x3f82, "tie up");
  for (uint32_t X = 0; X < 0x10000; ++X) {
    float F = mxfp_bf16_to_f32((uint16_t)X);
    if (!isnan(F))
      CHECK(mxfp_bf16_from_f32(F) == X, "bf16 round trip 0x%x", X);
  }
  // Against the nearest of the two neighbouring bfloat16 values.
  for (int I = 0; I < 200000; ++I) {
    float X = float_of(rnd());
    if (isnan(X) || isinf(X))
      continue;
    uint32_t Lo = bits_of(X) & 0xffff0000u, Hi = Lo + 0x10000u;
    double DL = fabs((double)X - float_of(Lo));
    double DH = (Hi & 0x7fffffffu) >= 0x7f800000u
                    ? fabs(ldexp(1.0, 128) - fabs((double)X))
                    : fabs((double)X - float_of(Hi));
    uint32_t Want = DL < DH ? Lo : DH < DL ? Hi : (Lo & 0x10000u) ? Hi : Lo;
    CHECK(mxfp_bf16_from_f32(X) == (uint16_t)(Want >> 16), "bf16(%a)", X);
  }
}

//===----------------------------------------------------------------------===//
// Layout
//===----------------------------------------------------------------------===//

static void test_layout(void) {
  CHECK(mxfp_data_bytes(MXFP_FMT_NVFP4, 16) == 8, "nvfp4 bytes");
  CHECK(mxfp_data_bytes(MXFP_FMT_NVFP4, 17) == 9, "nvfp4 bytes, odd");
  CHECK(mxfp_data_bytes(MXFP_FMT_MXFP8_E4M3, 33) == 33, "mxfp8 bytes");
  CHECK(mxfp_scale_count(MXFP_FMT_NVFP4, 32) == 2, "nvfp4 scales");
  CHECK(mxfp_scale_count(MXFP_FMT_NVFP4, 33) == 3, "nvfp4 scales, tail");
  CHECK(mxfp_scale_count(MXFP_FMT_MXFP4, 64) == 2, "mxfp4 scales");
  CHECK(mxfp_scale_count(MXFP_FMT_FP8_E4M3, 64) == 0, "fp8 scales");
  CHECK(mxfp_get_format_info((mxfp_format)99) == NULL, "unknown format");
  CHECK(mxfp_data_bytes((mxfp_format)99, 8) == 0, "unknown format bytes");

  // MXFP4 with a block maximum of 6: the scale is 1, so the element codes
  // are the E2M1 codes of the inputs.  Element 2i is in the low nibble.
  float Src[32] = {6, -0.5f, 1, 1.5f, -2, 3, 4, 0};
  uint8_t Data[16], Scale[1];
  CHECK(mxfp_quantize_f32(MXFP_FMT_MXFP4, Src, 1, 32, Data, Scale, NULL,
                          NULL) == MXFP_OK,
        "quantize");
  CHECK(Scale[0] == 127, "scale %d", Scale[0]);
  CHECK(Data[0] == 0x97, "byte 0 = 0x%02x", Data[0]); // 6 low, -0.5 high
  CHECK(Data[1] == 0x32, "byte 1 = 0x%02x", Data[1]); // 1 low, 1.5 high
  CHECK(Data[2] == 0x5c, "byte 2 = 0x%02x", Data[2]); // -2 low, 3 high
  CHECK(Data[3] == 0x06, "byte 3 = 0x%02x", Data[3]); // 4 low, 0 high

  // An odd row leaves the last high nibble zero, and rows start on bytes.
  float Odd[6] = {6, 6, 6, 3, 3, 3};
  uint8_t OddData[4] = {0xff, 0xff, 0xff, 0xff}, OddScales[2];
  mxfp_quantize_f32(MXFP_FMT_MXFP4, Odd, 2, 3, OddData, OddScales, NULL, NULL);
  CHECK(OddData[0] == 0x77 && OddData[1] == 0x07, "row 0: %02x %02x",
        OddData[0], OddData[1]);
  CHECK(OddData[2] == 0x77 && OddData[3] == 0x07, "row 1: %02x %02x",
        OddData[2], OddData[3]);
  CHECK(OddScales[0] == 127 && OddScales[1] == 126, "row scales %d %d",
        OddScales[0], OddScales[1]);

  // Errors.
  CHECK(mxfp_quantize_f32((mxfp_format)99, Src, 1, 32, Data, Scale, NULL,
                          NULL) == MXFP_ERR_FORMAT,
        "bad format");
  CHECK(mxfp_quantize_f32(MXFP_FMT_MXFP4, Src, 1, 32, Data, NULL, NULL, NULL) ==
            MXFP_ERR_ARGUMENT,
        "missing scales");
  CHECK(mxfp_quantize_f32(MXFP_FMT_NVFP4, Src, 1, 32, Data, Scale, NULL,
                          NULL) == MXFP_ERR_ARGUMENT,
        "missing global");
}

//===----------------------------------------------------------------------===//
// Quantization recipes
//===----------------------------------------------------------------------===//

// The NVFP4 procedure of the paper's appendix B, written out separately.
static void test_nvfp4_recipe(void) {
  enum { Rows = 3, Cols = 48 };
  float Src[Rows * Cols], Out[Rows * Cols];
  for (int I = 0; I < Rows * Cols; ++I)
    Src[I] = rnd_normal() * (I < Cols ? 100.0f : 0.01f);
  uint8_t Data[Rows * Cols / 2], Scales[Rows * Cols / 16];
  float Global;
  CHECK(mxfp_quantize_f32(MXFP_FMT_NVFP4, Src, Rows, Cols, Data, Scales,
                          &Global, NULL) == MXFP_OK,
        "quantize");

  float AMax = 0;
  for (int I = 0; I < Rows * Cols; ++I)
    AMax = fmaxf(AMax, fabsf(Src[I]));
  float SEnc = 6.0f * 448.0f / AMax; // (1)
  float SDec = (float)(1.0 / SEnc);
  CHECK(Global == SDec, "global %a, want %a", Global, SDec);

  int Largest = 0;
  for (int B = 0; B < Rows * Cols / 16; ++B) {
    float BMax = 0;
    for (int K = 0; K < 16; ++K)
      BMax = fmaxf(BMax, fabsf(Src[B * 16 + K]));
    // (2), (3): the decode scale, in units of the global one, as E4M3.
    uint8_t S = mxfp_encode_element(MXFP_ELEM_E4M3, BMax * (SEnc * (1.0f / 6)),
                                    MXFP_ROUND_NEAREST_EVEN, 0);
    CHECK(Scales[B] == S, "block %d scale 0x%x, want 0x%x", B, Scales[B], S);
    if (S > Largest)
      Largest = S;
    float BEnc = 1.0f / (mxfp_decode_element(MXFP_ELEM_E4M3, S) * SDec);
    for (int K = 0; K < 16; ++K) {
      int I = B * 16 + K;
      int Want =
          mxfp_encode_element(MXFP_ELEM_E2M1, Src[I] * BEnc, 0, 0); // (4)
      int Got = (Data[I / 2] >> (I % 2 * 4)) & 0xf;
      CHECK(Got == Want, "element %d: 0x%x, want 0x%x", I, Got, Want);
    }
  }
  // The block holding the tensor maximum gets the largest E4M3 scale.
  CHECK(Largest == 0x7e, "largest block scale 0x%x", Largest);

  // Reconstruction error is bounded by the E2M1 step at each block's scale:
  // at most 1 (between 4 and 6) times the block scale, plus the scale's own
  // rounding.
  mxfp_dequantize_f32(MXFP_FMT_NVFP4, Data, Scales, Global, Rows, Cols, Out);
  for (int I = 0; I < Rows * Cols; ++I) {
    float Step = mxfp_decode_element(MXFP_ELEM_E4M3, Scales[I / 16]) * Global;
    CHECK(fabsf(Out[I] - Src[I]) <= 1.1f * Step, "element %d: %g vs %g", I,
          Out[I], Src[I]);
  }
}

static void test_zero_and_special(void) {
  // All formats: an all-zero tensor quantizes to zeros and decodes to zeros.
  for (int F = 0; F < MXFP_FORMAT_COUNT; ++F) {
    float Src[64] = {0}, Out[64];
    uint8_t Data[64], Scales[8];
    float Global = -1;
    CHECK(mxfp_quantize_f32((mxfp_format)F, Src, 2, 32, Data, Scales, &Global,
                            NULL) == MXFP_OK,
          "format %d", F);
    mxfp_dequantize_f32((mxfp_format)F, Data, Scales, Global, 2, 32, Out);
    for (int I = 0; I < 64; ++I)
      CHECK(Out[I] == 0.0f, "format %d element %d = %g", F, I, Out[I]);
    if (mxfp_get_format_info((mxfp_format)F)->has_global_scale)
      CHECK(Global == 1.0f, "format %d global %g", F, Global);
  }
  // Empty tensors are accepted.
  uint8_t D[1], S[1];
  float G;
  CHECK(mxfp_quantize_f32(MXFP_FMT_NVFP4, NULL, 0, 0, D, S, &G, NULL) ==
            MXFP_OK,
        "empty");
}

// For every format: decode(quantize(x)) is close to x, the block maximum
// never saturates, and bfloat16 input gives the same bytes as its float
// equivalent.
static void test_round_trip(void) {
  enum { Rows = 5, Cols = 77, N = Rows * Cols };
  static float Src[N], Out[N];
  static uint16_t SrcBF[N], OutBF[N];
  static uint8_t Data[N], Data2[N], Scales[N], Scales2[N];
  for (int F = 0; F < MXFP_FORMAT_COUNT; ++F) {
    const mxfp_format_info *I = mxfp_get_format_info((mxfp_format)F);
    for (int K = 0; K < N; ++K) {
      SrcBF[K] = mxfp_bf16_from_f32(rnd_normal() * 3.0f);
      Src[K] = mxfp_bf16_to_f32(SrcBF[K]);
    }
    float Global = 0, Global2 = 0;
    CHECK(mxfp_quantize_f32((mxfp_format)F, Src, Rows, Cols, Data, Scales,
                            &Global, NULL) == MXFP_OK,
          "%s", I->name);
    CHECK(mxfp_quantize_bf16((mxfp_format)F, SrcBF, Rows, Cols, Data2, Scales2,
                             &Global2, NULL) == MXFP_OK,
          "%s bf16", I->name);
    size_t Bytes = Rows * mxfp_data_bytes((mxfp_format)F, Cols);
    size_t NScales = Rows * mxfp_scale_count((mxfp_format)F, Cols);
    CHECK(memcmp(Data, Data2, Bytes) == 0, "%s: bf16 data differs", I->name);
    CHECK(memcmp(Scales, Scales2, NScales) == 0, "%s: bf16 scales differ",
          I->name);
    CHECK(Global == Global2, "%s: bf16 global differs", I->name);

    CHECK(mxfp_dequantize_f32((mxfp_format)F, Data, Scales, Global, Rows, Cols,
                              Out) == MXFP_OK,
          "%s dequantize", I->name);
    mxfp_dequantize_bf16((mxfp_format)F, Data, Scales, Global, Rows, Cols,
                         OutBF);
    // Relative to the largest magnitude of the block (or tensor): half the
    // largest step of the element format, with a factor of two for
    // power-of-two scales, which may leave the top binade unused, and 7%
    // for the rounding of an E4M3 scale.  A value just below the maximum
    // may round up past it by the same amount.
    double Tol = I->element_bits == 4           ? 1.07 / 6
                 : I->element == MXFP_ELEM_E5M2 ? 0.125
                                                : 0.0625;
    double Over = I->element_bits == 4 ? 1.21 : 1.0 + Tol; // 5.01 -> 6
    if (I->scale == MXFP_SCALE_E8M0)
      Tol *= 2;
    size_t Block = I->block_size ? I->block_size : (size_t)N;
    for (int R = 0; R < Rows; ++R)
      for (int C = 0; C < Cols; ++C) {
        int K = R * Cols + C;
        float AMax = 0;
        if (I->block_size) {
          size_t B0 = C / Block * Block;
          for (size_t J = B0; J < B0 + Block && J < Cols; ++J)
            AMax = fmaxf(AMax, fabsf(Src[R * Cols + J]));
        } else {
          for (int J = 0; J < N; ++J)
            AMax = fmaxf(AMax, fabsf(Src[J]));
        }
        CHECK(fabs((double)Out[K] - Src[K]) <= Tol * AMax * 1.01,
              "%s: element %d: %g vs %g (amax %g)", I->name, K, Out[K], Src[K],
              AMax);
        CHECK(fabsf(Out[K]) <= AMax * Over, "%s: element %d overshoots",
              I->name, K);
        CHECK(OutBF[K] == mxfp_bf16_from_f32(Out[K]), "%s: bf16 output %d",
              I->name, K);
      }
  }
}

//===----------------------------------------------------------------------===//
// Products
//===----------------------------------------------------------------------===//

static void test_products(void) {
  enum { M = 4, N = 3, K = 70 };
  static float A[M * K], B[N * K], DA[M * K], DB[N * K], C[M * N];
  static uint8_t AData[M * K], BData[N * K], AScales[M * K], BScales[N * K];
  static const mxfp_format Pairs[][2] = {
      {MXFP_FMT_NVFP4, MXFP_FMT_NVFP4},
      {MXFP_FMT_MXFP4, MXFP_FMT_MXFP4},
      {MXFP_FMT_MXFP8_E4M3, MXFP_FMT_MXFP8_E4M3},
      {MXFP_FMT_MXFP8_E4M3, MXFP_FMT_MXFP8_E5M2},
      {MXFP_FMT_MXFP4, MXFP_FMT_MXFP8_E4M3},
      {MXFP_FMT_FP8_E4M3, MXFP_FMT_FP8_E5M2},
  };
  for (size_t P = 0; P < sizeof(Pairs) / sizeof(Pairs[0]); ++P) {
    mxfp_format FA = Pairs[P][0], FB = Pairs[P][1];
    for (int I = 0; I < M * K; ++I)
      A[I] = rnd_normal();
    for (int I = 0; I < N * K; ++I)
      B[I] = rnd_normal() * 20.0f;
    mxfp_tensor TA = {FA, AData, AScales, 0, M, K};
    mxfp_tensor TB = {FB, BData, BScales, 0, N, K};
    mxfp_quantize_f32(FA, A, M, K, AData, AScales, &TA.global, NULL);
    mxfp_quantize_f32(FB, B, N, K, BData, BScales, &TB.global, NULL);
    mxfp_dequantize_f32(FA, AData, AScales, TA.global, M, K, DA);
    mxfp_dequantize_f32(FB, BData, BScales, TB.global, N, K, DB);

    CHECK(mxfp_gemm_f32(&TA, &TB, C) == MXFP_OK, "gemm %zu", P);
    for (int I = 0; I < M; ++I)
      for (int J = 0; J < N; ++J) {
        // The product of the decoded operands, in double.
        double Want = 0, Mag = 0;
        for (int X = 0; X < K; ++X) {
          Want += (double)DA[I * K + X] * DB[J * K + X];
          Mag += fabs((double)DA[I * K + X] * DB[J * K + X]);
        }
        CHECK(fabs(C[I * N + J] - Want) <= 1e-5 * Mag + 1e-30,
              "pair %zu: c[%d][%d] = %g, want %g", P, I, J, C[I * N + J], Want);
        float Dot;
        CHECK(mxfp_dot(&TA, I, &TB, J, &Dot) == MXFP_OK, "dot");
        CHECK(Dot == C[I * N + J], "dot differs from gemm");
      }
  }

  // Operands that cannot be multiplied.
  mxfp_tensor TA = {MXFP_FMT_NVFP4, AData, AScales, 1, 1, 32};
  mxfp_tensor TB = {MXFP_FMT_MXFP4, BData, BScales, 1, 1, 32};
  float Dot;
  CHECK(mxfp_dot(&TA, 0, &TB, 0, &Dot) == MXFP_ERR_ARGUMENT, "block sizes");
  TB.format = MXFP_FMT_NVFP4;
  TB.cols = 16;
  CHECK(mxfp_dot(&TA, 0, &TB, 0, &Dot) == MXFP_ERR_ARGUMENT, "columns");
  TB.cols = 32;
  CHECK(mxfp_dot(&TA, 1, &TB, 0, &Dot) == MXFP_ERR_ARGUMENT, "row range");
  TB.format = (mxfp_format)99;
  CHECK(mxfp_dot(&TA, 0, &TB, 0, &Dot) == MXFP_ERR_FORMAT, "format");

  // A hand-checked NVFP4 product: one block each, both with maximum 6.
  float X[16] = {6, 1, -2, 0.5f}, Y[16] = {3, 4, 1.5f, -6};
  uint8_t XD[8], YD[8], XS[1], YS[1];
  mxfp_tensor TX = {MXFP_FMT_NVFP4, XD, XS, 0, 1, 16};
  mxfp_tensor TY = {MXFP_FMT_NVFP4, YD, YS, 0, 1, 16};
  mxfp_quantize_f32(MXFP_FMT_NVFP4, X, 1, 16, XD, XS, &TX.global, NULL);
  mxfp_quantize_f32(MXFP_FMT_NVFP4, Y, 1, 16, YD, YS, &TY.global, NULL);
  mxfp_dot(&TX, 0, &TY, 0, &Dot);
  CHECK(fabsf(Dot - (18 + 4 - 3 - 3)) < 1e-4f, "dot = %g, want 16", Dot);
}

// A kernel set gives the same bits as the portable one.
static void test_kernel_set(const char *Native) {
  enum { M = 5, N = 4, MaxK = 32 * 70 + 16 };
  static float A[M * MaxK], B[N * MaxK], Ref[M * N], Got[M * N];
  static uint8_t AData[M * MaxK], BData[N * MaxK], AScales[M * MaxK],
      BScales[N * MaxK];
  static const mxfp_format Pairs[][2] = {
      {MXFP_FMT_NVFP4, MXFP_FMT_NVFP4},
      {MXFP_FMT_MXFP4, MXFP_FMT_MXFP4},
      {MXFP_FMT_MXFP8_E4M3, MXFP_FMT_MXFP8_E4M3},
      {MXFP_FMT_FP8_E4M3, MXFP_FMT_FP8_E4M3},
      {MXFP_FMT_MXFP8_E4M3, MXFP_FMT_MXFP8_E5M2},
      {MXFP_FMT_MXFP8_E5M2, MXFP_FMT_MXFP8_E5M2},
      {MXFP_FMT_FP8_E5M2, MXFP_FMT_FP8_E4M3},
      {MXFP_FMT_MXFP4, MXFP_FMT_MXFP8_E5M2},
      {MXFP_FMT_FP8_B128_E4M3, MXFP_FMT_FP8_B128_E4M3},
      {MXFP_FMT_FP8_B128_E5M2, MXFP_FMT_FP8_B128_E4M3},
  };
  // Whole blocks, a short last block, an odd number of blocks, an odd
  // number of elements, and more blocks than are handed over at once.
  static const size_t Cols[] = {16,  32,  48, 80, 100,
                                101, 144, 7,  1,  32 * 70 + 16};
  printf("kernels: %s\n", Native);

  for (size_t P = 0; P < sizeof(Pairs) / sizeof(Pairs[0]); ++P)
    for (size_t CI = 0; CI < sizeof(Cols) / sizeof(Cols[0]); ++CI) {
      mxfp_format FA = Pairs[P][0], FB = Pairs[P][1];
      size_t K = Cols[CI];
      for (size_t I = 0; I < M * K; ++I)
        A[I] = rnd_normal() * (I % 7 ? 1.0f : 1e-3f);
      for (size_t I = 0; I < N * K; ++I)
        B[I] = rnd_normal() * 50.0f;
      mxfp_tensor TA = {FA, AData, AScales, 0, M, K};
      mxfp_tensor TB = {FB, BData, BScales, 0, N, K};
      mxfp_quantize_f32(FA, A, M, K, AData, AScales, &TA.global, NULL);
      mxfp_quantize_f32(FB, B, N, K, BData, BScales, &TB.global, NULL);
      // Make the elements cover every code, small ones and NaN included.
      if (CI % 2)
        for (size_t I = 0; I < M * mxfp_data_bytes(FA, K); ++I)
          AData[I] = (uint8_t)rnd();

      CHECK(mxfp_select_kernel("reference") == MXFP_OK, "reference");
      CHECK(mxfp_gemm_f32(&TA, &TB, Ref) == MXFP_OK, "gemm");
      CHECK(mxfp_select_kernel(Native) == MXFP_OK, "native");
      CHECK(mxfp_gemm_f32(&TA, &TB, Got) == MXFP_OK, "gemm");
      for (int I = 0; I < M * N; ++I) {
        CHECK(bits_of(Ref[I]) == bits_of(Got[I]) ||
                  (isnan(Ref[I]) && isnan(Got[I])),
              "pair %zu, %zu columns, c[%d]: %s %a, reference %a", P, K, I,
              Native, Got[I], Ref[I]);
        // A single dot product takes a different path from the matrix
        // product and must agree with it.
        float Dot = 0;
        CHECK(mxfp_dot(&TA, I / N, &TB, I % N, &Dot) == MXFP_OK, "dot");
        CHECK(bits_of(Dot) == bits_of(Got[I]) || (isnan(Dot) && isnan(Got[I])),
              "pair %zu, %zu columns, c[%d]: dot %a, gemm %a", P, K, I, Dot,
              Got[I]);
      }
    }

  // 4-bit formats with more rows than a tile of a matrix-multiplying
  // kernel holds, and a short last block.
  {
    enum { FM = 37, FN = 21, FK = 16 * 9 + 5 };
    static float FA[FM * FK], FB[FN * FK], FRef[FM * FN], FGot[FM * FN];
    static uint8_t FAD[FM * FK], FBD[FN * FK], FAS[FM * 10], FBS[FN * 10];
    static const mxfp_format Formats[] = {MXFP_FMT_NVFP4, MXFP_FMT_MXFP4};
    for (int FI = 0; FI < 2; ++FI) {
      for (int I = 0; I < FM * FK; ++I)
        FA[I] = rnd_normal();
      for (int I = 0; I < FN * FK; ++I)
        FB[I] = rnd_normal() * 7.0f;
      mxfp_tensor TA = {Formats[FI], FAD, FAS, 0, FM, FK};
      mxfp_tensor TB = {Formats[FI], FBD, FBS, 0, FN, FK};
      mxfp_quantize_f32(TA.format, FA, FM, FK, FAD, FAS, &TA.global, NULL);
      mxfp_quantize_f32(TB.format, FB, FN, FK, FBD, FBS, &TB.global, NULL);
      mxfp_select_kernel("reference");
      mxfp_gemm_f32(&TA, &TB, FRef);
      CHECK(mxfp_select_kernel(Native) == MXFP_OK, "native");
      mxfp_gemm_f32(&TA, &TB, FGot);
      CHECK(!memcmp(FRef, FGot, sizeof(FRef)), "%s: %d x %d product of %s",
            Native, FM, FN, mxfp_get_format_info(Formats[FI])->name);
    }
  }

  // A matrix product large enough to be decoded in several groups of rows
  // and ranges of columns, with a NaN in one row of each operand.
  enum { TM = 67, TN = 19, TK = 1000 };
  static float TAF[TM * TK], TBF[TN * TK], TC[TM * TN];
  static uint8_t TAD[TM * TK], TBD[TN * TK], TAS[TM * (TK / 32 + 1)],
      TBS[TN * (TK / 32 + 1)];
  for (int I = 0; I < TM * TK; ++I)
    TAF[I] = rnd_normal();
  for (int I = 0; I < TN * TK; ++I)
    TBF[I] = rnd_normal() * 9.0f;
  TAF[2 * TK + 5] = NAN;
  TBF[17 * TK + 999] = NAN;
  for (int Pass = 0; Pass < 2; ++Pass) {
    mxfp_select_kernel(NULL);
    mxfp_tensor TA = {
        Pass ? MXFP_FMT_MXFP8_E5M2 : MXFP_FMT_MXFP8_E4M3, TAD, TAS, 0, TM, TK};
    mxfp_tensor TB = {MXFP_FMT_MXFP8_E4M3, TBD, TBS, 0, TN, TK};
    mxfp_quantize_f32(TA.format, TAF, TM, TK, TAD, TAS, NULL, NULL);
    mxfp_quantize_f32(TB.format, TBF, TN, TK, TBD, TBS, NULL, NULL);
    CHECK(mxfp_gemm_f32(&TA, &TB, TC) == MXFP_OK, "gemm");
    CHECK(mxfp_select_kernel("reference") == MXFP_OK, "reference");
    for (int I = 0; I < TM; ++I)
      for (int J = 0; J < TN; ++J) {
        float Dot = 0;
        mxfp_dot(&TA, I, &TB, J, &Dot);
        CHECK(isnan(Dot) == (I == 2 || J == 17), "NaN at %d, %d", I, J);
        CHECK(bits_of(Dot) == bits_of(TC[I * TN + J]) ||
                  (isnan(Dot) && isnan(TC[I * TN + J])),
              "c[%d][%d]: reference dot %a, %s gemm %a", I, J, Dot, Native,
              TC[I * TN + J]);
      }
  }
  mxfp_select_kernel(NULL);
}

// Every set that this processor can run, the ones that are only used when
// selected included.
static void test_kernels(void) {
  CHECK(mxfp_select_kernel("no such kernel") == MXFP_ERR_ARGUMENT, "name");
  CHECK(mxfp_select_kernel(NULL) == MXFP_OK, "best");
  const char *Default = mxfp_kernel_name();
  CHECK(!strcmp(mxfp_kernel_available(0), "reference"), "first set");
  int SawDefault = 0;
  for (size_t I = 1; mxfp_kernel_available(I); ++I) {
    SawDefault |= !strcmp(mxfp_kernel_available(I), Default);
    test_kernel_set(mxfp_kernel_available(I));
  }
  CHECK(SawDefault || !strcmp(Default, "reference"), "default is listed");
  CHECK(mxfp_select_kernel(NULL) == MXFP_OK &&
            !strcmp(mxfp_kernel_name(), Default),
        "back to the default");
}

// The tiled scale layout, against the description in the cuBLAS
// documentation ("1D Block Scaling Factors Layout"), which gives the
// mapping from an offset in a tile back to the indices.
static void test_swizzle(void) {
  CHECK(mxfp_swizzled_scale_bytes(1, 1) == 512, "one tile");
  CHECK(mxfp_swizzled_scale_bytes(128, 4) == 512, "exactly one tile");
  CHECK(mxfp_swizzled_scale_bytes(129, 5) == 4 * 512, "four tiles");
  CHECK(mxfp_swizzled_scale_bytes(0, 7) == 0, "empty");

  static const size_t Shapes[][2] = {{1, 1},    {128, 4}, {129, 5}, {300, 11},
                                     {64, 128}, {257, 3}, {31, 9}};
  enum { MaxIn = 300 * 128, MaxOut = 3 * 128 * 128 };
  static uint8_t In[MaxIn], Out[MaxOut], Back[MaxIn];
  for (size_t SI = 0; SI < sizeof(Shapes) / sizeof(Shapes[0]); ++SI) {
    size_t Rows = Shapes[SI][0], SPR = Shapes[SI][1];
    size_t PRows = (Rows + 127) / 128 * 128, PSPR = (SPR + 3) / 4 * 4;
    size_t Bytes = mxfp_swizzled_scale_bytes(Rows, SPR);
    CHECK(Bytes == PRows * PSPR && Bytes <= MaxOut, "size");
    for (size_t I = 0; I < Rows * SPR; ++I)
      In[I] = (uint8_t)(1 + rnd() % 255); // never zero
    memset(Out, 0xee, Bytes);
    CHECK(mxfp_swizzle_scales(In, Rows, SPR, Out) == MXFP_OK, "swizzle");

    // Walk the output: tiles row-major over (128 rows, 4 scales), and in a
    // tile  outer = ((offset % 16) / 4) * 32 + offset / 16,
    //       inner = offset % 4.
    for (size_t Off = 0; Off < Bytes; ++Off) {
      size_t Tile = Off / 512, InTile = Off % 512;
      size_t Row =
          Tile / (PSPR / 4) * 128 + (InTile % 16) / 4 * 32 + InTile / 16;
      size_t Scale = Tile % (PSPR / 4) * 4 + InTile % 4;
      uint8_t Want = Row < Rows && Scale < SPR ? In[Row * SPR + Scale] : 0;
      CHECK(Out[Off] == Want, "%zux%zu: offset %zu = 0x%x, want 0x%x", Rows,
            SPR, Off, Out[Off], Want);
    }
    memset(Back, 0, Rows * SPR);
    CHECK(mxfp_unswizzle_scales(Out, Rows, SPR, Back) == MXFP_OK, "unswizzle");
    CHECK(memcmp(In, Back, Rows * SPR) == 0, "%zux%zu: round trip", Rows, SPR);
  }

  // The start of a tile spelled out: rows 0, 32, 64 and 96, then row 1.
  for (size_t I = 0; I < 128 * 4; ++I)
    In[I] = (uint8_t)(I / 4); // the row number
  mxfp_swizzle_scales(In, 128, 4, Out);
  static const uint8_t Start[20] = {0,  0,  0,  0,  32, 32, 32, 32, 64, 64,
                                    64, 64, 96, 96, 96, 96, 1,  1,  1,  1};
  CHECK(memcmp(Out, Start, 20) == 0, "start of a tile");
  CHECK(mxfp_swizzle_scales(In, 1, 1, NULL) == MXFP_ERR_ARGUMENT, "null");
}

// The entry points for compiler-generated code against the ordinary ones.
static void test_rt(void) {
  enum { M = 3, N = 2, K = 80 };
  static float A[M * K], B[N * K], Out[M * K], Out2[M * K], C[M * N], C2[M * N];
  static uint16_t ABF[M * K], OutBF[M * K], OutBF2[M * K];
  static uint8_t AD[M * K], AS[M * K], AD2[M * K], AS2[M * K], BD[N * K],
      BS[N * K];
  for (int F = 0; F < MXFP_FORMAT_COUNT; ++F)
    for (int Stochastic = 0; Stochastic < 2; ++Stochastic) {
      for (int I = 0; I < M * K; ++I) {
        A[I] = rnd_normal();
        ABF[I] = mxfp_bf16_from_f32(A[I]);
      }
      for (int I = 0; I < N * K; ++I)
        B[I] = rnd_normal() * 4.0f;
      mxfp_quantize_options Opt = {
          Stochastic ? MXFP_ROUND_STOCHASTIC : MXFP_ROUND_NEAREST_EVEN, 99, 0};
      float G = 1.0f, GB = 1.0f;
      mxfp_quantize_f32((mxfp_format)F, A, M, K, AD, AS, &G, &Opt);
      float G2 = mxfp_rt_quantize_f32(F, A, M, K, AD2, AS2, Stochastic, 99, 0);
      size_t Bytes = M * mxfp_data_bytes((mxfp_format)F, K);
      size_t NS = M * mxfp_scale_count((mxfp_format)F, K);
      CHECK(G == G2 && !memcmp(AD, AD2, Bytes) && !memcmp(AS, AS2, NS),
            "format %d: rt quantize", F);
      G2 = mxfp_rt_quantize_bf16(F, ABF, M, K, AD2, AS2, Stochastic, 99, 0);
      mxfp_quantize_bf16((mxfp_format)F, ABF, M, K, AD, AS, &G, &Opt);
      CHECK(G == G2 && !memcmp(AD, AD2, Bytes) && !memcmp(AS, AS2, NS),
            "format %d: rt quantize bf16", F);

      mxfp_dequantize_f32((mxfp_format)F, AD, AS, G, M, K, Out);
      mxfp_rt_dequantize_f32(F, AD, AS, G, M, K, Out2);
      CHECK(!memcmp(Out, Out2, sizeof(Out)), "format %d: rt dequantize", F);
      mxfp_dequantize_bf16((mxfp_format)F, AD, AS, G, M, K, OutBF);
      mxfp_rt_dequantize_bf16(F, AD, AS, G, M, K, OutBF2);
      CHECK(!memcmp(OutBF, OutBF2, sizeof(OutBF)), "format %d: rt bf16", F);

      mxfp_quantize_f32((mxfp_format)F, B, N, K, BD, BS, &GB, NULL);
      mxfp_tensor TA = {(mxfp_format)F, AD, AS, G, M, K};
      mxfp_tensor TB = {(mxfp_format)F, BD, BS, GB, N, K};
      mxfp_gemm_f32(&TA, &TB, C);
      mxfp_rt_gemm_f32(F, AD, AS, G, M, F, BD, BS, GB, N, K, C2);
      CHECK(!memcmp(C, C2, sizeof(C)), "format %d: rt gemm", F);
      for (int I = 0; I < M; ++I)
        for (int J = 0; J < N; ++J)
          CHECK(bits_of(mxfp_rt_dot(F, AD, AS, G, M, I, F, BD, BS, GB, N, J,
                                    K)) == bits_of(C[I * N + J]),
                "format %d: rt dot %d %d", F, I, J);
    }
}

// Blocks of 128, and scales shared down the rows.
static void test_block128_and_tiles(void) {
  const mxfp_format_info *I = mxfp_get_format_info(MXFP_FMT_FP8_B128_E4M3);
  CHECK(I && I->block_size == 128 && I->scale == MXFP_SCALE_E8M0 &&
            I->element == MXFP_ELEM_E4M3 && !I->has_global_scale,
        "format info");
  CHECK(mxfp_scale_count(MXFP_FMT_FP8_B128_E5M2, 300) == 3, "scale count");
  CHECK(mxfp_data_bytes(MXFP_FMT_FP8_B128_E5M2, 300) == 300, "data bytes");
  CHECK(mxfp_get_format_info((mxfp_format)MXFP_FORMAT_COUNT) == NULL, "count");

  // One scale for 128 elements: the smallest power of two that keeps the
  // largest of them in range.
  enum { Rows = 40, Cols = 300, N = Rows * Cols };
  static float Src[N], Out[N];
  static uint8_t Data[N], Scales[Rows * 3], Scales2[Rows * 3], Data2[N];
  for (int K = 0; K < N; ++K)
    Src[K] = rnd_normal() * (K % Cols < 128 ? 1000.0f : 0.001f);
  CHECK(mxfp_quantize_f32(MXFP_FMT_FP8_B128_E4M3, Src, Rows, Cols, Data, Scales,
                          NULL, NULL) == MXFP_OK,
        "quantize");
  for (int R = 0; R < Rows; ++R)
    for (int B = 0; B < 3; ++B) {
      float AMax = 0;
      for (int C = B * 128; C < (B + 1) * 128 && C < Cols; ++C)
        AMax = fmaxf(AMax, fabsf(Src[R * Cols + C]));
      CHECK(Scales[R * 3 + B] == mxfp_e8m0_from_f32(AMax * (1.0f / 448.0f)),
            "row %d block %d scale", R, B);
    }
  mxfp_dequantize_f32(MXFP_FMT_FP8_B128_E4M3, Data, Scales, 0, Rows, Cols, Out);
  for (int K = 0; K < N; ++K) {
    float S = mxfp_e8m0_to_f32(Scales[K / Cols * 3 + K % Cols / 128]);
    CHECK(Out[K] == mxfp_decode_element(MXFP_ELEM_E4M3, Data[K]) * S &&
              fabsf(Out[K] - Src[K]) <= 448.0f * S / 8,
          "element %d: %g vs %g", K, Out[K], Src[K]);
  }

  // tile_rows 1 and 0 are the default.
  mxfp_quantize_options One = {MXFP_ROUND_NEAREST_EVEN, 0, 1};
  mxfp_quantize_f32(MXFP_FMT_FP8_B128_E4M3, Src, Rows, Cols, Data2, Scales2,
                    NULL, &One);
  CHECK(!memcmp(Data, Data2, N) && !memcmp(Scales, Scales2, Rows * 3),
        "tile_rows 1");

  // Tiles of 16 rows: every block has one scale for the rows of its tile,
  // the one that the largest magnitude in the tile gives; the last tile is
  // short.  NVFP4, 16 x 16; and 128-element blocks with tiles of 16.
  static const mxfp_format Formats[] = {MXFP_FMT_NVFP4, MXFP_FMT_FP8_B128_E4M3,
                                        MXFP_FMT_FP8_E4M3};
  for (int FI = 0; FI < 3; ++FI) {
    mxfp_format F = Formats[FI];
    const mxfp_format_info *FInfo = mxfp_get_format_info(F);
    size_t Block = FInfo->block_size, NS = mxfp_scale_count(F, Cols);
    mxfp_quantize_options Tiled = {MXFP_ROUND_NEAREST_EVEN, 0, 16};
    float G = 1, G2 = 1;
    static uint8_t TS[Rows * 19], US[Rows * 19];
    CHECK(mxfp_quantize_f32(F, Src, Rows, Cols, Data, TS, &G, &Tiled) ==
              MXFP_OK,
          "tiled quantize");
    mxfp_quantize_f32(F, Src, Rows, Cols, Data2, US, &G2, NULL);
    CHECK(G == G2, "%s: the global scale does not depend on tiles",
          FInfo->name);
    if (!Block) { // no block scales: the option changes nothing
      CHECK(!memcmp(Data, Data2, N), "%s: tiles ignored", FInfo->name);
      continue;
    }
    int Differ = 0;
    for (int R = 0; R < Rows; ++R)
      for (size_t B = 0; B < NS; ++B) {
        int R0 = R / 16 * 16;
        float AMax = 0;
        for (int RR = R0; RR < R0 + 16 && RR < Rows; ++RR)
          for (size_t C = B * Block; C < (B + 1) * Block && C < Cols; ++C)
            AMax = fmaxf(AMax, fabsf(Src[RR * Cols + C]));
        CHECK(TS[R * NS + B] == TS[R0 * NS + B], "%s: row %d block %zu shares",
              FInfo->name, R, B);
        // The scale of the row of the tile that holds that maximum, when
        // quantized on its own, is the tile's scale.
        uint8_t Largest = 0;
        for (int RR = R0; RR < R0 + 16 && RR < Rows; ++RR)
          if (US[RR * NS + B] > Largest)
            Largest = US[RR * NS + B];
        CHECK(TS[R * NS + B] == Largest,
              "%s: row %d block %zu: 0x%x, want 0x%x", FInfo->name, R, B,
              TS[R * NS + B], Largest);
        Differ += TS[R * NS + B] != US[R * NS + B];
        (void)AMax;
      }
    CHECK(Differ > 0, "%s: tiles change some scales", FInfo->name);
    // Decoding does not need to know about tiles.
    mxfp_dequantize_f32(F, Data, TS, G, Rows, Cols, Out);
    for (int K = 0; K < N; ++K)
      CHECK(fabsf(Out[K]) <= 1e4f, "%s: element %d", FInfo->name, K);
  }
}

// An accelerator is tried first, may decline, and never touches
// mxfp_gemm_f32.
static int AcceleratorCalls, AcceleratorResult, DeviceMatrices;
static int test_accelerator_gemm(const mxfp_tensor *A, const mxfp_tensor *B,
                                 float *C) {
  ++AcceleratorCalls;
  if (AcceleratorResult == MXFP_OK)
    for (size_t I = 0; I < A->rows * B->rows; ++I)
      C[I] = 12345.0f;
  return AcceleratorResult;
}
// A "device" matrix that is just a counted copy of the description.
static void *test_accelerator_create(const mxfp_tensor *Host) {
  if (AcceleratorResult != MXFP_OK)
    return NULL;
  mxfp_tensor *Copy = malloc(sizeof(*Copy));
  *Copy = *Host;
  ++DeviceMatrices;
  return Copy;
}
static void test_accelerator_destroy(void *Matrix) {
  --DeviceMatrices;
  free(Matrix);
}
static int test_accelerator_matrix_gemm(const void *A, const void *B,
                                        float *C) {
  return test_accelerator_gemm(A, B, C);
}

static void test_accelerator(void) {
  enum { M = 2, N = 3, K = 64 };
  static float A[M * K], B[N * K], Want[M * N], Got[M * N];
  static uint8_t AD[M * K], AS[M * 4], BD[N * K], BS[N * 4];
  for (int I = 0; I < M * K; ++I)
    A[I] = rnd_normal();
  for (int I = 0; I < N * K; ++I)
    B[I] = rnd_normal();
  float AG = 1, BG = 1;
  int F = MXFP_FMT_NVFP4;
  mxfp_quantize_f32((mxfp_format)F, A, M, K, AD, AS, &AG, NULL);
  mxfp_quantize_f32((mxfp_format)F, B, N, K, BD, BS, &BG, NULL);
  mxfp_tensor TA = {(mxfp_format)F, AD, AS, AG, M, K};
  mxfp_tensor TB = {(mxfp_format)F, BD, BS, BG, N, K};
  mxfp_gemm_f32(&TA, &TB, Want);

  // Without an accelerator a "device" matrix stays on the host.
  void *HA = mxfp_rt_matrix_to_device(F, AD, AS, AG, M, K);
  void *HB = mxfp_rt_matrix_to_device(F, BD, BS, BG, N, K);
  memset(Got, 0, sizeof(Got));
  mxfp_rt_device_gemm_f32(HA, HB, Got);
  CHECK(!memcmp(Want, Got, sizeof(Want)), "host handles");
  mxfp_rt_matrix_release(HA);
  mxfp_rt_matrix_release(HB);
  mxfp_rt_matrix_release(NULL);

  // Results that are kept, and quantized again, without an accelerator:
  // everything happens here, with the bits of the ordinary functions.
  {
    void *XA = mxfp_rt_matrix_to_device(F, AD, AS, AG, M, K);
    void *XB = mxfp_rt_matrix_to_device(F, BD, BS, BG, N, K);
    void *V = mxfp_rt_device_gemm(XA, XB);
    memset(Got, 0, sizeof(Got));
    mxfp_rt_values_to_host(V, Got);
    CHECK(!memcmp(Want, Got, sizeof(Want)), "kept result");
    // M x N floats quantized to MXFP4 are a matrix of M rows of N columns.
    void *Q = mxfp_rt_values_quantize(V, MXFP_FMT_MXFP4, 0, 0, 0);
    uint8_t QD[M * N], QS[M];
    float QOut[M * M], QWant[M * M];
    mxfp_quantize_f32(MXFP_FMT_MXFP4, Want, M, N, QD, QS, NULL, NULL);
    mxfp_tensor TQ = {MXFP_FMT_MXFP4, QD, QS, 1.0f, M, N};
    mxfp_gemm_f32(&TQ, &TQ, QWant);
    mxfp_rt_device_gemm_f32(Q, Q, QOut);
    CHECK(!memcmp(QWant, QOut, sizeof(QWant)), "quantized result");
    mxfp_rt_values_release(V);
    mxfp_rt_values_release(NULL);
    mxfp_rt_matrix_release(Q);
    mxfp_rt_matrix_release(XA);
    mxfp_rt_matrix_release(XB);
  }

  // The scales from the largest magnitudes are the ones of quantization.
  for (int FI = 0; FI < MXFP_FORMAT_COUNT; ++FI) {
    const mxfp_format_info *Info = mxfp_get_format_info((mxfp_format)FI);
    size_t NS = mxfp_scale_count((mxfp_format)FI, K);
    uint8_t D[M * K], S[M * 4], S2[M * 4];
    float BlockMax[M * 4], Factors[M * 4], G = 1, G2 = 1, TMax = 0;
    mxfp_quantize_f32((mxfp_format)FI, A, M, K, D, S, &G, NULL);
    for (int X = 0; X < M * K; ++X)
      TMax = fmaxf(TMax, fabsf(A[X]));
    for (size_t R = 0; R < M; ++R)
      for (size_t Bk = 0; Bk < NS; ++Bk) {
        float Mx = 0;
        for (size_t X = Bk * Info->block_size;
             X < (Bk + 1) * Info->block_size && X < K; ++X)
          Mx = fmaxf(Mx, fabsf(A[R * K + X]));
        BlockMax[R * NS + Bk] = Mx;
      }
    CHECK(mxfp_scales_from_amax((mxfp_format)FI, BlockMax, M * NS, TMax, S2,
                                Factors, &G2) == MXFP_OK,
          "%s: scales from amax", Info->name);
    CHECK(!memcmp(S, S2, M * NS) && (!Info->has_global_scale || G == G2),
          "%s: scales from amax differ", Info->name);
    // And the factors encode the elements to the same codes.
    for (int X = 0; X < M * K; ++X) {
      float Fc = Factors[NS ? X / K * NS + X % K / Info->block_size : 0];
      uint8_t Code = mxfp_encode_element(Info->element, A[X] * Fc,
                                         MXFP_ROUND_NEAREST_EVEN, 0);
      uint8_t Have = Info->element_bits == 8
                         ? D[X]
                         : (D[X / K * (K / 2) + X % K / 2] >> (X % 2 * 4)) & 15;
      CHECK(Code == Have, "%s: element %d from its factor", Info->name, X);
    }
  }

  static const mxfp_rt_accelerator Acc = {test_accelerator_gemm,
                                          test_accelerator_create,
                                          test_accelerator_destroy,
                                          test_accelerator_matrix_gemm,
                                          NULL,
                                          NULL,
                                          NULL,
                                          NULL,
                                          NULL,
                                          NULL,
                                          NULL,
                                          NULL,
                                          NULL};
  mxfp_rt_set_accelerator(&Acc);
  AcceleratorResult = MXFP_ERR_UNSUPPORTED; // declines: computed here
  mxfp_rt_gemm_f32(F, AD, AS, AG, M, F, BD, BS, BG, N, K, Got);
  CHECK(AcceleratorCalls == 1 && !memcmp(Want, Got, sizeof(Want)), "declined");
  AcceleratorResult = MXFP_ERR_DEVICE; // fails: computed here as well
  mxfp_rt_gemm_f32(F, AD, AS, AG, M, F, BD, BS, BG, N, K, Got);
  CHECK(AcceleratorCalls == 2 && !memcmp(Want, Got, sizeof(Want)), "failed");
  // A matrix that the accelerator does not take stays on the host.
  HA = mxfp_rt_matrix_to_device(F, AD, AS, AG, M, K);
  CHECK(DeviceMatrices == 0, "declined matrix");
  AcceleratorResult = MXFP_OK; // its result is the result
  mxfp_rt_gemm_f32(F, AD, AS, AG, M, F, BD, BS, BG, N, K, Got);
  CHECK(AcceleratorCalls == 3 && Got[0] == 12345.0f, "accelerated");
  mxfp_gemm_f32(&TA, &TB, Got); // never accelerated
  CHECK(AcceleratorCalls == 3 && !memcmp(Want, Got, sizeof(Want)), "gemm");

  // One operand on the device and one not: computed here.
  HB = mxfp_rt_matrix_to_device(F, BD, BS, BG, N, K);
  CHECK(DeviceMatrices == 1, "matrix on the device");
  mxfp_rt_device_gemm_f32(HA, HB, Got);
  CHECK(AcceleratorCalls == 3 && !memcmp(Want, Got, sizeof(Want)), "mixed");
  mxfp_rt_matrix_release(HA);
  // Both on the device: the accelerator's product.
  HA = mxfp_rt_matrix_to_device(F, AD, AS, AG, M, K);
  mxfp_rt_device_gemm_f32(HA, HB, Got);
  CHECK(AcceleratorCalls == 4 && Got[0] == 12345.0f, "device product");
  // A device product that fails is computed here.
  AcceleratorResult = MXFP_ERR_DEVICE;
  mxfp_rt_device_gemm_f32(HA, HB, Got);
  CHECK(AcceleratorCalls == 5 && !memcmp(Want, Got, sizeof(Want)), "fallback");
  // Removing the accelerator does not strand the matrices it made.
  mxfp_rt_set_accelerator(NULL);
  mxfp_rt_gemm_f32(F, AD, AS, AG, M, F, BD, BS, BG, N, K, Got);
  CHECK(AcceleratorCalls == 5 && !memcmp(Want, Got, sizeof(Want)), "removed");
  mxfp_rt_matrix_release(HA);
  mxfp_rt_matrix_release(HB);
  CHECK(DeviceMatrices == 0, "released");
}

// bfloat16 products against the definition written out: products in double,
// eight partial sums for every 32 elements, those sums added in order.
static float bf16_dot_definition(const uint16_t *A, const uint16_t *B,
                                 size_t N) {
  double Sum = 0;
  for (size_t First = 0; First < N; First += 32) {
    double L[8] = {0};
    for (size_t I = First; I < First + 32 && I < N; ++I)
      L[(I - First) & 7] +=
          (double)mxfp_bf16_to_f32(A[I]) * (double)mxfp_bf16_to_f32(B[I]);
    Sum += ((L[0] + L[4]) + (L[2] + L[6])) + ((L[1] + L[5]) + (L[3] + L[7]));
  }
  return (float)Sum;
}

static void test_bf16_products(void) {
  enum { M = 70, N = 11, MaxK = 1000 };
  static uint16_t A[M * MaxK], B[N * MaxK];
  static float C[M * N], CRef[M * N];
  static const size_t Cols[] = {0,   1,   7,   31,  32,  33,  64,
                                255, 256, 257, 512, 513, 1000};
  for (size_t CI = 0; CI < sizeof(Cols) / sizeof(Cols[0]); ++CI) {
    size_t K = Cols[CI];
    // Ordinary values with a wide spread of magnitudes, and in every other
    // case any bit pattern: infinities, NaNs, subnormals, and products that
    // would overflow or vanish in a float.
    for (size_t I = 0; I < M * K; ++I)
      A[I] = CI % 2 ? (uint16_t)rnd()
                    : mxfp_bf16_from_f32(rnd_normal() *
                                         ldexpf(1.0f, (int)(rnd() % 40) - 20));
    for (size_t I = 0; I < N * K; ++I)
      B[I] = CI % 2 ? (uint16_t)rnd()
                    : mxfp_bf16_from_f32(rnd_normal() *
                                         ldexpf(1.0f, (int)(rnd() % 40) - 20));
    for (size_t KS = 0; mxfp_kernel_available(KS); ++KS) {
      CHECK(mxfp_select_kernel(mxfp_kernel_available(KS)) == MXFP_OK, "select");
      memset(C, 0x55, sizeof(C));
      CHECK(mxfp_bf16_gemm_f32(A, M, B, N, K, C) == MXFP_OK, "bf16 gemm");
      for (int I = 0; I < M; ++I)
        for (int J = 0; J < N; ++J) {
          float Want = bf16_dot_definition(A + I * K, B + J * K, K);
          float Dot = mxfp_bf16_dot(A + I * K, B + J * K, K);
          float Got = C[I * N + J];
          CHECK(bits_of(Dot) == bits_of(Want) || (isnan(Dot) && isnan(Want)),
                "%s: bf16 dot of %zu: %a, want %a", mxfp_kernel_available(KS),
                K, Dot, Want);
          CHECK(bits_of(Got) == bits_of(Want) || (isnan(Got) && isnan(Want)),
                "%s: bf16 gemm of %zu, c[%d][%d]: %a, want %a",
                mxfp_kernel_available(KS), K, I, J, Got, Want);
        }
      if (KS == 0)
        memcpy(CRef, C, sizeof(C));
    }
    mxfp_select_kernel(NULL);
  }

  // Exactly representable: (1 + 2^-7)^2 summed 3 times, and a product that
  // overflows a float but not the double that holds it before it is added
  // to its opposite.
  uint16_t X[3], Big[2], Opp[2];
  for (int I = 0; I < 3; ++I)
    X[I] = mxfp_bf16_from_f32(1.0f + ldexpf(1.0f, -7));
  CHECK(mxfp_bf16_dot(X, X, 3) ==
            3.0f * (1.0f + ldexpf(1.0f, -6) + ldexpf(1.0f, -14)),
        "exact bf16 dot");
  Big[0] = Big[1] = mxfp_bf16_from_f32(1e30f);
  Opp[0] = mxfp_bf16_from_f32(1e30f);
  Opp[1] = mxfp_bf16_from_f32(-1e30f);
  CHECK(mxfp_bf16_dot(Big, Opp, 2) == 0.0f, "no overflow in between");
  CHECK(mxfp_bf16_dot(Big, Big, 2) == INFINITY, "overflow of the result");
  CHECK(mxfp_bf16_gemm_f32(NULL, 0, NULL, 0, 5, C) == MXFP_OK, "empty");
  CHECK(mxfp_bf16_gemm_f32(X, 1, X, 1, 3, NULL) == MXFP_ERR_ARGUMENT, "null");
}

// The ordinary product a * b: for bfloat16 directly, and for the block
// formats with the second operand quantized down its columns.
static void test_ab_products(void) {
  enum { M = 5, K = 96, N = 7 };
  static float A[M * K], B[K * N], BT[N * K], C[M * N], Want[M * N];
  static uint16_t AH[M * K], BH[K * N], BTH[N * K];
  for (int I = 0; I < M * K; ++I) {
    AH[I] = mxfp_bf16_from_f32(rnd_normal());
    A[I] = mxfp_bf16_to_f32(AH[I]);
  }
  for (int I = 0; I < K * N; ++I) {
    BH[I] = mxfp_bf16_from_f32(rnd_normal() * 3.0f);
    B[I] = mxfp_bf16_to_f32(BH[I]);
  }
  for (int R = 0; R < K; ++R)
    for (int Cc = 0; Cc < N; ++Cc) {
      BT[Cc * K + R] = B[R * N + Cc];
      BTH[Cc * K + R] = BH[R * N + Cc];
    }

  // bfloat16: a * b is a * transpose(transpose(b)), and close to the product
  // of the values in double.
  CHECK(mxfp_bf16_matmul_f32(AH, M, K, BH, N, C) == MXFP_OK, "bf16 matmul");
  mxfp_bf16_gemm_f32(AH, M, BTH, N, K, Want);
  CHECK(!memcmp(C, Want, sizeof(C)), "bf16 a * b");
  for (int I = 0; I < M; ++I)
    for (int J = 0; J < N; ++J) {
      double S = 0, Mag = 0;
      for (int X = 0; X < K; ++X) {
        S += (double)A[I * K + X] * B[X * N + J];
        Mag += fabs((double)A[I * K + X] * B[X * N + J]);
      }
      CHECK(fabs(C[I * N + J] - S) <= 1e-6 * Mag, "bf16 c[%d][%d]", I, J);
    }
  memset(C, 0, sizeof(C));
  mxfp_rt_bf16_matmul_f32(AH, M, K, BH, N, C);
  CHECK(!memcmp(C, Want, sizeof(C)), "bf16 rt matmul");
  memset(C, 0, sizeof(C));
  mxfp_rt_bf16_gemm_f32(AH, M, BTH, N, K, C);
  CHECK(!memcmp(C, Want, sizeof(C)), "bf16 rt gemm");

  // Block formats: quantizing the transpose is quantizing the transposed
  // floats, from float and from bfloat16, and the product with it is a * b
  // of the decoded operands.
  for (int F = 0; F < MXFP_FORMAT_COUNT; ++F) {
    const mxfp_format_info *Info = mxfp_get_format_info((mxfp_format)F);
    static uint8_t AD[M * K], AS[M * K], BD[N * K], BS[N * K], BD2[N * K],
        BS2[N * K];
    static float DA[M * K], DB[N * K];
    float AG = 1, BG = 1, BG2 = 1;
    mxfp_quantize_options Opt = {MXFP_ROUND_NEAREST_EVEN, 0, F % 2 ? 4 : 0};
    mxfp_quantize_f32((mxfp_format)F, A, M, K, AD, AS, &AG, NULL);
    CHECK(mxfp_quantize_transposed_f32((mxfp_format)F, B, K, N, BD, BS, &BG,
                                       &Opt) == MXFP_OK,
          "%s: quantize transposed", Info->name);
    mxfp_quantize_f32((mxfp_format)F, BT, N, K, BD2, BS2, &BG2, &Opt);
    size_t Bytes = N * mxfp_data_bytes((mxfp_format)F, K);
    size_t NS = N * mxfp_scale_count((mxfp_format)F, K);
    CHECK(!memcmp(BD, BD2, Bytes) && !memcmp(BS, BS2, NS) && BG == BG2,
          "%s: the transpose's bytes", Info->name);
    memset(BD2, 0, Bytes);
    mxfp_quantize_transposed_bf16((mxfp_format)F, BH, K, N, BD2, BS2, &BG2,
                                  &Opt);
    CHECK(!memcmp(BD, BD2, Bytes) && !memcmp(BS, BS2, NS) && BG == BG2,
          "%s: from bfloat16", Info->name);
    memset(BD2, 0, Bytes);
    BG2 = mxfp_rt_quantize_transposed_f32(F, B, K, N, BD2, BS2, 0, 0,
                                          Opt.tile_rows);
    CHECK(!memcmp(BD, BD2, Bytes) && !memcmp(BS, BS2, NS) && BG == BG2,
          "%s: rt", Info->name);

    mxfp_tensor TA = {(mxfp_format)F, AD, AS, AG, M, K};
    mxfp_tensor TB = {(mxfp_format)F, BD, BS, BG, N, K};
    CHECK(mxfp_gemm_f32(&TA, &TB, C) == MXFP_OK, "%s: gemm", Info->name);
    mxfp_dequantize_f32((mxfp_format)F, AD, AS, AG, M, K, DA);
    mxfp_dequantize_f32((mxfp_format)F, BD, BS, BG, N, K, DB); // n rows of k
    for (int I = 0; I < M; ++I)
      for (int J = 0; J < N; ++J) {
        double S = 0, Mag = 0;
        for (int X = 0; X < K; ++X) { // decoded b[x][j] is DB[j][x]
          S += (double)DA[I * K + X] * DB[J * K + X];
          Mag += fabs((double)DA[I * K + X] * DB[J * K + X]);
        }
        CHECK(fabs(C[I * N + J] - S) <= 1e-5 * Mag + 1e-30,
              "%s: a * b at %d, %d", Info->name, I, J);
        // And the decoded b is close to b itself, element for element.
        CHECK(fabsf(DB[J * K + I] - B[I * N + J]) <= 4.0f, "%s: b", Info->name);
      }
  }
  CHECK(mxfp_bf16_matmul_f32(AH, M, K, BH, N, NULL) == MXFP_ERR_ARGUMENT,
        "null");

  // bfloat16 matrices kept for products, without an accelerator: the same
  // bits as the ordinary functions, also when a result is rounded to
  // bfloat16 and multiplied again.
  void *HA = mxfp_rt_bf16_to_device(AH, M, K);
  void *HB = mxfp_rt_bf16_to_device(BTH, N, K);
  void *HV = mxfp_rt_device_bf16_gemm(HA, HB);
  memset(C, 0, sizeof(C));
  mxfp_rt_values_to_host(HV, C);
  CHECK(!memcmp(C, Want, sizeof(C)), "kept bf16 product");
  void *HR = mxfp_rt_values_to_bf16(HV); // M rows of N
  static uint16_t RH[M * N];
  static float RR[M * M], RWant[M * M];
  mxfp_bf16_from_f32_n(Want, M * N, RH);
  mxfp_bf16_gemm_f32(RH, M, RH, M, N, RWant);
  void *HV2 = mxfp_rt_device_bf16_gemm(HR, HR);
  mxfp_rt_values_to_host(HV2, RR);
  CHECK(!memcmp(RR, RWant, sizeof(RR)), "chained bf16 product");
  mxfp_rt_values_release(HV);
  mxfp_rt_values_release(HV2);
  mxfp_rt_bf16_release(HR);
  mxfp_rt_bf16_release(HA);
  mxfp_rt_bf16_release(HB);
  mxfp_rt_bf16_release(NULL);
}

int main(void) {
  test_ab_products();
  test_bf16_products();
  test_accelerator();
  test_block128_and_tiles();
  test_rt();
  test_swizzle();
  test_kernels();
  test_elements();
  test_stochastic();
  test_e8m0();
  test_bf16();
  test_layout();
  test_nvfp4_recipe();
  test_zero_and_special();
  test_round_trip();
  test_products();
  printf("%d checks, %d failed\n", Checks, Failures);
  return Failures != 0;
}
