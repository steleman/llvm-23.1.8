//===-- mxfp.c - Portable reference implementation of libmxfp -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Everything here is plain C on integers, float and double, with no library
// calls beyond memcpy, so that it behaves identically on every target.  It
// is the definition that target-specific kernels are checked against.
//
// The quantization recipes follow the NVFP4 paper ("Pretraining Large
// Language Models with NVFP4", appendix B) and the order of floating-point
// operations in NVIDIA Transformer Engine, so that the same input gives the
// same bytes.  Element encodings follow the CUDA fp4/fp8 conversions:
// round to nearest even, saturate to the largest finite value.
//
//===----------------------------------------------------------------------===//

#include "mxfp/mxfp.h"
#include "mxfp_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FLT_MAX_ 3.40282346638528859811704183484516925e+38F

static const mxfp_format_info Formats[] = {
    {"mxfp8-e4m3", MXFP_ELEM_E4M3, MXFP_SCALE_E8M0, 8, 32, 0, 448.0f},
    {"mxfp8-e5m2", MXFP_ELEM_E5M2, MXFP_SCALE_E8M0, 8, 32, 0, 57344.0f},
    {"mxfp4", MXFP_ELEM_E2M1, MXFP_SCALE_E8M0, 4, 32, 0, 6.0f},
    {"nvfp4", MXFP_ELEM_E2M1, MXFP_SCALE_E4M3, 4, 16, 1, 6.0f},
    {"fp8-e4m3", MXFP_ELEM_E4M3, MXFP_SCALE_NONE, 8, 0, 1, 448.0f},
    {"fp8-e5m2", MXFP_ELEM_E5M2, MXFP_SCALE_NONE, 8, 0, 1, 57344.0f},
    {"fp8-b128-e4m3", MXFP_ELEM_E4M3, MXFP_SCALE_E8M0, 8, 128, 0, 448.0f},
    {"fp8-b128-e5m2", MXFP_ELEM_E5M2, MXFP_SCALE_E8M0, 8, 128, 0, 57344.0f},
};

// The kernel set in use; see "Kernel selection" below.
static const mxfp_kernels *kernels(void);

const mxfp_format_info *mxfp_get_format_info(mxfp_format fmt) {
  if ((unsigned)fmt >= sizeof(Formats) / sizeof(Formats[0]))
    return NULL;
  return &Formats[fmt];
}

size_t mxfp_data_bytes(mxfp_format fmt, size_t n) {
  const mxfp_format_info *I = mxfp_get_format_info(fmt);
  if (!I)
    return 0;
  return I->element_bits == 4 ? n / 2 + (n & 1) : n;
}

size_t mxfp_scale_count(mxfp_format fmt, size_t n) {
  const mxfp_format_info *I = mxfp_get_format_info(fmt);
  if (!I || !I->block_size)
    return 0;
  return n / I->block_size + (n % I->block_size != 0);
}

//===----------------------------------------------------------------------===//
// Bit access and small helpers
//===----------------------------------------------------------------------===//

static uint32_t f32_bits(float F) {
  uint32_t U;
  memcpy(&U, &F, sizeof(U));
  return U;
}

static float f32_from_bits(uint32_t U) {
  float F;
  memcpy(&F, &U, sizeof(F));
  return F;
}

static double f64_from_bits(uint64_t U) {
  double D;
  memcpy(&D, &U, sizeof(D));
  return D;
}

// 2^E for -1022 <= E <= 1023.
static double pow2(int E) { return f64_from_bits((uint64_t)(E + 1023) << 52); }

static int f32_is_nan(float F) {
  return (f32_bits(F) & 0x7fffffffu) > 0x7f800000u;
}

static float f32_abs(float F) {
  return f32_from_bits(f32_bits(F) & 0x7fffffffu);
}

// fminf as CUDA and C define it: a NaN operand loses.
static float f32_min(float A, float B) {
  if (f32_is_nan(A))
    return B;
  if (f32_is_nan(B))
    return A;
  return A < B ? A : B;
}

//===----------------------------------------------------------------------===//
// Element encodings
//===----------------------------------------------------------------------===//

const mxfp_elem_desc mxfp_elem_descs[3] = {
    {2, 1, 1, 0x7, 0, 0x100, 0},        // E2M1: 6 = 1.5 * 2^2
    {4, 3, 7, 0x7e, 0x7f, 0x7f, 0x7e},  // E4M3: 448 = 1.75 * 2^8
    {5, 2, 15, 0x7b, 0x7e, 0x7c, 0x7c}, // E5M2: 57344 = 1.75 * 2^15
};

uint8_t mxfp_encode_element(mxfp_element E, float X, mxfp_rounding Rounding,
                            uint8_t RBits) {
  if ((unsigned)E >= 3)
    return 0;
  const mxfp_elem_desc *D = &mxfp_elem_descs[E];
  uint8_t SignBit = (uint8_t)(1u << (D->ExpBits + D->MantBits));
  uint32_t Bits = f32_bits(X);
  uint8_t Sign = (Bits >> 31) ? SignBit : 0;
  uint32_t Abs = Bits & 0x7fffffffu;

  if (Abs > 0x7f800000u) // NaN
    return D->NaNCode ? (uint8_t)(Sign | D->NaNCode) : D->MaxCode;
  if (Abs == 0)
    return Sign;
  if (Abs == 0x7f800000u)
    return (uint8_t)(Sign | D->MaxCode);

  // The exponent the result would have without rounding, but not below the
  // format's smallest one: values under it are subnormal there.
  int EMin = 1 - D->Bias;
  int Exp = (int)(Abs >> 23) - 127;
  if (Exp < EMin)
    Exp = EMin;
  if (Exp > 64) // far above every format's range
    return (uint8_t)(Sign | D->MaxCode);

  // Significand in units of the last place: exact, a power-of-two scaling.
  double Q = (double)f32_from_bits(Abs) * pow2(D->MantBits - Exp);
  uint32_t N = (uint32_t)Q; // < 2^(MantBits + 1)
  double Frac = Q - (double)N;
  if (Rounding == MXFP_ROUND_STOCHASTIC) {
    // Add random bits below the last place and truncate.
    if ((uint32_t)(Frac * 256.0) + RBits >= 256u)
      ++N;
  } else if (Frac > 0.5 || (Frac == 0.5 && (N & 1))) {
    ++N;
  }

  uint32_t Implicit = 1u << D->MantBits;
  if (N == 2 * Implicit) { // carried into the next binade
    N = Implicit;
    ++Exp;
  }
  uint32_t Code;
  if (N < Implicit) // subnormal (Exp is EMin)
    Code = N;
  else
    Code = ((uint32_t)(Exp + D->Bias) << D->MantBits) | (N - Implicit);
  if (Code > D->MaxCode)
    Code = D->MaxCode;
  return (uint8_t)(Sign | Code);
}

float mxfp_decode_element(mxfp_element E, uint8_t Code) {
  if ((unsigned)E >= 3)
    return 0.0f;
  const mxfp_elem_desc *D = &mxfp_elem_descs[E];
  uint32_t SignBit = 1u << (D->ExpBits + D->MantBits);
  uint32_t Sign = (Code & SignBit) ? 0x80000000u : 0;
  uint32_t Mag = Code & (SignBit - 1);
  uint32_t ExpField = Mag >> D->MantBits;
  uint32_t Mant = Mag & ((1u << D->MantBits) - 1);

  if (D->NaNCode && ExpField == (1u << D->ExpBits) - 1) {
    // E5M2 has Inf and NaNs here; E4M3 only the all-ones NaN.
    if (E == MXFP_ELEM_E5M2)
      return f32_from_bits(Sign | 0x7f800000u | (Mant ? 0x00400000u : 0));
    if (Mag == D->NaNCode)
      return f32_from_bits(Sign | 0x7fc00000u);
  }
  if (ExpField == 0) // zero or subnormal: Mant * 2^(1 - Bias - MantBits)
    return f32_from_bits(
        Sign | f32_bits((float)Mant * (float)pow2(1 - D->Bias - D->MantBits)));
  return f32_from_bits(Sign | ((ExpField - (uint32_t)D->Bias + 127u) << 23) |
                       (Mant << (23 - D->MantBits)));
}

// Every code of every element format, decoded once when the library is
// loaded: the inner loops look values up here.
static float DecodeTable[3][256];

// The same as doubles, for rows decoded ahead of a matrix product.
static double DecodeTableF64[3][256];

__attribute__((constructor)) static void init_decode_table(void) {
  for (int E = 0; E < 3; ++E)
    for (int C = 0; C < 256; ++C) {
      DecodeTable[E][C] = mxfp_decode_element((mxfp_element)E, (uint8_t)C);
      DecodeTableF64[E][C] = (double)DecodeTable[E][C];
    }
}

uint8_t mxfp_e8m0_from_f32(float X) {
  uint32_t Abs = f32_bits(X) & 0x7fffffffu;
  if (Abs > 0x7f800000u)
    return 255;
  if (Abs == 0x7f800000u)
    return 254;
  uint32_t Code = Abs >> 23; // 2^(Code - 127), rounded down
  // Round up unless X is a power of two; nothing below 2^-127 rounds up.
  if ((Abs & 0x007fffffu) && Abs > 0x00400000u)
    ++Code;
  return Code > 254 ? 254 : (uint8_t)Code;
}

float mxfp_e8m0_to_f32(uint8_t Code) {
  if (Code == 255)
    return f32_from_bits(0x7fc00000u);
  if (Code == 0)
    return f32_from_bits(0x00400000u); // 2^-127 is subnormal
  return f32_from_bits((uint32_t)Code << 23);
}

// 1 / mxfp_e8m0_to_f32(Code).
static float e8m0_reciprocal(uint8_t Code) {
  if (Code == 255)
    return f32_from_bits(0x7fc00000u);
  if (Code == 254)
    return f32_from_bits(0x00400000u);
  return f32_from_bits((uint32_t)(254 - Code) << 23);
}

//===----------------------------------------------------------------------===//
// bfloat16
//===----------------------------------------------------------------------===//

uint16_t mxfp_bf16_from_f32(float X) {
  uint32_t Bits = f32_bits(X);
  if ((Bits & 0x7fffffffu) > 0x7f800000u)
    return (uint16_t)((Bits >> 16) | 0x0040u); // quiet the NaN
  // Round to nearest even; a carry out of the significand is correct as is,
  // and overflows into infinity.
  Bits += 0x7fffu + ((Bits >> 16) & 1);
  return (uint16_t)(Bits >> 16);
}

float mxfp_bf16_to_f32(uint16_t X) { return f32_from_bits((uint32_t)X << 16); }

void mxfp_bf16_from_f32_n(const float *Src, size_t N, uint16_t *Dst) {
  for (size_t I = 0; I < N; ++I)
    Dst[I] = mxfp_bf16_from_f32(Src[I]);
}

void mxfp_bf16_to_f32_n(const uint16_t *Src, size_t N, float *Dst) {
  for (size_t I = 0; I < N; ++I)
    Dst[I] = mxfp_bf16_to_f32(Src[I]);
}

//===----------------------------------------------------------------------===//
// Element access
//===----------------------------------------------------------------------===//

static uint8_t get_code(const mxfp_format_info *I, const uint8_t *Data,
                        size_t Idx) {
  if (I->element_bits == 8)
    return Data[Idx];
  return (Data[Idx >> 1] >> ((Idx & 1) * 4)) & 0xf;
}

//===----------------------------------------------------------------------===//
// Random bits for stochastic rounding (splitmix64)
//===----------------------------------------------------------------------===//

typedef struct Rng {
  uint64_t State;
  uint64_t Pool;
  unsigned Left; // bytes left in Pool
} Rng;

static uint64_t rng_next(Rng *R) {
  uint64_t Z = (R->State += 0x9e3779b97f4a7c15ull);
  Z = (Z ^ (Z >> 30)) * 0xbf58476d1ce4e5b9ull;
  Z = (Z ^ (Z >> 27)) * 0x94d049bb133111ebull;
  return Z ^ (Z >> 31);
}

// The next N random bytes: each 64-bit output, low byte first.
static void rng_fill(Rng *R, uint8_t *Out, size_t N) {
  size_t I = 0;
  for (; I < N && R->Left; ++I, --R->Left, R->Pool >>= 8)
    Out[I] = (uint8_t)R->Pool;
  for (; I + 8 <= N; I += 8) {
    uint64_t Z = rng_next(R);
    for (int B = 0; B < 8; ++B)
      Out[I + B] = (uint8_t)(Z >> (8 * B));
  }
  if (I < N) {
    R->Pool = rng_next(R);
    R->Left = 8;
    for (; I < N; ++I, --R->Left, R->Pool >>= 8)
      Out[I] = (uint8_t)R->Pool;
  }
}

//===----------------------------------------------------------------------===//
// Quantization
//===----------------------------------------------------------------------===//

// Rows are converted in pieces: up to MaxBlocks whole blocks at a time, or
// MaxRun elements of a format without blocks, or the short last block of a
// row.  No piece is longer than MaxRun.
enum { MaxBlocks = 64, MaxRun = 2048 };

// Splits what is left of a row, Left > 0 elements, for a format with blocks
// of Block elements (0 if it has none): *NB runs of *Run elements.
static void next_piece(size_t Left, size_t Block, size_t *NB, size_t *Run) {
  if (!Block) {
    *NB = 1;
    *Run = Left < MaxRun ? Left : MaxRun;
  } else if (Left >= Block) {
    size_t Most = MaxRun / Block < MaxBlocks ? MaxRun / Block : MaxBlocks;
    *NB = Left / Block < Most ? Left / Block : Most;
    *Run = Block;
  } else {
    *NB = 1;
    *Run = Left;
  }
}

// The source is read through this so that float and bfloat16 inputs share
// one implementation.  bfloat16 to float is exact.
typedef struct Source {
  const float *F32;
  const uint16_t *BF16;
} Source;

// N <= MaxRun elements starting at First, as floats; Tmp is used if they
// have to be converted.
static const float *src_run(const Source *S, size_t First, size_t N,
                            float *Tmp) {
  if (S->F32)
    return S->F32 + First;
  for (size_t I = 0; I < N; ++I)
    Tmp[I] = mxfp_bf16_to_f32(S->BF16[First + I]);
  return Tmp;
}

// Largest magnitude of the whole source; NaNs are ignored.
static float src_amax(const mxfp_kernels *K, const Source *S, size_t N) {
  float Tmp[MaxRun], Max = 0.0f, A;
  if (S->F32) {
    if (N)
      K->amax_f32(S->F32, 1, N, &Max);
    return Max;
  }
  for (size_t First = 0; First < N; First += MaxRun) {
    size_t Run = N - First < MaxRun ? N - First : MaxRun;
    K->amax_f32(src_run(S, First, Run, Tmp), 1, Run, &A);
    if (A > Max)
      Max = A;
  }
  return Max;
}

// The global scale: maps the tensor's largest magnitude to the largest value
// a block can hold.  Enc is what encoding multiplies by, Dec its reciprocal.
static void global_scales(const mxfp_format_info *I, float AMax, float *Enc,
                          float *Dec) {
  float Range =
      I->scale == MXFP_SCALE_E4M3 ? 448.0f * I->element_max : I->element_max;
  *Enc = f32_min(Range / AMax, FLT_MAX_);
  if (AMax == 0.0f || *Enc == 0.0f)
    *Enc = 1.0f;
  *Dec = (float)(1.0 / (double)*Enc);
}

// The scales of N blocks from their largest magnitudes, and the factors that
// move the elements of each block into the element range.
static void block_scales(const mxfp_format_info *I, const float *AMax, size_t N,
                         float GlobalEnc, float GlobalDec, uint8_t *Scales,
                         float *Enc) {
  float MaxRcp = 1.0f / I->element_max;
  if (I->scale == MXFP_SCALE_E8M0) {
    for (size_t J = 0; J < N; ++J) {
      uint8_t S = mxfp_e8m0_from_f32(AMax[J] * MaxRcp);
      Scales[J] = S;
      Enc[J] = e8m0_reciprocal(S);
    }
    return;
  }
  for (size_t J = 0; J < N; ++J) { // E4M3
    float Dec = AMax[J] * (GlobalEnc * MaxRcp);
    uint8_t S = mxfp_encode_element(MXFP_ELEM_E4M3, f32_min(Dec, FLT_MAX_),
                                    MXFP_ROUND_NEAREST_EVEN, 0);
    Scales[J] = S;
    Enc[J] =
        f32_min(1.0f / (DecodeTable[MXFP_ELEM_E4M3][S] * GlobalDec), FLT_MAX_);
  }
}

int mxfp_scales_from_amax(mxfp_format Fmt, const float *BlockAMax,
                          size_t NBlocks, float TensorAMax, uint8_t *Scales,
                          float *Factors, float *Global) {
  const mxfp_format_info *I = mxfp_get_format_info(Fmt);
  if (!I)
    return MXFP_ERR_FORMAT;
  if (!Factors || (I->block_size && NBlocks && (!BlockAMax || !Scales)))
    return MXFP_ERR_ARGUMENT;
  float GlobalEnc = 1.0f, GlobalDec = 1.0f;
  if (I->has_global_scale)
    global_scales(I, TensorAMax, &GlobalEnc, &GlobalDec);
  if (Global)
    *Global = GlobalDec;
  if (I->block_size)
    block_scales(I, BlockAMax, NBlocks, GlobalEnc, GlobalDec, Scales, Factors);
  else
    Factors[0] = GlobalEnc;
  return MXFP_OK;
}

static int quantize(mxfp_format Fmt, const Source *Src, size_t Rows,
                    size_t Cols, uint8_t *Data, uint8_t *Scales, float *Global,
                    const mxfp_quantize_options *Options) {
  const mxfp_format_info *I = mxfp_get_format_info(Fmt);
  if (!I)
    return MXFP_ERR_FORMAT;
  if (!Data || (I->block_size && !Scales) || (I->has_global_scale && !Global))
    return MXFP_ERR_ARGUMENT;
  if ((Rows && Cols) && !Src->F32 && !Src->BF16)
    return MXFP_ERR_ARGUMENT;

  mxfp_rounding Rounding =
      Options ? Options->rounding : MXFP_ROUND_NEAREST_EVEN;
  if (Rounding != MXFP_ROUND_NEAREST_EVEN && Rounding != MXFP_ROUND_STOCHASTIC)
    return MXFP_ERR_ARGUMENT;
  Rng R = {Options ? Options->seed : 0, 0, 0};
  const mxfp_kernels *K = kernels();

  // The global scale: maps the tensor's largest magnitude to the largest
  // value a block can hold.  Decoding multiplies by its reciprocal.
  float GlobalEnc = 1.0f, GlobalDec = 1.0f;
  if (I->has_global_scale) {
    global_scales(I, src_amax(K, Src, Rows * Cols), &GlobalEnc, &GlobalDec);
    *Global = GlobalDec;
  }

  size_t RowBytes = mxfp_data_bytes(Fmt, Cols);
  size_t RowScales = mxfp_scale_count(Fmt, Cols);
  float Tmp[MaxRun], AMax[MaxBlocks], Enc[MaxBlocks];
  uint8_t Codes[MaxRun], RBits[MaxRun];

  // With scales shared down the rows: the largest magnitude of each block
  // over the rows of the current group.
  size_t Tile = Options && I->block_size ? Options->tile_rows : 0;
  float *TileAMax = NULL;
  if (Tile > 1 && RowScales) {
    TileAMax = malloc(RowScales * sizeof(float));
    if (!TileAMax)
      return MXFP_ERR_MEMORY;
  }

  for (size_t Row = 0; Row < Rows; ++Row) {
    if (TileAMax && Row % Tile == 0) {
      for (size_t B = 0; B < RowScales; ++B)
        TileAMax[B] = 0.0f;
      for (size_t R = Row; R < Rows && R < Row + Tile; ++R)
        for (size_t Col = 0, B = 0, NB, Run; Col < Cols;
             Col += NB * Run, B += NB) {
          next_piece(Cols - Col, I->block_size, &NB, &Run);
          K->amax_f32(src_run(Src, R * Cols + Col, NB * Run, Tmp), NB, Run,
                      AMax);
          for (size_t J = 0; J < NB; ++J)
            if (AMax[J] > TileAMax[B + J])
              TileAMax[B + J] = AMax[J];
        }
    }
    uint8_t *RowData = Data + Row * RowBytes;
    uint8_t *RowScale = Scales ? Scales + Row * RowScales : NULL;
    for (size_t Col = 0, B = 0, NB, Run; Col < Cols; Col += NB * Run, B += NB) {
      next_piece(Cols - Col, I->block_size, &NB, &Run);
      size_t N = NB * Run;
      const float *X = src_run(Src, Row * Cols + Col, N, Tmp);

      // The factor that moves each block into the element range.
      if (I->block_size) {
        if (TileAMax)
          memcpy(AMax, TileAMax + B, NB * sizeof(float));
        else
          K->amax_f32(X, NB, Run, AMax);
        block_scales(I, AMax, NB, GlobalEnc, GlobalDec, RowScale + B, Enc);
      } else {
        Enc[0] = GlobalEnc;
      }

      // One random byte per element, in element order.
      const uint8_t *RB = NULL;
      if (Rounding == MXFP_ROUND_STOCHASTIC) {
        rng_fill(&R, RBits, N);
        RB = RBits;
      }

      if (I->element_bits == 8) {
        K->encode_f32(I->element, X, NB, Run, Enc, RB, RowData + Col);
      } else {
        // Two elements per byte, the first in the low nibble; the unused
        // nibble of an odd-length row is zero.  Blocks start on a byte.
        K->encode_f32(I->element, X, NB, Run, Enc, RB, Codes);
        uint8_t *Out = RowData + Col / 2;
        for (size_t J = 0; J < N / 2; ++J)
          Out[J] = (uint8_t)(Codes[2 * J] | (Codes[2 * J + 1] << 4));
        if (N & 1)
          Out[N / 2] = Codes[N - 1];
      }
    }
  }
  free(TileAMax);
  return MXFP_OK;
}

int mxfp_quantize_f32(mxfp_format Fmt, const float *Src, size_t Rows,
                      size_t Cols, uint8_t *Data, uint8_t *Scales,
                      float *Global, const mxfp_quantize_options *Options) {
  Source S = {Src, NULL};
  return quantize(Fmt, &S, Rows, Cols, Data, Scales, Global, Options);
}

int mxfp_quantize_bf16(mxfp_format Fmt, const uint16_t *Src, size_t Rows,
                       size_t Cols, uint8_t *Data, uint8_t *Scales,
                       float *Global, const mxfp_quantize_options *Options) {
  Source S = {NULL, Src};
  return quantize(Fmt, &S, Rows, Cols, Data, Scales, Global, Options);
}

//===----------------------------------------------------------------------===//
// Dequantization
//===----------------------------------------------------------------------===//

// The factor that decoding block B of a row multiplies by.
static float block_scale(const mxfp_format_info *I, const uint8_t *RowScales,
                         size_t B, float Global) {
  switch (I->scale) {
  case MXFP_SCALE_E8M0:
    return mxfp_e8m0_to_f32(RowScales[B]);
  case MXFP_SCALE_E4M3:
    return DecodeTable[MXFP_ELEM_E4M3][RowScales[B]] * Global;
  default:
    return Global;
  }
}

static int dequantize(mxfp_format Fmt, const uint8_t *Data,
                      const uint8_t *Scales, float Global, size_t Rows,
                      size_t Cols, float *F32, uint16_t *BF16) {
  const mxfp_format_info *I = mxfp_get_format_info(Fmt);
  if (!I)
    return MXFP_ERR_FORMAT;
  if (!Data || (I->block_size && !Scales) || (!F32 && !BF16))
    return MXFP_ERR_ARGUMENT;
  const mxfp_kernels *K = kernels();

  size_t RowBytes = mxfp_data_bytes(Fmt, Cols);
  size_t RowScales = mxfp_scale_count(Fmt, Cols);
  float Tmp[MaxRun], Dec[MaxBlocks];
  uint8_t Codes[MaxRun];
  for (size_t Row = 0; Row < Rows; ++Row) {
    const uint8_t *RowData = Data + Row * RowBytes;
    const uint8_t *RowScale = Scales ? Scales + Row * RowScales : NULL;
    for (size_t Col = 0, B = 0, NB, Run; Col < Cols; Col += NB * Run, B += NB) {
      next_piece(Cols - Col, I->block_size, &NB, &Run);
      size_t N = NB * Run;
      for (size_t J = 0; J < NB; ++J)
        Dec[J] = block_scale(I, RowScale, B + J, Global);
      const uint8_t *C = RowData + Col;
      if (I->element_bits == 4) {
        const uint8_t *In = RowData + Col / 2;
        for (size_t J = 0; J < N / 2; ++J) {
          Codes[2 * J] = In[J] & 0xf;
          Codes[2 * J + 1] = In[J] >> 4;
        }
        if (N & 1)
          Codes[N - 1] = In[N / 2] & 0xf;
        C = Codes;
      }
      if (F32) {
        K->decode_f32(I->element, C, NB, Run, Dec, F32 + Row * Cols + Col);
      } else {
        K->decode_f32(I->element, C, NB, Run, Dec, Tmp);
        for (size_t J = 0; J < N; ++J)
          BF16[Row * Cols + Col + J] = mxfp_bf16_from_f32(Tmp[J]);
      }
    }
  }
  return MXFP_OK;
}

int mxfp_dequantize_f32(mxfp_format Fmt, const uint8_t *Data,
                        const uint8_t *Scales, float Global, size_t Rows,
                        size_t Cols, float *Dst) {
  return dequantize(Fmt, Data, Scales, Global, Rows, Cols, Dst, NULL);
}

int mxfp_dequantize_bf16(mxfp_format Fmt, const uint8_t *Data,
                         const uint8_t *Scales, float Global, size_t Rows,
                         size_t Cols, uint16_t *Dst) {
  return dequantize(Fmt, Data, Scales, Global, Rows, Cols, NULL, Dst);
}

//===----------------------------------------------------------------------===//
// Scale layout for GPU matrix products
//===----------------------------------------------------------------------===//

enum { SwizzleRows = 128, SwizzleScales = 4 };

static size_t round_up(size_t N, size_t To) { return (N + To - 1) / To * To; }

size_t mxfp_swizzled_scale_bytes(size_t Rows, size_t ScalesPerRow) {
  return round_up(Rows, SwizzleRows) * round_up(ScalesPerRow, SwizzleScales);
}

// Offset of the scale of (Row, Scale) when a row of tiles holds TilesPerRow.
static size_t swizzled_offset(size_t Row, size_t Scale, size_t TilesPerRow) {
  size_t Tile = Row / SwizzleRows * TilesPerRow + Scale / SwizzleScales;
  size_t R = Row % SwizzleRows;
  return Tile * (SwizzleRows * SwizzleScales) + (R % 32) * 16 + (R / 32) * 4 +
         Scale % SwizzleScales;
}

int mxfp_swizzle_scales(const uint8_t *Scales, size_t Rows, size_t ScalesPerRow,
                        uint8_t *Out) {
  if (!Out || (!Scales && Rows && ScalesPerRow))
    return MXFP_ERR_ARGUMENT;
  size_t TilesPerRow = round_up(ScalesPerRow, SwizzleScales) / SwizzleScales;
  memset(Out, 0, mxfp_swizzled_scale_bytes(Rows, ScalesPerRow));
  for (size_t Row = 0; Row < Rows; ++Row)
    for (size_t S = 0; S < ScalesPerRow; ++S)
      Out[swizzled_offset(Row, S, TilesPerRow)] =
          Scales[Row * ScalesPerRow + S];
  return MXFP_OK;
}

int mxfp_unswizzle_scales(const uint8_t *Swizzled, size_t Rows,
                          size_t ScalesPerRow, uint8_t *Out) {
  if ((!Out || !Swizzled) && Rows && ScalesPerRow)
    return MXFP_ERR_ARGUMENT;
  size_t TilesPerRow = round_up(ScalesPerRow, SwizzleScales) / SwizzleScales;
  for (size_t Row = 0; Row < Rows; ++Row)
    for (size_t S = 0; S < ScalesPerRow; ++S)
      Out[Row * ScalesPerRow + S] =
          Swizzled[swizzled_offset(Row, S, TilesPerRow)];
  return MXFP_OK;
}

//===----------------------------------------------------------------------===//
// Products
//===----------------------------------------------------------------------===//

// E2M1 values times two: small integers, so a block of products sums exactly.
const int8_t mxfp_e2m1_x2[16] = {0, 1,  2,  3,  4,  6,  8,  12,
                                 0, -1, -2, -3, -4, -6, -8, -12};

//--- The portable kernels ---------------------------------------------------//

static void ref_amax_f32(const float *X, size_t NBlocks, size_t Block,
                         float *Out) {
  for (size_t B = 0; B < NBlocks; ++B, X += Block) {
    float Max = 0.0f;
    for (size_t I = 0; I < Block; ++I) {
      float A = f32_abs(X[I]);
      if (A > Max)
        Max = A;
    }
    Out[B] = Max;
  }
}

static void ref_encode_f32(mxfp_element E, const float *X, size_t NBlocks,
                           size_t Block, const float *Scales,
                           const uint8_t *RBits, uint8_t *Codes) {
  for (size_t B = 0, I = 0; B < NBlocks; ++B)
    for (size_t End = I + Block; I < End; ++I)
      Codes[I] = mxfp_encode_element(E, X[I] * Scales[B],
                                     RBits ? MXFP_ROUND_STOCHASTIC
                                           : MXFP_ROUND_NEAREST_EVEN,
                                     RBits ? RBits[I] : 0);
}

static void ref_decode_f32(mxfp_element E, const uint8_t *Codes, size_t NBlocks,
                           size_t Block, const float *Scales, float *Out) {
  const float *Table = DecodeTable[E];
  for (size_t B = 0, I = 0; B < NBlocks; ++B)
    for (size_t End = I + Block; I < End; ++I)
      Out[I] = Table[Codes[I]] * Scales[B];
}

static void ref_fp4_block_sums(const uint8_t *A, const uint8_t *B,
                               size_t NBlocks, size_t BlockBytes,
                               int32_t *Out) {
  for (size_t Blk = 0; Blk < NBlocks; ++Blk) {
    int32_t Acc = 0;
    for (size_t I = Blk * BlockBytes; I < (Blk + 1) * BlockBytes; ++I)
      Acc += mxfp_e2m1_x2[A[I] & 0xf] * mxfp_e2m1_x2[B[I] & 0xf] +
             mxfp_e2m1_x2[A[I] >> 4] * mxfp_e2m1_x2[B[I] >> 4];
    Out[Blk] = Acc;
  }
}

static void ref_e4m3_block_sums(const uint8_t *A, const uint8_t *B,
                                size_t NBlocks, double *Out) {
  for (size_t Blk = 0; Blk < NBlocks; ++Blk) {
    double Acc = 0.0;
    for (size_t I = Blk * 32; I < (Blk + 1) * 32; ++I)
      Acc += (double)DecodeTable[MXFP_ELEM_E4M3][A[I]] *
             (double)DecodeTable[MXFP_ELEM_E4M3][B[I]];
    Out[Blk] = Acc;
  }
}

// The sum of N <= 32 products in the order that mxfp_internal.h defines.
static double block_sum8(const double *A, const double *B, size_t N) {
  double L[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (size_t I = 0; I < N; ++I)
    L[I & 7] += A[I] * B[I];
  return mxfp_combine8(L);
}

static void ref_f64_block_sums(const double *A, const double *B, size_t NBlocks,
                               double *Out) {
  for (size_t Blk = 0; Blk < NBlocks; ++Blk)
    Out[Blk] = block_sum8(A + Blk * 32, B + Blk * 32, 32);
}

const mxfp_kernels mxfp_kernels_reference = {"reference",
                                             ref_amax_f32,
                                             ref_encode_f32,
                                             ref_decode_f32,
                                             ref_fp4_block_sums,
                                             ref_e4m3_block_sums,
                                             ref_f64_block_sums,
                                             NULL,
                                             NULL};

// The portable kernels with a matrix-multiplying one in plain C: it makes
// the path that AMX and SME take available, and testable, everywhere.
static size_t ref_fp4_tile_rows(void) { return 16; }

static void ref_fp4_tile_sums(const int8_t *A, size_t AStride, size_t ARows,
                              const int8_t *B, size_t BStride, size_t BRows,
                              size_t Block, int32_t *Out) {
  for (size_t I = 0; I < ARows; ++I)
    for (size_t J = 0; J < BRows; ++J) {
      int32_t Acc = 0;
      for (size_t X = 0; X < Block; ++X)
        Acc += A[I * AStride + X] * B[J * BStride + X];
      Out[I * BRows + J] = Acc;
    }
}

static const mxfp_kernels ReferenceTilesKernels = {
    "reference-tiles",  ref_amax_f32,       ref_encode_f32,
    ref_decode_f32,     ref_fp4_block_sums, ref_e4m3_block_sums,
    ref_f64_block_sums, ref_fp4_tile_rows,  ref_fp4_tile_sums};

//--- Kernel selection -------------------------------------------------------//

// Written once with the same value by any thread that gets here first.
static const mxfp_kernels *Selected;

static const mxfp_kernels *kernels(void) {
  const mxfp_kernels *K = __atomic_load_n(&Selected, __ATOMIC_RELAXED);
  if (!K) {
    K = mxfp_kernels_native();
    if (!K)
      K = &mxfp_kernels_reference;
    __atomic_store_n(&Selected, K, __ATOMIC_RELAXED);
  }
  return K;
}

const char *mxfp_kernel_name(void) { return kernels()->name; }

// Every set that can run here: the portable one, the processor's default,
// then the ones that are only used on request.
static const mxfp_kernels *available(size_t Index) {
  if (Index == 0)
    return &mxfp_kernels_reference;
  const mxfp_kernels *Native = mxfp_kernels_native();
  if (Native && Index == 1)
    return Native;
  Index -= Native ? 2 : 1;
  size_t Optional = 0;
  while (mxfp_kernels_optional(Optional))
    ++Optional;
  if (Index < Optional)
    return mxfp_kernels_optional(Index);
  return Index == Optional ? &ReferenceTilesKernels : NULL;
}

const char *mxfp_kernel_available(size_t Index) {
  const mxfp_kernels *K = available(Index);
  return K ? K->name : NULL;
}

int mxfp_select_kernel(const char *Name) {
  const mxfp_kernels *K = NULL;
  if (!Name) {
    K = mxfp_kernels_native();
    if (!K)
      K = &mxfp_kernels_reference;
  } else {
    for (size_t I = 0; !K && available(I); ++I)
      if (!strcmp(Name, available(I)->name))
        K = available(I);
    if (!K)
      return MXFP_ERR_ARGUMENT;
  }
  __atomic_store_n(&Selected, K, __ATOMIC_RELAXED);
  return MXFP_OK;
}

typedef struct Operand {
  const mxfp_format_info *Info;
  const uint8_t *Data;
  const uint8_t *Scales;
  float Global;
} Operand;

// Returns the number of elements whose products are summed before the block
// scales are applied, or 0 if the operands cannot be multiplied: they must
// have the same block size.  It is that block size, except that 8-bit
// elements in blocks of 128, or without block scales, are summed 32 at a
// time, so that those sums are exact or ordered the same way for all 8-bit
// formats.
static size_t common_block(const mxfp_tensor *A, const mxfp_tensor *B,
                           const mxfp_format_info **IA,
                           const mxfp_format_info **IB) {
  *IA = mxfp_get_format_info(A->format);
  *IB = mxfp_get_format_info(B->format);
  if (!*IA || !*IB || A->cols != B->cols)
    return 0;
  if ((*IA)->block_size != (*IB)->block_size)
    return 0;
  if (!A->data || !B->data || ((*IA)->block_size && (!A->scales || !B->scales)))
    return 0;
  return (*IA)->block_size == 16 ? 16 : 32;
}

// The sum of the element products of N elements starting at Col.
static double partial_sum(const Operand *A, const Operand *B, size_t Col,
                          size_t N) {
  if (A->Info->element_bits == 4 && B->Info->element_bits == 4) {
    int32_t Acc = 0;
    for (size_t K = 0; K < N; ++K)
      Acc += mxfp_e2m1_x2[get_code(A->Info, A->Data, Col + K)] *
             mxfp_e2m1_x2[get_code(B->Info, B->Data, Col + K)];
    return Acc * 0.25;
  }
  // Any other pair of formats: in the order that the kernels follow.
  const double *TA = DecodeTableF64[A->Info->element];
  const double *TB = DecodeTableF64[B->Info->element];
  double L[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (size_t K = 0; K < N; ++K)
    L[K & 7] += TA[get_code(A->Info, A->Data, Col + K)] *
                TB[get_code(B->Info, B->Data, Col + K)];
  return mxfp_combine8(L);
}

// The factors that decoding a row multiplies by, for its first N pieces of
// Piece elements (see common_block): a format with larger blocks repeats
// each of its scales.
static void row_factors(const Operand *O, size_t N, size_t Piece, double *Out) {
  size_t Block = O->Info->block_size;
  for (size_t P = 0; P < N; ++P)
    Out[P] = (double)block_scale(O->Info, O->Scales,
                                 Block ? P * Piece / Block : 0, O->Global);
}

// Each block's products are summed, that sum is multiplied by the two block
// scales (FA and FB, from row_factors), and the results are added in block
// order, all in double.
static float dot_rows(const Operand *A, const Operand *B, size_t Cols,
                      size_t Block, const double *FA, const double *FB) {
  enum { Chunk = 64 };
  const mxfp_kernels *K = kernels();
  size_t Full = Cols / Block; // whole blocks
  size_t Blk = 0;
  double Sum = 0.0;

  if (A->Info->element == MXFP_ELEM_E2M1 &&
      B->Info->element == MXFP_ELEM_E2M1) {
    int32_t Sums[Chunk];
    size_t BlockBytes = Block / 2;
    while (Blk < Full) {
      size_t N = Full - Blk < Chunk ? Full - Blk : Chunk;
      K->fp4_block_sums(A->Data + Blk * BlockBytes, B->Data + Blk * BlockBytes,
                        N, BlockBytes, Sums);
      for (size_t I = 0; I < N; ++I, ++Blk)
        Sum += Sums[I] * 0.25 * FA[Blk] * FB[Blk];
    }
  } else if (A->Info->element == MXFP_ELEM_E4M3 &&
             B->Info->element == MXFP_ELEM_E4M3 && Block == 32) {
    double Sums[Chunk];
    while (Blk < Full) {
      size_t N = Full - Blk < Chunk ? Full - Blk : Chunk;
      K->e4m3_block_sums(A->Data + Blk * 32, B->Data + Blk * 32, N, Sums);
      for (size_t I = 0; I < N; ++I, ++Blk)
        Sum += Sums[I] * FA[Blk] * FB[Blk];
    }
  }
  // Other element combinations, and a short last block.
  for (size_t Col = Blk * Block; Col < Cols; Col += Block, ++Blk) {
    size_t N = Cols - Col < Block ? Cols - Col : Block;
    Sum += partial_sum(A, B, Col, N) * FA[Blk] * FB[Blk];
  }
  return (float)Sum;
}

//--- Products of rows of 8-bit elements decoded beforehand ------------------//

static void decode_row(const double *Table, const uint8_t *Row, size_t Cols,
                       double *Out) {
  for (size_t I = 0; I < Cols; ++I)
    Out[I] = Table[Row[I]];
}

// Adds to *Acc the products of Cols decoded values, the same way dot_rows
// does: per block of 32, times the two block scales, in block order.
static void dot_decoded(const double *A, const double *B, size_t Cols,
                        const double *FA, const double *FB, double *Acc) {
  enum { Chunk = 64 };
  const mxfp_kernels *K = kernels();
  size_t Full = Cols / 32, Blk = 0;
  double Sum = *Acc;
  double Sums[Chunk];
  while (Blk < Full) {
    size_t N = Full - Blk < Chunk ? Full - Blk : Chunk;
    K->f64_block_sums(A + Blk * 32, B + Blk * 32, N, Sums);
    for (size_t I = 0; I < N; ++I, ++Blk)
      Sum += Sums[I] * FA[Blk] * FB[Blk];
  }
  if (Blk * 32 < Cols) // a short last block
    Sum += block_sum8(A + Blk * 32, B + Blk * 32, Cols - Blk * 32) * FA[Blk] *
           FB[Blk];
  *Acc = Sum;
}

// c = a * transpose(b) for 8-bit elements.  Decoding an element costs more
// than multiplying it, and every row takes part in many products, so rows
// are decoded to doubles first.  To keep the decoded values in the cache
// this is done for a group of rows and a range of columns at a time:
//
//   for each group of GA rows of A               (decoded: second-level cache)
//     for each range of W columns
//       decode that range of the group's rows
//       for each group of GB rows of B           (decoded: first-level cache)
//         decode that range of them, and multiply the two groups
//
// The ranges are taken in order and each product keeps a running sum, so
// the additions happen in the same order as in dot_rows.
static int gemm_fp8(const mxfp_tensor *A, const mxfp_tensor *B, float *C,
                    const double *FB, size_t NBlk) {
  enum { W = 256, GAMax = 64, GBMax = 8 };
  size_t Cols = A->cols;
  size_t GA = A->rows < GAMax ? A->rows : GAMax;
  size_t GB = B->rows < GBMax ? B->rows : GBMax;
  size_t ARowBytes = mxfp_data_bytes(A->format, Cols);
  size_t BRowBytes = mxfp_data_bytes(B->format, Cols);
  size_t ARowScales = mxfp_scale_count(A->format, Cols);
  const mxfp_format_info *IA = mxfp_get_format_info(A->format);
  const double *TA = DecodeTableF64[IA->element];
  const double *TB = DecodeTableF64[mxfp_get_format_info(B->format)->element];

  double *D = malloc((GA + GB) * W * sizeof(double));
  double *FA = malloc(GA * (NBlk + 1) * sizeof(double));
  double *Acc = malloc(GA * B->rows * sizeof(double));
  if (!D || !FA || !Acc) {
    free(D);
    free(FA);
    free(Acc);
    return MXFP_ERR_MEMORY;
  }
  double *DA = D, *DB = D + GA * W;

  for (size_t I0 = 0; I0 < A->rows; I0 += GA) {
    size_t IN = A->rows - I0 < GA ? A->rows - I0 : GA;
    for (size_t I = 0; I < IN; ++I) {
      Operand OA = {IA, A->data + (I0 + I) * ARowBytes,
                    A->scales ? A->scales + (I0 + I) * ARowScales : NULL,
                    A->global};
      row_factors(&OA, NBlk, 32, FA + I * NBlk);
    }
    for (size_t K = 0; K < IN * B->rows; ++K)
      Acc[K] = 0.0;

    for (size_t C0 = 0; C0 < Cols; C0 += W) {
      size_t CN = Cols - C0 < W ? Cols - C0 : W;
      size_t Blk0 = C0 / 32;
      for (size_t I = 0; I < IN; ++I)
        decode_row(TA, A->data + (I0 + I) * ARowBytes + C0, CN, DA + I * W);
      for (size_t J0 = 0; J0 < B->rows; J0 += GB) {
        size_t JN = B->rows - J0 < GB ? B->rows - J0 : GB;
        for (size_t J = 0; J < JN; ++J)
          decode_row(TB, B->data + (J0 + J) * BRowBytes + C0, CN, DB + J * W);
        for (size_t I = 0; I < IN; ++I)
          for (size_t J = 0; J < JN; ++J)
            dot_decoded(DA + I * W, DB + J * W, CN, FA + I * NBlk + Blk0,
                        FB + (J0 + J) * NBlk + Blk0,
                        &Acc[I * B->rows + J0 + J]);
      }
    }
    for (size_t K = 0; K < IN * B->rows; ++K)
      C[I0 * B->rows + K] = (float)Acc[K];
  }
  free(D);
  free(FA);
  free(Acc);
  return MXFP_OK;
}

static Operand row_of(const mxfp_tensor *T, const mxfp_format_info *I,
                      size_t Row) {
  Operand O = {
      I, T->data + Row * mxfp_data_bytes(T->format, T->cols),
      T->scales ? T->scales + Row * mxfp_scale_count(T->format, T->cols) : NULL,
      T->global};
  return O;
}

//--- bfloat16 ---------------------------------------------------------------//

// bfloat16 to double: exact.
static void bf16_decode(const uint16_t *X, size_t N, double *Out) {
  for (size_t I = 0; I < N; ++I)
    Out[I] = (double)f32_from_bits((uint32_t)X[I] << 16);
}

float mxfp_bf16_dot(const uint16_t *A, const uint16_t *B, size_t N) {
  enum { Blocks = 16, Piece = Blocks * 32 };
  const mxfp_kernels *K = kernels();
  double DA[Piece], DB[Piece], Sums[Blocks], Sum = 0.0;
  for (size_t First = 0; First < N; First += Piece) {
    size_t Run = N - First < Piece ? N - First : Piece;
    bf16_decode(A + First, Run, DA);
    bf16_decode(B + First, Run, DB);
    size_t Full = Run / 32;
    K->f64_block_sums(DA, DB, Full, Sums);
    for (size_t Blk = 0; Blk < Full; ++Blk)
      Sum += Sums[Blk];
    if (Full * 32 < Run) // the last, short group
      Sum += block_sum8(DA + Full * 32, DB + Full * 32, Run - Full * 32);
  }
  return (float)Sum;
}

// Rows are decoded once, a group of rows and a range of columns at a time,
// as in gemm_fp8, and with the same running sums: the bits are those of
// mxfp_bf16_dot.
int mxfp_bf16_gemm_f32(const uint16_t *A, size_t ARows, const uint16_t *B,
                       size_t BRows, size_t Cols, float *C) {
  enum { W = 256, GAMax = 64, GBMax = 8 };
  if (!C || ((!A || !B) && ARows && BRows && Cols))
    return MXFP_ERR_ARGUMENT;
  if (!ARows || !BRows)
    return MXFP_OK;
  size_t GA = ARows < GAMax ? ARows : GAMax;
  size_t GB = BRows < GBMax ? BRows : GBMax;
  double *D = malloc((GA + GB) * W * sizeof(double));
  double *Acc = malloc(GA * BRows * sizeof(double));
  if (!D || !Acc) {
    free(D);
    free(Acc);
    return MXFP_ERR_MEMORY;
  }
  double *DA = D, *DB = D + GA * W;
  double Ones[W / 32 + 1]; // no scales: every group of 32 counts once
  for (size_t I = 0; I < W / 32 + 1; ++I)
    Ones[I] = 1.0;

  for (size_t I0 = 0; I0 < ARows; I0 += GA) {
    size_t IN = ARows - I0 < GA ? ARows - I0 : GA;
    for (size_t X = 0; X < IN * BRows; ++X)
      Acc[X] = 0.0;
    for (size_t C0 = 0; C0 < Cols; C0 += W) {
      size_t CN = Cols - C0 < W ? Cols - C0 : W;
      for (size_t I = 0; I < IN; ++I)
        bf16_decode(A + (I0 + I) * Cols + C0, CN, DA + I * W);
      for (size_t J0 = 0; J0 < BRows; J0 += GB) {
        size_t JN = BRows - J0 < GB ? BRows - J0 : GB;
        for (size_t J = 0; J < JN; ++J)
          bf16_decode(B + (J0 + J) * Cols + C0, CN, DB + J * W);
        for (size_t I = 0; I < IN; ++I)
          for (size_t J = 0; J < JN; ++J)
            dot_decoded(DA + I * W, DB + J * W, CN, Ones, Ones,
                        &Acc[I * BRows + J0 + J]);
      }
    }
    for (size_t X = 0; X < IN * BRows; ++X)
      C[I0 * BRows + X] = (float)Acc[X];
  }
  free(D);
  free(Acc);
  return MXFP_OK;
}

// The transpose of Rows x Cols elements of Size bytes, in new memory.
static void *transposed(const void *Src, size_t Rows, size_t Cols,
                        size_t Size) {
  size_t Bytes = Rows * Cols * Size;
  uint8_t *T = malloc(Bytes > 0 ? Bytes : 1);
  if (!T)
    return NULL;
  const uint8_t *S = Src;
  for (size_t R = 0; R < Rows; ++R)
    for (size_t C = 0; C < Cols; ++C)
      memcpy(T + (C * Rows + R) * Size, S + (R * Cols + C) * Size, Size);
  return T;
}

int mxfp_bf16_matmul_f32(const uint16_t *A, size_t Rows, size_t Inner,
                         const uint16_t *B, size_t Cols, float *C) {
  if (!C || ((!A || !B) && Rows && Cols && Inner))
    return MXFP_ERR_ARGUMENT;
  uint16_t *BT = transposed(B, Inner, Cols, sizeof(uint16_t));
  if (!BT)
    return MXFP_ERR_MEMORY;
  int Result = mxfp_bf16_gemm_f32(A, Rows, BT, Cols, Inner, C);
  free(BT);
  return Result;
}

int mxfp_quantize_transposed_f32(mxfp_format Fmt, const float *Src, size_t Rows,
                                 size_t Cols, uint8_t *Data, uint8_t *Scales,
                                 float *Global,
                                 const mxfp_quantize_options *Options) {
  if (!Src && Rows && Cols)
    return MXFP_ERR_ARGUMENT;
  float *T = transposed(Src, Rows, Cols, sizeof(float));
  if (!T)
    return MXFP_ERR_MEMORY;
  int Result =
      mxfp_quantize_f32(Fmt, T, Cols, Rows, Data, Scales, Global, Options);
  free(T);
  return Result;
}

int mxfp_quantize_transposed_bf16(mxfp_format Fmt, const uint16_t *Src,
                                  size_t Rows, size_t Cols, uint8_t *Data,
                                  uint8_t *Scales, float *Global,
                                  const mxfp_quantize_options *Options) {
  if (!Src && Rows && Cols)
    return MXFP_ERR_ARGUMENT;
  uint16_t *T = transposed(Src, Rows, Cols, sizeof(uint16_t));
  if (!T)
    return MXFP_ERR_MEMORY;
  int Result =
      mxfp_quantize_bf16(Fmt, T, Cols, Rows, Data, Scales, Global, Options);
  free(T);
  return Result;
}

// c = a * transpose(b) for 4-bit elements with a kernel set that multiplies
// matrices: groups of rows of the two operands are decoded to bytes and
// handed over a block at a time.  The block sums are integers, and they are
// scaled and added in block order as in dot_rows, so the bits are the same.
static int gemm_fp4_tiles(const mxfp_tensor *A, const mxfp_tensor *B, float *C,
                          const double *FB, size_t NBlk, size_t Block) {
  const mxfp_kernels *K = kernels();
  size_t T = K->fp4_tile_rows();
  if (T > 16)
    T = 16;
  size_t Cols = A->cols, Full = Cols / Block;
  size_t ARowBytes = mxfp_data_bytes(A->format, Cols);
  size_t BRowBytes = mxfp_data_bytes(B->format, Cols);
  size_t ARowScales = mxfp_scale_count(A->format, Cols);
  const mxfp_format_info *IA = mxfp_get_format_info(A->format);

  int8_t *D = malloc(2 * T * (Cols + 1));
  double *FA = malloc(T * (NBlk + 1) * sizeof(double));
  double *Acc = malloc(T * B->rows * sizeof(double));
  if (!D || !FA || !Acc) {
    free(D);
    free(FA);
    free(Acc);
    return MXFP_ERR_MEMORY;
  }
  int8_t *DA = D, *DB = D + T * (Cols + 1);
  int32_t Sums[16 * 16];

  for (size_t I0 = 0; I0 < A->rows; I0 += T) {
    size_t IN = A->rows - I0 < T ? A->rows - I0 : T;
    for (size_t I = 0; I < IN; ++I) {
      const uint8_t *Row = A->data + (I0 + I) * ARowBytes;
      Operand OA = {IA, Row, A->scales + (I0 + I) * ARowScales, A->global};
      row_factors(&OA, NBlk, Block, FA + I * NBlk);
      for (size_t X = 0; X < Cols; ++X)
        DA[I * Cols + X] = mxfp_e2m1_x2[(Row[X / 2] >> ((X & 1) * 4)) & 0xf];
    }
    for (size_t X = 0; X < IN * B->rows; ++X)
      Acc[X] = 0.0;

    for (size_t J0 = 0; J0 < B->rows; J0 += T) {
      size_t JN = B->rows - J0 < T ? B->rows - J0 : T;
      for (size_t J = 0; J < JN; ++J) {
        const uint8_t *Row = B->data + (J0 + J) * BRowBytes;
        for (size_t X = 0; X < Cols; ++X)
          DB[J * Cols + X] = mxfp_e2m1_x2[(Row[X / 2] >> ((X & 1) * 4)) & 0xf];
      }
      for (size_t Blk = 0; Blk <= Full; ++Blk) {
        if (Blk < Full) {
          K->fp4_tile_sums(DA + Blk * Block, Cols, IN, DB + Blk * Block, Cols,
                           JN, Block, Sums);
        } else if (Full * Block < Cols) { // a short last block
          for (size_t I = 0; I < IN; ++I)
            for (size_t J = 0; J < JN; ++J) {
              int32_t S = 0;
              for (size_t X = Full * Block; X < Cols; ++X)
                S += DA[I * Cols + X] * DB[J * Cols + X];
              Sums[I * JN + J] = S;
            }
        } else {
          break;
        }
        for (size_t I = 0; I < IN; ++I)
          for (size_t J = 0; J < JN; ++J)
            Acc[I * B->rows + J0 + J] += Sums[I * JN + J] * 0.25 *
                                         FA[I * NBlk + Blk] *
                                         FB[(J0 + J) * NBlk + Blk];
      }
    }
    for (size_t X = 0; X < IN * B->rows; ++X)
      C[I0 * B->rows + X] = (float)Acc[X];
  }
  free(D);
  free(FA);
  free(Acc);
  return MXFP_OK;
}

int mxfp_dot(const mxfp_tensor *A, size_t ARow, const mxfp_tensor *B,
             size_t BRow, float *Result) {
  if (!A || !B || !Result)
    return MXFP_ERR_ARGUMENT;
  const mxfp_format_info *IA, *IB;
  if (!mxfp_get_format_info(A->format) || !mxfp_get_format_info(B->format))
    return MXFP_ERR_FORMAT;
  size_t Block = common_block(A, B, &IA, &IB);
  if (!Block || ARow >= A->rows || BRow >= B->rows)
    return MXFP_ERR_ARGUMENT;
  size_t NBlk = A->cols / Block + (A->cols % Block != 0);
  double *F = malloc(2 * (NBlk + 1) * sizeof(double));
  if (!F)
    return MXFP_ERR_MEMORY;
  Operand OA = row_of(A, IA, ARow), OB = row_of(B, IB, BRow);
  row_factors(&OA, NBlk, Block, F);
  row_factors(&OB, NBlk, Block, F + NBlk);
  *Result = dot_rows(&OA, &OB, A->cols, Block, F, F + NBlk);
  free(F);
  return MXFP_OK;
}

int mxfp_gemm_f32(const mxfp_tensor *A, const mxfp_tensor *B, float *C) {
  if (!A || !B || !C)
    return MXFP_ERR_ARGUMENT;
  const mxfp_format_info *IA, *IB;
  if (!mxfp_get_format_info(A->format) || !mxfp_get_format_info(B->format))
    return MXFP_ERR_FORMAT;
  size_t Block = common_block(A, B, &IA, &IB);
  if (!Block)
    return MXFP_ERR_ARGUMENT;
  // Decode the block scales once: those of every row of B, and of one row
  // of A at a time.
  size_t NBlk = A->cols / Block + (A->cols % Block != 0);
  double *F = malloc((B->rows + 1) * (NBlk + 1) * sizeof(double));
  if (!F)
    return MXFP_ERR_MEMORY;
  double *FA = F + B->rows * NBlk;
  for (size_t J = 0; J < B->rows; ++J) {
    Operand OB = row_of(B, IB, J);
    row_factors(&OB, NBlk, Block, F + J * NBlk);
  }

  size_t Cols = A->cols;
  if (IA->element == MXFP_ELEM_E2M1 && IB->element == MXFP_ELEM_E2M1 &&
      kernels()->fp4_tile_sums && Cols && A->rows && B->rows) {
    int Result = gemm_fp4_tiles(A, B, C, F, NBlk, Block);
    free(F);
    return Result;
  }
  if (IA->element_bits == 8 && IB->element_bits == 8 && Cols && A->rows &&
      B->rows) {
    int Result = gemm_fp8(A, B, C, F, NBlk);
    free(F);
    return Result;
  }

  for (size_t I = 0; I < A->rows; ++I) {
    Operand OA = row_of(A, IA, I);
    row_factors(&OA, NBlk, Block, FA);
    for (size_t J = 0; J < B->rows; ++J) {
      Operand OB = row_of(B, IB, J);
      C[I * B->rows + J] = dot_rows(&OA, &OB, Cols, Block, FA, F + J * NBlk);
    }
  }
  free(F);
  return MXFP_OK;
}

//===----------------------------------------------------------------------===//
// Entry points for compiler-generated code
//===----------------------------------------------------------------------===//

static void rt_check(int Result, const char *What) {
  if (Result == MXFP_OK)
    return;
  fprintf(stderr, "libmxfp: %s failed: %s\n", What,
          Result == MXFP_ERR_FORMAT     ? "unknown format"
          : Result == MXFP_ERR_ARGUMENT ? "invalid argument"
          : Result == MXFP_ERR_MEMORY   ? "out of memory"
                                        : "unknown error");
  abort();
}

static float rt_quantize(int32_t Fmt, const Source *Src, size_t Rows,
                         size_t Cols, uint8_t *Data, uint8_t *Scales,
                         int32_t Stochastic, uint64_t Seed, uint64_t TileRows) {
  mxfp_quantize_options Options = {Stochastic ? MXFP_ROUND_STOCHASTIC
                                              : MXFP_ROUND_NEAREST_EVEN,
                                   Seed, (uint32_t)TileRows};
  float Global = 1.0f;
  rt_check(quantize((mxfp_format)Fmt, Src, Rows, Cols, Data, Scales, &Global,
                    &Options),
           "quantize");
  return Global;
}

float mxfp_rt_quantize_f32(int32_t Fmt, const float *Src, size_t Rows,
                           size_t Cols, uint8_t *Data, uint8_t *Scales,
                           int32_t Stochastic, uint64_t Seed,
                           uint64_t TileRows) {
  Source S = {Src, NULL};
  return rt_quantize(Fmt, &S, Rows, Cols, Data, Scales, Stochastic, Seed,
                     TileRows);
}

float mxfp_rt_quantize_bf16(int32_t Fmt, const uint16_t *Src, size_t Rows,
                            size_t Cols, uint8_t *Data, uint8_t *Scales,
                            int32_t Stochastic, uint64_t Seed,
                            uint64_t TileRows) {
  Source S = {NULL, Src};
  return rt_quantize(Fmt, &S, Rows, Cols, Data, Scales, Stochastic, Seed,
                     TileRows);
}

float mxfp_rt_quantize_transposed_f32(int32_t Fmt, const float *Src,
                                      size_t Rows, size_t Cols, uint8_t *Data,
                                      uint8_t *Scales, int32_t Stochastic,
                                      uint64_t Seed, uint64_t TileRows) {
  mxfp_quantize_options Options = {Stochastic ? MXFP_ROUND_STOCHASTIC
                                              : MXFP_ROUND_NEAREST_EVEN,
                                   Seed, (uint32_t)TileRows};
  float Global = 1.0f;
  rt_check(mxfp_quantize_transposed_f32((mxfp_format)Fmt, Src, Rows, Cols, Data,
                                        Scales, &Global, &Options),
           "quantize");
  return Global;
}

float mxfp_rt_quantize_transposed_bf16(int32_t Fmt, const uint16_t *Src,
                                       size_t Rows, size_t Cols, uint8_t *Data,
                                       uint8_t *Scales, int32_t Stochastic,
                                       uint64_t Seed, uint64_t TileRows) {
  mxfp_quantize_options Options = {Stochastic ? MXFP_ROUND_STOCHASTIC
                                              : MXFP_ROUND_NEAREST_EVEN,
                                   Seed, (uint32_t)TileRows};
  float Global = 1.0f;
  rt_check(mxfp_quantize_transposed_bf16((mxfp_format)Fmt, Src, Rows, Cols,
                                         Data, Scales, &Global, &Options),
           "quantize");
  return Global;
}

void mxfp_rt_dequantize_f32(int32_t Fmt, const uint8_t *Data,
                            const uint8_t *Scales, float Global, size_t Rows,
                            size_t Cols, float *Dst) {
  rt_check(
      dequantize((mxfp_format)Fmt, Data, Scales, Global, Rows, Cols, Dst, NULL),
      "dequantize");
}

void mxfp_rt_dequantize_bf16(int32_t Fmt, const uint8_t *Data,
                             const uint8_t *Scales, float Global, size_t Rows,
                             size_t Cols, uint16_t *Dst) {
  rt_check(
      dequantize((mxfp_format)Fmt, Data, Scales, Global, Rows, Cols, NULL, Dst),
      "dequantize");
}

// Tried first by the entry points below; see mxfp.h.
static const mxfp_rt_accelerator *Accelerator;

void mxfp_rt_set_accelerator(const mxfp_rt_accelerator *New) {
  __atomic_store_n(&Accelerator, New, __ATOMIC_RELAXED);
}

static const mxfp_rt_accelerator *accelerator(void) {
  return __atomic_load_n(&Accelerator, __ATOMIC_RELAXED);
}

void mxfp_rt_gemm_f32(int32_t AFmt, const uint8_t *AData,
                      const uint8_t *AScales, float AGlobal, size_t ARows,
                      int32_t BFmt, const uint8_t *BData,
                      const uint8_t *BScales, float BGlobal, size_t BRows,
                      size_t Cols, float *C) {
  mxfp_tensor A = {(mxfp_format)AFmt, AData, AScales, AGlobal, ARows, Cols};
  mxfp_tensor B = {(mxfp_format)BFmt, BData, BScales, BGlobal, BRows, Cols};
  const mxfp_rt_accelerator *Acc = accelerator();
  if (Acc && Acc->gemm && Acc->gemm(&A, &B, C) == MXFP_OK)
    return;
  rt_check(mxfp_gemm_f32(&A, &B, C), "matrix product");
}

void mxfp_rt_bf16_gemm_f32(const uint16_t *A, size_t ARows, const uint16_t *B,
                           size_t BRows, size_t Cols, float *C) {
  const mxfp_rt_accelerator *Acc = accelerator();
  if (Acc && Acc->bf16_gemm &&
      Acc->bf16_gemm(A, ARows, B, BRows, Cols, C) == MXFP_OK)
    return;
  rt_check(mxfp_bf16_gemm_f32(A, ARows, B, BRows, Cols, C),
           "bfloat16 matrix product");
}

void mxfp_rt_bf16_matmul_f32(const uint16_t *A, size_t Rows, size_t Inner,
                             const uint16_t *B, size_t Cols, float *C) {
  uint16_t *BT = transposed(B, Inner, Cols, sizeof(uint16_t));
  rt_check(BT ? MXFP_OK : MXFP_ERR_MEMORY, "bfloat16 matrix product");
  mxfp_rt_bf16_gemm_f32(A, Rows, BT, Cols, Inner, C);
  free(BT);
}

// A matrix that may have a copy on a device.  The functions of the
// accelerator that made the copy are kept with it, so that it is used and
// released correctly whatever is installed later.
typedef struct RtMatrix {
  mxfp_tensor Host; // data is NULL if the matrix only exists on the device
  void *Device;     // NULL: only on the host
  const mxfp_rt_accelerator *Owner;
  uint8_t *OwnedData, *OwnedScales; // host buffers that belong to the handle
} RtMatrix;

// The same for a matrix of floats: the result of a product.
typedef struct RtValues {
  float *Host;  // NULL if it only exists on the device
  void *Device; // NULL: only on the host
  const mxfp_rt_accelerator *Owner;
  size_t Rows, Cols;
} RtValues;

static void *rt_alloc(size_t Bytes, const char *What) {
  void *P = malloc(Bytes ? Bytes : 1);
  rt_check(P ? MXFP_OK : MXFP_ERR_MEMORY, What);
  return P;
}

void *mxfp_rt_matrix_to_device(int32_t Fmt, const uint8_t *Data,
                               const uint8_t *Scales, float Global, size_t Rows,
                               size_t Cols) {
  RtMatrix *M = rt_alloc(sizeof(RtMatrix), "moving a matrix to a device");
  mxfp_tensor Host = {(mxfp_format)Fmt, Data, Scales, Global, Rows, Cols};
  rt_check(mxfp_get_format_info(Host.format) ? MXFP_OK : MXFP_ERR_FORMAT,
           "moving a matrix to a device");
  M->Host = Host;
  M->Device = NULL;
  M->OwnedData = M->OwnedScales = NULL;
  M->Owner = accelerator();
  if (M->Owner && M->Owner->matrix_create && M->Owner->matrix_destroy &&
      M->Owner->matrix_gemm)
    M->Device = M->Owner->matrix_create(&M->Host);
  return M;
}

void mxfp_rt_matrix_release(void *Matrix) {
  RtMatrix *M = Matrix;
  if (!M)
    return;
  if (M->Device)
    M->Owner->matrix_destroy(M->Device);
  free(M->OwnedData);
  free(M->OwnedScales);
  free(M);
}

// Whether a product of the two can run on their device.
static int both_on_device(const RtMatrix *A, const RtMatrix *B) {
  return A->Device && B->Device && A->Owner == B->Owner;
}

// The product on the host, which needs the operands there.
static void host_gemm(const RtMatrix *A, const RtMatrix *B, float *C) {
  rt_check(A->Host.data && B->Host.data ? MXFP_OK : MXFP_ERR_UNSUPPORTED,
           "matrix product of a matrix that only exists on a device");
  rt_check(mxfp_gemm_f32(&A->Host, &B->Host, C), "matrix product");
}

void mxfp_rt_device_gemm_f32(const void *AMatrix, const void *BMatrix,
                             float *C) {
  const RtMatrix *A = AMatrix, *B = BMatrix;
  rt_check(A && B && C ? MXFP_OK : MXFP_ERR_ARGUMENT, "matrix product");
  if (both_on_device(A, B) &&
      A->Owner->matrix_gemm(A->Device, B->Device, C) == MXFP_OK)
    return;
  host_gemm(A, B, C);
}

void *mxfp_rt_device_gemm(const void *AMatrix, const void *BMatrix) {
  const RtMatrix *A = AMatrix, *B = BMatrix;
  rt_check(A && B ? MXFP_OK : MXFP_ERR_ARGUMENT, "matrix product");
  RtValues *V = rt_alloc(sizeof(RtValues), "matrix product");
  V->Rows = A->Host.rows;
  V->Cols = B->Host.rows;
  V->Host = NULL;
  V->Device = NULL;
  V->Owner = A->Owner;
  if (both_on_device(A, B) && A->Owner->values_gemm &&
      A->Owner->values_download && A->Owner->values_destroy)
    V->Device = A->Owner->values_gemm(A->Device, B->Device);
  if (!V->Device) {
    V->Host = rt_alloc(V->Rows * V->Cols * sizeof(float), "matrix product");
    mxfp_rt_device_gemm_f32(A, B, V->Host);
  }
  return V;
}

void mxfp_rt_values_to_host(const void *Values, float *Dst) {
  const RtValues *V = Values;
  rt_check(V && Dst ? MXFP_OK : MXFP_ERR_ARGUMENT, "copying from a device");
  if (V->Device)
    rt_check(V->Owner->values_download(V->Device, Dst),
             "copying from a device");
  else
    memcpy(Dst, V->Host, V->Rows * V->Cols * sizeof(float));
}

void mxfp_rt_values_release(void *Values) {
  RtValues *V = Values;
  if (!V)
    return;
  if (V->Device)
    V->Owner->values_destroy(V->Device);
  free(V->Host);
  free(V);
}

// A bfloat16 matrix that may have a copy on a device.
typedef struct RtBf16 {
  const uint16_t *Host; // NULL if it only exists on the device
  uint16_t *Owned;      // a host buffer that belongs to the handle
  void *Device;         // NULL: only on the host
  const mxfp_rt_accelerator *Owner;
  size_t Rows, Cols;
} RtBf16;

static int has_bf16_device(const mxfp_rt_accelerator *Acc) {
  return Acc && Acc->bf16_create && Acc->bf16_destroy &&
         Acc->bf16_values_gemm && Acc->values_download && Acc->values_destroy;
}

void *mxfp_rt_bf16_to_device(const uint16_t *Data, size_t Rows, size_t Cols) {
  RtBf16 *M = rt_alloc(sizeof(RtBf16), "moving a matrix to a device");
  M->Host = Data;
  M->Owned = NULL;
  M->Rows = Rows;
  M->Cols = Cols;
  M->Owner = accelerator();
  M->Device = has_bf16_device(M->Owner)
                  ? M->Owner->bf16_create(Data, Rows, Cols)
                  : NULL;
  return M;
}

void mxfp_rt_bf16_release(void *Matrix) {
  RtBf16 *M = Matrix;
  if (!M)
    return;
  if (M->Device)
    M->Owner->bf16_destroy(M->Device);
  free(M->Owned);
  free(M);
}

void *mxfp_rt_device_bf16_gemm(const void *AMatrix, const void *BMatrix) {
  const RtBf16 *A = AMatrix, *B = BMatrix;
  rt_check(A && B && A->Cols == B->Cols ? MXFP_OK : MXFP_ERR_ARGUMENT,
           "bfloat16 matrix product");
  RtValues *V = rt_alloc(sizeof(RtValues), "bfloat16 matrix product");
  V->Rows = A->Rows;
  V->Cols = B->Rows;
  V->Host = NULL;
  V->Device = NULL;
  V->Owner = A->Owner;
  if (A->Device && B->Device && A->Owner == B->Owner)
    V->Device = A->Owner->bf16_values_gemm(A->Device, B->Device);
  if (!V->Device) {
    rt_check(A->Host && B->Host ? MXFP_OK : MXFP_ERR_UNSUPPORTED,
             "bfloat16 product of a matrix that only exists on a device");
    V->Host = rt_alloc(V->Rows * V->Cols * sizeof(float), "matrix product");
    rt_check(mxfp_bf16_gemm_f32(A->Host, A->Rows, B->Host, B->Rows, A->Cols,
                                V->Host),
             "bfloat16 matrix product");
  }
  return V;
}

void *mxfp_rt_values_to_bf16(const void *Values) {
  const RtValues *V = Values;
  rt_check(V ? MXFP_OK : MXFP_ERR_ARGUMENT, "converting to bfloat16");
  RtBf16 *M = rt_alloc(sizeof(RtBf16), "converting to bfloat16");
  M->Host = NULL;
  M->Owned = NULL;
  M->Device = NULL;
  M->Rows = V->Rows;
  M->Cols = V->Cols;
  M->Owner = V->Owner;
  // On the device, if the values are there and it can.
  if (V->Device && has_bf16_device(V->Owner) && V->Owner->values_to_bf16) {
    M->Device = V->Owner->values_to_bf16(V->Device);
    if (M->Device)
      return M;
  }
  // Otherwise here, in a buffer that belongs to the handle.
  size_t N = V->Rows * V->Cols;
  float *Floats = V->Host;
  if (!Floats) {
    Floats = rt_alloc(N * sizeof(float), "converting to bfloat16");
    mxfp_rt_values_to_host(V, Floats);
  }
  M->Owned = rt_alloc(N * sizeof(uint16_t), "converting to bfloat16");
  mxfp_bf16_from_f32_n(Floats, N, M->Owned);
  if (Floats != V->Host)
    free(Floats);
  M->Host = M->Owned;
  M->Owner = accelerator();
  if (has_bf16_device(M->Owner))
    M->Device = M->Owner->bf16_create(M->Host, M->Rows, M->Cols);
  return M;
}

void *mxfp_rt_values_quantize(const void *Values, int32_t Fmt,
                              int32_t Stochastic, uint64_t Seed,
                              uint64_t TileRows) {
  mxfp_quantize_options Options = {Stochastic ? MXFP_ROUND_STOCHASTIC
                                              : MXFP_ROUND_NEAREST_EVEN,
                                   Seed, (uint32_t)TileRows};
  const RtValues *V = Values;
  const mxfp_format_info *I = mxfp_get_format_info((mxfp_format)Fmt);
  rt_check(V ? MXFP_OK : MXFP_ERR_ARGUMENT, "quantizing on a device");
  rt_check(I ? MXFP_OK : MXFP_ERR_FORMAT, "quantizing on a device");
  RtMatrix *M = rt_alloc(sizeof(RtMatrix), "quantizing on a device");
  mxfp_tensor Host = {(mxfp_format)Fmt, NULL, NULL, 1.0f, V->Rows, V->Cols};
  M->Host = Host;
  M->Device = NULL;
  M->OwnedData = M->OwnedScales = NULL;
  M->Owner = V->Owner;
  // On the device, if the values are there and it can.
  if (V->Device && V->Owner->values_quantize && V->Owner->matrix_destroy &&
      V->Owner->matrix_gemm) {
    M->Device = V->Owner->values_quantize(V->Device, M->Host.format, &Options,
                                          &M->Host.global);
    if (M->Device)
      return M;
  }
  // Otherwise here, into buffers that belong to the handle, and from there
  // to the device again if an accelerator takes the result.
  float *Floats = V->Host;
  if (!Floats) {
    Floats = rt_alloc(V->Rows * V->Cols * sizeof(float), "quantizing");
    mxfp_rt_values_to_host(V, Floats);
  }
  M->OwnedData = rt_alloc(V->Rows * mxfp_data_bytes(M->Host.format, V->Cols),
                          "quantizing");
  M->OwnedScales = rt_alloc(V->Rows * mxfp_scale_count(M->Host.format, V->Cols),
                            "quantizing");
  rt_check(mxfp_quantize_f32(M->Host.format, Floats, V->Rows, V->Cols,
                             M->OwnedData, M->OwnedScales, &M->Host.global,
                             &Options),
           "quantizing");
  if (Floats != V->Host)
    free(Floats);
  M->Host.data = M->OwnedData;
  M->Host.scales = M->OwnedScales;
  M->Owner = accelerator();
  if (M->Owner && M->Owner->matrix_create && M->Owner->matrix_destroy &&
      M->Owner->matrix_gemm)
    M->Device = M->Owner->matrix_create(&M->Host);
  return M;
}

float mxfp_rt_dot(int32_t AFmt, const uint8_t *AData, const uint8_t *AScales,
                  float AGlobal, size_t ARows, size_t ARow, int32_t BFmt,
                  const uint8_t *BData, const uint8_t *BScales, float BGlobal,
                  size_t BRows, size_t BRow, size_t Cols) {
  mxfp_tensor A = {(mxfp_format)AFmt, AData, AScales, AGlobal, ARows, Cols};
  mxfp_tensor B = {(mxfp_format)BFmt, BData, BScales, BGlobal, BRows, Cols};
  float Result = 0.0f;
  rt_check(mxfp_dot(&A, ARow, &B, BRow, &Result), "dot product");
  return Result;
}
