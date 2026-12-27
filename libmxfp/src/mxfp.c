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

#include <string.h>

#define FLT_MAX_ 3.40282346638528859811704183484516925e+38F

static const mxfp_format_info Formats[] = {
    {"mxfp8-e4m3", MXFP_ELEM_E4M3, MXFP_SCALE_E8M0, 8, 32, 0, 448.0f},
    {"mxfp8-e5m2", MXFP_ELEM_E5M2, MXFP_SCALE_E8M0, 8, 32, 0, 57344.0f},
    {"mxfp4", MXFP_ELEM_E2M1, MXFP_SCALE_E8M0, 4, 32, 0, 6.0f},
    {"nvfp4", MXFP_ELEM_E2M1, MXFP_SCALE_E4M3, 4, 16, 1, 6.0f},
    {"fp8-e4m3", MXFP_ELEM_E4M3, MXFP_SCALE_NONE, 8, 0, 1, 448.0f},
    {"fp8-e5m2", MXFP_ELEM_E5M2, MXFP_SCALE_NONE, 8, 0, 1, 57344.0f},
};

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

static int f32_is_nan(float F) { return (f32_bits(F) & 0x7fffffffu) > 0x7f800000u; }

static float f32_abs(float F) { return f32_from_bits(f32_bits(F) & 0x7fffffffu); }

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

typedef struct ElemDesc {
  int ExpBits;
  int MantBits;
  int Bias;
  uint8_t MaxCode; // largest finite magnitude
  uint8_t NaNCode; // 0 if the format has no NaN
} ElemDesc;

static const ElemDesc Elems[] = {
    {2, 1, 1, 0x7, 0},      // E2M1: 6 = 1.5 * 2^2
    {4, 3, 7, 0x7e, 0x7f},  // E4M3: 448 = 1.75 * 2^8
    {5, 2, 15, 0x7b, 0x7e}, // E5M2: 57344 = 1.75 * 2^15
};

uint8_t mxfp_encode_element(mxfp_element E, float X, mxfp_rounding Rounding,
                            uint8_t RBits) {
  if ((unsigned)E >= sizeof(Elems) / sizeof(Elems[0]))
    return 0;
  const ElemDesc *D = &Elems[E];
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
  if ((unsigned)E >= sizeof(Elems) / sizeof(Elems[0]))
    return 0.0f;
  const ElemDesc *D = &Elems[E];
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

static void put_code(const mxfp_format_info *I, uint8_t *Data, size_t Idx,
                     uint8_t Code) {
  if (I->element_bits == 8) {
    Data[Idx] = Code;
    return;
  }
  unsigned Shift = (Idx & 1) * 4;
  // Writing the low nibble clears the byte: elements are written in order,
  // and the unused high nibble of an odd-length row must be zero.
  if (Shift == 0)
    Data[Idx >> 1] = Code & 0xf;
  else
    Data[Idx >> 1] |= (uint8_t)(Code << 4);
}

//===----------------------------------------------------------------------===//
// Random bits for stochastic rounding (splitmix64)
//===----------------------------------------------------------------------===//

typedef struct Rng {
  uint64_t State;
  uint64_t Pool;
  unsigned Left; // bytes left in Pool
} Rng;

static uint8_t rng_byte(Rng *R) {
  if (!R->Left) {
    uint64_t Z = (R->State += 0x9e3779b97f4a7c15ull);
    Z = (Z ^ (Z >> 30)) * 0xbf58476d1ce4e5b9ull;
    Z = (Z ^ (Z >> 27)) * 0x94d049bb133111ebull;
    R->Pool = Z ^ (Z >> 31);
    R->Left = 8;
  }
  uint8_t B = (uint8_t)R->Pool;
  R->Pool >>= 8;
  --R->Left;
  return B;
}

//===----------------------------------------------------------------------===//
// Quantization
//===----------------------------------------------------------------------===//

// The source is read through this so that float and bfloat16 inputs share
// one implementation.  bfloat16 to float is exact.
typedef struct Source {
  const float *F32;
  const uint16_t *BF16;
} Source;

static float src_at(const Source *S, size_t Idx) {
  return S->F32 ? S->F32[Idx] : mxfp_bf16_to_f32(S->BF16[Idx]);
}

// Largest magnitude of N elements; NaNs are ignored, as fmaxf does.
static float src_amax(const Source *S, size_t First, size_t N) {
  float Max = 0.0f;
  for (size_t I = 0; I < N; ++I) {
    float A = f32_abs(src_at(S, First + I));
    if (A > Max)
      Max = A;
  }
  return Max;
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

  mxfp_rounding Rounding = Options ? Options->rounding : MXFP_ROUND_NEAREST_EVEN;
  if (Rounding != MXFP_ROUND_NEAREST_EVEN && Rounding != MXFP_ROUND_STOCHASTIC)
    return MXFP_ERR_ARGUMENT;
  Rng R = {Options ? Options->seed : 0, 0, 0};

  // The global scale: maps the tensor's largest magnitude to the largest
  // value a block can hold.  Decoding multiplies by its reciprocal.
  float GlobalEnc = 1.0f, GlobalDec = 1.0f;
  if (I->has_global_scale) {
    float AMax = src_amax(Src, 0, Rows * Cols);
    float Range = I->scale == MXFP_SCALE_E4M3 ? 448.0f * I->element_max
                                              : I->element_max;
    GlobalEnc = f32_min(Range / AMax, FLT_MAX_);
    if (AMax == 0.0f || GlobalEnc == 0.0f)
      GlobalEnc = 1.0f;
    GlobalDec = (float)(1.0 / (double)GlobalEnc);
    *Global = GlobalDec;
  }

  size_t Block = I->block_size ? I->block_size : Cols;
  size_t RowBytes = mxfp_data_bytes(Fmt, Cols);
  size_t RowScales = mxfp_scale_count(Fmt, Cols);
  float MaxRcp = 1.0f / I->element_max;

  for (size_t Row = 0; Row < Rows; ++Row) {
    uint8_t *RowData = Data + Row * RowBytes;
    for (size_t Col = 0, B = 0; Col < Cols; Col += Block, ++B) {
      size_t N = Cols - Col < Block ? Cols - Col : Block;
      size_t First = Row * Cols + Col;

      // Factor that moves the block into the element range.
      float Enc;
      switch (I->scale) {
      case MXFP_SCALE_E8M0: {
        uint8_t S = mxfp_e8m0_from_f32(src_amax(Src, First, N) * MaxRcp);
        Scales[Row * RowScales + B] = S;
        Enc = e8m0_reciprocal(S);
        break;
      }
      case MXFP_SCALE_E4M3: {
        float Dec = src_amax(Src, First, N) * (GlobalEnc * MaxRcp);
        uint8_t S = mxfp_encode_element(MXFP_ELEM_E4M3, f32_min(Dec, FLT_MAX_),
                                        MXFP_ROUND_NEAREST_EVEN, 0);
        Scales[Row * RowScales + B] = S;
        Enc = f32_min(
            1.0f / (mxfp_decode_element(MXFP_ELEM_E4M3, S) * GlobalDec),
            FLT_MAX_);
        break;
      }
      default:
        Enc = GlobalEnc;
        break;
      }

      for (size_t K = 0; K < N; ++K) {
        uint8_t RB = Rounding == MXFP_ROUND_STOCHASTIC ? rng_byte(&R) : 0;
        put_code(I, RowData, Col + K,
                 mxfp_encode_element(I->element, src_at(Src, First + K) * Enc,
                                     Rounding, RB));
      }
    }
  }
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
    return mxfp_decode_element(MXFP_ELEM_E4M3, RowScales[B]) * Global;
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

  size_t Block = I->block_size ? I->block_size : Cols;
  size_t RowBytes = mxfp_data_bytes(Fmt, Cols);
  size_t RowScales = mxfp_scale_count(Fmt, Cols);
  for (size_t Row = 0; Row < Rows; ++Row) {
    const uint8_t *RowData = Data + Row * RowBytes;
    for (size_t Col = 0, B = 0; Col < Cols; Col += Block, ++B) {
      size_t N = Cols - Col < Block ? Cols - Col : Block;
      float S = block_scale(I, Scales ? Scales + Row * RowScales : NULL, B,
                            Global);
      for (size_t K = 0; K < N; ++K) {
        float V =
            mxfp_decode_element(I->element, get_code(I, RowData, Col + K)) * S;
        if (F32)
          F32[Row * Cols + Col + K] = V;
        else
          BF16[Row * Cols + Col + K] = mxfp_bf16_from_f32(V);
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
// Products
//===----------------------------------------------------------------------===//

// E2M1 values times two: small integers, so a block of products sums exactly.
static const int8_t E2M1x2[16] = {0, 1, 2, 3, 4, 6, 8, 12,
                                  0, -1, -2, -3, -4, -6, -8, -12};

typedef struct Operand {
  const mxfp_format_info *Info;
  const uint8_t *Data;
  const uint8_t *Scales;
  float Global;
} Operand;

// Returns the block size the two operands share (the whole row if neither
// has blocks), or 0 if they cannot be multiplied.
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
  return (*IA)->block_size ? (*IA)->block_size : (A->cols ? A->cols : 1);
}

static float dot_rows(const Operand *A, const Operand *B, size_t Cols,
                      size_t Block) {
  int BothFP4 = A->Info->element_bits == 4 && B->Info->element_bits == 4;
  double Sum = 0.0;
  for (size_t Col = 0, Blk = 0; Col < Cols; Col += Block, ++Blk) {
    size_t N = Cols - Col < Block ? Cols - Col : Block;
    double Partial;
    if (BothFP4) {
      int32_t Acc = 0;
      for (size_t K = 0; K < N; ++K)
        Acc += E2M1x2[get_code(A->Info, A->Data, Col + K)] *
               E2M1x2[get_code(B->Info, B->Data, Col + K)];
      Partial = Acc * 0.25;
    } else {
      Partial = 0.0;
      for (size_t K = 0; K < N; ++K)
        Partial += (double)mxfp_decode_element(
                       A->Info->element, get_code(A->Info, A->Data, Col + K)) *
                   (double)mxfp_decode_element(
                       B->Info->element, get_code(B->Info, B->Data, Col + K));
    }
    Sum += Partial * (double)block_scale(A->Info, A->Scales, Blk, A->Global) *
           (double)block_scale(B->Info, B->Scales, Blk, B->Global);
  }
  return (float)Sum;
}

static Operand row_of(const mxfp_tensor *T, const mxfp_format_info *I,
                      size_t Row) {
  Operand O = {I, T->data + Row * mxfp_data_bytes(T->format, T->cols),
               T->scales ? T->scales + Row * mxfp_scale_count(T->format, T->cols)
                         : NULL,
               T->global};
  return O;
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
  Operand OA = row_of(A, IA, ARow), OB = row_of(B, IB, BRow);
  *Result = dot_rows(&OA, &OB, A->cols, Block);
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
  for (size_t I = 0; I < A->rows; ++I) {
    Operand OA = row_of(A, IA, I);
    for (size_t J = 0; J < B->rows; ++J) {
      Operand OB = row_of(B, IB, J);
      C[I * B->rows + J] = dot_rows(&OA, &OB, A->cols, Block);
    }
  }
  return MXFP_OK;
}
