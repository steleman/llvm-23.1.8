//===-- kernels_x86.c - AVX2 kernels and their detection ------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file is compiled without -mavx2: the kernels carry a target
// attribute, so nothing else in the library can end up using AVX2 or FMA.
//
// E4M3 decoding, used by all the vector kernels: for a magnitude code M
// (the low seven bits), the float with the same value has the bit pattern
// (M + 960) << 20 when M >= 8, since both formats then hold a biased
// exponent above a three-bit fraction.  M < 8 is subnormal, M * 2^-9, and
// M == 0x7f is the NaN.
//
//===----------------------------------------------------------------------===//

#include "mxfp_internal.h"

#if defined(__x86_64__)

#include <cpuid.h>
#include <immintrin.h>

#define AVX2 __attribute__((target("avx2,fma")))

//--- Conversions ------------------------------------------------------------//
//
// Encoding works on the bits of |x|.  Where the result is normal, both
// formats hold a biased exponent above a fraction, so dropping the low
// 23 - MantBits bits with rounding and subtracting the difference of the
// biases, shifted, gives the code; a carry out of the fraction lands in the
// exponent as it should.  Where the result is subnormal, the code is |x| in
// units of the format's smallest step, rounded to an integer.  Decoding is
// the reverse.

AVX2 static void avx2_amax_f32(const float *X, size_t NBlocks, size_t Block,
                               float *Out) {
  const __m256 Abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
  for (size_t B = 0; B < NBlocks; ++B, X += Block) {
    __m256 Max = _mm256_setzero_ps();
    size_t I = 0;
    // maxps returns its second operand if either is a NaN: NaNs are ignored.
    for (; I + 8 <= Block; I += 8)
      Max = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(X + I), Abs), Max);
    __m128 M =
        _mm_max_ps(_mm256_castps256_ps128(Max), _mm256_extractf128_ps(Max, 1));
    M = _mm_max_ps(M, _mm_movehl_ps(M, M));
    M = _mm_max_ss(M, _mm_shuffle_ps(M, M, 1));
    float Result = _mm_cvtss_f32(M);
    if (I < Block) {
      float Tail;
      mxfp_kernels_reference.amax_f32(X + I, 1, Block - I, &Tail);
      if (Tail > Result)
        Result = Tail;
    }
    Out[B] = Result;
  }
}

AVX2 static void avx2_encode_f32(mxfp_element E, const float *X, size_t NBlocks,
                                 size_t Block, const float *Scales,
                                 const uint8_t *RBits, uint8_t *Codes) {
  const mxfp_elem_desc *D = &mxfp_elem_descs[E];
  int Drop = 23 - D->MantBits; // fraction bits that the code does not keep
  int EMin = 1 - D->Bias;
  const __m128i DropCount = _mm_cvtsi32_si128(Drop);
  const __m128i Drop8Count = _mm_cvtsi32_si128(Drop - 8);
  const __m128i SignCount = _mm_cvtsi32_si128(D->ExpBits + D->MantBits);
  const __m256i AbsMask = _mm256_set1_epi32(0x7fffffff);
  const __m256i One = _mm256_set1_epi32(1);
  const __m256i Byte = _mm256_set1_epi32(0xff);
  const __m256i HalfLess1 = _mm256_set1_epi32((1 << (Drop - 1)) - 1);
  const __m256i BiasDiff = _mm256_set1_epi32((127 - D->Bias) << D->MantBits);
  const __m256i MinNormal = _mm256_set1_epi32((EMin + 127) << 23);
  const __m256i Inf = _mm256_set1_epi32(0x7f800000);
  const __m256i MaxCode = _mm256_set1_epi32(D->MaxCode);
  const __m256i NaNCode =
      _mm256_set1_epi32(D->NaNCode ? D->NaNCode : D->MaxCode);
  // |x| in units of the smallest step; at most 2^MantBits where it is used.
  const __m256 ToSteps =
      _mm256_castsi256_ps(_mm256_set1_epi32((D->MantBits - EMin + 127) << 23));
  const __m256 StepsLimit = _mm256_set1_ps((float)(1 << D->MantBits));
  const __m256i Gather = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

  for (size_t B = 0, I = 0; B < NBlocks; ++B) {
    const __m256 VScale = _mm256_set1_ps(Scales[B]);
    size_t End = I + Block;
    for (; I + 8 <= End; I += 8) {
      __m256i Bits =
          _mm256_castps_si256(_mm256_mul_ps(_mm256_loadu_ps(X + I), VScale));
      __m256i Abs = _mm256_and_si256(Bits, AbsMask);
      __m256i Sign = _mm256_sll_epi32(_mm256_srli_epi32(Bits, 31), SignCount);
      __m256 Steps = _mm256_min_ps(
          _mm256_mul_ps(_mm256_castsi256_ps(Abs), ToSteps), StepsLimit);

      __m256i Normal, Sub;
      if (!RBits) {
        // To nearest, ties to even.
        __m256i Odd = _mm256_and_si256(_mm256_srl_epi32(Abs, DropCount), One);
        Normal = _mm256_srl_epi32(
            _mm256_add_epi32(_mm256_add_epi32(Abs, HalfLess1), Odd), DropCount);
        Sub = _mm256_cvtps_epi32(Steps);
      } else {
        // Add eight random bits below the last place and truncate.
        __m256i R =
            _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(RBits + I)));
        __m256i Frac =
            _mm256_and_si256(_mm256_srl_epi32(Abs, Drop8Count), Byte);
        Normal =
            _mm256_add_epi32(_mm256_srl_epi32(Abs, DropCount),
                             _mm256_srli_epi32(_mm256_add_epi32(Frac, R), 8));
        __m256i Whole = _mm256_cvttps_epi32(Steps);
        __m256i SubFrac = _mm256_cvttps_epi32(
            _mm256_mul_ps(_mm256_sub_ps(Steps, _mm256_cvtepi32_ps(Whole)),
                          _mm256_set1_ps(256.0f)));
        Sub = _mm256_add_epi32(
            Whole, _mm256_srli_epi32(_mm256_add_epi32(SubFrac, R), 8));
      }
      Normal = _mm256_sub_epi32(Normal, BiasDiff);
      __m256i Code =
          _mm256_blendv_epi8(Normal, Sub, _mm256_cmpgt_epi32(MinNormal, Abs));
      Code = _mm256_min_epu32(Code, MaxCode); // also Inf

      __m256i IsNaN = _mm256_cmpgt_epi32(Abs, Inf);
      Code = _mm256_blendv_epi8(Code, NaNCode, IsNaN);
      if (!D->NaNCode) // no NaN in this format: the largest positive value
        Sign = _mm256_andnot_si256(IsNaN, Sign);
      Code = _mm256_or_si256(Code, Sign);

      // Eight 32-bit lanes to eight bytes.
      __m256i Packed =
          _mm256_packus_epi16(_mm256_packus_epi32(Code, Code), Code);
      Packed = _mm256_permutevar8x32_epi32(Packed, Gather);
      _mm_storel_epi64((__m128i *)(Codes + I), _mm256_castsi256_si128(Packed));
    }
    if (I < End) {
      mxfp_kernels_reference.encode_f32(E, X + I, 1, End - I, Scales + B,
                                        RBits ? RBits + I : NULL, Codes + I);
      I = End;
    }
  }
}

AVX2 static void avx2_decode_f32(mxfp_element E, const uint8_t *Codes,
                                 size_t NBlocks, size_t Block,
                                 const float *Scales, float *Out) {
  const mxfp_elem_desc *D = &mxfp_elem_descs[E];
  int SignBit = 1 << (D->ExpBits + D->MantBits);
  const __m128i RaiseCount = _mm_cvtsi32_si128(23 - D->MantBits);
  const __m128i SignCount = _mm_cvtsi32_si128(31 - D->ExpBits - D->MantBits);
  const __m256i MagMask = _mm256_set1_epi32(SignBit - 1);
  const __m256i SignMask = _mm256_set1_epi32((int)0x80000000u);
  const __m256i BiasDiff = _mm256_set1_epi32((127 - D->Bias) << D->MantBits);
  const __m256i MinNormal = _mm256_set1_epi32(1 << D->MantBits);
  const __m256i SpecialMin = _mm256_set1_epi32(D->SpecialMin);
  const __m256i InfCode = _mm256_set1_epi32(D->InfCode);
  const __m256i Inf = _mm256_set1_epi32(0x7f800000);
  const __m256i Quiet = _mm256_set1_epi32(0x00400000);
  // The smallest step: 2^(1 - Bias - MantBits).
  const __m256 Step = _mm256_castsi256_ps(
      _mm256_set1_epi32((1 - D->Bias - D->MantBits + 127) << 23));

  for (size_t B = 0, I = 0; B < NBlocks; ++B) {
    const __m256 VScale = _mm256_set1_ps(Scales[B]);
    size_t End = I + Block;
    for (; I + 8 <= End; I += 8) {
      __m256i C =
          _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(Codes + I)));
      __m256i Mag = _mm256_and_si256(C, MagMask);
      __m256i Normal =
          _mm256_sll_epi32(_mm256_add_epi32(Mag, BiasDiff), RaiseCount);
      __m256i Sub =
          _mm256_castps_si256(_mm256_mul_ps(_mm256_cvtepi32_ps(Mag), Step));
      __m256i Bits =
          _mm256_blendv_epi8(Normal, Sub, _mm256_cmpgt_epi32(MinNormal, Mag));
      // Inf, or a NaN above it.
      __m256i Special = _mm256_or_si256(
          Inf, _mm256_and_si256(_mm256_cmpgt_epi32(Mag, InfCode), Quiet));
      Bits = _mm256_blendv_epi8(Special, Bits,
                                _mm256_cmpgt_epi32(SpecialMin, Mag));
      Bits = _mm256_or_si256(
          Bits, _mm256_and_si256(_mm256_sll_epi32(C, SignCount), SignMask));
      _mm256_storeu_ps(Out + I,
                       _mm256_mul_ps(_mm256_castsi256_ps(Bits), VScale));
    }
    if (I < End) {
      mxfp_kernels_reference.decode_f32(E, Codes + I, 1, End - I, Scales + B,
                                        Out + I);
      I = End;
    }
  }
}

//--- Products ---------------------------------------------------------------//

AVX2 static __m256i e2m1_values(__m256i Nibbles) {
  const __m256i Table =
      _mm256_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
                       0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
  return _mm256_shuffle_epi8(Table, Nibbles);
}

// Sums of signed byte products, pairwise, as 16-bit lanes.
AVX2 static __m256i mul_pairs(__m256i X, __m256i Y) {
  return _mm256_maddubs_epi16(_mm256_abs_epi8(X), _mm256_sign_epi8(Y, X));
}

AVX2 static void avx2_fp4_block_sums(const uint8_t *A, const uint8_t *B,
                                     size_t NBlocks, size_t BlockBytes,
                                     int32_t *Out) {
  const __m256i Low = _mm256_set1_epi8(0x0f);
  size_t PerVector = 32 / BlockBytes; // blocks in 32 bytes: 4 or 2
  size_t Lanes = BlockBytes / 4;      // 32-bit lanes per block: 2 or 4
  size_t Blk = 0;
  for (; Blk + PerVector <= NBlocks; Blk += PerVector) {
    __m256i VA = _mm256_loadu_si256((const __m256i *)(A + Blk * BlockBytes));
    __m256i VB = _mm256_loadu_si256((const __m256i *)(B + Blk * BlockBytes));
    __m256i ALo = e2m1_values(_mm256_and_si256(VA, Low));
    __m256i AHi = e2m1_values(_mm256_and_si256(_mm256_srli_epi16(VA, 4), Low));
    __m256i BLo = e2m1_values(_mm256_and_si256(VB, Low));
    __m256i BHi = e2m1_values(_mm256_and_si256(_mm256_srli_epi16(VB, 4), Low));
    // Each 16-bit lane covers two bytes (at most 4 * 144), each 32-bit
    // lane four bytes.
    __m256i S16 = _mm256_add_epi16(mul_pairs(ALo, BLo), mul_pairs(AHi, BHi));
    __m256i S32 = _mm256_madd_epi16(S16, _mm256_set1_epi16(1));
    int32_t Lane[8];
    _mm256_storeu_si256((__m256i *)Lane, S32);
    for (size_t I = 0; I < PerVector; ++I) {
      int32_t Acc = 0;
      for (size_t L = 0; L < Lanes; ++L)
        Acc += Lane[I * Lanes + L];
      Out[Blk + I] = Acc;
    }
  }
  if (Blk < NBlocks)
    mxfp_kernels_reference.fp4_block_sums(A + Blk * BlockBytes,
                                          B + Blk * BlockBytes, NBlocks - Blk,
                                          BlockBytes, Out + Blk);
}

// Eight E4M3 codes to floats.
AVX2 static __m256 e4m3_decode(const uint8_t *P) {
  __m256i C = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)P));
  __m256i Mag = _mm256_and_si256(C, _mm256_set1_epi32(0x7f));
  __m256i Normal =
      _mm256_slli_epi32(_mm256_add_epi32(Mag, _mm256_set1_epi32(960)), 20);
  __m256i Sub = _mm256_castps_si256(
      _mm256_mul_ps(_mm256_cvtepi32_ps(Mag), _mm256_set1_ps(0x1p-9f)));
  __m256i Bits = _mm256_blendv_epi8(
      Normal, Sub, _mm256_cmpgt_epi32(_mm256_set1_epi32(8), Mag));
  Bits = _mm256_blendv_epi8(Bits, _mm256_set1_epi32(0x7fc00000),
                            _mm256_cmpeq_epi32(Mag, _mm256_set1_epi32(0x7f)));
  __m256i Sign = _mm256_and_si256(_mm256_slli_epi32(C, 24),
                                  _mm256_set1_epi32((int)0x80000000u));
  return _mm256_castsi256_ps(_mm256_or_si256(Bits, Sign));
}

AVX2 static void avx2_e4m3_block_sums(const uint8_t *A, const uint8_t *B,
                                      size_t NBlocks, double *Out) {
  for (size_t Blk = 0; Blk < NBlocks; ++Blk, A += 32, B += 32) {
    __m256d Acc = _mm256_setzero_pd();
    for (int I = 0; I < 32; I += 8) {
      // The product of two E4M3 values is exact in a float.
      __m256 P = _mm256_mul_ps(e4m3_decode(A + I), e4m3_decode(B + I));
      Acc = _mm256_add_pd(Acc, _mm256_cvtps_pd(_mm256_castps256_ps128(P)));
      Acc = _mm256_add_pd(Acc, _mm256_cvtps_pd(_mm256_extractf128_ps(P, 1)));
    }
    __m128d S =
        _mm_add_pd(_mm256_castpd256_pd128(Acc), _mm256_extractf128_pd(Acc, 1));
    Out[Blk] = _mm_cvtsd_f64(_mm_add_sd(S, _mm_unpackhi_pd(S, S)));
  }
}

AVX2 static void avx2_f64_block_sums(const double *A, const double *B,
                                     size_t NBlocks, double *Out) {
  for (size_t Blk = 0; Blk < NBlocks; ++Blk, A += 32, B += 32) {
    __m256d Acc0 = _mm256_setzero_pd(), Acc1 = Acc0;
    for (int I = 0; I < 32; I += 8) {
      Acc0 =
          _mm256_fmadd_pd(_mm256_loadu_pd(A + I), _mm256_loadu_pd(B + I), Acc0);
      Acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(A + I + 4),
                             _mm256_loadu_pd(B + I + 4), Acc1);
    }
    // Acc0 and Acc1 hold partial sums 0-3 and 4-7; this is mxfp_combine8.
    __m256d Acc = _mm256_add_pd(Acc0, Acc1);
    __m128d S =
        _mm_add_pd(_mm256_castpd256_pd128(Acc), _mm256_extractf128_pd(Acc, 1));
    Out[Blk] = _mm_cvtsd_f64(_mm_add_sd(S, _mm_unpackhi_pd(S, S)));
  }
}

static const mxfp_kernels Avx2Kernels = {"avx2",
                                         avx2_amax_f32,
                                         avx2_encode_f32,
                                         avx2_decode_f32,
                                         avx2_fp4_block_sums,
                                         avx2_e4m3_block_sums,
                                         avx2_f64_block_sums,
                                         NULL,
                                         NULL};

const mxfp_kernels *mxfp_kernels_native(void) {
  unsigned A, B, C, D;
  // The processor has AVX2 and FMA, and the system saves the YMM registers.
  if (!__get_cpuid(1, &A, &B, &C, &D) || !(C & (1u << 27)) || // OSXSAVE
      !(C & (1u << 12)))                                      // FMA
    return NULL;
  unsigned XCR0Lo, XCR0Hi;
  __asm__("xgetbv" : "=a"(XCR0Lo), "=d"(XCR0Hi) : "c"(0));
  if ((XCR0Lo & 6) != 6)
    return NULL;
  if (!__get_cpuid_count(7, 0, &A, &B, &C, &D) || !(B & (1u << 5)))
    return NULL;
  return &Avx2Kernels;
}

//--- AMX --------------------------------------------------------------------//
//
// A tile holds up to 16 rows of 64 bytes, and one instruction multiplies two
// tiles of signed bytes into a tile of 32-bit sums: C[m][n] += sum over k and
// t < 4 of A[m][4k + t] * B[k][4n + t].  A is the rows of the first operand
// as they are; B is the rows of the second with their columns taken four at
// a time, which is how its tile wants them.
//
// This code has been compiled but never run: neither a processor nor an
// emulator with AMX was available where it was written.  It is therefore
// only used when selected by name.

#if defined(__linux__)

#include <string.h>
#include <sys/syscall.h>

// <unistd.h> only declares this with extensions enabled.
long syscall(long Number, ...);

#define AMX __attribute__((target("amx-tile,amx-int8")))

static size_t amx_fp4_tile_rows(void) { return 16; }

AMX static void amx_fp4_tile_sums(const int8_t *A, size_t AStride, size_t ARows,
                                  const int8_t *B, size_t BStride, size_t BRows,
                                  size_t Block, int32_t *Out) {
  struct {
    uint8_t Palette, StartRow, Reserved[14];
    uint16_t ColsB[16];
    uint8_t Rows[16];
  } __attribute__((aligned(64))) Config;
  memset(&Config, 0, sizeof(Config));
  Config.Palette = 1;
  Config.Rows[0] = (uint8_t)ARows; // A: ARows x Block bytes
  Config.ColsB[0] = (uint16_t)Block;
  Config.Rows[1] = (uint8_t)(Block / 4); // B: a row for every four columns
  Config.ColsB[1] = (uint16_t)(BRows * 4);
  Config.Rows[2] = (uint8_t)ARows; // C: ARows x BRows sums
  Config.ColsB[2] = (uint16_t)(BRows * 4);

  int8_t QB[8 * 64];
  int32_t C[16 * 16];
  for (size_t Q = 0; Q < Block / 4; ++Q)
    for (size_t J = 0; J < BRows; ++J)
      memcpy(QB + Q * 64 + 4 * J, B + J * BStride + 4 * Q, 4);

  _tile_loadconfig(&Config);
  _tile_zero(2);
  _tile_loadd(0, A, AStride);
  _tile_loadd(1, QB, 64);
  _tile_dpbssd(2, 0, 1);
  _tile_stored(2, C, 64);
  _tile_release();
  for (size_t I = 0; I < ARows; ++I)
    memcpy(Out + I * BRows, C + I * 16, BRows * sizeof(int32_t));
}

static const mxfp_kernels AmxKernels = {"amx",
                                        avx2_amax_f32,
                                        avx2_encode_f32,
                                        avx2_decode_f32,
                                        avx2_fp4_block_sums,
                                        avx2_e4m3_block_sums,
                                        avx2_f64_block_sums,
                                        amx_fp4_tile_rows,
                                        amx_fp4_tile_sums};

const mxfp_kernels *mxfp_kernels_optional(size_t Index) {
  if (Index != 0 || !mxfp_kernels_native())
    return NULL;
  unsigned A, B, C, D;
  // AMX tiles and 8-bit integer products.
  if (!__get_cpuid_count(7, 0, &A, &B, &C, &D) || !(D & (1u << 24)) ||
      !(D & (1u << 25)))
    return NULL;
  // The system only saves the tile registers of a process that asks for
  // them: ARCH_REQ_XCOMP_PERM for the tile data, state component 18.
  if (syscall(SYS_arch_prctl, 0x1023, 18) != 0)
    return NULL;
  unsigned XCR0Lo, XCR0Hi;
  __asm__("xgetbv" : "=a"(XCR0Lo), "=d"(XCR0Hi) : "c"(0));
  if ((XCR0Lo & (3u << 17)) != (3u << 17))
    return NULL;
  return &AmxKernels;
}

#else // !__linux__

const mxfp_kernels *mxfp_kernels_optional(size_t Index) {
  (void)Index;
  return NULL;
}

#endif

#endif // __x86_64__
