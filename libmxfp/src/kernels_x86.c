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
  __m256i Bits =
      _mm256_blendv_epi8(Normal, Sub,
                         _mm256_cmpgt_epi32(_mm256_set1_epi32(8), Mag));
  Bits = _mm256_blendv_epi8(
      Bits, _mm256_set1_epi32(0x7fc00000),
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
    __m128d S = _mm_add_pd(_mm256_castpd256_pd128(Acc),
                           _mm256_extractf128_pd(Acc, 1));
    Out[Blk] = _mm_cvtsd_f64(_mm_add_sd(S, _mm_unpackhi_pd(S, S)));
  }
}

AVX2 static void avx2_f64_block_sums(const double *A, const double *B,
                                     size_t NBlocks, double *Out) {
  for (size_t Blk = 0; Blk < NBlocks; ++Blk, A += 32, B += 32) {
    __m256d Acc0 = _mm256_setzero_pd(), Acc1 = Acc0;
    for (int I = 0; I < 32; I += 8) {
      Acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(A + I), _mm256_loadu_pd(B + I),
                             Acc0);
      Acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(A + I + 4),
                             _mm256_loadu_pd(B + I + 4), Acc1);
    }
    // Acc0 and Acc1 hold partial sums 0-3 and 4-7; this is mxfp_combine8.
    __m256d Acc = _mm256_add_pd(Acc0, Acc1);
    __m128d S = _mm_add_pd(_mm256_castpd256_pd128(Acc),
                           _mm256_extractf128_pd(Acc, 1));
    Out[Blk] = _mm_cvtsd_f64(_mm_add_sd(S, _mm_unpackhi_pd(S, S)));
  }
}

static const mxfp_kernels Avx2Kernels = {"avx2", avx2_fp4_block_sums,
                                         avx2_e4m3_block_sums,
                                         avx2_f64_block_sums};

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

#endif // __x86_64__
