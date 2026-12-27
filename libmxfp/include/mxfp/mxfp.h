/*===-- mxfp/mxfp.h - Block-scaled low-precision floating point ----*- C
-*-===*\
|*
|* Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
|* See https://llvm.org/LICENSE.txt for license information.
|* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
|*
|*===----------------------------------------------------------------------===*|
|*
|* libmxfp: quantization, dequantization and arithmetic for block-scaled
|* low-precision floating-point tensors (MXFP8, MXFP4, NVFP4, FP8 with one
|* scale per tensor), plus bfloat16 conversions.
|*
|* None of these formats has scalar values: an element only has a meaning
|* together with the scale factor that its block shares.  A tensor is
|* therefore always described by three things, kept in separate buffers:
|*
|*   data    the elements; one byte each for the 8-bit formats, two per byte
|*           for the 4-bit ones (element 2i in the low nibble of byte i,
|*           element 2i+1 in the high nibble)
|*   scales  one byte per block of elements
|*   global  one float per tensor (NVFP4 and the per-tensor FP8 formats);
|*           it is the factor that decoding multiplies by
|*
|* A matrix is stored row by row.  Every row starts on a byte boundary and
|* has its own blocks, so a row of `cols` elements takes
|* mxfp_data_bytes(fmt, cols) bytes and mxfp_scale_count(fmt, cols) scales.
|*
|* The library depends on the C library only.
|*
\*===----------------------------------------------------------------------===*/

#ifndef MXFP_MXFP_H
#define MXFP_MXFP_H

#include <stddef.h>
#include <stdint.h>

#define MXFP_VERSION_MAJOR 0
#define MXFP_VERSION_MINOR 1

#if defined(_WIN32)
#define MXFP_API
#else
#define MXFP_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Element encodings.  ExMy: one sign bit, x exponent bits, y mantissa bits. */
typedef enum mxfp_element {
  MXFP_ELEM_E2M1 = 0, /* 4 bits, magnitudes 0 0.5 1 1.5 2 3 4 6, no Inf/NaN */
  MXFP_ELEM_E4M3 = 1, /* 8 bits, largest 448, NaN, no Inf */
  MXFP_ELEM_E5M2 = 2  /* 8 bits, largest 57344, Inf and NaN */
} mxfp_element;

/* Block scale encodings. */
typedef enum mxfp_scale {
  MXFP_SCALE_NONE = 0, /* no block scales: one global scale only */
  MXFP_SCALE_E8M0 = 1, /* power of two: 2^(code - 127); code 255 is NaN */
  MXFP_SCALE_E4M3 = 2  /* an E4M3 value */
} mxfp_scale;

typedef enum mxfp_format {
  MXFP_FMT_MXFP8_E4M3 = 0, /* blocks of 32 E4M3, E8M0 scale */
  MXFP_FMT_MXFP8_E5M2 = 1, /* blocks of 32 E5M2, E8M0 scale */
  MXFP_FMT_MXFP4 = 2,      /* blocks of 32 E2M1, E8M0 scale */
  MXFP_FMT_NVFP4 = 3,      /* blocks of 16 E2M1, E4M3 scale, global scale */
  MXFP_FMT_FP8_E4M3 = 4,   /* E4M3, global scale only */
  MXFP_FMT_FP8_E5M2 = 5,   /* E5M2, global scale only */
  /* FP8 with blocks of 128 and a power-of-two scale: the "FP8 block
     scaling" of NVIDIA Transformer Engine. */
  MXFP_FMT_FP8_B128_E4M3 = 6, /* blocks of 128 E4M3, E8M0 scale */
  MXFP_FMT_FP8_B128_E5M2 = 7  /* blocks of 128 E5M2, E8M0 scale */
} mxfp_format;

enum { MXFP_FORMAT_COUNT = 8 };

typedef struct mxfp_format_info {
  const char *name;
  mxfp_element element;
  mxfp_scale scale;
  unsigned element_bits; /* 4 or 8 */
  unsigned block_size;   /* elements per block scale; 0 if there are none */
  int has_global_scale;  /* nonzero if the format uses the global scale */
  float element_max;     /* largest finite element magnitude */
} mxfp_format_info;

typedef enum mxfp_rounding {
  MXFP_ROUND_NEAREST_EVEN = 0,
  MXFP_ROUND_STOCHASTIC = 1 /* up with probability equal to the fraction */
} mxfp_rounding;

/* Options for quantization; pass NULL for the defaults (round to nearest
   even, one scale per block of a row).  Stochastic rounding draws from a
   generator seeded with `seed`.

   `tile_rows`, if above 1, makes blocks share their scale down the rows as
   well: rows are taken in groups of that many, and a block's scale comes
   from the largest magnitude in the same block of all the rows of the
   group.  This is the "2D" scaling used for weights, with 16 for NVFP4 and
   128 for FP8 in blocks of 128; it gives the same scales whether the matrix
   or its transpose is quantized.  The result is stored as usual, with the
   scale repeated in each row.  Formats without block scales ignore it. */
typedef struct mxfp_quantize_options {
  mxfp_rounding rounding;
  uint64_t seed;
  uint32_t tile_rows;
} mxfp_quantize_options;

enum {
  MXFP_OK = 0,
  MXFP_ERR_FORMAT = -1,      /* unknown format */
  MXFP_ERR_ARGUMENT = -2,    /* null pointer or unsupported option */
  MXFP_ERR_MEMORY = -3,      /* out of memory */
  MXFP_ERR_UNSUPPORTED = -4, /* not possible on this device; see mxfp_cuda.h */
  MXFP_ERR_DEVICE = -5       /* the device reported an error */
};

/* Returns NULL for an unknown format. */
MXFP_API const mxfp_format_info *mxfp_get_format_info(mxfp_format fmt);

/* Bytes of element data, and number of block scales, for a row of `n`
   elements.  Both are 0 for an unknown format. */
MXFP_API size_t mxfp_data_bytes(mxfp_format fmt, size_t n);
MXFP_API size_t mxfp_scale_count(mxfp_format fmt, size_t n);

/*--- Single elements (building blocks; a tensor needs its scales too) ------*/

/* Encode with saturation to the largest finite magnitude.  A NaN becomes
   +6 in E2M1, which has no NaN, and stays a NaN in E4M3 and E5M2.  `rbits`
   is used only for stochastic rounding: eight random bits. */
MXFP_API uint8_t mxfp_encode_element(mxfp_element e, float x,
                                     mxfp_rounding rounding, uint8_t rbits);
MXFP_API float mxfp_decode_element(mxfp_element e, uint8_t code);

/* E8M0 scale: the smallest power of two that is not below `x`, limited to
   2^-127 .. 2^127.  A NaN gives 255. */
MXFP_API uint8_t mxfp_e8m0_from_f32(float x);
MXFP_API float mxfp_e8m0_to_f32(uint8_t code);

/*--- bfloat16 (stored as uint16_t so that no compiler support is needed) ---*/

MXFP_API uint16_t mxfp_bf16_from_f32(float x); /* round to nearest even */
MXFP_API float mxfp_bf16_to_f32(uint16_t x);
MXFP_API void mxfp_bf16_from_f32_n(const float *src, size_t n, uint16_t *dst);
MXFP_API void mxfp_bf16_to_f32_n(const uint16_t *src, size_t n, float *dst);

/* Products of bfloat16 vectors and matrices, with a float result.

   mxfp_bf16_dot is the dot product of two vectors of `n` elements.
   mxfp_bf16_gemm_f32 is c = a * transpose(b) for `a` of arows x cols and `b`
   of brows x cols, both row-major: c is arows x brows floats, and c[i][j]
   the dot product of row i of a and row j of b, with the bits that
   mxfp_bf16_dot gives.

   The product of two bfloat16 values is exact in a double, and the sum is
   taken in double and rounded to float once, so the result is at least as
   accurate as accumulating in float, which is what the bfloat16 dot-product
   instructions of processors do.  Those instructions are not used: they
   differ from one another in how they round, and the results here are the
   same on every processor.  The order of the additions is fixed: elements
   are taken 32 at a time, each such sum formed from eight partial sums as
   for the 8-bit formats, and the sums added in order.

   mxfp_bf16_gemm_f32 returns MXFP_OK, MXFP_ERR_ARGUMENT or MXFP_ERR_MEMORY.

   mxfp_bf16_matmul_f32 is the ordinary product c = a * b, for `a` of
   rows x inner and `b` of inner x cols, both row-major: c is rows x cols.
   It is the previous function applied to the transpose of `b`, which it
   forms in working memory. */
MXFP_API int mxfp_bf16_matmul_f32(const uint16_t *a, size_t rows, size_t inner,
                                  const uint16_t *b, size_t cols, float *c);
MXFP_API float mxfp_bf16_dot(const uint16_t *a, const uint16_t *b, size_t n);
MXFP_API int mxfp_bf16_gemm_f32(const uint16_t *a, size_t arows,
                                const uint16_t *b, size_t brows, size_t cols,
                                float *c);

/*--- Quantization -----------------------------------------------------------*/

/* Quantize the matrix `src` (rows x cols, row-major) into `data`, `scales`
   and `*global`.  Blocks run along each row.  `scales` may be NULL for a
   format without block scales and `global` may be NULL for a format without
   a global scale.  Returns MXFP_OK or a negative MXFP_ERR_ value. */
MXFP_API int mxfp_quantize_f32(mxfp_format fmt, const float *src, size_t rows,
                               size_t cols, uint8_t *data, uint8_t *scales,
                               float *global,
                               const mxfp_quantize_options *options);
MXFP_API int mxfp_quantize_bf16(mxfp_format fmt, const uint16_t *src,
                                size_t rows, size_t cols, uint8_t *data,
                                uint8_t *scales, float *global,
                                const mxfp_quantize_options *options);

/* Quantizes the transpose of `src`: the result is a matrix of `cols` rows of
   `rows` elements whose blocks run down the columns of `src`.

   This is what the ordinary product c = a * b needs for its second operand.
   A product sums over the columns of `a` and the rows of `b`, and the
   elements that are summed must share their scales, so the blocks of `b`
   have to run down its columns; quantized this way, b is the second operand
   of mxfp_gemm_f32, which then computes a * b:

     mxfp_quantize_f32(fmt, a, m, k, ...);              a: m rows of k
     mxfp_quantize_transposed_f32(fmt, b, k, n, ...);   b: n rows of k
     mxfp_gemm_f32(&ta, &tb, c);                        c = a * b, m x n

   The data buffer holds cols * mxfp_data_bytes(fmt, rows) bytes and the
   scales buffer cols * mxfp_scale_count(fmt, rows).  The options apply to
   the transpose.  Returns as mxfp_quantize_f32, or MXFP_ERR_MEMORY. */
MXFP_API int mxfp_quantize_transposed_f32(mxfp_format fmt, const float *src,
                                          size_t rows, size_t cols,
                                          uint8_t *data, uint8_t *scales,
                                          float *global,
                                          const mxfp_quantize_options *options);
MXFP_API int
mxfp_quantize_transposed_bf16(mxfp_format fmt, const uint16_t *src, size_t rows,
                              size_t cols, uint8_t *data, uint8_t *scales,
                              float *global,
                              const mxfp_quantize_options *options);

/* The reverse.  `global` is ignored by formats that do not use it. */
MXFP_API int mxfp_dequantize_f32(mxfp_format fmt, const uint8_t *data,
                                 const uint8_t *scales, float global,
                                 size_t rows, size_t cols, float *dst);
MXFP_API int mxfp_dequantize_bf16(mxfp_format fmt, const uint8_t *data,
                                  const uint8_t *scales, float global,
                                  size_t rows, size_t cols, uint16_t *dst);

/* The second half of quantization, for code that finds the largest
   magnitudes itself (libmxfp_cuda does, on the GPU): from the largest
   magnitude of each of `nblocks` blocks and of the whole tensor, the block
   scales, the factor that each block's elements are multiplied by before
   they are encoded, and the global scale.  For a format without block scales
   there is one factor and `block_amax`, `nblocks` and `scales` are unused;
   `tensor_amax` is only used by the formats with a global scale, and
   `global` may be NULL. */
MXFP_API int mxfp_scales_from_amax(mxfp_format fmt, const float *block_amax,
                                   size_t nblocks, float tensor_amax,
                                   uint8_t *scales, float *factors,
                                   float *global);

/*--- Arithmetic on quantized data ------------------------------------------*/

/* One operand of a product: `rows` x `cols`, blocks along the rows. */
typedef struct mxfp_tensor {
  mxfp_format format;
  const uint8_t *data;
  const uint8_t *scales; /* NULL if the format has no block scales */
  float global;          /* ignored if the format has no global scale */
  size_t rows;
  size_t cols;
} mxfp_tensor;

/* Dot product of row `arow` of `a` and row `brow` of `b`, which must have
   the same number of columns and the same block size (the element formats
   may differ).  The products of each block are summed first and that sum
   is multiplied by the two block scales, as hardware for these formats
   does.  Returns MXFP_OK or a negative MXFP_ERR_ value. */
MXFP_API int mxfp_dot(const mxfp_tensor *a, size_t arow, const mxfp_tensor *b,
                      size_t brow, float *result);

/* c = a * transpose(b): `c` is a->rows x b->rows floats, row-major, and
   c[i][j] is the dot product of row i of `a` and row j of `b`, with the
   same bits as mxfp_dot gives.  It allocates working memory, and returns
   MXFP_ERR_MEMORY if it cannot. */
MXFP_API int mxfp_gemm_f32(const mxfp_tensor *a, const mxfp_tensor *b,
                           float *c);

/*--- Scale layout for GPU matrix products -----------------------------------*/

/* This library keeps the block scales of a matrix as rows x scales_per_row
   bytes in row-major order, scales_per_row being mxfp_scale_count(fmt,
   cols).  NVIDIA's block-scaled matrix products (cuBLASLt, and Transformer
   Engine on top of it) take them in a tiled order instead: tiles of 128 rows
   by 4 scales, 512 bytes each, stored row-major, and inside a tile the scale
   of (row r, scale k) at offset (r % 32) * 16 + (r / 32) * 4 + k.  Both
   dimensions are padded to whole tiles and the padding is zero.

   mxfp_swizzled_scale_bytes() is the size of that form.  mxfp_swizzle_scales()
   writes it to `out`, which must not overlap `scales`; cuBLASLt wants it
   aligned to 16 bytes.  mxfp_unswizzle_scales() is the reverse and ignores
   the padding.  The functions move bytes and do not depend on the format. */
MXFP_API size_t mxfp_swizzled_scale_bytes(size_t rows, size_t scales_per_row);
MXFP_API int mxfp_swizzle_scales(const uint8_t *scales, size_t rows,
                                 size_t scales_per_row, uint8_t *out);
MXFP_API int mxfp_unswizzle_scales(const uint8_t *swizzled, size_t rows,
                                   size_t scales_per_row, uint8_t *out);

/*--- Entry points for compiler-generated code -------------------------------*/

/* The same operations with every argument a scalar or a pointer, so that a
   compiler can call them without building structures (the MLIR `mxfp`
   dialect lowers to these).  They cannot report an error: on one, they print
   a message and call abort().  `fmt` is an mxfp_format.

   mxfp_rt_quantize_* return the global scale (1 for a format without one),
   round stochastically, with `seed`, if `stochastic` is nonzero, and share
   scales down `tile_rows` rows if that is above 1 (see
   mxfp_quantize_options).
   mxfp_rt_dot is the product of row `arow` of a and row `brow` of b. */
MXFP_API float mxfp_rt_quantize_f32(int32_t fmt, const float *src, size_t rows,
                                    size_t cols, uint8_t *data, uint8_t *scales,
                                    int32_t stochastic, uint64_t seed,
                                    uint64_t tile_rows);
MXFP_API float mxfp_rt_quantize_bf16(int32_t fmt, const uint16_t *src,
                                     size_t rows, size_t cols, uint8_t *data,
                                     uint8_t *scales, int32_t stochastic,
                                     uint64_t seed, uint64_t tile_rows);
/* The same for the transpose of `src`, as mxfp_quantize_transposed_f32. */
MXFP_API float mxfp_rt_quantize_transposed_f32(
    int32_t fmt, const float *src, size_t rows, size_t cols, uint8_t *data,
    uint8_t *scales, int32_t stochastic, uint64_t seed, uint64_t tile_rows);
MXFP_API float mxfp_rt_quantize_transposed_bf16(
    int32_t fmt, const uint16_t *src, size_t rows, size_t cols, uint8_t *data,
    uint8_t *scales, int32_t stochastic, uint64_t seed, uint64_t tile_rows);
/* Products of bfloat16 matrices: mxfp_bf16_gemm_f32 and
   mxfp_bf16_matmul_f32. */
MXFP_API void mxfp_rt_bf16_gemm_f32(const uint16_t *a, size_t arows,
                                    const uint16_t *b, size_t brows,
                                    size_t cols, float *c);
MXFP_API void mxfp_rt_bf16_matmul_f32(const uint16_t *a, size_t rows,
                                      size_t inner, const uint16_t *b,
                                      size_t cols, float *c);
MXFP_API void mxfp_rt_dequantize_f32(int32_t fmt, const uint8_t *data,
                                     const uint8_t *scales, float global,
                                     size_t rows, size_t cols, float *dst);
MXFP_API void mxfp_rt_dequantize_bf16(int32_t fmt, const uint8_t *data,
                                      const uint8_t *scales, float global,
                                      size_t rows, size_t cols, uint16_t *dst);
MXFP_API void mxfp_rt_gemm_f32(int32_t afmt, const uint8_t *adata,
                               const uint8_t *ascales, float aglobal,
                               size_t arows, int32_t bfmt, const uint8_t *bdata,
                               const uint8_t *bscales, float bglobal,
                               size_t brows, size_t cols, float *c);
MXFP_API float mxfp_rt_dot(int32_t afmt, const uint8_t *adata,
                           const uint8_t *ascales, float aglobal, size_t arows,
                           size_t arow, int32_t bfmt, const uint8_t *bdata,
                           const uint8_t *bscales, float bglobal, size_t brows,
                           size_t brow, size_t cols);

/* An accelerator for the entry points above: functions that they try
   first.  Each may be NULL.  If one returns anything but MXFP_OK (or NULL,
   for matrix_create), the work is done here as usual, so an accelerator can
   decline what it does not handle (MXFP_ERR_UNSUPPORTED) and cannot make a
   product fail.  mxfp_rt_set_accelerator(NULL) removes it.

   libmxfp_cuda installs one when it is loaded, which is how code that a
   compiler generated uses a GPU without being compiled for it.  With an
   accelerator the results agree with the ones computed here to rounding,
   not to the last bit.  Only the mxfp_rt_ functions are affected:
   mxfp_gemm_f32 always computes here. */
typedef struct mxfp_rt_accelerator {
  /* The interface of mxfp_gemm_f32. */
  int (*gemm)(const mxfp_tensor *a, const mxfp_tensor *b, float *c);
  /* A copy of a matrix on the device, or NULL; its release; and the product
     of two such copies, written to host memory. */
  void *(*matrix_create)(const mxfp_tensor *host);
  void (*matrix_destroy)(void *matrix);
  int (*matrix_gemm)(const void *a, const void *b, float *c);
  /* The same product with the result left on the device, as rows of floats,
     or NULL; its copy to host memory; its release; and its quantization on
     the device to a matrix as matrix_create returns, or NULL, with the
     global scale stored through `global`. */
  void *(*values_gemm)(const void *a, const void *b);
  int (*values_download)(const void *values, float *dst);
  void (*values_destroy)(void *values);
  void *(*values_quantize)(const void *values, mxfp_format fmt,
                           const mxfp_quantize_options *options, float *global);
  /* The interface of mxfp_bf16_gemm_f32. */
  int (*bf16_gemm)(const uint16_t *a, size_t arows, const uint16_t *b,
                   size_t brows, size_t cols, float *c);
  /* bfloat16 matrices on the device: a copy of one, or NULL; its release;
     the product of two with the result left on the device, as values_gemm
     returns it; and such a result converted to bfloat16 on the device. */
  void *(*bf16_create)(const uint16_t *host, size_t rows, size_t cols);
  void (*bf16_destroy)(void *matrix);
  void *(*bf16_values_gemm)(const void *a, const void *b);
  void *(*values_to_bf16)(const void *values);
} mxfp_rt_accelerator;

/* The structure must stay valid while it is installed. */
MXFP_API void mxfp_rt_set_accelerator(const mxfp_rt_accelerator *accelerator);

/* Matrices that stay on a device between products, for compiler-generated
   code (the MLIR dialect's !mxfp.device_matrix).

   mxfp_rt_matrix_to_device returns a handle for the matrix.  If an
   accelerator is installed and takes the matrix, a copy now lives on its
   device and products of such handles run there without copying the
   operands again.  Otherwise the handle refers to the host buffers and the
   products are computed here.  Either way the buffers must stay valid and
   unchanged until mxfp_rt_matrix_release, which frees the handle and the
   copy.

   mxfp_rt_device_gemm_f32 is c = a * transpose(b) for two handles, written
   to host memory.  Like the other mxfp_rt_ functions, these abort on an
   error. */
MXFP_API void *mxfp_rt_matrix_to_device(int32_t fmt, const uint8_t *data,
                                        const uint8_t *scales, float global,
                                        size_t rows, size_t cols);
MXFP_API void mxfp_rt_matrix_release(void *matrix);
MXFP_API void mxfp_rt_device_gemm_f32(const void *a, const void *b, float *c);

/* Results that stay on a device as well (the dialect's !mxfp.device_values).

   mxfp_rt_device_gemm is the same product with the result kept: it returns
   a handle for rows(a) x rows(b) floats, on the device if the operands are
   there.  mxfp_rt_values_to_host copies them to host memory, and
   mxfp_rt_values_release frees the handle.

   mxfp_rt_values_quantize quantizes such a result to a format, with the
   options of mxfp_rt_quantize_f32, and returns a matrix handle as
   mxfp_rt_matrix_to_device does, to be released with mxfp_rt_matrix_release.
   With an accelerator that can, this happens on the device, so that the result
   of one product becomes an operand of the next without leaving it; the bytes
   are the ones that mxfp_quantize_f32 produces.  Otherwise it happens here, in
   buffers that belong to the handle. */
MXFP_API void *mxfp_rt_device_gemm(const void *a, const void *b);
MXFP_API void mxfp_rt_values_to_host(const void *values, float *dst);
MXFP_API void mxfp_rt_values_release(void *values);
MXFP_API void *mxfp_rt_values_quantize(const void *values, int32_t fmt,
                                       int32_t stochastic, uint64_t seed,
                                       uint64_t tile_rows);

/* bfloat16 matrices that stay on a device (the dialect's !mxfp.device_bf16).

   mxfp_rt_bf16_to_device returns a handle for a matrix of rows x cols
   bfloat16 values, a copy on the device if an accelerator takes it and a
   reference to the buffer otherwise; the buffer must stay valid and
   unchanged until mxfp_rt_bf16_release.  mxfp_rt_device_bf16_gemm is
   c = a * transpose(b) with the result kept, a handle as
   mxfp_rt_device_gemm returns, which mxfp_rt_values_to_host,
   mxfp_rt_values_quantize and mxfp_rt_values_release take.
   mxfp_rt_values_to_bf16 rounds such a result to bfloat16, to nearest even,
   where it is, and returns a matrix handle: the operand of a next product. */
MXFP_API void *mxfp_rt_bf16_to_device(const uint16_t *data, size_t rows,
                                      size_t cols);
MXFP_API void mxfp_rt_bf16_release(void *matrix);
MXFP_API void *mxfp_rt_device_bf16_gemm(const void *a, const void *b);
MXFP_API void *mxfp_rt_values_to_bf16(const void *values);

/*--- Kernels ----------------------------------------------------------------*/

/* The products use vector instructions where the processor has them: "avx2"
   on x86-64, "neon" on AArch64, "rvv" on RISC-V with the V extension, and
   otherwise the portable "reference" code.  All of them give the same
   results, bit for bit, except for the sign and payload of a NaN.
   mxfp_select_kernel() switches to the named set, or back to the best one
   for this processor when given NULL; it returns MXFP_ERR_ARGUMENT for a set
   that this processor or this build does not have.  It is meant for testing
   and must not run while another thread is using the library. */
MXFP_API const char *mxfp_kernel_name(void);
/* The names that mxfp_select_kernel() accepts on this processor, for index
   0, 1, ... until NULL: "reference", the default set, and then the sets that
   are only used when selected.  Those are "amx" on x86-64 with AMX (tiles
   and 8-bit integers) and "sme" on AArch64 with SME, both for matrix
   products of 4-bit formats.  They are not defaults because nothing
   measured shows them to be faster; "amx" has not even been run, for want
   of a processor or an emulator with AMX where it was written.  The last
   is "reference-tiles", the portable code going through the path that those
   two take. */
MXFP_API const char *mxfp_kernel_available(size_t index);
MXFP_API int mxfp_select_kernel(const char *name);

#ifdef __cplusplus
}
#endif

#endif /* MXFP_MXFP_H */
