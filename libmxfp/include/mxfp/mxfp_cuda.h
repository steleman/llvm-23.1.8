/*===-- mxfp/mxfp_cuda.h - Products on an NVIDIA GPU ---------------*- C
-*-===*\
|*
|* Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
|* See https://llvm.org/LICENSE.txt for license information.
|* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
|*
|*===----------------------------------------------------------------------===*|
|*
|* libmxfp_cuda: the matrix product of libmxfp on an NVIDIA GPU, with the
|* block-scaled tensor-core kernels of CUTLASS.  It is a library of its own,
|* built only on request, so that libmxfp itself keeps depending on nothing
|* but the C library.
|*
|* The operands are the buffers that libmxfp uses, unchanged: the element
|* data goes to the GPU as it is, and the block scales after
|* mxfp_swizzle_scales().
|*
|* The results agree with mxfp_gemm_f32 to float rounding, not to the last
|* bit: tensor cores do not define the order of their additions.
|*
\*===----------------------------------------------------------------------===*/

#ifndef MXFP_MXFP_CUDA_H
#define MXFP_MXFP_CUDA_H

#include "mxfp/mxfp.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The name of the GPU that the products run on, or NULL if there is none
   that has block-scaled products (compute capability 10.0 or later). */
MXFP_API const char *mxfp_cuda_device_name(void);

/* c = a * transpose(b), as mxfp_gemm_f32, computed on the GPU.  `a`, `b` and
   `c` are in host memory; the function copies them to the device and back.

   Returns MXFP_OK, or
     MXFP_ERR_UNSUPPORTED  there is no suitable GPU, or it has no kernel for
                           this pair of formats or for these sizes; nothing
                           was computed, and mxfp_gemm_f32 can be used
     MXFP_ERR_DEVICE       the GPU reported an error
     MXFP_ERR_FORMAT, MXFP_ERR_ARGUMENT, MXFP_ERR_MEMORY  as mxfp_gemm_f32

   Supported pairs of formats: NVFP4 with NVFP4, MXFP4 with MXFP4, and the
   8-bit formats with one another when they have the same blocks (MXFP8 with
   MXFP8, FP8 with one scale per tensor with the same, FP8 in blocks of 128
   with the same), each of the two with E4M3 or E5M2 elements.  The number
   of columns must be a multiple of 32; the numbers of rows are free. */
MXFP_API int mxfp_cuda_gemm_f32(const mxfp_tensor *a, const mxfp_tensor *b,
                                float *c);

/* c = a * transpose(b) for bfloat16 matrices, as mxfp_bf16_gemm_f32, on the
   GPU, with host buffers.  The number of columns must be a multiple of 8.
   Returns as mxfp_cuda_gemm_f32.  The tensor cores accumulate in float, so
   the result agrees with mxfp_bf16_gemm_f32, which sums in double, to float
   rounding. */
MXFP_API int mxfp_cuda_bf16_gemm_f32(const uint16_t *a, size_t arows,
                                     const uint16_t *b, size_t brows,
                                     size_t cols, float *c);

/*--- Operands that stay on the device ---------------------------------------*/

/* A matrix whose element data and block scales are in device memory, so that
   it can take part in many products without being copied again. */
typedef struct mxfp_cuda_matrix mxfp_cuda_matrix;

/* Copies a matrix to the device.  The scales are put in the layout that the
   kernels read.  The matrix does not refer to the host buffers afterwards.
   Returns the same values as mxfp_cuda_gemm_f32. */
MXFP_API int mxfp_cuda_matrix_create(const mxfp_tensor *host,
                                     mxfp_cuda_matrix **matrix);

/* Makes a matrix of buffers that are on the device already, without copying
   them and without taking ownership: `data` holds rows x cols elements in
   the layout of libmxfp, and `scales` the block scales in the tiled layout
   of mxfp_swizzle_scales(), mxfp_swizzled_scale_bytes() of them, aligned to
   16 bytes.  The buffers must outlive the matrix.  Only for the formats with
   blocks of 16 or 32, whose scales the kernels read as they are. */
MXFP_API int mxfp_cuda_matrix_wrap(mxfp_format format, const void *data,
                                   const void *scales, float global,
                                   size_t rows, size_t cols,
                                   mxfp_cuda_matrix **matrix);

/* Frees a matrix, and its buffers if mxfp_cuda_matrix_create() made them.
   NULL is accepted. */
MXFP_API void mxfp_cuda_matrix_destroy(mxfp_cuda_matrix *matrix);

/* c = a * transpose(b) with everything on the device: `c` is device memory
   for rows(a) x rows(b) floats, row-major.  Nothing is copied to or from
   the host.  When the second operand was wrapped and its number of rows is
   not a multiple of four, or the result's number of columns is not, the
   function makes a padded copy on the device first. */
MXFP_API int mxfp_cuda_gemm_f32_device(const mxfp_cuda_matrix *a,
                                       const mxfp_cuda_matrix *b, float *c);

/* Quantizes floats that are on the device, `values` being rows x cols of
   them row-major, to a matrix on the device, with the options of
   mxfp_quantize_f32 (NULL for the defaults): to nearest even or
   stochastically, and with scales shared down the rows.  The result has the
   bytes that mxfp_quantize_f32 produces from the same floats and options,
   stochastic rounding included: the random bits of an element depend only
   on the seed and its position.  The number of columns must be a multiple
   of 32. */
MXFP_API int mxfp_cuda_quantize_f32_device(mxfp_format format,
                                           const float *values, size_t rows,
                                           size_t cols,
                                           const mxfp_quantize_options *options,
                                           mxfp_cuda_matrix **matrix);

/* Copies a matrix back: its element data, its block scales in the row-major
   order of libmxfp (`scales` may be NULL for a format without them), and its
   global scale (`global` may be NULL). */
MXFP_API int mxfp_cuda_matrix_download(const mxfp_cuda_matrix *matrix,
                                       uint8_t *data, uint8_t *scales,
                                       float *global);

/*--- Code that a compiler generated -----------------------------------------*/

/* When this library is loaded it installs itself as the accelerator of the
   mxfp_rt_ functions (see mxfp_rt_set_accelerator in <mxfp/mxfp.h>), which
   are what the MLIR `mxfp` dialect lowers its products to:
   mxfp_rt_gemm_f32 for `mxfp.matmul_transposed`, and
   mxfp_rt_matrix_to_device and mxfp_rt_device_gemm_f32 for matrices that
   the program keeps on the device (`!mxfp.device_matrix`), and
   mxfp_rt_device_gemm and mxfp_rt_values_quantize for results that stay
   there (`!mxfp.device_values`); and the same for bfloat16 matrices
   (`!mxfp.device_bf16`): mxfp_rt_bf16_to_device, mxfp_rt_device_bf16_gemm
   and mxfp_rt_values_to_bf16, the last of which rounds a result to bfloat16
   on the device with the bits of mxfp_bf16_from_f32.  A program compiled
   from that dialect therefore uses the GPU when it is linked with, or simply
   loads, this library, and the processor otherwise, without being recompiled.

   Of the products whose operands are in host memory, the GPU gets those
   that it has a kernel for and that are large enough to be worth the
   copies: at least 4 * 2^20 element products (rows of a times rows of b
   times columns).  Products of matrices that are on the device run there
   whatever their size.  Everything else is computed by libmxfp.
   mxfp_cuda_rt_enable(0) switches this off and (1) on again. With the
   environment variable MXFP_RT_VERBOSE set, each product that reaches the
   accelerator is reported on stderr. */
MXFP_API void mxfp_cuda_rt_enable(int enable);

#ifdef __cplusplus
}
#endif

#endif /* MXFP_MXFP_CUDA_H */
