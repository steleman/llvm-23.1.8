/*===-- mxfp/mxfp_cuda.h - Products on an NVIDIA GPU ---------------*- C -*-===*\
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

   Supported: both operands NVFP4, or both MXFP8 with E4M3 elements, with a
   number of columns that is a multiple of 32.  Any numbers of rows. */
MXFP_API int mxfp_cuda_gemm_f32(const mxfp_tensor *a, const mxfp_tensor *b,
                                float *c);

#ifdef __cplusplus
}
#endif

#endif /* MXFP_MXFP_CUDA_H */
