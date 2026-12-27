//===-- kernels_generic.c - Architectures without vector kernels ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mxfp_internal.h"

#if !defined(__x86_64__) && !defined(__aarch64__) &&                           \
    !(defined(__riscv) && __riscv_xlen == 64)

const mxfp_kernels *mxfp_kernels_native(void) { return NULL; }

const mxfp_kernels *mxfp_kernels_optional(size_t Index) {
  (void)Index;
  return NULL;
}

#else

// ISO C does not allow an empty translation unit.
typedef int mxfp_kernels_generic_unused;

#endif
