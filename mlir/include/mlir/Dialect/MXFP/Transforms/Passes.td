//===- Passes.td - MXFP pass definitions -------------------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_MXFP_TRANSFORMS_PASSES_TD
#define MLIR_DIALECT_MXFP_TRANSFORMS_PASSES_TD

include "mlir/Pass/PassBase.td"

def LowerToRuntimeCallsPass
    : Pass<"mxfp-lower-to-runtime-calls", "ModuleOp"> {
  let summary = "Lower the mxfp dialect to calls to the libmxfp runtime";
  let description = [{
    Replaces the operations of the `mxfp` dialect by calls to the
    `mxfp_rt_*` functions of the `libmxfp` runtime library, which it declares
    in the module, and removes the `!mxfp.matrix` type. The result is ready
    for the conversions to the LLVM dialect.

    A matrix is replaced by the five values that describe it to the runtime,
    which also take its place as a function argument, a function result or
    an argument of a block of a function, in this order:

    | Part | Type |
    |---|---|
    | address of the element data | `!llvm.ptr` |
    | address of the block scales | `!llvm.ptr` |
    | global scale | `f32` |
    | number of rows | `i64` |
    | number of columns | `i64` |

    A matrix or a result that is kept on a device, `!mxfp.device_matrix` or
    `!mxfp.device_values`, is replaced by one value: the `!llvm.ptr` handle
    that the runtime returns for it.

    A function `@f(%m: !mxfp.matrix<nvfp4, ?x?>)` therefore becomes one that
    C code can call as `f(const uint8_t *data, const uint8_t *scales,
    float global, size_t rows, size_t cols)`, and the same holds for
    declarations of functions defined elsewhere. The format is part of the
    type and is not passed.

    `mxfp.matmul_transposed` becomes a call to `mxfp_rt_gemm_f32`, which the
    runtime computes on the processor unless an accelerator is installed.
    `libmxfp_cuda` installs one when it is loaded: a program lowered by this
    pass therefore runs its larger products on an NVIDIA GPU when that
    library is linked or loaded with it, and needs no change or option for
    that. Results on a GPU agree with the processor's to rounding, not to
    the last bit.

    Matrices can be defined and used by the operations of this dialect,
    `func.call`, `func.return`, `cf.br` and `cf.cond_br`. Anything else, such
    as a matrix yielded by a region or called through `func.call_indirect`,
    is reported as an error.
  }];
  let dependentDialects = [
    "arith::ArithDialect", "cf::ControlFlowDialect", "func::FuncDialect",
    "LLVM::LLVMDialect", "memref::MemRefDialect"
  ];
}

def DecomposeToTileScalePass : Pass<"mxfp-decompose-to-tilescale"> {
  let summary = "Write mxfp conversions as tiles, scales and encodings";
  let description = [{
    Replaces `mxfp.quantize` and `mxfp.dequantize` by what the format of the
    matrix is made of, in the `tilescale` and `arith` dialects: the tile
    shape, the element and scale formats, and the arithmetic that relates
    the scales. A quantization leaves an `mxfp.pack` of the buffers that it
    filled, so the rest of the program is unchanged.

    | Format | Tile | Elements | Scales | Global scale |
    |---|---|---|---|---|
    | `mxfp8_e4m3`, `mxfp8_e5m2` | 1 x 32 | E4M3, E5M2 | E8M0 | no |
    | `mxfp4` | 1 x 32 | E2M1 | E8M0 | no |
    | `nvfp4` | 1 x 16 | E2M1 | E4M3 | yes |
    | `fp8_e4m3`, `fp8_e5m2` | the matrix | E4M3, E5M2 | none | yes |
    | `fp8_b128_e4m3`, `fp8_b128_e5m2` | 1 x 128 | E4M3, E5M2 | E8M0 | no |

    `tile_rows(n)` makes the tile `n` rows high, and `stochastic` carries
    over. For `transposed` the same operations read the source down its
    columns; no transposed copy is made. The element data, the scales and the global scale are those that
    the `libmxfp` runtime library produces, to the last bit, so the two
    paths can be mixed: after `convert-tilescale-to-loops` the conversions
    need no runtime library, and the products that remain still go to it.

    `mxfp.matmul_transposed` and `mxfp.dot` become
    `tilescale.matmul_transposed` of the element data and of the factors
    that the scales of each operand stand for, summing 16 elements at a
    time for blocks of 16 and 32 otherwise. The result is the one the
    runtime computes on a processor, to the last bit.
    `mxfp.bf16_matmul_transposed` and `mxfp.bf16_matmul` become
    `tilescale.values_matmul`, with and without `transposed`, summing 32
    elements at a time; `mxfp.bf16_matmul` then reads its second operand
    down the columns and needs no transposed copy. A product written
    this way no longer goes to the runtime, and so not to a GPU either:
    the option `products=false` leaves the products alone.

    The operations on matrices that are kept on a device get the meaning
    they have without a device, which is the one the runtime gives them
    when no accelerator is installed, with the same bits: a kept matrix is
    the matrix itself, a kept result a buffer of `f32` that this pass
    allocates and `mxfp.release` frees, `mxfp.device_quantize` a
    quantization into buffers that belong to the result,
    `mxfp.device_to_bf16` a `tilescale.convert`, and the products the host
    ones. This is done for a function as a whole, and only if everything
    that is kept begins and ends in it: no kept value is an argument, is
    returned, or is passed to a call, and every `mxfp.to_device` takes an
    `mxfp.pack`. `products=false` leaves all of this alone too.

    An operation in its tensor form becomes operations of the `tilescale`
    dialect in their tensor form, with the same values. The element data
    and the scales, tensors in one dimension, are reshaped to rows by
    `tensor.expand_shape` and back by `tensor.collapse_shape`, and the
    destination tensors of `mxfp.quantize` give sizes only. After this
    pass `--canonicalize` folds what is constant, and `one-shot-bufferize`
    and `convert-tilescale-to-loops` lower the rest. This is the only
    lowering of the tensor forms: the runtime library takes buffers.

    Left as they are: an operation on a
    matrix that is not the result of an `mxfp.pack` in the same function
    (after this pass, that of a quantization is); and functions through
    which kept matrices pass.
  }];
  let options = [
    Option<"products", "products", "bool", /*default=*/"true",
           "Decompose matrix and dot products as well as conversions">
  ];
  let dependentDialects = [
    "arith::ArithDialect", "func::FuncDialect", "memref::MemRefDialect",
    "tensor::TensorDialect", "tilescale::TileScaleDialect"
  ];
}

#endif // MLIR_DIALECT_MXFP_TRANSFORMS_PASSES_TD
