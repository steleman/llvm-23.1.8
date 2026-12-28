//===- Passes.td - TileScale passes ------------------------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_TILESCALE_TRANSFORMS_PASSES_TD
#define MLIR_DIALECT_TILESCALE_TRANSFORMS_PASSES_TD

include "mlir/Pass/PassBase.td"

def ConvertTileScaleToLoopsPass : Pass<"convert-tilescale-to-loops"> {
  let summary = "Lower the tilescale dialect to loops";
  let description = [{
    Replaces each operation of the `tilescale` dialect by `scf.for` loops
    over its matrices, with `memref.load` and `memref.store` and the
    arithmetic of the `arith` dialect. No runtime library is needed.

    The operations must be in their `memref` form: a program on tensors is
    bufferized first, for example with `one-shot-bufferize`.

    The encodings are computed on the bits of the values, with integer
    operations: the only floating-point operations are the multiplications
    by scales and factors, one division for a reciprocal, comparisons, and
    one exact conversion for subnormal elements. A product is summed in
    `f64` in the order that the dialect defines, and rounded once. The
    result is therefore the same on every target, to the last bit, as the
    dialect requires.

    The loops are scalar and in the order of the elements. A product
    decodes its elements again for every entry of the result: it is correct
    and needs no library, but it is much slower than a library kernel.
  }];
  let dependentDialects = [
    "arith::ArithDialect", "memref::MemRefDialect", "scf::SCFDialect"
  ];
}

#endif // MLIR_DIALECT_TILESCALE_TRANSFORMS_PASSES_TD
