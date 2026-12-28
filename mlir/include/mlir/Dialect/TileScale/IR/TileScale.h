//===- TileScale.h - TileScale dialect --------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_TILESCALE_IR_TILESCALE_H
#define MLIR_DIALECT_TILESCALE_IR_TILESCALE_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "mlir/Dialect/TileScale/IR/TileScaleOpsDialect.h.inc"

#include "mlir/Dialect/TileScale/IR/TileScaleEnums.h.inc"

#define GET_ATTRDEF_CLASSES
#include "mlir/Dialect/TileScale/IR/TileScaleAttributes.h.inc"

namespace mlir {
namespace tilescale {

/// The layout of an element format: a sign, `expBits` of exponent with the
/// given bias and `mantBits` of significand, with subnormals.
struct ElementLayout {
  unsigned expBits, mantBits;
  int bias;
  /// The code of the largest finite magnitude.
  unsigned maxCode;
  /// The code that a NaN is encoded to, without its sign; 0 if the format
  /// has none, and a NaN then becomes the largest positive value.
  unsigned nanCode;

  /// Bits of an element: four or eight.
  unsigned bits() const { return 1 + expBits + mantBits; }
};

ElementLayout getElementLayout(ElementFormat format);

/// The number of tiles of `tile` elements that cover `extent` elements; a
/// tile of 0 is the whole extent.  Dynamic if the extent is.
int64_t getNumTiles(int64_t extent, int64_t tile);

/// The bytes that a row of `cols` elements of the format takes.
int64_t getRowBytes(ElementFormat format, int64_t cols);

} // namespace tilescale
} // namespace mlir

#define GET_OP_CLASSES
#include "mlir/Dialect/TileScale/IR/TileScaleOps.h.inc"

#endif // MLIR_DIALECT_TILESCALE_IR_TILESCALE_H
