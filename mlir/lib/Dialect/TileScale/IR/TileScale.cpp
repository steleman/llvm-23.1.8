//===- TileScale.cpp - TileScale dialect ----------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/TileScale/IR/TileScale.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mlir::tilescale;

#include "mlir/Dialect/TileScale/IR/TileScaleOpsDialect.cpp.inc"

#include "mlir/Dialect/TileScale/IR/TileScaleEnums.cpp.inc"

#define GET_ATTRDEF_CLASSES
#include "mlir/Dialect/TileScale/IR/TileScaleAttributes.cpp.inc"

void TileScaleDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "mlir/Dialect/TileScale/IR/TileScaleAttributes.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "mlir/Dialect/TileScale/IR/TileScaleOps.cpp.inc"
      >();
}

Operation *TileScaleDialect::materializeConstant(OpBuilder &builder,
                                                 Attribute value, Type type,
                                                 Location loc) {
  return arith::ConstantOp::materialize(builder, value, type, loc);
}

ElementLayout tilescale::getElementLayout(ElementFormat format) {
  switch (format) {
  case ElementFormat::E2M1:
    return {2, 1, 1, 0x7, 0}; // 6 = 1.5 * 2^2
  case ElementFormat::E4M3:
    return {4, 3, 7, 0x7e, 0x7f}; // 448 = 1.75 * 2^8
  case ElementFormat::E5M2:
    return {5, 2, 15, 0x7b, 0x7e}; // 57344 = 1.75 * 2^15
  }
  llvm_unreachable("unknown element format");
}

int64_t tilescale::getNumTiles(int64_t extent, int64_t tile) {
  if (tile == 0)
    return 1;
  if (ShapedType::isDynamic(extent))
    return ShapedType::kDynamic;
  return (extent + tile - 1) / tile;
}

int64_t tilescale::getRowBytes(ElementFormat format, int64_t cols) {
  if (ShapedType::isDynamic(cols))
    return ShapedType::kDynamic;
  return getElementLayout(format).bits() == 4 ? (cols + 1) / 2 : cols;
}

//===----------------------------------------------------------------------===//
// Verification
//===----------------------------------------------------------------------===//

static bool compatible(int64_t a, int64_t b) {
  return ShapedType::isDynamic(a) || ShapedType::isDynamic(b) || a == b;
}

static ArrayRef<int64_t> shapeOf(Value matrix) {
  return cast<ShapedType>(matrix.getType()).getShape();
}

/// The matrices of an operation are all memrefs or all tensors.  That a
/// tensor destination has a result of its type, and a memref one none, is
/// verified with the destination-passing style.
static LogicalResult verifyForm(Operation *op) {
  bool tensors = false, memrefs = false;
  for (Type type : op->getOperandTypes()) {
    tensors |= isa<TensorType>(type);
    memrefs |= isa<MemRefType>(type);
  }
  if (tensors && memrefs)
    return op->emitOpError()
           << "operands must be all memrefs or all tensors, not a mix";
  return success();
}

/// The shape of the matrix that a source stands for: its own, or that of
/// its transpose.
static std::array<int64_t, 2> matrixShape(Value src, bool transposed) {
  ArrayRef<int64_t> shape = shapeOf(src);
  return {shape[transposed ? 1 : 0], shape[transposed ? 0 : 1]};
}

static LogicalResult verifyTile(Operation *op, ArrayRef<int64_t> tile) {
  if (tile.size() != 2)
    return op->emitOpError()
           << "expected a tile of two extents, [rows, cols], but got "
           << tile.size();
  for (int64_t extent : tile)
    if (extent < 0)
      return op->emitOpError() << "invalid tile extent " << extent;
  return success();
}

/// `perTile` has one entry for each tile of a matrix of the shape `matrix`.
static LogicalResult verifyPerTile(Operation *op, ArrayRef<int64_t> matrix,
                                   ArrayRef<int64_t> tile, Value perTile,
                                   StringRef what) {
  ArrayRef<int64_t> shape = shapeOf(perTile);
  int64_t rows = getNumTiles(matrix[0], tile[0]);
  int64_t cols = getNumTiles(matrix[1], tile[1]);
  if (!compatible(rows, shape[0]) || !compatible(cols, shape[1])) {
    InFlightDiagnostic diag = op->emitOpError();
    diag << what << " must have one entry per tile, ";
    if (ShapedType::isDynamic(rows))
      diag << "?";
    else
      diag << rows;
    diag << "x";
    if (ShapedType::isDynamic(cols))
      diag << "?";
    else
      diag << cols;
    return diag << ", but has " << shape[0] << "x" << shape[1];
  }
  return success();
}

static LogicalResult verifySameShape(Operation *op, Value a, Value b) {
  ArrayRef<int64_t> sa = shapeOf(a), sb = shapeOf(b);
  if (!compatible(sa[0], sb[0]) || !compatible(sa[1], sb[1]))
    return op->emitOpError()
           << "source and destination must have the same shape, but have "
           << sa[0] << "x" << sa[1] << " and " << sb[0] << "x" << sb[1];
  return success();
}

/// `data` holds the elements of a matrix of the shape `matrix`.
static LogicalResult verifyData(Operation *op, ElementFormat format,
                                ArrayRef<int64_t> matrix, Value data) {
  ArrayRef<int64_t> shape = shapeOf(data);
  int64_t bytes = getRowBytes(format, matrix[1]);
  if (!compatible(matrix[0], shape[0]) || !compatible(bytes, shape[1])) {
    InFlightDiagnostic diag = op->emitOpError();
    diag << "element data must have the rows of the matrix and "
         << (getElementLayout(format).bits() == 4 ? "a byte for two elements"
                                                  : "a byte per element")
         << ", " << matrix[0] << "x";
    if (ShapedType::isDynamic(bytes))
      diag << "?";
    else
      diag << bytes;
    return diag << ", but has " << shape[0] << "x" << shape[1];
  }
  return success();
}

LogicalResult AMaxOp::verify() {
  if (failed(verifyForm(*this)))
    return failure();
  if (failed(verifyTile(*this, getTile())))
    return failure();
  std::array<int64_t, 2> matrix = matrixShape(getSrc(), getTransposed());
  return verifyPerTile(*this, matrix, getTile(), getDst(), "the destination");
}

LogicalResult BroadcastOp::verify() {
  if (failed(verifyForm(*this)))
    return failure();
  if (failed(verifyTile(*this, getTile())))
    return failure();
  if (cast<ShapedType>(getSrc().getType()).getElementType() !=
      cast<ShapedType>(getDst().getType()).getElementType())
    return emitOpError()
           << "source and destination must have the same element type";
  return verifyPerTile(*this, shapeOf(getDst()), getTile(), getSrc(),
                       "the source");
}

LogicalResult EncodeScalesOp::verify() {
  if (failed(verifyForm(*this)))
    return failure();
  return verifySameShape(*this, getSrc(), getDst());
}

LogicalResult DecodeScalesOp::verify() {
  if (failed(verifyForm(*this)))
    return failure();
  return verifySameShape(*this, getSrc(), getDst());
}

LogicalResult QuantizeOp::verify() {
  if (failed(verifyForm(*this)))
    return failure();
  std::array<int64_t, 2> matrix = matrixShape(getSrc(), getTransposed());
  if (failed(verifyTile(*this, getTile())) ||
      failed(
          verifyPerTile(*this, matrix, getTile(), getFactors(), "the factors")))
    return failure();
  return verifyData(*this, getFormat(), matrix, getData());
}

LogicalResult DequantizeOp::verify() {
  if (failed(verifyForm(*this)))
    return failure();
  if (failed(verifyTile(*this, getTile())) ||
      failed(verifyPerTile(*this, shapeOf(getDst()), getTile(), getFactors(),
                           "the factors")))
    return failure();
  return verifyData(*this, getFormat(), shapeOf(getDst()), getData());
}

LogicalResult MatmulTransposedOp::verify() {
  if (failed(verifyForm(*this)))
    return failure();
  int64_t group = getGroup();
  if (group < 1)
    return emitOpError() << "group must be at least 1 but is " << group;
  ArrayRef<int64_t> dst = shapeOf(getDst());
  // One operand: its tile, and the rows of its data and of its factors.
  auto verifyOperand = [&](StringRef name, ArrayRef<int64_t> tile, Value data,
                           Value factors, int64_t rows) -> LogicalResult {
    if (failed(verifyTile(*this, tile)))
      return failure();
    if (tile[1] % group != 0)
      return emitOpError() << "a group of " << group
                           << " elements crosses the tiles of the " << name
                           << " operand, which have " << tile[1] << " columns";
    if (!compatible(shapeOf(data)[0], rows))
      return emitOpError() << "the " << name << " operand has "
                           << shapeOf(data)[0]
                           << " rows but the destination is " << dst[0] << "x"
                           << dst[1];
    int64_t tiles = getNumTiles(shapeOf(data)[0], tile[0]);
    if (!compatible(shapeOf(factors)[0], tiles))
      return emitOpError() << "the factors of the " << name
                           << " operand must have " << tiles
                           << " rows, one per tile, but have "
                           << shapeOf(factors)[0];
    return success();
  };
  if (failed(verifyOperand("first", getLhsTile(), getLhs(), getLhsFactors(),
                           dst[0])) ||
      failed(verifyOperand("second", getRhsTile(), getRhs(), getRhsFactors(),
                           dst[1])))
    return failure();
  return success();
}

LogicalResult ConvertOp::verify() {
  if (failed(verifyForm(*this)))
    return failure();
  return verifySameShape(*this, getSrc(), getDst());
}

LogicalResult ValuesMatmulOp::verify() {
  if (failed(verifyForm(*this)))
    return failure();
  if (getGroup() < 1)
    return emitOpError() << "group must be at least 1 but is " << getGroup();
  ArrayRef<int64_t> a = shapeOf(getLhs()), b = shapeOf(getRhs());
  ArrayRef<int64_t> c = shapeOf(getDst());
  // The dimension of the second operand that is summed, and the other.
  unsigned summed = getTransposed() ? 1 : 0;
  if (!compatible(a[1], b[summed]))
    return emitOpError() << "operands do not fit: the first has " << a[1]
                         << " columns and the second " << b[summed]
                         << (summed ? " columns" : " rows");
  int64_t cols = b[1 - summed];
  if (!compatible(a[0], c[0]) || !compatible(cols, c[1]))
    return emitOpError() << "destination must be " << a[0] << "x" << cols
                         << " but is " << c[0] << "x" << c[1];
  return success();
}

#define GET_OP_CLASSES
#include "mlir/Dialect/TileScale/IR/TileScaleOps.cpp.inc"
