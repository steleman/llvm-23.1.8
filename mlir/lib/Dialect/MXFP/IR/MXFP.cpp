//===- MXFP.cpp - MXFP dialect, type and operations -----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/MXFP/IR/MXFP.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"

using namespace mlir;
using namespace mlir::mxfp;

#include "mlir/Dialect/MXFP/IR/MXFPOpsDialect.cpp.inc"

#include "mlir/Dialect/MXFP/IR/MXFPEnums.cpp.inc"

void MXFPDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "mlir/Dialect/MXFP/IR/MXFPOps.cpp.inc"
      >();
  addTypes<
#define GET_TYPEDEF_LIST
#include "mlir/Dialect/MXFP/IR/MXFPOpsTypes.cpp.inc"
      >();
}

//===----------------------------------------------------------------------===//
// MatrixType
//===----------------------------------------------------------------------===//

namespace {
struct FormatInfo {
  unsigned blockSize; // 0: no block scales
  unsigned elementBits;
  bool hasGlobalScale;
};
} // namespace

static FormatInfo getFormatInfo(Format format) {
  switch (format) {
  case Format::MXFP8_E4M3:
  case Format::MXFP8_E5M2:
    return {32, 8, false};
  case Format::MXFP4:
    return {32, 4, false};
  case Format::NVFP4:
    return {16, 4, true};
  case Format::FP8_E4M3:
  case Format::FP8_E5M2:
    return {0, 8, true};
  case Format::FP8_B128_E4M3:
  case Format::FP8_B128_E5M2:
    return {128, 8, false};
  }
  llvm_unreachable("unknown format");
}

unsigned MatrixType::getBlockSize() const {
  return getFormatInfo(getFormat()).blockSize;
}

unsigned MatrixType::getElementBits() const {
  return getFormatInfo(getFormat()).elementBits;
}

bool MatrixType::hasGlobalScale() const {
  return getFormatInfo(getFormat()).hasGlobalScale;
}

int64_t MatrixType::getRowDataBytes() const {
  int64_t cols = getCols();
  if (ShapedType::isDynamic(cols))
    return ShapedType::kDynamic;
  return getElementBits() == 4 ? (cols + 1) / 2 : cols;
}

int64_t MatrixType::getRowScales() const {
  int64_t cols = getCols();
  unsigned block = getBlockSize();
  if (!block)
    return 0;
  if (ShapedType::isDynamic(cols))
    return ShapedType::kDynamic;
  return (cols + block - 1) / block;
}

static LogicalResult verifyShape(function_ref<InFlightDiagnostic()> emitError,
                                 ArrayRef<int64_t> shape);

LogicalResult MatrixType::verify(function_ref<InFlightDiagnostic()> emitError,
                                 Format format, ArrayRef<int64_t> shape) {
  return verifyShape(emitError, shape);
}

/// `<` format `,` rows `x` cols `>`, shared by the two types.
static ParseResult parseFormatAndShape(AsmParser &parser, Format &format,
                                       SmallVectorImpl<int64_t> &shape,
                                       SMLoc &shapeLoc) {
  SMLoc formatLoc;
  StringRef keyword;
  if (parser.parseLess() || parser.getCurrentLocation(&formatLoc) ||
      parser.parseKeyword(&keyword))
    return failure();
  std::optional<Format> parsed = symbolizeFormat(keyword);
  if (!parsed)
    return parser.emitError(formatLoc)
           << "unknown format '" << keyword
           << "'; expected one of mxfp8_e4m3, mxfp8_e5m2, mxfp4, nvfp4, "
              "fp8_e4m3, fp8_e5m2, fp8_b128_e4m3, fp8_b128_e5m2";
  format = *parsed;
  return failure(parser.parseComma() || parser.getCurrentLocation(&shapeLoc) ||
                 parser.parseDimensionList(shape, /*allowDynamic=*/true,
                                           /*withTrailingX=*/false) ||
                 parser.parseGreater());
}

static void printFormatAndShape(AsmPrinter &printer, Format format,
                                ArrayRef<int64_t> shape) {
  printer << "<" << stringifyFormat(format) << ", ";
  printer.printDimensionList(shape);
  printer << ">";
}

static LogicalResult verifyShape(function_ref<InFlightDiagnostic()> emitError,
                                 ArrayRef<int64_t> shape) {
  if (shape.size() != 2)
    return emitError() << "expected two dimensions, rows x columns, but got "
                       << shape.size();
  for (int64_t dim : shape)
    if (!ShapedType::isDynamic(dim) && dim < 0)
      return emitError() << "invalid dimension " << dim;
  return success();
}

Type MatrixType::parse(AsmParser &parser) {
  Format format;
  SmallVector<int64_t, 2> shape;
  SMLoc shapeLoc;
  if (parseFormatAndShape(parser, format, shape, shapeLoc))
    return {};
  return parser.getChecked<MatrixType>(shapeLoc, parser.getContext(), format,
                                       ArrayRef<int64_t>(shape));
}

void MatrixType::print(AsmPrinter &printer) const {
  printFormatAndShape(printer, getFormat(), getShape());
}

LogicalResult
DeviceMatrixType::verify(function_ref<InFlightDiagnostic()> emitError,
                         Format format, ArrayRef<int64_t> shape) {
  return verifyShape(emitError, shape);
}

Type DeviceMatrixType::parse(AsmParser &parser) {
  Format format;
  SmallVector<int64_t, 2> shape;
  SMLoc shapeLoc;
  if (parseFormatAndShape(parser, format, shape, shapeLoc))
    return {};
  return parser.getChecked<DeviceMatrixType>(shapeLoc, parser.getContext(),
                                             format, ArrayRef<int64_t>(shape));
}

void DeviceMatrixType::print(AsmPrinter &printer) const {
  printFormatAndShape(printer, getFormat(), getShape());
}

//===----------------------------------------------------------------------===//
// Verification helpers
//===----------------------------------------------------------------------===//

/// The runtime takes plain pointers: the buffers must be contiguous.
static LogicalResult verifyContiguous(Operation *op, Value buffer,
                                      StringRef name) {
  auto memref = dyn_cast<MemRefType>(buffer.getType());
  if (memref && !memref.getLayout().isIdentity())
    return op->emitOpError()
           << "expects " << name
           << " to be a memref with the identity layout (contiguous)";
  return success();
}

static ArrayRef<int64_t> shapeOf(Value shaped) {
  return cast<ShapedType>(shaped.getType()).getShape();
}

/// The operands that are memrefs or tensors are all of one kind, and an
/// operation with a destination has a result exactly if that is a tensor,
/// of its type.
static LogicalResult verifyForm(Operation *op, Value dst = Value()) {
  bool tensors = false, memrefs = false;
  for (Type type : op->getOperandTypes()) {
    tensors |= isa<TensorType>(type);
    memrefs |= isa<MemRefType>(type);
  }
  if (tensors && memrefs)
    return op->emitOpError()
           << "operands must be all memrefs or all tensors, not a mix";
  if (!dst)
    return success();
  if (isa<TensorType>(dst.getType())) {
    if (op->getNumResults() != 1 || op->getResult(0).getType() != dst.getType())
      return op->emitOpError() << "with a tensor destination must have one "
                                  "result, of the type of the destination";
  } else if (op->getNumResults() != 0) {
    return op->emitOpError()
           << "with a memref destination must not have a result";
  }
  return success();
}

/// Two extents match unless both are static and differ.
static bool compatible(int64_t lhs, int64_t rhs) {
  return ShapedType::isDynamic(lhs) || ShapedType::isDynamic(rhs) || lhs == rhs;
}

/// A matrix and a memref of its values must have the same shape.
static LogicalResult verifySameShape(Operation *op, MatrixType matrix,
                                     Value values, StringRef name) {
  ArrayRef<int64_t> shape = shapeOf(values);
  if (!compatible(matrix.getRows(), shape[0]) ||
      !compatible(matrix.getCols(), shape[1]))
    return op->emitOpError()
           << "shape of " << name << " (" << shape[0] << "x" << shape[1]
           << ") does not match the matrix type " << matrix;
  return success();
}

/// The buffers must be large enough when all the sizes are static.
static LogicalResult verifyBufferSizes(Operation *op, MatrixType matrix,
                                       Value data, Value scales) {
  if (failed(verifyContiguous(op, data, "the data buffer")) ||
      failed(verifyContiguous(op, scales, "the scales buffer")))
    return failure();
  int64_t rows = matrix.getRows();
  if (ShapedType::isDynamic(rows) || ShapedType::isDynamic(matrix.getCols()))
    return success();
  int64_t dataSize = cast<ShapedType>(data.getType()).getDimSize(0);
  int64_t dataNeeded = rows * matrix.getRowDataBytes();
  if (!ShapedType::isDynamic(dataSize) && dataSize < dataNeeded)
    return op->emitOpError()
           << "data buffer of " << dataSize << " bytes is too small: " << matrix
           << " needs " << dataNeeded;
  int64_t scalesSize = cast<ShapedType>(scales.getType()).getDimSize(0);
  int64_t scalesNeeded = rows * matrix.getRowScales();
  if (!ShapedType::isDynamic(scalesSize) && scalesSize < scalesNeeded)
    return op->emitOpError()
           << "scales buffer of " << scalesSize
           << " bytes is too small: " << matrix << " needs " << scalesNeeded;
  return success();
}

/// Two matrices can be multiplied along their rows.
static LogicalResult verifyOperands(Operation *op, MatrixType lhs,
                                    MatrixType rhs) {
  if (!compatible(lhs.getCols(), rhs.getCols()))
    return op->emitOpError()
           << "operands have different numbers of columns: " << lhs.getCols()
           << " and " << rhs.getCols();
  if (lhs.getBlockSize() != rhs.getBlockSize())
    return op->emitOpError()
           << "operands have different block sizes: "
           << stringifyFormat(lhs.getFormat()) << " has " << lhs.getBlockSize()
           << " and " << stringifyFormat(rhs.getFormat()) << " has "
           << rhs.getBlockSize();
  return success();
}

//===----------------------------------------------------------------------===//
// Operations
//===----------------------------------------------------------------------===//

LogicalResult PackOp::verify() {
  if (failed(verifyForm(*this)))
    return failure();
  MatrixType matrix = getResult().getType();
  if (getDynamicSizes().size() != matrix.getNumDynamicDims())
    return emitOpError() << "expected " << matrix.getNumDynamicDims()
                         << " dynamic sizes, one for each dynamic dimension "
                            "of the result type, but got "
                         << getDynamicSizes().size();
  return verifyBufferSizes(*this, matrix, getData(), getScales());
}

/// The number of rows that share a scale, if given, is at least one.
static LogicalResult verifyTileRows(Operation *op,
                                    std::optional<uint64_t> tileRows) {
  if (tileRows && static_cast<int64_t>(*tileRows) < 1)
    return op->emitOpError() << "tile_rows must be at least 1 but is "
                             << static_cast<int64_t>(*tileRows);
  return success();
}

/// A tensor of the bytes of a matrix holds `perRow` bytes for each row.
static LogicalResult verifyBytes(Operation *op, MatrixType matrix,
                                 int64_t perRow, Type result, StringRef what) {
  int64_t size = cast<ShapedType>(result).getDimSize(0);
  if (ShapedType::isDynamic(size) || ShapedType::isDynamic(matrix.getRows()) ||
      ShapedType::isDynamic(perRow) || size == matrix.getRows() * perRow)
    return success();
  return op->emitOpError() << "result must hold the "
                           << matrix.getRows() * perRow << " " << what << " of "
                           << matrix << " but has " << size << " elements";
}

LogicalResult DataOp::verify() {
  MatrixType matrix = getMatrix().getType();
  return verifyBytes(*this, matrix, matrix.getRowDataBytes(),
                     getResult().getType(), "bytes of element data");
}

LogicalResult ScalesOp::verify() {
  MatrixType matrix = getMatrix().getType();
  return verifyBytes(*this, matrix, matrix.getRowScales(),
                     getResult().getType(), "block scales");
}

LogicalResult QuantizeOp::verify() {
  if (failed(verifyForm(*this)))
    return failure();
  MatrixType matrix = getResult().getType();
  if (failed(verifyTileRows(*this, getTileRows())))
    return failure();
  if (failed(verifyContiguous(*this, getSrc(), "the source")))
    return failure();
  if (getTransposed()) {
    // The matrix has the columns of the source as its rows.
    ArrayRef<int64_t> shape = shapeOf(getSrc());
    if (!compatible(matrix.getRows(), shape[1]) ||
        !compatible(matrix.getCols(), shape[0]))
      return emitOpError() << "shape of the source (" << shape[0] << "x"
                           << shape[1]
                           << "), transposed, does not match the matrix type "
                           << matrix;
  } else if (failed(verifySameShape(*this, matrix, getSrc(), "the source"))) {
    return failure();
  }
  return verifyBufferSizes(*this, matrix, getData(), getScales());
}

LogicalResult DequantizeOp::verify() {
  if (failed(verifyForm(*this, getDst())))
    return failure();
  if (failed(verifyContiguous(*this, getDst(), "the destination")))
    return failure();
  return verifySameShape(*this, getMatrix().getType(), getDst(),
                         "the destination");
}

LogicalResult MatmulTransposedOp::verify() {
  if (failed(verifyForm(*this, getDst())))
    return failure();
  MatrixType lhs = getLhs().getType(), rhs = getRhs().getType();
  if (failed(verifyOperands(*this, lhs, rhs)) ||
      failed(verifyContiguous(*this, getDst(), "the destination")))
    return failure();
  ArrayRef<int64_t> shape = shapeOf(getDst());
  if (!compatible(lhs.getRows(), shape[0]) ||
      !compatible(rhs.getRows(), shape[1]))
    return emitOpError() << "destination must have the rows of the first "
                            "operand by the rows of the second ("
                         << lhs.getRows() << "x" << rhs.getRows()
                         << ") but has " << shape[0] << "x" << shape[1];
  return success();
}

LogicalResult
DeviceValuesType::verify(function_ref<InFlightDiagnostic()> emitError,
                         ArrayRef<int64_t> shape) {
  return verifyShape(emitError, shape);
}

Type DeviceValuesType::parse(AsmParser &parser) {
  SmallVector<int64_t, 2> shape;
  SMLoc shapeLoc;
  if (parser.parseLess() || parser.getCurrentLocation(&shapeLoc) ||
      parser.parseDimensionList(shape, /*allowDynamic=*/true,
                                /*withTrailingX=*/false) ||
      parser.parseGreater())
    return {};
  return parser.getChecked<DeviceValuesType>(shapeLoc, parser.getContext(),
                                             ArrayRef<int64_t>(shape));
}

void DeviceValuesType::print(AsmPrinter &printer) const {
  printer << "<";
  printer.printDimensionList(getShape());
  printer << ">";
}

LogicalResult DeviceMatmulTransposedKeepOp::verify() {
  MatrixType lhs = getLhs().getType().getHostType();
  MatrixType rhs = getRhs().getType().getHostType();
  if (failed(verifyOperands(*this, lhs, rhs)))
    return failure();
  DeviceValuesType result = getResult().getType();
  if (!compatible(lhs.getRows(), result.getRows()) ||
      !compatible(rhs.getRows(), result.getCols()))
    return emitOpError() << "result must have the rows of the first operand "
                            "by the rows of the second ("
                         << lhs.getRows() << "x" << rhs.getRows() << ") but is "
                         << result;
  return success();
}

LogicalResult DeviceQuantizeOp::verify() {
  if (failed(verifyTileRows(*this, getTileRows())))
    return failure();
  DeviceValuesType values = getValues().getType();
  MatrixType matrix = getResult().getType().getHostType();
  if (!compatible(values.getRows(), matrix.getRows()) ||
      !compatible(values.getCols(), matrix.getCols()))
    return emitOpError() << "result must have the shape of the operand, "
                         << values << ", but is " << getResult().getType();
  return success();
}

LogicalResult FromDeviceOp::verify() {
  if (failed(verifyContiguous(*this, getDst(), "the destination")))
    return failure();
  DeviceValuesType values = getValues().getType();
  ArrayRef<int64_t> shape = shapeOf(getDst());
  if (!compatible(values.getRows(), shape[0]) ||
      !compatible(values.getCols(), shape[1]))
    return emitOpError() << "shape of the destination (" << shape[0] << "x"
                         << shape[1] << ") does not match " << values;
  return success();
}

LogicalResult ToDeviceOp::verify() {
  if (getResult().getType().getHostType() != getMatrix().getType())
    return emitOpError() << "result must have the format and the shape of "
                            "the operand, "
                         << getMatrix().getType() << ", but is "
                         << getResult().getType();
  return success();
}

LogicalResult DeviceMatmulTransposedOp::verify() {
  MatrixType lhs = getLhs().getType().getHostType();
  MatrixType rhs = getRhs().getType().getHostType();
  if (failed(verifyOperands(*this, lhs, rhs)) ||
      failed(verifyContiguous(*this, getDst(), "the destination")))
    return failure();
  ArrayRef<int64_t> shape = shapeOf(getDst());
  if (!compatible(lhs.getRows(), shape[0]) ||
      !compatible(rhs.getRows(), shape[1]))
    return emitOpError() << "destination must have the rows of the first "
                            "operand by the rows of the second ("
                         << lhs.getRows() << "x" << rhs.getRows()
                         << ") but has " << shape[0] << "x" << shape[1];
  return success();
}

/// The three memrefs of a bfloat16 product: contiguous, and with shapes that
/// fit, the inner dimension being the columns of the first operand and
/// dimension `rhsInner` of the second.
static LogicalResult verifyBF16Product(Operation *op, Value lhs, Value rhs,
                                       Value dst, unsigned rhsInner) {
  if (failed(verifyContiguous(op, lhs, "the first operand")) ||
      failed(verifyContiguous(op, rhs, "the second operand")) ||
      failed(verifyContiguous(op, dst, "the destination")))
    return failure();
  ArrayRef<int64_t> a = shapeOf(lhs);
  ArrayRef<int64_t> b = shapeOf(rhs);
  ArrayRef<int64_t> c = shapeOf(dst);
  if (!compatible(a[1], b[rhsInner]))
    return op->emitOpError() << "operands do not fit: the first has " << a[1]
                             << " columns and the second " << b[rhsInner]
                             << (rhsInner ? " columns" : " rows");
  int64_t outCols = b[1 - rhsInner];
  if (!compatible(a[0], c[0]) || !compatible(outCols, c[1]))
    return op->emitOpError() << "destination must be " << a[0] << "x" << outCols
                             << " but is " << c[0] << "x" << c[1];
  return success();
}

LogicalResult BF16MatmulTransposedOp::verify() {
  if (failed(verifyForm(*this, getDst())))
    return failure();
  return verifyBF16Product(*this, getLhs(), getRhs(), getDst(), 1);
}

LogicalResult BF16MatmulOp::verify() {
  if (failed(verifyForm(*this, getDst())))
    return failure();
  return verifyBF16Product(*this, getLhs(), getRhs(), getDst(), 0);
}

LogicalResult
DeviceBF16Type::verify(function_ref<InFlightDiagnostic()> emitError,
                       ArrayRef<int64_t> shape) {
  return verifyShape(emitError, shape);
}

Type DeviceBF16Type::parse(AsmParser &parser) {
  SmallVector<int64_t, 2> shape;
  SMLoc shapeLoc;
  if (parser.parseLess() || parser.getCurrentLocation(&shapeLoc) ||
      parser.parseDimensionList(shape, /*allowDynamic=*/true,
                                /*withTrailingX=*/false) ||
      parser.parseGreater())
    return {};
  return parser.getChecked<DeviceBF16Type>(shapeLoc, parser.getContext(),
                                           ArrayRef<int64_t>(shape));
}

void DeviceBF16Type::print(AsmPrinter &printer) const {
  printer << "<";
  printer.printDimensionList(getShape());
  printer << ">";
}

LogicalResult BF16ToDeviceOp::verify() {
  if (failed(verifyContiguous(*this, getSrc(), "the source")))
    return failure();
  ArrayRef<int64_t> shape = shapeOf(getSrc());
  DeviceBF16Type result = getResult().getType();
  if (!compatible(result.getRows(), shape[0]) ||
      !compatible(result.getCols(), shape[1]))
    return emitOpError() << "shape of the source (" << shape[0] << "x"
                         << shape[1] << ") does not match " << result;
  return success();
}

LogicalResult DeviceBF16MatmulTransposedKeepOp::verify() {
  DeviceBF16Type lhs = getLhs().getType(), rhs = getRhs().getType();
  if (!compatible(lhs.getCols(), rhs.getCols()))
    return emitOpError() << "operands do not fit: the first has "
                         << lhs.getCols() << " columns and the second "
                         << rhs.getCols() << " columns";
  DeviceValuesType result = getResult().getType();
  if (!compatible(lhs.getRows(), result.getRows()) ||
      !compatible(rhs.getRows(), result.getCols()))
    return emitOpError() << "result must have the rows of the first operand "
                            "by the rows of the second ("
                         << lhs.getRows() << "x" << rhs.getRows() << ") but is "
                         << result;
  return success();
}

LogicalResult DeviceToBF16Op::verify() {
  DeviceValuesType values = getValues().getType();
  DeviceBF16Type result = getResult().getType();
  if (!compatible(values.getRows(), result.getRows()) ||
      !compatible(values.getCols(), result.getCols()))
    return emitOpError() << "result must have the shape of the operand, "
                         << values << ", but is " << result;
  return success();
}

LogicalResult DotOp::verify() {
  return verifyOperands(*this, getLhs().getType(), getRhs().getType());
}

#define GET_TYPEDEF_CLASSES
#include "mlir/Dialect/MXFP/IR/MXFPOpsTypes.cpp.inc"

#define GET_OP_CLASSES
#include "mlir/Dialect/MXFP/IR/MXFPOps.cpp.inc"
