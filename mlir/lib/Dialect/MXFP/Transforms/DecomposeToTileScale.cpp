//===- DecomposeToTileScale.cpp - mxfp conversions as tiles and scales ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Writes mxfp.quantize and mxfp.dequantize as what each format is made of:
// a tile shape, an element format, a scale format and the arithmetic that
// relates its scales, in the tilescale and arith dialects.  The results are
// those of the libmxfp runtime library, to the last bit.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MXFP/IR/MXFP.h"
#include "mlir/Dialect/MXFP/Transforms/Passes.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/TileScale/IR/TileScale.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"

namespace mlir {
namespace mxfp {
#define GEN_PASS_DEF_DECOMPOSETOTILESCALEPASS
#include "mlir/Dialect/MXFP/Transforms/Passes.h.inc"
} // namespace mxfp
} // namespace mlir

using namespace mlir;
using namespace mlir::mxfp;

namespace {

/// What a format is made of.
struct Recipe {
  tilescale::ElementFormat element;
  /// The format of the block scales, if the format has blocks.
  std::optional<tilescale::ScaleFormat> scale;
  int64_t block; // elements per block scale; 0: the whole matrix
  bool hasGlobalScale;
  float elementMax; // largest finite element
};

Recipe recipeOf(Format format) {
  using tilescale::ElementFormat;
  using tilescale::ScaleFormat;
  switch (format) {
  case Format::MXFP8_E4M3:
    return {ElementFormat::E4M3, ScaleFormat::E8M0, 32, false, 448.0f};
  case Format::MXFP8_E5M2:
    return {ElementFormat::E5M2, ScaleFormat::E8M0, 32, false, 57344.0f};
  case Format::MXFP4:
    return {ElementFormat::E2M1, ScaleFormat::E8M0, 32, false, 6.0f};
  case Format::NVFP4:
    return {ElementFormat::E2M1, ScaleFormat::E4M3, 16, true, 6.0f};
  case Format::FP8_E4M3:
    return {ElementFormat::E4M3, std::nullopt, 0, true, 448.0f};
  case Format::FP8_E5M2:
    return {ElementFormat::E5M2, std::nullopt, 0, true, 57344.0f};
  case Format::FP8_B128_E4M3:
    return {ElementFormat::E4M3, ScaleFormat::E8M0, 128, false, 448.0f};
  case Format::FP8_B128_E5M2:
    return {ElementFormat::E5M2, ScaleFormat::E8M0, 128, false, 57344.0f};
  }
  llvm_unreachable("unknown format");
}

/// Builds either form of the operations: on memrefs, where a destination
/// is written and temporaries are freed, or on tensors, where an operation
/// returns its result and there is nothing to free.
struct Builder {
  OpBuilder &b;
  Location loc;
  bool tensors = false;
  Type resultType;

  Builder(OpBuilder &b, Location loc) : b(b), loc(loc) {}

  Value index(int64_t v) { return arith::ConstantIndexOp::create(b, loc, v); }
  Value cf32(float v) {
    return arith::ConstantOp::create(b, loc, b.getF32FloatAttr(v));
  }
  Value cmp(arith::CmpFPredicate p, Value x, Value y) {
    return arith::CmpFOp::create(b, loc, p, x, y);
  }
  Value select(Value c, Value x, Value y) {
    return arith::SelectOp::create(b, loc, c, x, y);
  }
  OpFoldResult fold(Value extent) {
    if (std::optional<int64_t> known = getConstantIntValue(extent))
      return b.getIndexAttr(*known);
    return extent;
  }
  Value mul(Value x, Value y) {
    std::optional<int64_t> kx = getConstantIntValue(x);
    std::optional<int64_t> ky = getConstantIntValue(y);
    if (kx && ky)
      return index(*kx * *ky);
    return arith::MulIOp::create(b, loc, x, y);
  }

  Value dim(Value matrix, unsigned d) {
    int64_t size = cast<ShapedType>(matrix.getType()).getDimSize(d);
    if (!ShapedType::isDynamic(size))
      return index(size);
    if (isa<TensorType>(matrix.getType()))
      return tensor::DimOp::create(b, loc, matrix, d);
    return memref::DimOp::create(b, loc, matrix, d);
  }

  /// ceil(extent / tile).
  Value tiles(Value extent, int64_t tile) {
    if (tile == 1)
      return extent;
    if (std::optional<int64_t> known = getConstantIntValue(extent))
      return index((*known + tile - 1) / tile);
    Value sum = arith::AddIOp::create(b, loc, extent, index(tile - 1));
    return arith::DivUIOp::create(b, loc, sum, index(tile));
  }

  /// A new matrix of rows x cols values of `element`: a buffer to be freed,
  /// or a tensor to be the destination of an operation.
  Value alloc(Type element, Value rows, Value cols) {
    // Extents that are known go into the type.
    SmallVector<int64_t, 2> shape;
    SmallVector<Value, 2> dynamic;
    for (Value extent : {rows, cols}) {
      std::optional<int64_t> known = getConstantIntValue(extent);
      shape.push_back(known ? *known : ShapedType::kDynamic);
      if (!known)
        dynamic.push_back(extent);
    }
    if (tensors)
      return tensor::EmptyOp::create(b, loc, shape, element, dynamic);
    return memref::AllocOp::create(b, loc, MemRefType::get(shape, element),
                                   dynamic);
  }
  void free(Value matrix) {
    if (!tensors)
      memref::DeallocOp::create(b, loc, matrix);
  }

  /// The bytes of `buffer` as rows x cols, from byte `offset` if one is
  /// given.  A buffer is viewed; of a tensor, the part that is needed is
  /// taken and reshaped.
  Value view(Value buffer, Value rows, Value cols, Value offset = Value()) {
    if (!tensors)
      return memref::ReinterpretCastOp::create(
          b, loc, buffer,
          offset ? OpFoldResult(offset) : OpFoldResult(b.getIndexAttr(0)),
          ArrayRef<OpFoldResult>{fold(rows), fold(cols)},
          ArrayRef<OpFoldResult>{fold(cols), OpFoldResult(b.getIndexAttr(1))});
    auto type = cast<RankedTensorType>(buffer.getType());
    Value needed = mul(rows, cols);
    std::optional<int64_t> known = getConstantIntValue(needed);
    if (offset || !known || type.getDimSize(0) != *known)
      buffer = tensor::ExtractSliceOp::create(
          b, loc, buffer,
          ArrayRef<OpFoldResult>{offset ? OpFoldResult(offset)
                                        : OpFoldResult(b.getIndexAttr(0))},
          ArrayRef<OpFoldResult>{fold(needed)},
          ArrayRef<OpFoldResult>{OpFoldResult(b.getIndexAttr(1))});
    std::optional<int64_t> r = getConstantIntValue(rows);
    std::optional<int64_t> c = getConstantIntValue(cols);
    RankedTensorType shaped = RankedTensorType::get(
        {r ? *r : ShapedType::kDynamic, c ? *c : ShapedType::kDynamic},
        type.getElementType());
    return tensor::ExpandShapeOp::create(
        b, loc, shaped, buffer, ArrayRef<ReassociationIndices>{{0, 1}},
        ArrayRef<OpFoldResult>{fold(rows), fold(cols)});
  }

  /// Where the bytes of a matrix that is being made go: the buffer that
  /// the program gave, viewed as rows x cols, or a new tensor.
  Value destination(Value given, Value rows, Value cols) {
    if (tensors)
      return alloc(b.getI8Type(), rows, cols);
    return view(given, rows, cols);
  }
  /// What a matrix refers to once `made`, rows x cols, holds its bytes: the
  /// buffer that the program gave, or the tensor in one dimension.
  Value flat(Value given, Value made) {
    if (!tensors)
      return given;
    return tensor::CollapseShapeOp::create(
        b, loc, made, ArrayRef<ReassociationIndices>{{0, 1}});
  }

  /// A 1 x 1 matrix holding `value`.
  Value single(Value value) {
    if (tensors)
      return tensor::FromElementsOp::create(
          b, loc, RankedTensorType::get({1, 1}, b.getF32Type()),
          ValueRange{value});
    Value m = alloc(b.getF32Type(), index(1), index(1));
    memref::StoreOp::create(b, loc, value, m, ValueRange{index(0), index(0)});
    return m;
  }
  /// The value of a 1 x 1 matrix.
  Value only(Value matrix) {
    SmallVector<Value, 2> indices = {index(0), index(0)};
    if (tensors)
      return tensor::ExtractOp::create(b, loc, matrix, indices);
    return memref::LoadOp::create(b, loc, matrix, indices);
  }

  Value bytesPerRow(const Recipe &r, Value cols) {
    return tilescale::getElementLayout(r.element).bits() == 4 ? tiles(cols, 2)
                                                              : cols;
  }

  /// The result types of an operation whose destination is `dst`, and what
  /// holds its result once it is made.
  TypeRange results(Value dst) {
    resultType = dst.getType();
    return tensors ? TypeRange(resultType) : TypeRange();
  }
  template <typename OpT>
  Value done(OpT op, Value dst) {
    return tensors ? op->getResult(0) : dst;
  }

  // The operations of the tilescale dialect, in the form of this builder.
  Value amax(Value src, Value dst, ArrayRef<int64_t> tile, bool transposed) {
    return done(tilescale::AMaxOp::create(b, loc, results(dst), src, dst, tile,
                                          transposed),
                dst);
  }
  Value broadcast(Value src, Value dst, ArrayRef<int64_t> tile) {
    return done(
        tilescale::BroadcastOp::create(b, loc, results(dst), src, dst, tile),
        dst);
  }
  Value encodeScales(Value src, Value dst, tilescale::ScaleFormat format,
                     Value times) {
    return done(tilescale::EncodeScalesOp::create(b, loc, results(dst), src,
                                                  dst, format, times),
                dst);
  }
  Value decodeScales(Value src, Value dst, tilescale::ScaleFormat format,
                     Value times, bool reciprocal) {
    return done(tilescale::DecodeScalesOp::create(
                    b, loc, results(dst), src, dst, format, times, reciprocal),
                dst);
  }
};

bool isTensor(Value value) { return isa<TensorType>(value.getType()); }

/// Whether the bytes can be viewed as matrices: a tensor, or a buffer with
/// no layout to carry over.
bool isPlain(Value buffer) {
  if (isTensor(buffer))
    return true;
  return cast<MemRefType>(buffer.getType()).getLayout().isIdentity();
}

/// Whether the two buffers of a matrix can be used, and in one form.
bool isPlain(PackOp pack) {
  return isPlain(pack.getData()) && isPlain(pack.getScales()) &&
         isTensor(pack.getData()) == isTensor(pack.getScales());
}

/// Returns the mxfp.pack that takes the place of the result, or a null
/// value if the operation is left as it is.
Value decompose(QuantizeOp op) {
  if (!isPlain(op.getData()) || !isPlain(op.getScales()))
    return Value();
  OpBuilder ob(op);
  Builder b{ob, op.getLoc()};
  b.tensors = isTensor(op.getSrc());
  Location loc = op.getLoc();
  MatrixType type = op.getResult().getType();
  Recipe r = recipeOf(type.getFormat());
  Value src = op.getSrc();
  // The matrix is the source or, for `transposed`, its transpose, which
  // the operations read down the columns of the source.
  bool transposed = op.getTransposed();
  Value rows = b.dim(src, transposed ? 1 : 0);
  Value cols = b.dim(src, transposed ? 0 : 1);
  Type f32 = ob.getF32Type();
  SmallVector<Value> temporaries;
  auto fresh = [&](Type element, Value nRows, Value nCols) {
    temporaries.push_back(b.alloc(element, nRows, nCols));
    return temporaries.back();
  };

  // The global scale maps the largest magnitude of the matrix to the largest
  // value a block can hold.  Encoding multiplies by `enc`; `dec`, its
  // reciprocal, is the scale that the matrix carries.
  Value enc = b.cf32(1.0f), dec = enc;
  if (r.hasGlobalScale) {
    Value all =
        b.amax(src, fresh(f32, b.index(1), b.index(1)), {0, 0}, transposed);
    Value amax = b.only(all);
    float range = r.scale ? 448.0f * r.elementMax : r.elementMax;
    Value largest = b.cf32(std::numeric_limits<float>::max());
    Value zero = b.cf32(0.0f);
    enc = arith::DivFOp::create(ob, loc, b.cf32(range), amax);
    enc =
        b.select(b.cmp(arith::CmpFPredicate::OLT, enc, largest), enc, largest);
    Value degenerate = arith::OrIOp::create(
        ob, loc, b.cmp(arith::CmpFPredicate::OEQ, amax, zero),
        b.cmp(arith::CmpFPredicate::OEQ, enc, zero));
    enc = b.select(degenerate, b.cf32(1.0f), enc);
    // The runtime library takes the reciprocal in double and rounds it to
    // single precision.  That is the single-precision quotient: with 53
    // bits against 24 the second rounding cannot change the result.  The
    // division is written in single precision, which folds on a constant.
    dec = arith::DivFOp::create(ob, loc, b.cf32(1.0f), enc);
  }

  Value data = b.destination(op.getData(), rows, b.bytesPerRow(r, cols));
  Value scales = op.getScales(), factors;
  SmallVector<int64_t, 2> tile = {0, 0};
  if (r.scale) {
    // The largest magnitude of each block, shared down the rows if asked,
    // then given to each row: the scales are stored per row.
    int64_t tileRows = std::max<int64_t>(op.getTileRows().value_or(1), 1);
    Value rowScales = b.tiles(cols, r.block);
    Value amax = b.amax(src, fresh(f32, b.tiles(rows, tileRows), rowScales),
                        {tileRows, r.block}, transposed);
    if (tileRows > 1)
      amax = b.broadcast(amax, fresh(f32, rows, rowScales), {tileRows, 1});
    // The scale of a block brings its largest magnitude within the largest
    // element; with a global scale it is taken after that one.
    float maxRcp = 1.0f / r.elementMax;
    Value multiplier = b.cf32(maxRcp);
    if (r.hasGlobalScale)
      multiplier = arith::MulFOp::create(ob, loc, enc, multiplier);
    Value stored =
        b.encodeScales(amax, b.destination(op.getScales(), rows, rowScales),
                       *r.scale, multiplier);
    // Elements are encoded against the scale as it was stored.
    factors = b.decodeScales(stored, fresh(f32, rows, rowScales), *r.scale,
                             r.hasGlobalScale ? dec : Value(),
                             /*reciprocal=*/true);
    scales = b.flat(op.getScales(), stored);
    tile = {1, r.block};
  } else {
    factors = b.single(enc);
    temporaries.push_back(factors);
  }
  data = b.done(tilescale::QuantizeOp::create(ob, loc, b.results(data), src,
                                              factors, data, r.element, tile,
                                              op.getSeed(), transposed),
                data);
  for (Value temporary : temporaries)
    b.free(temporary);

  SmallVector<Value> dynamicSizes;
  if (ShapedType::isDynamic(type.getRows()))
    dynamicSizes.push_back(rows);
  if (ShapedType::isDynamic(type.getCols()))
    dynamicSizes.push_back(cols);
  Value matrix = PackOp::create(ob, loc, type, b.flat(op.getData(), data),
                                scales, dec, dynamicSizes);
  op.getResult().replaceAllUsesWith(matrix);
  op.erase();
  return matrix;
}

/// A matrix, or one row of it, as the operations take it.
struct Factor {
  Value data, factors;
  tilescale::ElementFormat element;
  SmallVector<int64_t, 2> tile;
};

/// The number of rows of the matrix that `pack` forms.
Value rowsOf(Builder &b, PackOp pack) {
  MatrixType type = pack.getResult().getType();
  if (!ShapedType::isDynamic(type.getRows()))
    return b.index(type.getRows());
  return pack.getDynamicSizes()[0];
}

/// The number of columns of the matrix that `pack` forms.
Value colsOf(Builder &b, PackOp pack) {
  MatrixType type = pack.getResult().getType();
  if (!ShapedType::isDynamic(type.getCols()))
    return b.index(type.getCols());
  return pack.getDynamicSizes()[ShapedType::isDynamic(type.getRows()) ? 1 : 0];
}

/// Views `rows` rows of the matrix from row `first` (the first if null),
/// and makes the factors of their blocks.
Factor factorOf(Builder &b, PackOp pack, Value rows, Value cols, Value first,
                SmallVectorImpl<Value> &temporaries) {
  OpBuilder &ob = b.b;
  Recipe r = recipeOf(pack.getResult().getType().getFormat());
  auto from = [&](Value perRow) -> Value {
    return first ? b.mul(first, perRow) : Value();
  };
  Value rowBytes = b.bytesPerRow(r, cols);
  Factor f;
  f.element = r.element;
  f.data = b.view(pack.getData(), rows, rowBytes, from(rowBytes));
  if (r.scale) {
    Value rowScales = b.tiles(cols, r.block);
    Value scales = b.view(pack.getScales(), rows, rowScales, from(rowScales));
    f.factors = b.decodeScales(
        scales, b.alloc(ob.getF32Type(), rows, rowScales), *r.scale,
        r.hasGlobalScale ? pack.getGlobal() : Value(), /*reciprocal=*/false);
    f.tile = {1, r.block};
  } else {
    f.factors = b.single(pack.getGlobal());
    f.tile = {0, 0};
  }
  temporaries.push_back(f.factors);
  return f;
}

/// The mxfp.pack that forms a matrix, if its buffers can be used in the
/// form of the destination `dst`: all on memrefs, or all on tensors.
PackOp usablePack(Value matrix, Value dst) {
  auto pack = matrix.getDefiningOp<PackOp>();
  if (!pack || !isPlain(pack) ||
      (dst && isTensor(pack.getData()) != isTensor(dst)))
    return PackOp();
  return pack;
}

bool decompose(DequantizeOp op) {
  // The buffers of the matrix have to be at hand.
  PackOp pack = usablePack(op.getMatrix(), op.getDst());
  if (!pack)
    return false;
  OpBuilder ob(op);
  Builder b{ob, op.getLoc()};
  b.tensors = isTensor(op.getDst());
  Recipe r = recipeOf(op.getMatrix().getType().getFormat());
  Value dst = op.getDst();
  SmallVector<Value> temporaries;
  Factor f =
      factorOf(b, pack, b.dim(dst, 0), b.dim(dst, 1), Value(), temporaries);
  Value result = b.done(
      tilescale::DequantizeOp::create(ob, op.getLoc(), b.results(dst), f.data,
                                      f.factors, dst, r.element, f.tile),
      dst);
  for (Value temporary : temporaries)
    b.free(temporary);
  if (b.tensors)
    op->getResult(0).replaceAllUsesWith(result);
  op.erase();
  return true;
}

/// The elements whose products are summed before the scales are applied:
/// the block, except that blocks of 128 and matrices without blocks are
/// taken 32 at a time, as all the other formats of 8-bit elements are.
int64_t groupOf(MatrixType type) { return type.getBlockSize() == 16 ? 16 : 32; }

/// a * transpose(b) of `rows` rows of a from `lhsFirst` and `cols` rows of
/// b from `rhsFirst` into `dst`; returns what holds the result.
Value product(Builder &b, PackOp lhsPack, PackOp rhsPack, Value lhsFirst,
              Value rhsFirst, Value dst) {
  Value inner = colsOf(b, lhsPack);
  SmallVector<Value> temporaries;
  Factor lhs =
      factorOf(b, lhsPack, b.dim(dst, 0), inner, lhsFirst, temporaries);
  Factor rhs =
      factorOf(b, rhsPack, b.dim(dst, 1), inner, rhsFirst, temporaries);
  Value result =
      b.done(tilescale::MatmulTransposedOp::create(
                 b.b, b.loc, b.results(dst), lhs.data, lhs.factors, rhs.data,
                 rhs.factors, dst, inner, lhs.element, rhs.element, lhs.tile,
                 rhs.tile, groupOf(lhsPack.getResult().getType())),
             dst);
  for (Value temporary : temporaries)
    b.free(temporary);
  return result;
}

bool decompose(MatmulTransposedOp op) {
  PackOp lhsPack = usablePack(op.getLhs(), op.getDst());
  PackOp rhsPack = usablePack(op.getRhs(), op.getDst());
  if (!lhsPack || !rhsPack)
    return false;
  OpBuilder ob(op);
  Builder b{ob, op.getLoc()};
  b.tensors = isTensor(op.getDst());
  Value result = product(b, lhsPack, rhsPack, Value(), Value(), op.getDst());
  if (b.tensors)
    op->getResult(0).replaceAllUsesWith(result);
  op.erase();
  return true;
}

bool decompose(DotOp op) {
  PackOp lhsPack = usablePack(op.getLhs(), Value());
  PackOp rhsPack = usablePack(op.getRhs(), Value());
  if (!lhsPack || !rhsPack ||
      isTensor(lhsPack.getData()) != isTensor(rhsPack.getData()))
    return false;
  // The product of the two rows, as matrices of one row.
  OpBuilder ob(op);
  Builder b{ob, op.getLoc()};
  b.tensors = isTensor(lhsPack.getData());
  Value dst = b.alloc(ob.getF32Type(), b.index(1), b.index(1));
  Value result =
      product(b, lhsPack, rhsPack, op.getLhsRow(), op.getRhsRow(), dst);
  Value value = b.only(result);
  b.free(dst);
  op.getResult().replaceAllUsesWith(value);
  op.erase();
  return true;
}

/// bfloat16 has no blocks and no scales: the runtime sums 32 elements at a
/// time, as it does for every 8-bit format.
template <typename OpT>
bool decomposeBF16(OpT op, bool transposed) {
  OpBuilder ob(op);
  Builder b{ob, op.getLoc()};
  b.tensors = isTensor(op.getDst());
  Value result = b.done(
      tilescale::ValuesMatmulOp::create(ob, op.getLoc(), b.results(op.getDst()),
                                        op.getLhs(), op.getRhs(), op.getDst(),
                                        /*group=*/32, transposed),
      op.getDst());
  if (b.tensors)
    op->getResult(0).replaceAllUsesWith(result);
  op.erase();
  return true;
}

//===----------------------------------------------------------------------===//
// Matrices that are kept on a device
//===----------------------------------------------------------------------===//

/// Gives the operations on matrices that stay on a device the meaning they
/// have without a device, which is the one the runtime gives them when no
/// accelerator is installed: a kept matrix is the matrix itself, a kept
/// result is a buffer of f32, and the operations are the host ones.
///
/// A function is rewritten only as a whole, and only if everything that is
/// kept begins and ends in it: the types cannot change for part of a chain.
class DeviceChains {
public:
  explicit DeviceChains(func::FuncOp function) : function(function) {}

  void run() {
    if (!collect())
      return;
    for (Operation *op : work)
      define(op);
    // Uses before definitions: nothing else uses these values.
    while (!work.empty()) {
      bool erased = false;
      for (Operation *&op : work) {
        if (!op || !op->use_empty())
          continue;
        op->erase();
        op = nullptr;
        erased = true;
      }
      llvm::erase(work, nullptr);
      assert(erased && "operations on kept matrices use one another in a ring");
      if (!erased)
        break;
    }
  }

private:
  static bool isKept(Type type) {
    return isa<DeviceMatrixType, DeviceValuesType, DeviceBF16Type>(type);
  }

  /// Finds the operations on kept matrices.  Returns false if the function
  /// has none or cannot be rewritten.
  bool collect() {
    bool possible = true;
    function.walk([&](Operation *op) {
      for (Region &region : op->getRegions())
        for (Block &block : region)
          for (BlockArgument arg : block.getArguments())
            possible &= !isKept(arg.getType());
      if (!llvm::any_of(op->getOperandTypes(), isKept) &&
          !llvm::any_of(op->getResultTypes(), isKept))
        return;
      if (!isa<ToDeviceOp, ReleaseOp, DeviceMatmulTransposedOp,
               DeviceMatmulTransposedKeepOp, DeviceQuantizeOp, FromDeviceOp,
               BF16ToDeviceOp, DeviceBF16MatmulTransposedKeepOp,
               DeviceToBF16Op>(op)) {
        possible = false; // passed to a call, returned, ...
        return;
      }
      // The buffers of a matrix have to be at hand.
      if (auto toDevice = dyn_cast<ToDeviceOp>(op)) {
        // Kept matrices are a matter of buffers: not of tensors.
        auto pack = toDevice.getMatrix().getDefiningOp<PackOp>();
        possible &= pack && isPlain(pack) && !isTensor(pack.getData());
      }
      work.push_back(op);
    });
    return possible && !work.empty();
  }

  /// What a kept value is on the host.
  struct Host {
    Value value;                // an mxfp.pack, or a memref of values
    SmallVector<Value, 2> owns; // buffers that a release frees
  };

  const Host &hostOf(Value kept) {
    auto it = hosts.find(kept);
    if (it == hosts.end()) {
      define(kept.getDefiningOp());
      it = hosts.find(kept);
    }
    return it->second;
  }
  PackOp packOf(Value kept) {
    return hostOf(kept).value.getDefiningOp<PackOp>();
  }

  /// A product of two host matrices into the buffer `dst`.
  void product(OpBuilder &ob, Location loc, Value lhs, Value rhs, Value dst) {
    Builder b{ob, loc};
    ::product(b, lhs.getDefiningOp<PackOp>(), rhs.getDefiningOp<PackOp>(),
              Value(), Value(), dst);
  }

  void define(Operation *op) {
    if (!defined.insert(op).second)
      return;
    OpBuilder ob(op);
    Location loc = op->getLoc();
    Builder b{ob, loc};
    Type f32 = ob.getF32Type();

    if (auto toDevice = dyn_cast<ToDeviceOp>(op)) {
      hosts[toDevice.getResult()] = {toDevice.getMatrix(), {}};
    } else if (auto bf16 = dyn_cast<BF16ToDeviceOp>(op)) {
      hosts[bf16.getResult()] = {bf16.getSrc(), {}};
    } else if (auto matmul = dyn_cast<DeviceMatmulTransposedOp>(op)) {
      Value lhs = hostOf(matmul.getLhs()).value;
      Value rhs = hostOf(matmul.getRhs()).value;
      product(ob, loc, lhs, rhs, matmul.getDst());
    } else if (auto keep = dyn_cast<DeviceMatmulTransposedKeepOp>(op)) {
      PackOp lhs = packOf(keep.getLhs()), rhs = packOf(keep.getRhs());
      Value values = b.alloc(f32, rowsOf(b, lhs), rowsOf(b, rhs));
      product(ob, loc, lhs.getResult(), rhs.getResult(), values);
      hosts[keep.getResult()] = {values, {values}};
    } else if (auto quantize = dyn_cast<DeviceQuantizeOp>(op)) {
      // Into buffers that belong to the kept matrix.
      Value values = hostOf(quantize.getValues()).value;
      MatrixType type = quantize.getResult().getType().getHostType();
      Recipe r = recipeOf(type.getFormat());
      Value rows = b.dim(values, 0), cols = b.dim(values, 1);
      auto bytes = [&](Value perRow) -> Value {
        Value size = arith::MulIOp::create(ob, loc, rows, perRow);
        MemRefType flat =
            MemRefType::get({ShapedType::kDynamic}, ob.getI8Type());
        return memref::AllocOp::create(ob, loc, flat, ValueRange{size});
      };
      Value data = bytes(b.bytesPerRow(r, cols));
      Value scales = bytes(r.scale ? b.tiles(cols, r.block) : b.index(0));
      QuantizeOp host = QuantizeOp::create(
          ob, loc, type, values, data, scales, quantize.getSeed(),
          quantize.getTileRowsAttr(), /*transposed=*/false);
      Value matrix = decompose(host);
      assert(matrix && "the buffers were allocated here");
      hosts[quantize.getResult()] = {matrix, {data, scales}};
    } else if (auto fromDevice = dyn_cast<FromDeviceOp>(op)) {
      memref::CopyOp::create(ob, loc, hostOf(fromDevice.getValues()).value,
                             fromDevice.getDst());
    } else if (auto bf16Keep = dyn_cast<DeviceBF16MatmulTransposedKeepOp>(op)) {
      Value lhs = hostOf(bf16Keep.getLhs()).value;
      Value rhs = hostOf(bf16Keep.getRhs()).value;
      Value values = b.alloc(f32, b.dim(lhs, 0), b.dim(rhs, 0));
      tilescale::ValuesMatmulOp::create(ob, loc, TypeRange(), lhs, rhs, values,
                                        /*group=*/32, /*transposed=*/true);
      hosts[bf16Keep.getResult()] = {values, {values}};
    } else if (auto toBF16 = dyn_cast<DeviceToBF16Op>(op)) {
      Value values = hostOf(toBF16.getValues()).value;
      Value rounded =
          b.alloc(ob.getBF16Type(), b.dim(values, 0), b.dim(values, 1));
      tilescale::ConvertOp::create(ob, loc, TypeRange(), values, rounded);
      hosts[toBF16.getResult()] = {rounded, {rounded}};
    } else {
      // What the kept value owns is given up; the rest is the program's.
      for (Value buffer : hostOf(cast<ReleaseOp>(op).getMatrix()).owns)
        b.free(buffer);
    }
  }

  func::FuncOp function;
  SmallVector<Operation *> work;
  DenseSet<Operation *> defined;
  DenseMap<Value, Host> hosts;
};

struct DecomposeToTileScale
    : public mxfp::impl::DecomposeToTileScalePassBase<DecomposeToTileScale> {
  using Base::Base;

  void runOnOperation() override {
    bool products_ = products;
    SmallVector<QuantizeOp> quantizes;
    SmallVector<DequantizeOp> dequantizes;
    SmallVector<Operation *> products;
    getOperation()->walk([&](Operation *op) {
      if (auto quantize = dyn_cast<QuantizeOp>(op))
        quantizes.push_back(quantize);
      else if (auto dequantize = dyn_cast<DequantizeOp>(op))
        dequantizes.push_back(dequantize);
      else if (products_ && isa<MatmulTransposedOp, DotOp,
                                BF16MatmulTransposedOp, BF16MatmulOp>(op))
        products.push_back(op);
    });
    // Quantizations first: they leave an mxfp.pack, which is what a
    // dequantization needs to find.
    for (QuantizeOp op : quantizes)
      decompose(op);
    for (DequantizeOp op : dequantizes)
      decompose(op);
    // Chains on a device, which leave host products where they can; those
    // are decomposed as they are made.
    if (products_) {
      SmallVector<func::FuncOp> functions;
      getOperation()->walk(
          [&](func::FuncOp function) { functions.push_back(function); });
      for (func::FuncOp function : functions)
        DeviceChains(function).run();
    }
    for (Operation *op : products) {
      if (auto matmul = dyn_cast<MatmulTransposedOp>(op))
        decompose(matmul);
      else if (auto dot = dyn_cast<DotOp>(op))
        decompose(dot);
      else if (auto bf16T = dyn_cast<BF16MatmulTransposedOp>(op))
        decomposeBF16(bf16T, /*transposed=*/true);
      else
        decomposeBF16(cast<BF16MatmulOp>(op), /*transposed=*/false);
    }

    // What is left of matrices made from tensors: the global scale of one
    // is the value it was made with, and a matrix that nothing uses any
    // more goes.  The runtime library, which takes buffers, has no use for
    // either.
    SmallVector<GlobalScaleOp> globals;
    SmallVector<PackOp> packs;
    SmallVector<Operation *> accessors;
    getOperation()->walk([&](Operation *op) {
      if (isa<DataOp, ScalesOp>(op))
        accessors.push_back(op);
      if (auto global = dyn_cast<GlobalScaleOp>(op))
        globals.push_back(global);
      else if (auto pack = dyn_cast<PackOp>(op))
        packs.push_back(pack);
    });
    // The bytes of a matrix are the tensors it was made from.
    for (Operation *op : accessors) {
      auto pack = op->getOperand(0).getDefiningOp<PackOp>();
      if (!pack || !isTensor(pack.getData()))
        continue;
      Value bytes = isa<DataOp>(op) ? pack.getData() : pack.getScales();
      Type wanted = op->getResult(0).getType();
      if (bytes.getType() != wanted) {
        if (!tensor::CastOp::areCastCompatible(bytes.getType(), wanted)) {
          op->emitError() << "the matrix was made from " << bytes.getType()
                          << ", which is not the result type " << wanted;
          signalPassFailure();
          continue;
        }
        OpBuilder ob(op);
        bytes = tensor::CastOp::create(ob, op->getLoc(), wanted, bytes);
      }
      op->getResult(0).replaceAllUsesWith(bytes);
      op->erase();
    }
    for (GlobalScaleOp global : globals)
      if (auto pack = global.getMatrix().getDefiningOp<PackOp>())
        if (isTensor(pack.getData())) {
          global.getResult().replaceAllUsesWith(pack.getGlobal());
          global.erase();
        }
    for (PackOp pack : packs)
      if (isTensor(pack.getData()) && pack.use_empty())
        pack.erase();
  }
};

} // namespace
