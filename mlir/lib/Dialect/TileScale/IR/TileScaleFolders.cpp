//===- TileScaleFolders.cpp - Constant folding of tilescale ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The tensor forms of the operations fold when their inputs are constants:
// a matrix of constant weights is quantized, and constant operands are
// multiplied, when the program is compiled.
//
// The results are those of the operations, to the last bit, whatever the
// machine the compiler runs on: encodings are computed on the bits of the
// values, and the floating-point operations of the definitions (the
// multiplications by factors, the division of a reciprocal, the sums of a
// product) are done by APFloat, not by the host.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/TileScale/IR/TileScale.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/bit.h"
#include <cmath>

using namespace mlir;
using namespace mlir::tilescale;

namespace {

/// Folding is for the constants of a program, not for work that belongs at
/// run time: nothing above these sizes is folded.
constexpr int64_t maxFoldedElements = int64_t(1) << 24;
constexpr int64_t maxFoldedProducts = int64_t(1) << 22;

//===----------------------------------------------------------------------===//
// The arithmetic of the definitions, on the bits of f32 values
//===----------------------------------------------------------------------===//

APFloat single(uint32_t bits) {
  return APFloat(APFloat::IEEEsingle(), APInt(32, bits));
}
uint32_t bitsOf(const APFloat &value) {
  return static_cast<uint32_t>(value.bitcastToAPInt().getZExtValue());
}
uint32_t mulF32(uint32_t a, uint32_t b) {
  APFloat x = single(a);
  x.multiply(single(b), APFloat::rmNearestTiesToEven);
  return bitsOf(x);
}
/// 1 / x.
uint32_t reciprocalF32(uint32_t x) {
  APFloat one = single(0x3f800000u);
  one.divide(single(x), APFloat::rmNearestTiesToEven);
  return bitsOf(one);
}
/// An f32 as f64: exact.
APFloat wide(uint32_t bits) {
  APFloat x = single(bits);
  bool losesInfo;
  x.convert(APFloat::IEEEdouble(), APFloat::rmNearestTiesToEven, &losesInfo);
  return x;
}

/// bf16 to f32 is exact: the bits, followed by sixteen zeros.
uint32_t fromBF16(uint16_t half) { return static_cast<uint32_t>(half) << 16; }

/// f32 to bf16, to nearest even.
uint16_t toBF16(uint32_t bits) {
  if ((bits & 0x7fffffffu) > 0x7f800000u)
    return static_cast<uint16_t>((bits >> 16) | 0x0040u); // quiet the NaN
  // A carry out of the significand is correct as it is.
  bits += 0x7fffu + ((bits >> 16) & 1);
  return static_cast<uint16_t>(bits >> 16);
}

/// The code of a value in an element format: to nearest even, or, with
/// eight random bits, stochastically.
uint8_t encodeElement(ElementLayout l, uint32_t bits, int rbits = -1) {
  unsigned m = l.mantBits;
  uint32_t sign = (bits >> 31) << (l.expBits + m);
  uint32_t abs = bits & 0x7fffffffu;
  if (abs > 0x7f800000u)
    return static_cast<uint8_t>(l.nanCode ? (sign | l.nanCode) : l.maxCode);
  int expField = static_cast<int>(abs >> 23);
  // The exponent the result would have without rounding, but not below the
  // format's smallest: values under it are subnormal there.
  int eMin = 1 - l.bias;
  int exp = expField - 127;
  if (exp > 64) // infinities, and what is far above every format's range
    return static_cast<uint8_t>(sign | l.maxCode);
  int expC = std::max(exp, eMin);
  // The value is sig * 2^(e0 - 23).
  uint64_t sig = (abs & 0x007fffffu) | (expField ? 0x00800000u : 0);
  int e0 = std::max(expField, 1) - 127;
  // In units of the last place of the result it is sig / 2^s, s > 0.
  // Beyond 2^40 the quotient is 0 and far below a half either way.
  unsigned s = std::min(23 - static_cast<int>(m) + expC - e0, 40);
  uint64_t n = sig >> s;
  uint64_t rem = sig & ((uint64_t(1) << s) - 1);
  bool up;
  if (rbits >= 0) {
    // Add random bits below the last place and truncate.
    up = ((rem << 8) >> s) + static_cast<uint64_t>(rbits) >= 256;
  } else {
    uint64_t half = uint64_t(1) << (s - 1);
    up = rem > half || (rem == half && (n & 1));
  }
  uint32_t n32 = static_cast<uint32_t>(n + up);
  uint32_t implicit = 1u << m;
  if (n32 == 2 * implicit) { // carried into the next binade
    n32 = implicit;
    ++expC;
  }
  uint32_t code =
      n32 < implicit
          ? n32
          : ((static_cast<uint32_t>(expC + l.bias) << m) | (n32 - implicit));
  return static_cast<uint8_t>(sign | std::min<uint32_t>(code, l.maxCode));
}

/// The value of a code of an element format.
uint32_t decodeElement(ElementFormat format, uint8_t code) {
  ElementLayout l = getElementLayout(format);
  unsigned m = l.mantBits;
  uint32_t signBit = 1u << (l.expBits + m);
  uint32_t sign = (code & signBit) ? 0x80000000u : 0;
  uint32_t mag = code & (signBit - 1);
  uint32_t expField = mag >> m;
  uint32_t mant = mag & ((1u << m) - 1);
  if (format == ElementFormat::E5M2 && expField == (1u << l.expBits) - 1)
    return sign | 0x7f800000u | (mant ? 0x00400000u : 0); // infinity, NaNs
  if (format == ElementFormat::E4M3 && mag == l.nanCode)
    return sign | 0x7fc00000u;
  if (expField == 0) // zero and subnormals: mant * 2^(1 - bias - m), exact
    return sign |
           llvm::bit_cast<uint32_t>(std::ldexp(
               static_cast<float>(mant), 1 - l.bias - static_cast<int>(m)));
  return sign | ((expField + 127 - l.bias) << 23) | (mant << (23 - m));
}

uint8_t encodeScale(ScaleFormat format, uint32_t bits) {
  if (format == ScaleFormat::E4M3)
    return encodeElement(getElementLayout(ElementFormat::E4M3), bits);
  // E8M0: 2^(code - 127), rounded up; nothing below 2^-127 rounds up.
  uint32_t abs = bits & 0x7fffffffu;
  if (abs > 0x7f800000u)
    return 255;
  uint32_t code = abs >> 23;
  if ((abs & 0x007fffffu) && abs > 0x00400000u)
    ++code;
  return static_cast<uint8_t>(std::min<uint32_t>(code, 254));
}

uint32_t decodeScale(ScaleFormat format, uint8_t code) {
  if (format == ScaleFormat::E4M3)
    return decodeElement(ElementFormat::E4M3, code);
  if (code == 255)
    return 0x7fc00000u;
  if (code == 0)
    return 0x00400000u; // 2^-127
  return static_cast<uint32_t>(code) << 23;
}

/// Eight random bits for element `e`: byte e mod 8, the lowest first, of
/// output e / 8 of splitmix64 started at `seed`.
unsigned randomByte(uint64_t seed, uint64_t e) {
  uint64_t z = seed + (e / 8 + 1) * 0x9e3779b97f4a7c15ull;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  z ^= z >> 31;
  return static_cast<unsigned>(z >> (8 * (e % 8))) & 0xff;
}

//===----------------------------------------------------------------------===//
// Constant matrices
//===----------------------------------------------------------------------===//

/// A constant matrix of f32 or bf16, as the bits of f32 values, or of i8.
struct Matrix {
  int64_t rows = 0, cols = 0;
  std::vector<uint32_t> values;

  uint32_t &at(int64_t i, int64_t j) { return values[i * cols + j]; }
  uint32_t at(int64_t i, int64_t j) const { return values[i * cols + j]; }
  explicit operator bool() const { return rows >= 0 && !failed; }
  bool failed = false;
};

Matrix none() {
  Matrix m;
  m.failed = true;
  return m;
}

/// Reads a constant; fails if `attr` is not one, or is too large.
Matrix read(Attribute attr) {
  auto elements = dyn_cast_if_present<DenseElementsAttr>(attr);
  if (!elements)
    return none();
  ShapedType type = elements.getType();
  if (type.getRank() != 2 || !type.hasStaticShape() ||
      type.getNumElements() > maxFoldedElements)
    return none();
  Matrix m;
  m.rows = type.getDimSize(0);
  m.cols = type.getDimSize(1);
  m.values.reserve(type.getNumElements());
  Type element = type.getElementType();
  if (element.isF32()) {
    for (APFloat v : elements.getValues<APFloat>())
      m.values.push_back(bitsOf(v));
  } else if (element.isBF16()) {
    for (APFloat v : elements.getValues<APFloat>())
      m.values.push_back(
          fromBF16(static_cast<uint16_t>(v.bitcastToAPInt().getZExtValue())));
  } else if (element.isInteger(8)) {
    for (APInt v : elements.getValues<APInt>())
      m.values.push_back(static_cast<uint32_t>(v.getZExtValue()) & 0xff);
  } else {
    return none();
  }
  return m;
}

/// A matrix of the shape of a static tensor type, or a failure.
Matrix shaped(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  if (!tensor || tensor.getRank() != 2 || !tensor.hasStaticShape() ||
      tensor.getNumElements() > maxFoldedElements)
    return none();
  Matrix m;
  m.rows = tensor.getDimSize(0);
  m.cols = tensor.getDimSize(1);
  m.values.assign(tensor.getNumElements(), 0);
  return m;
}

/// The constant of a matrix, in the element type of `type`.
Attribute write(const Matrix &m, Type type) {
  auto tensor = cast<RankedTensorType>(type);
  Type element = tensor.getElementType();
  if (element.isInteger(8)) {
    SmallVector<APInt> values;
    values.reserve(m.values.size());
    for (uint32_t v : m.values)
      values.push_back(APInt(8, v & 0xff));
    return DenseElementsAttr::get(tensor, values);
  }
  SmallVector<APFloat> values;
  values.reserve(m.values.size());
  for (uint32_t v : m.values) {
    if (element.isF32())
      values.push_back(single(v));
    else
      values.push_back(APFloat(APFloat::BFloat(), APInt(16, toBF16(v))));
  }
  return DenseElementsAttr::get(tensor, values);
}

std::optional<uint32_t> scalarF32(Attribute attr) {
  if (auto value = dyn_cast_if_present<FloatAttr>(attr))
    return bitsOf(value.getValue());
  return std::nullopt;
}

/// The index of the tile that element `i` of a dimension is in.
int64_t tileOf(int64_t i, int64_t tile) { return tile ? i / tile : 0; }

/// An element of a matrix or, for `transposed`, of its transpose.
uint32_t element(const Matrix &m, int64_t i, int64_t j, bool transposed) {
  return transposed ? m.at(j, i) : m.at(i, j);
}

/// The code of element `col` of row `row` of stored element data.
uint8_t codeAt(const Matrix &data, bool nibbles, int64_t row, int64_t col) {
  if (!nibbles)
    return static_cast<uint8_t>(data.at(row, col));
  return (data.at(row, col / 2) >> ((col & 1) * 4)) & 0xf;
}

/// The sum over `inner` of a(i, k) * b(j, k) for every entry of `result`,
/// as the dialect defines it; `aFactor` and `bFactor` give the factors of a
/// group, or are null.
void product(Matrix &result, int64_t inner, int64_t group,
             function_ref<uint32_t(int64_t, int64_t)> a,
             function_ref<uint32_t(int64_t, int64_t)> b,
             function_ref<uint32_t(int64_t, int64_t)> aFactor,
             function_ref<uint32_t(int64_t, int64_t)> bFactor) {
  const APFloat::roundingMode rm = APFloat::rmNearestTiesToEven;
  const APFloat zero(0.0);
  for (int64_t i = 0; i < result.rows; ++i)
    for (int64_t j = 0; j < result.cols; ++j) {
      APFloat total = zero;
      for (int64_t lo = 0; lo < inner; lo += group) {
        int64_t hi = std::min(lo + group, inner);
        SmallVector<APFloat, 8> s(8, zero);
        for (int64_t k = lo; k < hi; ++k) {
          APFloat term = wide(a(i, k));
          term.multiply(wide(b(j, k)), rm);
          s[(k - lo) & 7].add(term, rm);
        }
        auto plus = [&](APFloat x, const APFloat &y) {
          x.add(y, rm);
          return x;
        };
        APFloat sum = plus(plus(plus(s[0], s[4]), plus(s[2], s[6])),
                           plus(plus(s[1], s[5]), plus(s[3], s[7])));
        if (aFactor)
          sum.multiply(wide(aFactor(i, lo)), rm);
        if (bFactor)
          sum.multiply(wide(bFactor(j, lo)), rm);
        total.add(sum, rm);
      }
      bool losesInfo;
      total.convert(APFloat::IEEEsingle(), rm, &losesInfo);
      result.at(i, j) = bitsOf(total);
    }
}

} // namespace

//===----------------------------------------------------------------------===//
// Folders
//===----------------------------------------------------------------------===//

LogicalResult AMaxOp::fold(FoldAdaptor adaptor,
                           SmallVectorImpl<OpFoldResult> &results) {
  if (!hasTensorSemantics())
    return failure();
  Matrix src = read(adaptor.getSrc());
  Matrix dst = shaped(getDst().getType());
  if (!src || !dst)
    return failure();
  bool transposed = getTransposed();
  int64_t rows = transposed ? src.cols : src.rows;
  int64_t cols = transposed ? src.rows : src.cols;
  int64_t tileRows = getTile()[0] ? getTile()[0] : rows;
  int64_t tileCols = getTile()[1] ? getTile()[1] : cols;
  for (int64_t ti = 0; ti < dst.rows; ++ti)
    for (int64_t tj = 0; tj < dst.cols; ++tj) {
      uint32_t largest = 0;
      for (int64_t i = ti * tileRows; i < std::min((ti + 1) * tileRows, rows);
           ++i)
        for (int64_t j = tj * tileCols; j < std::min((tj + 1) * tileCols, cols);
             ++j) {
          // The magnitudes of numbers order as their bits do; a NaN is
          // left out.
          uint32_t abs = element(src, i, j, transposed) & 0x7fffffffu;
          if (abs <= 0x7f800000u && abs > largest)
            largest = abs;
        }
      dst.at(ti, tj) = largest;
    }
  results.push_back(write(dst, getDst().getType()));
  return success();
}

LogicalResult BroadcastOp::fold(FoldAdaptor adaptor,
                                SmallVectorImpl<OpFoldResult> &results) {
  if (!hasTensorSemantics())
    return failure();
  auto elements = dyn_cast_if_present<DenseElementsAttr>(adaptor.getSrc());
  auto type = dyn_cast<RankedTensorType>(getDst().getType());
  if (!elements || !type || !type.hasStaticShape() ||
      type.getNumElements() > maxFoldedElements)
    return failure();
  // The elements are copied as they are, whatever their type.
  ShapedType srcType = elements.getType();
  int64_t srcCols = srcType.getDimSize(1);
  int64_t rows = type.getDimSize(0), cols = type.getDimSize(1);
  SmallVector<Attribute> src(elements.getValues<Attribute>());
  SmallVector<Attribute> dst;
  dst.reserve(rows * cols);
  for (int64_t i = 0; i < rows; ++i)
    for (int64_t j = 0; j < cols; ++j)
      dst.push_back(
          src[tileOf(i, getTile()[0]) * srcCols + tileOf(j, getTile()[1])]);
  results.push_back(DenseElementsAttr::get(type, dst));
  return success();
}

LogicalResult EncodeScalesOp::fold(FoldAdaptor adaptor,
                                   SmallVectorImpl<OpFoldResult> &results) {
  if (!hasTensorSemantics())
    return failure();
  Matrix src = read(adaptor.getSrc());
  Matrix dst = shaped(getDst().getType());
  std::optional<uint32_t> times = scalarF32(adaptor.getMultiplier());
  if (!src || !dst || (getMultiplier() && !times))
    return failure();
  for (size_t x = 0; x < src.values.size(); ++x) {
    uint32_t v = src.values[x];
    if (times)
      v = mulF32(v, *times);
    dst.values[x] = encodeScale(getFormat(), v);
  }
  results.push_back(write(dst, getDst().getType()));
  return success();
}

LogicalResult DecodeScalesOp::fold(FoldAdaptor adaptor,
                                   SmallVectorImpl<OpFoldResult> &results) {
  if (!hasTensorSemantics())
    return failure();
  Matrix src = read(adaptor.getSrc());
  Matrix dst = shaped(getDst().getType());
  std::optional<uint32_t> times = scalarF32(adaptor.getMultiplier());
  if (!src || !dst || (getMultiplier() && !times))
    return failure();
  for (size_t x = 0; x < src.values.size(); ++x) {
    uint32_t v = decodeScale(getFormat(), static_cast<uint8_t>(src.values[x]));
    if (times)
      v = mulF32(v, *times);
    if (getReciprocal()) {
      // Limited to the largest finite value; a NaN stays one.
      v = reciprocalF32(v);
      if (v == 0x7f800000u)
        v = 0x7f7fffffu;
    }
    dst.values[x] = v;
  }
  results.push_back(write(dst, getDst().getType()));
  return success();
}

LogicalResult QuantizeOp::fold(FoldAdaptor adaptor,
                               SmallVectorImpl<OpFoldResult> &results) {
  if (!hasTensorSemantics())
    return failure();
  Matrix src = read(adaptor.getSrc());
  Matrix factors = read(adaptor.getFactors());
  Matrix data = shaped(getData().getType());
  if (!src || !factors || !data)
    return failure();
  std::optional<uint64_t> seed;
  if (getSeed()) {
    auto value = dyn_cast_if_present<IntegerAttr>(adaptor.getSeed());
    if (!value)
      return failure();
    seed = value.getValue().getZExtValue();
  }
  bool transposed = getTransposed();
  int64_t rows = transposed ? src.cols : src.rows;
  int64_t cols = transposed ? src.rows : src.cols;
  ElementLayout layout = getElementLayout(getFormat());
  bool nibbles = layout.bits() == 4;
  ArrayRef<int64_t> tile = getTile();
  for (int64_t i = 0; i < rows; ++i)
    for (int64_t j = 0; j < cols; ++j) {
      uint32_t factor = factors.at(tileOf(i, tile[0]), tileOf(j, tile[1]));
      uint32_t scaled = mulF32(element(src, i, j, transposed), factor);
      int rbits = seed ? static_cast<int>(randomByte(*seed, i * cols + j)) : -1;
      uint32_t code = encodeElement(layout, scaled, rbits);
      // Two elements per byte, the first in the low four bits; the unused
      // half of the last byte of an odd row stays zero.
      if (nibbles)
        data.at(i, j / 2) |= code << ((j & 1) * 4);
      else
        data.at(i, j) = code;
    }
  results.push_back(write(data, getData().getType()));
  return success();
}

LogicalResult DequantizeOp::fold(FoldAdaptor adaptor,
                                 SmallVectorImpl<OpFoldResult> &results) {
  if (!hasTensorSemantics())
    return failure();
  Matrix data = read(adaptor.getData());
  Matrix factors = read(adaptor.getFactors());
  Matrix dst = shaped(getDst().getType());
  if (!data || !factors || !dst)
    return failure();
  bool nibbles = getElementLayout(getFormat()).bits() == 4;
  ArrayRef<int64_t> tile = getTile();
  for (int64_t i = 0; i < dst.rows; ++i)
    for (int64_t j = 0; j < dst.cols; ++j) {
      uint32_t value = decodeElement(getFormat(), codeAt(data, nibbles, i, j));
      uint32_t factor = factors.at(tileOf(i, tile[0]), tileOf(j, tile[1]));
      dst.at(i, j) = mulF32(value, factor);
    }
  results.push_back(write(dst, getDst().getType()));
  return success();
}

LogicalResult MatmulTransposedOp::fold(FoldAdaptor adaptor,
                                       SmallVectorImpl<OpFoldResult> &results) {
  if (!hasTensorSemantics())
    return failure();
  auto innerAttr = dyn_cast_if_present<IntegerAttr>(adaptor.getInner());
  Matrix lhs = read(adaptor.getLhs()), rhs = read(adaptor.getRhs());
  Matrix lhsFactors = read(adaptor.getLhsFactors());
  Matrix rhsFactors = read(adaptor.getRhsFactors());
  Matrix dst = shaped(getDst().getType());
  if (!innerAttr || !lhs || !rhs || !lhsFactors || !rhsFactors || !dst)
    return failure();
  int64_t inner = innerAttr.getInt();
  bool lhsNibbles = getElementLayout(getLhsFormat()).bits() == 4;
  bool rhsNibbles = getElementLayout(getRhsFormat()).bits() == 4;
  // The data must hold `inner` elements a row, and the work must be small.
  if (inner < 0 || inner > (lhsNibbles ? 2 : 1) * lhs.cols ||
      inner > (rhsNibbles ? 2 : 1) * rhs.cols ||
      dst.rows * dst.cols * std::max<int64_t>(inner, 1) > maxFoldedProducts)
    return failure();
  ElementFormat lhsFormat = getLhsFormat(), rhsFormat = getRhsFormat();
  ArrayRef<int64_t> lhsTile = getLhsTile(), rhsTile = getRhsTile();
  product(
      dst, inner, getGroup(),
      [&](int64_t i, int64_t k) {
        return decodeElement(lhsFormat, codeAt(lhs, lhsNibbles, i, k));
      },
      [&](int64_t j, int64_t k) {
        return decodeElement(rhsFormat, codeAt(rhs, rhsNibbles, j, k));
      },
      [&](int64_t i, int64_t k) {
        return lhsFactors.at(tileOf(i, lhsTile[0]), tileOf(k, lhsTile[1]));
      },
      [&](int64_t j, int64_t k) {
        return rhsFactors.at(tileOf(j, rhsTile[0]), tileOf(k, rhsTile[1]));
      });
  results.push_back(write(dst, getDst().getType()));
  return success();
}

//===----------------------------------------------------------------------===//
// A part of a constant
//===----------------------------------------------------------------------===//

namespace {

/// Whether every use of `value` is an operation of this dialect, directly
/// or through reshapes and casts of tensors.
bool onlyFeedsTileScale(Value value, unsigned depth = 0) {
  if (value.use_empty() || depth > 4)
    return false;
  for (Operation *user : value.getUsers()) {
    if (isa<TileScaleDialect>(user->getDialect()))
      continue;
    if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp, tensor::CastOp>(
            user) &&
        onlyFeedsTileScale(user->getResult(0), depth + 1))
      continue;
    return false;
  }
  return true;
}

/// Folds a tensor.extract_slice of a constant with static bounds if its
/// result only feeds operations of this dialect: they fold in turn, so the
/// part of the constant that is copied here does not stay in the program.
struct FoldSliceOfConstant : public OpRewritePattern<tensor::ExtractSliceOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tensor::ExtractSliceOp slice,
                                PatternRewriter &rewriter) const override {
    DenseElementsAttr source;
    if (!matchPattern(slice.getSource(), m_Constant(&source)))
      return failure();
    RankedTensorType type = slice.getType();
    ShapedType sourceType = source.getType();
    // The same rank, static bounds, every element taken in order.
    if (!type.hasStaticShape() || type.getRank() != sourceType.getRank() ||
        !slice.getOffsets().empty() || !slice.getSizes().empty() ||
        !slice.getStrides().empty() ||
        sourceType.getNumElements() > maxFoldedElements ||
        llvm::any_of(slice.getStaticStrides(),
                     [](int64_t stride) { return stride != 1; }))
      return failure();
    if (!onlyFeedsTileScale(slice.getResult()))
      return failure();

    ArrayRef<int64_t> offsets = slice.getStaticOffsets();
    ArrayRef<int64_t> shape = type.getShape();
    ArrayRef<int64_t> sourceShape = sourceType.getShape();
    unsigned rank = type.getRank();
    SmallVector<Attribute> all(source.getValues<Attribute>());
    SmallVector<Attribute> part;
    part.reserve(type.getNumElements());
    // The elements in row-major order, counting through the indices.
    SmallVector<int64_t> index(rank, 0);
    for (int64_t n = 0, e = type.getNumElements(); n < e; ++n) {
      int64_t linear = 0;
      for (unsigned d = 0; d < rank; ++d)
        linear = linear * sourceShape[d] + offsets[d] + index[d];
      part.push_back(all[linear]);
      for (unsigned d = rank; d-- > 0;) {
        if (++index[d] < shape[d])
          break;
        index[d] = 0;
      }
    }
    rewriter.replaceOpWithNewOp<arith::ConstantOp>(
        slice, type, DenseElementsAttr::get(type, part));
    return success();
  }
};

} // namespace

void MatmulTransposedOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                                     MLIRContext *context) {
  // Not a pattern on this operation: it is here to be registered once.
  results.add<FoldSliceOfConstant>(context);
}

LogicalResult ValuesMatmulOp::fold(FoldAdaptor adaptor,
                                   SmallVectorImpl<OpFoldResult> &results) {
  if (!hasTensorSemantics())
    return failure();
  Matrix lhs = read(adaptor.getLhs()), rhs = read(adaptor.getRhs());
  Matrix dst = shaped(getDst().getType());
  if (!lhs || !rhs || !dst ||
      dst.rows * dst.cols * std::max<int64_t>(lhs.cols, 1) > maxFoldedProducts)
    return failure();
  bool transposed = getTransposed();
  product(
      dst, lhs.cols, getGroup(),
      [&](int64_t i, int64_t k) { return lhs.at(i, k); },
      [&](int64_t j, int64_t k) {
        return transposed ? rhs.at(j, k) : rhs.at(k, j);
      },
      nullptr, nullptr);
  results.push_back(write(dst, getDst().getType()));
  return success();
}

LogicalResult ConvertOp::fold(FoldAdaptor adaptor,
                              SmallVectorImpl<OpFoldResult> &results) {
  if (!hasTensorSemantics())
    return failure();
  Matrix src = read(adaptor.getSrc());
  if (!src || !shaped(getDst().getType()))
    return failure();
  // Reading widens to f32 and writing rounds to the type of the result.
  results.push_back(write(src, getDst().getType()));
  return success();
}
