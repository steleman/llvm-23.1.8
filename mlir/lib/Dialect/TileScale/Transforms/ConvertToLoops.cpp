//===- ConvertToLoops.cpp - Lower the tilescale dialect to loops ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Each operation becomes a nest of scf.for loops.  The encodings work on the
// bits of the values with integer arithmetic, so that the result does not
// depend on how a target rounds or converts.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/TileScale/IR/TileScale.h"
#include "mlir/Dialect/TileScale/Transforms/Passes.h"
#include "mlir/IR/Builders.h"

namespace mlir {
namespace tilescale {
#define GEN_PASS_DEF_CONVERTTILESCALETOLOOPSPASS
#include "mlir/Dialect/TileScale/Transforms/Passes.h.inc"
} // namespace tilescale
} // namespace mlir

using namespace mlir;
using namespace mlir::tilescale;

namespace {

/// Builds arithmetic at one place.
struct Emitter {
  OpBuilder &b;
  Location loc;

  Type i8() { return b.getI8Type(); }
  Type i32() { return b.getI32Type(); }
  Type i64() { return b.getI64Type(); }
  Type f32() { return b.getF32Type(); }

  Value index(int64_t v) { return arith::ConstantIndexOp::create(b, loc, v); }
  Value c32(uint32_t v) {
    return arith::ConstantOp::create(b, loc, b.getI32IntegerAttr((int32_t)v));
  }
  Value c64(uint64_t v) {
    return arith::ConstantOp::create(b, loc, b.getI64IntegerAttr((int64_t)v));
  }
  Value cf32(float v) {
    return arith::ConstantOp::create(b, loc, b.getF32FloatAttr(v));
  }

  Value add(Value x, Value y) { return arith::AddIOp::create(b, loc, x, y); }
  Value sub(Value x, Value y) { return arith::SubIOp::create(b, loc, x, y); }
  Value mul(Value x, Value y) { return arith::MulIOp::create(b, loc, x, y); }
  Value divu(Value x, Value y) { return arith::DivUIOp::create(b, loc, x, y); }
  Value band(Value x, Value y) { return arith::AndIOp::create(b, loc, x, y); }
  Value bor(Value x, Value y) { return arith::OrIOp::create(b, loc, x, y); }
  Value bxor(Value x, Value y) { return arith::XOrIOp::create(b, loc, x, y); }
  Value shl(Value x, Value y) { return arith::ShLIOp::create(b, loc, x, y); }
  Value shr(Value x, Value y) { return arith::ShRUIOp::create(b, loc, x, y); }
  Value cmp(arith::CmpIPredicate p, Value x, Value y) {
    return arith::CmpIOp::create(b, loc, p, x, y);
  }
  Value eq(Value x, Value y) { return cmp(arith::CmpIPredicate::eq, x, y); }
  Value ne(Value x, Value y) { return cmp(arith::CmpIPredicate::ne, x, y); }
  Value ugt(Value x, Value y) { return cmp(arith::CmpIPredicate::ugt, x, y); }
  Value ult(Value x, Value y) { return cmp(arith::CmpIPredicate::ult, x, y); }
  Value uge(Value x, Value y) { return cmp(arith::CmpIPredicate::uge, x, y); }
  Value slt(Value x, Value y) { return cmp(arith::CmpIPredicate::slt, x, y); }
  Value sgt(Value x, Value y) { return cmp(arith::CmpIPredicate::sgt, x, y); }
  Value select(Value c, Value x, Value y) {
    return arith::SelectOp::create(b, loc, c, x, y);
  }
  Value umin(Value x, Value y) { return select(ult(x, y), x, y); }
  Value zext(Type t, Value x) { return arith::ExtUIOp::create(b, loc, t, x); }
  Value trunc(Type t, Value x) { return arith::TruncIOp::create(b, loc, t, x); }
  Value bits(Value f) { return arith::BitcastOp::create(b, loc, i32(), f); }
  Value fromBits(Value i) { return arith::BitcastOp::create(b, loc, f32(), i); }
  Value mulf(Value x, Value y) { return arith::MulFOp::create(b, loc, x, y); }
  Value toI64(Value idx) {
    return arith::IndexCastOp::create(b, loc, i64(), idx);
  }

  /// The extent of a dimension of a memref.
  Value dim(Value memref, unsigned d) {
    int64_t size = cast<MemRefType>(memref.getType()).getDimSize(d);
    if (!ShapedType::isDynamic(size))
      return index(size);
    return memref::DimOp::create(b, loc, memref, d);
  }

  /// The index of the tile that element `i` of a dimension is in.
  Value tileOf(Value i, int64_t tile) {
    if (tile == 0)
      return index(0);
    if (tile == 1)
      return i;
    return divu(i, index(tile));
  }

  /// An element of a matrix of f32 or bf16, as f32.  bf16 to f32 is exact:
  /// the bits, followed by sixteen zeros.
  Value loadValue(Value memref, Value i, Value j) {
    Value v = memref::LoadOp::create(b, loc, memref, ValueRange{i, j});
    if (v.getType().isF32())
      return v;
    Value half = arith::BitcastOp::create(b, loc, b.getI16Type(), v);
    return fromBits(shl(zext(i32(), half), c32(16)));
  }

  /// Stores an f32 into a matrix of f32 or, rounded to nearest even, bf16.
  void storeValue(Value v, Value memref, Value i, Value j) {
    if (!cast<MemRefType>(memref.getType()).getElementType().isF32()) {
      Value x = bits(v);
      Value isNaN = ugt(band(x, c32(0x7fffffffu)), c32(0x7f800000u));
      Value quiet = bor(shr(x, c32(16)), c32(0x0040u));
      // A carry out of the significand is correct as it is.
      Value odd = band(shr(x, c32(16)), c32(1));
      Value rounded = shr(add(add(x, c32(0x7fffu)), odd), c32(16));
      Value half = trunc(b.getI16Type(), select(isNaN, quiet, rounded));
      v = arith::BitcastOp::create(b, loc, b.getBF16Type(), half);
    }
    memref::StoreOp::create(b, loc, v, memref, ValueRange{i, j});
  }

  /// The code of `x` in an element format, as i32: to nearest even, or, with
  /// eight random bits `rbits` (i32), stochastically.
  Value encodeElement(ElementLayout l, Value x, Value rbits = Value()) {
    unsigned m = l.mantBits;
    int eMin = 1 - l.bias;
    Value xb = bits(x);
    Value sign = shl(shr(xb, c32(31)), c32(l.expBits + m));
    Value abs = band(xb, c32(0x7fffffffu));
    Value expField = shr(abs, c32(23));
    // The exponent the result would have without rounding, but not below
    // the format's smallest: values under it are subnormal there.
    Value exp = sub(expField, c32(127));
    Value expC = select(slt(exp, c32(eMin)), c32(eMin), exp);
    // The value is sig * 2^(e0 - 23).
    Value sig = bor(band(abs, c32(0x007fffffu)),
                    select(ne(expField, c32(0)), c32(0x00800000u), c32(0)));
    Value e0 = sub(select(eq(expField, c32(0)), c32(1), expField), c32(127));
    // In units of the last place of the result it is sig / 2^s, s > 0.
    // Beyond 2^40 the quotient is 0 and far below a half either way.
    Value s = add(c32(23 - m), sub(expC, e0));
    Value s64 = zext(i64(), umin(s, c32(40)));
    Value sig64 = zext(i64(), sig);
    Value n = shr(sig64, s64);
    Value rem = band(sig64, sub(shl(c64(1), s64), c64(1)));
    Value up;
    if (rbits) {
      // Add random bits below the last place and truncate.
      Value frac = shr(shl(rem, c64(8)), s64);
      up = uge(add(frac, zext(i64(), rbits)), c64(256));
    } else {
      Value half = shl(c64(1), sub(s64, c64(1)));
      Value odd = ne(band(n, c64(1)), c64(0));
      up = bor(ugt(rem, half), band(eq(rem, half), odd));
    }
    Value n32 = trunc(i32(), add(n, zext(i64(), up)));
    // A carry into the next binade.
    Value implicit = c32(1u << m);
    Value carried = eq(n32, c32(2u << m));
    n32 = select(carried, implicit, n32);
    expC = select(carried, add(expC, c32(1)), expC);
    Value normal = bor(shl(add(expC, c32(l.bias)), c32(m)), sub(n32, implicit));
    Value code = select(ult(n32, implicit), n32, normal);
    code = umin(code, c32(l.maxCode));
    // Infinities and whatever else is far above every format's range.
    code = select(sgt(exp, c32(64)), c32(l.maxCode), code);
    code = bor(sign, code);
    Value isNaN = ugt(abs, c32(0x7f800000u));
    Value nan = l.nanCode ? bor(sign, c32(l.nanCode)) : c32(l.maxCode);
    return select(isNaN, nan, code);
  }

  /// The value of a code (i32) of an element format.
  Value decodeElement(ElementFormat format, Value code) {
    ElementLayout l = getElementLayout(format);
    unsigned m = l.mantBits;
    uint32_t signBit = 1u << (l.expBits + m);
    Value sign = shl(band(shr(code, c32(l.expBits + m)), c32(1)), c32(31));
    Value mag = band(code, c32(signBit - 1));
    Value expField = shr(mag, c32(m));
    Value mant = band(mag, c32((1u << m) - 1));
    Value normal = bor(shl(add(expField, c32(127 - l.bias)), c32(23)),
                       shl(mant, c32(23 - m)));
    // Zero and subnormals: mant * 2^(1 - bias - mantBits), exact.
    Value small = bits(mulf(arith::UIToFPOp::create(b, loc, f32(), mant),
                            cf32(std::ldexp(1.0f, 1 - l.bias - (int)m))));
    Value result = select(eq(expField, c32(0)), small, normal);
    if (format == ElementFormat::E5M2) {
      // The top exponent holds infinity and the NaNs.
      Value special = bor(c32(0x7f800000u),
                          select(ne(mant, c32(0)), c32(0x00400000u), c32(0)));
      result =
          select(eq(expField, c32((1u << l.expBits) - 1)), special, result);
    } else if (format == ElementFormat::E4M3) {
      result = select(eq(mag, c32(l.nanCode)), c32(0x7fc00000u), result);
    }
    return fromBits(bor(sign, result));
  }

  /// The code (i32) of `x` as a scale.
  Value encodeScale(ScaleFormat format, Value x) {
    if (format == ScaleFormat::E4M3)
      return encodeElement(getElementLayout(ElementFormat::E4M3), x);
    // E8M0: 2^(code - 127), rounded up; nothing below 2^-127 rounds up.
    Value abs = band(bits(x), c32(0x7fffffffu));
    Value code = shr(abs, c32(23));
    Value inexact = band(ne(band(abs, c32(0x007fffffu)), c32(0)),
                         ugt(abs, c32(0x00400000u)));
    code = umin(add(code, zext(i32(), inexact)), c32(254));
    return select(ugt(abs, c32(0x7f800000u)), c32(255), code);
  }

  /// The value of a scale code (i32).
  Value decodeScale(ScaleFormat format, Value code) {
    if (format == ScaleFormat::E4M3)
      return decodeElement(ElementFormat::E4M3, code);
    Value result = shl(code, c32(23));
    result = select(eq(code, c32(0)), c32(0x00400000u), result); // 2^-127
    result = select(eq(code, c32(255)), c32(0x7fc00000u), result);
    return fromBits(result);
  }

  /// Eight random bits (i32) for element `e` (index): byte e mod 8, the
  /// lowest first, of output e / 8 of splitmix64 started at `seed`.
  Value randomByte(Value seed, Value e) {
    Value e64 = toI64(e);
    Value z = add(
        seed, mul(add(shr(e64, c64(3)), c64(1)), c64(0x9e3779b97f4a7c15ull)));
    z = mul(bxor(z, shr(z, c64(30))), c64(0xbf58476d1ce4e5b9ull));
    z = mul(bxor(z, shr(z, c64(27))), c64(0x94d049bb133111ebull));
    z = bxor(z, shr(z, c64(31)));
    Value byte = shr(z, shl(band(e64, c64(7)), c64(3)));
    return trunc(i32(), band(byte, c64(0xff)));
  }
};

/// Loops over a matrix of rows x cols.
void forEach(OpBuilder &b, Location loc, Value rows, Value cols,
             function_ref<void(Emitter &, Value, Value)> body) {
  Value zero = arith::ConstantIndexOp::create(b, loc, 0);
  Value one = arith::ConstantIndexOp::create(b, loc, 1);
  scf::buildLoopNest(b, loc, {zero, zero}, {rows, cols}, {one, one},
                     [&](OpBuilder &nested, Location l, ValueRange ivs) {
                       Emitter e{nested, l};
                       body(e, ivs[0], ivs[1]);
                     });
}

void lower(AMaxOp op) {
  OpBuilder b(op);
  Location loc = op.getLoc();
  Emitter e{b, loc};
  Value src = op.getSrc(), dst = op.getDst();
  ArrayRef<int64_t> tile = op.getTile();
  // The matrix is the source, or its transpose read down the columns.
  bool transposed = op.getTransposed();
  Value rows = e.dim(src, transposed ? 1 : 0);
  Value cols = e.dim(src, transposed ? 0 : 1);
  Value tileRows = tile[0] ? e.index(tile[0]) : rows;
  Value tileCols = tile[1] ? e.index(tile[1]) : cols;
  forEach(b, loc, e.dim(dst, 0), e.dim(dst, 1),
          [&](Emitter &t, Value ti, Value tj) {
            // The elements of the tile, the last one of a dimension being
            // short if the extent is not a multiple.
            auto bounds = [&](Value i, Value size, Value extent, Value &lo,
                              Value &hi) {
              lo = t.mul(i, size);
              hi = t.umin(t.add(lo, size), extent);
            };
            Value r0, r1, c0, c1;
            bounds(ti, tileRows, rows, r0, r1);
            bounds(tj, tileCols, cols, c0, c1);
            Value one = t.index(1);
            Value zero = t.cf32(0.0f);
            scf::LoopNest nest = scf::buildLoopNest(
                t.b, t.loc, {r0, c0}, {r1, c1}, {one, one}, {zero},
                [&](OpBuilder &nested, Location l, ValueRange ivs,
                    ValueRange acc) -> scf::ValueVector {
                  Emitter in{nested, l};
                  Value x = in.loadValue(src, ivs[transposed ? 1 : 0],
                                         ivs[transposed ? 0 : 1]);
                  Value a =
                      in.fromBits(in.band(in.bits(x), in.c32(0x7fffffffu)));
                  // A NaN compares false and is left out.
                  Value larger = arith::CmpFOp::create(
                      nested, l, arith::CmpFPredicate::OGT, a, acc[0]);
                  return {in.select(larger, a, acc[0])};
                });
            memref::StoreOp::create(t.b, t.loc, nest.results[0], dst,
                                    ValueRange{ti, tj});
          });
  op.erase();
}

void lower(BroadcastOp op) {
  OpBuilder b(op);
  Location loc = op.getLoc();
  Emitter e{b, loc};
  Value src = op.getSrc(), dst = op.getDst();
  ArrayRef<int64_t> tile = op.getTile();
  forEach(b, loc, e.dim(dst, 0), e.dim(dst, 1),
          [&](Emitter &t, Value i, Value j) {
            Value v = memref::LoadOp::create(
                t.b, t.loc, src,
                ValueRange{t.tileOf(i, tile[0]), t.tileOf(j, tile[1])});
            memref::StoreOp::create(t.b, t.loc, v, dst, ValueRange{i, j});
          });
  op.erase();
}

void lower(EncodeScalesOp op) {
  OpBuilder b(op);
  Location loc = op.getLoc();
  Emitter e{b, loc};
  Value src = op.getSrc(), dst = op.getDst(), times = op.getMultiplier();
  ScaleFormat format = op.getFormat();
  forEach(b, loc, e.dim(src, 0), e.dim(src, 1),
          [&](Emitter &t, Value i, Value j) {
            Value v = memref::LoadOp::create(t.b, t.loc, src, ValueRange{i, j});
            if (times)
              v = t.mulf(v, times);
            Value code = t.trunc(t.i8(), t.encodeScale(format, v));
            memref::StoreOp::create(t.b, t.loc, code, dst, ValueRange{i, j});
          });
  op.erase();
}

void lower(DecodeScalesOp op) {
  OpBuilder b(op);
  Location loc = op.getLoc();
  Emitter e{b, loc};
  Value src = op.getSrc(), dst = op.getDst(), times = op.getMultiplier();
  ScaleFormat format = op.getFormat();
  bool reciprocal = op.getReciprocal();
  forEach(
      b, loc, e.dim(src, 0), e.dim(src, 1), [&](Emitter &t, Value i, Value j) {
        Value code = t.zext(
            t.i32(), memref::LoadOp::create(t.b, t.loc, src, ValueRange{i, j}));
        Value v = t.decodeScale(format, code);
        if (times)
          v = t.mulf(v, times);
        if (reciprocal) {
          // Limited to the largest finite value; a NaN stays one.
          v = arith::DivFOp::create(t.b, t.loc, t.cf32(1.0f), v);
          Value largest = t.cf32(std::numeric_limits<float>::max());
          Value above = arith::CmpFOp::create(
              t.b, t.loc, arith::CmpFPredicate::OGT, v, largest);
          v = t.select(above, largest, v);
        }
        memref::StoreOp::create(t.b, t.loc, v, dst, ValueRange{i, j});
      });
  op.erase();
}

void lower(QuantizeOp op) {
  OpBuilder b(op);
  Location loc = op.getLoc();
  Emitter e{b, loc};
  Value src = op.getSrc(), factors = op.getFactors(), data = op.getData();
  Value seed = op.getSeed();
  ArrayRef<int64_t> tile = op.getTile();
  ElementLayout layout = getElementLayout(op.getFormat());
  // The matrix is the source, or its transpose read down the columns.
  bool transposed = op.getTransposed();
  Value rows = e.dim(src, transposed ? 1 : 0);
  Value cols = e.dim(src, transposed ? 0 : 1);

  // The code (i32) of element i, j.
  auto codeOf = [&](Emitter &t, Value i, Value j) {
    Value factor = memref::LoadOp::create(
        t.b, t.loc, factors,
        ValueRange{t.tileOf(i, tile[0]), t.tileOf(j, tile[1])});
    Value scaled = t.mulf(
        (transposed ? t.loadValue(src, j, i) : t.loadValue(src, i, j)), factor);
    Value rbits;
    if (seed)
      rbits = t.randomByte(seed, t.add(t.mul(i, cols), j));
    return t.encodeElement(layout, scaled, rbits);
  };

  if (layout.bits() == 8) {
    forEach(b, loc, rows, cols, [&](Emitter &t, Value i, Value j) {
      memref::StoreOp::create(t.b, t.loc, t.trunc(t.i8(), codeOf(t, i, j)),
                              data, ValueRange{i, j});
    });
  } else {
    // Two elements per byte, the first in the low four bits; the unused
    // half of the last byte of an odd row is zero.
    Value bytes = e.divu(e.add(cols, e.index(1)), e.index(2));
    forEach(b, loc, rows, bytes, [&](Emitter &t, Value i, Value k) {
      Value j0 = t.mul(k, t.index(2));
      Value j1 = t.add(j0, t.index(1));
      Value inRow = t.ult(j1, cols);
      Value low = codeOf(t, i, j0);
      // Past the end of an odd row, encode the last element again and
      // drop the result: the loads stay in bounds without a branch.
      Value high = codeOf(t, i, t.select(inRow, j1, j0));
      high = t.select(inRow, high, t.c32(0));
      Value byte = t.bor(low, t.shl(high, t.c32(4)));
      memref::StoreOp::create(t.b, t.loc, t.trunc(t.i8(), byte), data,
                              ValueRange{i, k});
    });
  }
  op.erase();
}

void lower(DequantizeOp op) {
  OpBuilder b(op);
  Location loc = op.getLoc();
  Emitter e{b, loc};
  Value data = op.getData(), factors = op.getFactors(), dst = op.getDst();
  ArrayRef<int64_t> tile = op.getTile();
  ElementFormat format = op.getFormat();
  bool nibbles = getElementLayout(format).bits() == 4;
  forEach(
      b, loc, e.dim(dst, 0), e.dim(dst, 1), [&](Emitter &t, Value i, Value j) {
        Value k = nibbles ? t.divu(j, t.index(2)) : j;
        Value code = t.zext(t.i32(), memref::LoadOp::create(t.b, t.loc, data,
                                                            ValueRange{i, k}));
        if (nibbles) {
          Value odd = t.trunc(t.i32(), t.toI64(j));
          odd = t.band(odd, t.c32(1));
          code = t.band(t.shr(code, t.shl(odd, t.c32(2))), t.c32(0xf));
        }
        Value factor = memref::LoadOp::create(
            t.b, t.loc, factors,
            ValueRange{t.tileOf(i, tile[0]), t.tileOf(j, tile[1])});
        t.storeValue(t.mulf(t.decodeElement(format, code), factor), dst, i, j);
      });
  op.erase();
}

/// An f64 read at (row of the result's dimension, column of the row).
using ReadFn = function_ref<Value(Emitter &, Value, Value)>;

/// Writes to dst[i][j] the sum over `inner` elements of a(i, k) * b(j, k),
/// as the dialect defines it: in groups of `group`, each summed in eight
/// partial sums that are combined in a fixed order, multiplied by the
/// factors of the group if there are any, and added in group order, all in
/// f64; rounded to f32 once.
void emitProduct(OpBuilder &b, Location loc, Value dst, Value inner,
                 int64_t group, ReadFn a, ReadFn bElement, ReadFn aFactor,
                 ReadFn bFactor) {
  Emitter e{b, loc};
  auto addf = [](Emitter &t, Value x, Value y) -> Value {
    return arith::AddFOp::create(t.b, t.loc, x, y);
  };
  auto mulf = [](Emitter &t, Value x, Value y) -> Value {
    return arith::MulFOp::create(t.b, t.loc, x, y);
  };
  Value groups = e.divu(e.add(inner, e.index(group - 1)), e.index(group));
  forEach(
      b, loc, e.dim(dst, 0), e.dim(dst, 1), [&](Emitter &t, Value i, Value j) {
        Value zeroIdx = t.index(0), oneIdx = t.index(1);
        Value zero =
            arith::ConstantOp::create(t.b, t.loc, t.b.getF64FloatAttr(0.0));
        // The groups in order, with a running sum.
        scf::ForOp outer = scf::ForOp::create(
            t.b, t.loc, zeroIdx, groups, oneIdx, ValueRange{zero},
            [&](OpBuilder &gb, Location gl, Value p, ValueRange total) {
              Emitter g{gb, gl};
              Value lo = g.mul(p, g.index(group));
              Value hi = g.umin(g.add(lo, g.index(group)), inner);
              Value last = g.sub(hi, g.index(1));
              // Eight elements a step, each to its own partial sum; past
              // the end of the group the last element is read again and
              // left out.
              Value steps =
                  g.divu(g.add(g.sub(hi, lo), g.index(7)), g.index(8));
              SmallVector<Value, 8> zeros(
                  8,
                  arith::ConstantOp::create(gb, gl, gb.getF64FloatAttr(0.0)));
              scf::ForOp lanes = scf::ForOp::create(
                  gb, gl, g.index(0), steps, g.index(1), zeros,
                  [&](OpBuilder &lb, Location ll, Value q, ValueRange sums) {
                    Emitter l{lb, ll};
                    Value first = l.add(lo, l.mul(q, l.index(8)));
                    SmallVector<Value, 8> next;
                    for (unsigned lane = 0; lane < 8; ++lane) {
                      Value col = l.add(first, l.index(lane));
                      Value inGroup = l.ult(col, hi);
                      col = l.select(inGroup, col, last);
                      Value product =
                          mulf(l, a(l, i, col), bElement(l, j, col));
                      next.push_back(l.select(
                          inGroup, addf(l, sums[lane], product), sums[lane]));
                    }
                    scf::YieldOp::create(lb, ll, next);
                  });
              auto s = [&](unsigned lane) { return lanes.getResult(lane); };
              Value sum =
                  addf(g, addf(g, addf(g, s(0), s(4)), addf(g, s(2), s(6))),
                       addf(g, addf(g, s(1), s(5)), addf(g, s(3), s(7))));
              if (aFactor)
                sum = mulf(g, sum, aFactor(g, i, lo));
              if (bFactor)
                sum = mulf(g, sum, bFactor(g, j, lo));
              scf::YieldOp::create(gb, gl, addf(g, total[0], sum));
            });
        Value rounded =
            arith::TruncFOp::create(t.b, t.loc, t.f32(), outer.getResult(0));
        memref::StoreOp::create(t.b, t.loc, rounded, dst, ValueRange{i, j});
      });
}

void lower(MatmulTransposedOp op) {
  OpBuilder b(op);
  struct Operand {
    Value data, factors;
    ElementFormat format;
    ArrayRef<int64_t> tile;
    bool nibbles;
  };
  Operand lhs{op.getLhs(), op.getLhsFactors(), op.getLhsFormat(),
              op.getLhsTile(), false};
  Operand rhs{op.getRhs(), op.getRhsFactors(), op.getRhsFormat(),
              op.getRhsTile(), false};
  lhs.nibbles = getElementLayout(lhs.format).bits() == 4;
  rhs.nibbles = getElementLayout(rhs.format).bits() == 4;
  Type f64 = b.getF64Type();

  // Element `col` of row `row` of an operand, as f64: exact.
  auto element = [&](Emitter &t, const Operand &o, Value row, Value col) {
    Value k = o.nibbles ? t.divu(col, t.index(2)) : col;
    Value code = t.zext(t.i32(), memref::LoadOp::create(t.b, t.loc, o.data,
                                                        ValueRange{row, k}));
    if (o.nibbles) {
      Value odd = t.band(t.trunc(t.i32(), t.toI64(col)), t.c32(1));
      code = t.band(t.shr(code, t.shl(odd, t.c32(2))), t.c32(0xf));
    }
    Value value = t.decodeElement(o.format, code);
    return arith::ExtFOp::create(t.b, t.loc, f64, value).getResult();
  };
  // The factor of the group that starts at `col`, as f64.
  auto factor = [&](Emitter &t, const Operand &o, Value row, Value col) {
    Value f = memref::LoadOp::create(
        t.b, t.loc, o.factors,
        ValueRange{t.tileOf(row, o.tile[0]), t.tileOf(col, o.tile[1])});
    return arith::ExtFOp::create(t.b, t.loc, f64, f).getResult();
  };
  emitProduct(
      b, op.getLoc(), op.getDst(), op.getInner(), op.getGroup(),
      [&](Emitter &t, Value i, Value k) { return element(t, lhs, i, k); },
      [&](Emitter &t, Value j, Value k) { return element(t, rhs, j, k); },
      [&](Emitter &t, Value i, Value k) { return factor(t, lhs, i, k); },
      [&](Emitter &t, Value j, Value k) { return factor(t, rhs, j, k); });
  op.erase();
}

void lower(ConvertOp op) {
  OpBuilder b(op);
  Emitter e{b, op.getLoc()};
  Value src = op.getSrc(), dst = op.getDst();
  forEach(b, op.getLoc(), e.dim(src, 0), e.dim(src, 1),
          [&](Emitter &t, Value i, Value j) {
            t.storeValue(t.loadValue(src, i, j), dst, i, j);
          });
  op.erase();
}

void lower(ValuesMatmulOp op) {
  OpBuilder b(op);
  Value lhs = op.getLhs(), rhs = op.getRhs();
  bool transposed = op.getTransposed();
  Type f64 = b.getF64Type();
  Emitter e{b, op.getLoc()};
  // The values as f64, which is exact; so is each product.
  auto wide = [&](Emitter &t, Value memref, Value row, Value col) {
    Value v = t.loadValue(memref, row, col);
    return arith::ExtFOp::create(t.b, t.loc, f64, v).getResult();
  };
  emitProduct(
      b, op.getLoc(), op.getDst(), e.dim(lhs, 1), op.getGroup(),
      [&](Emitter &t, Value i, Value k) { return wide(t, lhs, i, k); },
      [&](Emitter &t, Value j, Value k) {
        // By rows if the second operand is the transpose, down its columns
        // otherwise.
        return transposed ? wide(t, rhs, j, k) : wide(t, rhs, k, j);
      },
      nullptr, nullptr);
  op.erase();
}

struct ConvertTileScaleToLoops
    : public tilescale::impl::ConvertTileScaleToLoopsPassBase<
          ConvertTileScaleToLoops> {
  void runOnOperation() override {
    SmallVector<Operation *> work;
    bool tensors = false;
    getOperation()->walk([&](Operation *op) {
      if (!isa<TileScaleDialect>(op->getDialect()))
        return;
      if (op->getNumResults()) {
        op->emitError() << "is in its tensor form: bufferize the program "
                           "before lowering it to loops";
        tensors = true;
      }
      work.push_back(op);
    });
    if (tensors)
      return signalPassFailure();
    for (Operation *op : work) {
      if (auto amax = dyn_cast<AMaxOp>(op))
        lower(amax);
      else if (auto broadcast = dyn_cast<BroadcastOp>(op))
        lower(broadcast);
      else if (auto encode = dyn_cast<EncodeScalesOp>(op))
        lower(encode);
      else if (auto decode = dyn_cast<DecodeScalesOp>(op))
        lower(decode);
      else if (auto quantize = dyn_cast<QuantizeOp>(op))
        lower(quantize);
      else if (auto dequantize = dyn_cast<DequantizeOp>(op))
        lower(dequantize);
      else if (auto matmul = dyn_cast<MatmulTransposedOp>(op))
        lower(matmul);
      else if (auto values = dyn_cast<ValuesMatmulOp>(op))
        lower(values);
      else if (auto convert = dyn_cast<ConvertOp>(op))
        lower(convert);
      else
        llvm_unreachable("unhandled operation");
    }
  }
};

} // namespace
