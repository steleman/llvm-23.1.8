//===- LowerToRuntimeCalls.cpp - Lower mxfp to calls to libmxfp -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A matrix value is replaced by the five values that describe it to the
// runtime: the addresses of its element data and of its block scales, its
// global scale, and its numbers of rows and columns.  They are computed
// where the matrix is defined, and they take its place wherever it crosses
// a block or a function boundary.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MXFP/IR/MXFP.h"
#include "mlir/Dialect/MXFP/Transforms/Passes.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"

namespace mlir {
namespace mxfp {
#define GEN_PASS_DEF_LOWERTORUNTIMECALLSPASS
#include "mlir/Dialect/MXFP/Transforms/Passes.h.inc"
} // namespace mxfp
} // namespace mlir

using namespace mlir;
using namespace mlir::mxfp;

namespace {

/// What a matrix is made of, in the order in which it is passed.
struct MatrixParts {
  Value data;   // !llvm.ptr
  Value scales; // !llvm.ptr
  Value global; // f32
  Value rows;   // i64
  Value cols;   // i64

  void appendTo(SmallVectorImpl<Value> &values) const {
    values.append({data, scales, global, rows, cols});
  }
};
constexpr unsigned kNumParts = 5;

class Lowering {
public:
  explicit Lowering(ModuleOp module) : module(module) {}

  LogicalResult run();

private:
  MLIRContext *ctx() { return module.getContext(); }

  static bool isMatrix(Type type) { return isa<MatrixType>(type); }
  /// A matrix or a result that is kept on a device: one handle.
  static bool isDevice(Type type) {
    return isa<DeviceMatrixType, DeviceValuesType, DeviceBF16Type>(type);
  }
  /// A type that this pass replaces.
  static bool isOurs(Type type) { return isMatrix(type) || isDevice(type); }

  /// The types that stand for a matrix.
  void appendPartTypes(SmallVectorImpl<Type> &types) {
    Type ptr = LLVM::LLVMPointerType::get(ctx());
    Type i64 = IntegerType::get(ctx(), 64);
    types.append({ptr, ptr, Float32Type::get(ctx()), i64, i64});
  }

  /// `types` with every matrix replaced by its parts.
  SmallVector<Type> expandTypes(TypeRange types) {
    SmallVector<Type> expanded;
    for (Type type : types) {
      if (isMatrix(type))
        appendPartTypes(expanded);
      else if (isDevice(type)) // the runtime's handle
        expanded.push_back(LLVM::LLVMPointerType::get(ctx()));
      else
        expanded.push_back(type);
    }
    return expanded;
  }

  /// `values` with every matrix replaced by its parts.
  SmallVector<Value> expandValues(ValueRange values) {
    SmallVector<Value> expanded;
    for (Value value : values) {
      if (isMatrix(value.getType()))
        partsOf(value).appendTo(expanded);
      else if (isDevice(value.getType()))
        expanded.push_back(handleOf(value));
      else
        expanded.push_back(value);
    }
    return expanded;
  }

  Value toI64(OpBuilder &b, Location loc, Value index) {
    return arith::IndexCastOp::create(b, loc, b.getI64Type(), index);
  }

  Value constI64(OpBuilder &b, Location loc, int64_t value) {
    return arith::ConstantOp::create(b, loc, b.getI64IntegerAttr(value));
  }

  Value constI32(OpBuilder &b, Location loc, int32_t value) {
    return arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(value));
  }

  Value formatOf(OpBuilder &b, Location loc, Value matrix) {
    return constI32(
        b, loc,
        static_cast<int32_t>(cast<MatrixType>(matrix.getType()).getFormat()));
  }

  /// The address of the first element of a contiguous memref.
  Value toPointer(OpBuilder &b, Location loc, Value memref) {
    Value address =
        memref::ExtractAlignedPointerAsIndexOp::create(b, loc, memref);
    return LLVM::IntToPtrOp::create(b, loc, LLVM::LLVMPointerType::get(ctx()),
                                    toI64(b, loc, address));
  }

  /// The extent of a dimension of a memref, as i64.
  Value dimOf(OpBuilder &b, Location loc, Value memref, unsigned dim) {
    int64_t size = cast<MemRefType>(memref.getType()).getDimSize(dim);
    if (!ShapedType::isDynamic(size))
      return constI64(b, loc, size);
    return toI64(b, loc, memref::DimOp::create(b, loc, memref, dim));
  }

  /// Calls a function of the runtime, declaring it in the module first if
  /// needed.  Returns its result, or a null value if it has none.
  Value callRuntime(OpBuilder &b, Location loc, StringRef name, Type result,
                    ArrayRef<Value> args) {
    func::FuncOp callee = module.lookupSymbol<func::FuncOp>(name);
    if (!callee) {
      SmallVector<Type> argTypes;
      for (Value arg : args)
        argTypes.push_back(arg.getType());
      FunctionType type = FunctionType::get(
          ctx(), argTypes, result ? TypeRange(result) : TypeRange());
      OpBuilder moduleBuilder(module.getBody(), module.getBody()->begin());
      callee = func::FuncOp::create(moduleBuilder, module.getLoc(), name, type);
      callee.setPrivate();
    }
    func::CallOp op = func::CallOp::create(b, loc, callee, args);
    return result ? op.getResult(0) : Value();
  }

  MatrixParts partsOf(Value matrix);
  Value handleOf(Value deviceMatrix);

  void expandBlockArguments(Block &block);
  void define(PackOp op);
  void define(QuantizeOp op);
  void define(func::CallOp op);
  void define(ToDeviceOp op);
  void define(DeviceMatmulTransposedKeepOp op);
  void define(BF16ToDeviceOp op);
  void define(DeviceBF16MatmulTransposedKeepOp op);
  void define(DeviceToBF16Op op);
  void define(DeviceQuantizeOp op);

  void lower(DequantizeOp op);
  void lower(GlobalScaleOp op);
  void lower(MatmulTransposedOp op);
  void lower(DotOp op);
  void lower(ReleaseOp op);
  void lower(DeviceMatmulTransposedOp op);
  void lower(FromDeviceOp op);
  void lower(BF16MatmulTransposedOp op);
  void lower(BF16MatmulOp op);
  void lower(func::ReturnOp op);
  void lower(cf::BranchOp op);
  void lower(cf::CondBranchOp op);

  ModuleOp module;
  /// The parts of the matrices seen so far, and the runtime's handles of
  /// the matrices that are kept on a device.
  DenseMap<Value, MatrixParts> parts;
  DenseMap<Value, Value> handles;
  /// Operations that defined matrices and have been replaced; they are
  /// erased once nothing refers to the matrices any more.
  SmallVector<Operation *> replaced;
  DenseSet<Operation *> defined;
};

} // namespace

/// The parts of a matrix.  Those of block arguments are known from the
/// start; the others are produced by replacing the defining operation, which
/// happens here if it has not happened yet.
MatrixParts Lowering::partsOf(Value matrix) {
  auto it = parts.find(matrix);
  if (it != parts.end())
    return it->second;
  Operation *def = matrix.getDefiningOp();
  assert(def && "the parts of block arguments are recorded first");
  if (auto pack = dyn_cast<PackOp>(def))
    define(pack);
  else if (auto quantize = dyn_cast<QuantizeOp>(def))
    define(quantize);
  else
    define(cast<func::CallOp>(def));
  return parts.lookup(matrix);
}

/// The handle of a matrix that is kept on a device, replacing the operation
/// that defines it if that has not happened yet.
Value Lowering::handleOf(Value deviceMatrix) {
  auto it = handles.find(deviceMatrix);
  if (it != handles.end())
    return it->second;
  Operation *def = deviceMatrix.getDefiningOp();
  assert(def && "the handles of block arguments are recorded first");
  if (auto toDevice = dyn_cast<ToDeviceOp>(def))
    define(toDevice);
  else if (auto keep = dyn_cast<DeviceMatmulTransposedKeepOp>(def))
    define(keep);
  else if (auto quantize = dyn_cast<DeviceQuantizeOp>(def))
    define(quantize);
  else if (auto bf16 = dyn_cast<BF16ToDeviceOp>(def))
    define(bf16);
  else if (auto bf16Keep = dyn_cast<DeviceBF16MatmulTransposedKeepOp>(def))
    define(bf16Keep);
  else if (auto toBF16 = dyn_cast<DeviceToBF16Op>(def))
    define(toBF16);
  else
    define(cast<func::CallOp>(def));
  return handles.lookup(deviceMatrix);
}

/// Replaces each matrix argument of a block by five arguments, and each
/// matrix that is kept on a device by its handle.
void Lowering::expandBlockArguments(Block &block) {
  for (unsigned i = block.getNumArguments(); i-- > 0;) {
    BlockArgument arg = block.getArgument(i);
    if (isDevice(arg.getType())) {
      handles[arg] = block.insertArgument(
          i + 1, LLVM::LLVMPointerType::get(ctx()), arg.getLoc());
      continue;
    }
    if (!isMatrix(arg.getType()))
      continue;
    SmallVector<Type> types;
    appendPartTypes(types);
    SmallVector<Value, kNumParts> values;
    for (unsigned k = 0; k < kNumParts; ++k)
      values.push_back(block.insertArgument(i + 1 + k, types[k], arg.getLoc()));
    parts[arg] = {values[0], values[1], values[2], values[3], values[4]};
  }
}

void Lowering::define(PackOp op) {
  if (!defined.insert(op).second)
    return;
  OpBuilder b(op);
  Location loc = op.getLoc();
  MatrixType type = op.getResult().getType();
  MatrixParts p;
  p.data = toPointer(b, loc, op.getData());
  p.scales = toPointer(b, loc, op.getScales());
  p.global = op.getGlobal();
  // One operand for each dynamic dimension, in order.
  unsigned next = 0;
  auto size = [&](int64_t extent) {
    if (!ShapedType::isDynamic(extent))
      return constI64(b, loc, extent);
    return toI64(b, loc, op.getDynamicSizes()[next++]);
  };
  p.rows = size(type.getRows());
  p.cols = size(type.getCols());
  parts[op.getResult()] = p;
  replaced.push_back(op);
}

void Lowering::define(QuantizeOp op) {
  if (!defined.insert(op).second)
    return;
  OpBuilder b(op);
  Location loc = op.getLoc();
  MatrixType type = op.getResult().getType();
  bool isBF16 =
      cast<MemRefType>(op.getSrc().getType()).getElementType().isBF16();
  bool transposed = op.getTransposed();
  // The static extent if the matrix type has one, else that of the source,
  // whose dimensions are the other way round if it is transposed.
  auto size = [&](int64_t extent, unsigned dim) {
    if (!ShapedType::isDynamic(extent))
      return constI64(b, loc, extent);
    return dimOf(b, loc, op.getSrc(), transposed ? 1 - dim : dim);
  };
  MatrixParts p;
  p.data = toPointer(b, loc, op.getData());
  p.scales = toPointer(b, loc, op.getScales());
  p.rows = size(type.getRows(), 0);
  p.cols = size(type.getCols(), 1);
  Value seed = op.getSeed() ? op.getSeed() : constI64(b, loc, 0);
  StringRef name =
      transposed ? (isBF16 ? "mxfp_rt_quantize_transposed_bf16"
                           : "mxfp_rt_quantize_transposed_f32")
                 : (isBF16 ? "mxfp_rt_quantize_bf16" : "mxfp_rt_quantize_f32");
  // The runtime takes the rows and columns of the source.
  p.global = callRuntime(
      b, loc, name, b.getF32Type(),
      {formatOf(b, loc, op.getResult()), toPointer(b, loc, op.getSrc()),
       transposed ? p.cols : p.rows, transposed ? p.rows : p.cols, p.data,
       p.scales, constI32(b, loc, op.getSeed() ? 1 : 0), seed,
       constI64(b, loc, op.getTileRows().value_or(0))});
  parts[op.getResult()] = p;
  replaced.push_back(op);
}

/// A call that takes or returns matrices: the same call with their parts.
void Lowering::define(func::CallOp op) {
  if (!defined.insert(op).second)
    return;
  SmallVector<Value> operands = expandValues(op.getOperands());
  OpBuilder b(op);
  func::CallOp call =
      func::CallOp::create(b, op.getLoc(), op.getCalleeAttr(),
                           expandTypes(op.getResultTypes()), operands);
  unsigned next = 0;
  for (Value result : op.getResults()) {
    if (isDevice(result.getType())) {
      handles[result] = call.getResult(next++);
      continue;
    }
    if (!isMatrix(result.getType())) {
      result.replaceAllUsesWith(call.getResult(next++));
      continue;
    }
    parts[result] = {call.getResult(next), call.getResult(next + 1),
                     call.getResult(next + 2), call.getResult(next + 3),
                     call.getResult(next + 4)};
    next += kNumParts;
  }
  replaced.push_back(op);
}

void Lowering::define(ToDeviceOp op) {
  if (!defined.insert(op).second)
    return;
  MatrixParts m = partsOf(op.getMatrix());
  OpBuilder b(op);
  Location loc = op.getLoc();
  handles[op.getResult()] = callRuntime(
      b, loc, "mxfp_rt_matrix_to_device", LLVM::LLVMPointerType::get(ctx()),
      {formatOf(b, loc, op.getMatrix()), m.data, m.scales, m.global, m.rows,
       m.cols});
  replaced.push_back(op);
}

void Lowering::define(DeviceMatmulTransposedKeepOp op) {
  if (!defined.insert(op).second)
    return;
  Value lhs = handleOf(op.getLhs()), rhs = handleOf(op.getRhs());
  OpBuilder b(op);
  handles[op.getResult()] =
      callRuntime(b, op.getLoc(), "mxfp_rt_device_gemm",
                  LLVM::LLVMPointerType::get(ctx()), {lhs, rhs});
  replaced.push_back(op);
}

void Lowering::define(DeviceQuantizeOp op) {
  if (!defined.insert(op).second)
    return;
  Value values = handleOf(op.getValues());
  OpBuilder b(op);
  Location loc = op.getLoc();
  Value seed = op.getSeed() ? op.getSeed() : constI64(b, loc, 0);
  handles[op.getResult()] = callRuntime(
      b, loc, "mxfp_rt_values_quantize", LLVM::LLVMPointerType::get(ctx()),
      {values,
       constI32(b, loc,
                static_cast<int32_t>(op.getResult().getType().getFormat())),
       constI32(b, loc, op.getSeed() ? 1 : 0), seed,
       constI64(b, loc, op.getTileRows().value_or(0))});
  replaced.push_back(op);
}

void Lowering::define(BF16ToDeviceOp op) {
  if (!defined.insert(op).second)
    return;
  OpBuilder b(op);
  Location loc = op.getLoc();
  DeviceBF16Type type = op.getResult().getType();
  auto size = [&](int64_t extent, unsigned dim) {
    if (!ShapedType::isDynamic(extent))
      return constI64(b, loc, extent);
    return dimOf(b, loc, op.getSrc(), dim);
  };
  Value rows = size(type.getRows(), 0), cols = size(type.getCols(), 1);
  handles[op.getResult()] = callRuntime(
      b, loc, "mxfp_rt_bf16_to_device", LLVM::LLVMPointerType::get(ctx()),
      {toPointer(b, loc, op.getSrc()), rows, cols});
  replaced.push_back(op);
}

void Lowering::define(DeviceBF16MatmulTransposedKeepOp op) {
  if (!defined.insert(op).second)
    return;
  Value lhs = handleOf(op.getLhs()), rhs = handleOf(op.getRhs());
  OpBuilder b(op);
  handles[op.getResult()] =
      callRuntime(b, op.getLoc(), "mxfp_rt_device_bf16_gemm",
                  LLVM::LLVMPointerType::get(ctx()), {lhs, rhs});
  replaced.push_back(op);
}

void Lowering::define(DeviceToBF16Op op) {
  if (!defined.insert(op).second)
    return;
  Value values = handleOf(op.getValues());
  OpBuilder b(op);
  handles[op.getResult()] =
      callRuntime(b, op.getLoc(), "mxfp_rt_values_to_bf16",
                  LLVM::LLVMPointerType::get(ctx()), {values});
  replaced.push_back(op);
}

void Lowering::lower(BF16MatmulTransposedOp op) {
  OpBuilder b(op);
  Location loc = op.getLoc();
  callRuntime(b, loc, "mxfp_rt_bf16_gemm_f32", Type(),
              {toPointer(b, loc, op.getLhs()), dimOf(b, loc, op.getLhs(), 0),
               toPointer(b, loc, op.getRhs()), dimOf(b, loc, op.getRhs(), 0),
               dimOf(b, loc, op.getLhs(), 1), toPointer(b, loc, op.getDst())});
  op.erase();
}

void Lowering::lower(BF16MatmulOp op) {
  OpBuilder b(op);
  Location loc = op.getLoc();
  // a: rows x inner, b: inner x cols.
  callRuntime(b, loc, "mxfp_rt_bf16_matmul_f32", Type(),
              {toPointer(b, loc, op.getLhs()), dimOf(b, loc, op.getLhs(), 0),
               dimOf(b, loc, op.getLhs(), 1), toPointer(b, loc, op.getRhs()),
               dimOf(b, loc, op.getRhs(), 1), toPointer(b, loc, op.getDst())});
  op.erase();
}

void Lowering::lower(FromDeviceOp op) {
  Value values = handleOf(op.getValues());
  OpBuilder b(op);
  Location loc = op.getLoc();
  callRuntime(b, loc, "mxfp_rt_values_to_host", Type(),
              {values, toPointer(b, loc, op.getDst())});
  op.erase();
}

void Lowering::lower(ReleaseOp op) {
  Value handle = handleOf(op.getMatrix());
  OpBuilder b(op);
  Type type = op.getMatrix().getType();
  StringRef name = isa<DeviceValuesType>(type) ? "mxfp_rt_values_release"
                   : isa<DeviceBF16Type>(type) ? "mxfp_rt_bf16_release"
                                               : "mxfp_rt_matrix_release";
  callRuntime(b, op.getLoc(), name, Type(), {handle});
  op.erase();
}

void Lowering::lower(DeviceMatmulTransposedOp op) {
  Value lhs = handleOf(op.getLhs()), rhs = handleOf(op.getRhs());
  OpBuilder b(op);
  Location loc = op.getLoc();
  callRuntime(b, loc, "mxfp_rt_device_gemm_f32", Type(),
              {lhs, rhs, toPointer(b, loc, op.getDst())});
  op.erase();
}

void Lowering::lower(DequantizeOp op) {
  MatrixParts m = partsOf(op.getMatrix());
  OpBuilder b(op);
  Location loc = op.getLoc();
  bool isBF16 =
      cast<MemRefType>(op.getDst().getType()).getElementType().isBF16();
  callRuntime(b, loc,
              isBF16 ? "mxfp_rt_dequantize_bf16" : "mxfp_rt_dequantize_f32",
              Type(),
              {formatOf(b, loc, op.getMatrix()), m.data, m.scales, m.global,
               m.rows, m.cols, toPointer(b, loc, op.getDst())});
  op.erase();
}

void Lowering::lower(GlobalScaleOp op) {
  op.getResult().replaceAllUsesWith(partsOf(op.getMatrix()).global);
  op.erase();
}

void Lowering::lower(MatmulTransposedOp op) {
  MatrixParts lhs = partsOf(op.getLhs()), rhs = partsOf(op.getRhs());
  OpBuilder b(op);
  Location loc = op.getLoc();
  callRuntime(b, loc, "mxfp_rt_gemm_f32", Type(),
              {formatOf(b, loc, op.getLhs()), lhs.data, lhs.scales, lhs.global,
               lhs.rows, formatOf(b, loc, op.getRhs()), rhs.data, rhs.scales,
               rhs.global, rhs.rows, lhs.cols, toPointer(b, loc, op.getDst())});
  op.erase();
}

void Lowering::lower(DotOp op) {
  MatrixParts lhs = partsOf(op.getLhs()), rhs = partsOf(op.getRhs());
  OpBuilder b(op);
  Location loc = op.getLoc();
  Value result = callRuntime(
      b, loc, "mxfp_rt_dot", b.getF32Type(),
      {formatOf(b, loc, op.getLhs()), lhs.data, lhs.scales, lhs.global,
       lhs.rows, toI64(b, loc, op.getLhsRow()), formatOf(b, loc, op.getRhs()),
       rhs.data, rhs.scales, rhs.global, rhs.rows,
       toI64(b, loc, op.getRhsRow()), lhs.cols});
  op.getResult().replaceAllUsesWith(result);
  op.erase();
}

void Lowering::lower(func::ReturnOp op) {
  SmallVector<Value> operands = expandValues(op.getOperands());
  op->setOperands(operands);
}

void Lowering::lower(cf::BranchOp op) {
  SmallVector<Value> operands = expandValues(op.getDestOperands());
  OpBuilder b(op);
  cf::BranchOp::create(b, op.getLoc(), op.getDest(), operands);
  op.erase();
}

void Lowering::lower(cf::CondBranchOp op) {
  SmallVector<Value> trueOperands = expandValues(op.getTrueDestOperands());
  SmallVector<Value> falseOperands = expandValues(op.getFalseDestOperands());
  OpBuilder b(op);
  cf::CondBranchOp::create(b, op.getLoc(), op.getCondition(), trueOperands,
                           falseOperands, op.getBranchWeightsAttr(),
                           op.getTrueDest(), op.getFalseDest());
  op.erase();
}

LogicalResult Lowering::run() {
  // Find what has to change, and what cannot be handled: a matrix can be
  // defined and used by this dialect, passed to and returned from functions,
  // and passed between the blocks of a function.
  SmallVector<Operation *> work;
  SmallVector<func::FuncOp> functions;
  bool failed = false;
  module.walk([&](Operation *op) {
    if (auto function = dyn_cast<func::FuncOp>(op)) {
      functions.push_back(function);
      return;
    }
    for (Region &region : op->getRegions())
      for (Block &block : region)
        for (BlockArgument arg : block.getArguments())
          if (isOurs(arg.getType())) {
            emitError(arg.getLoc())
                << "!mxfp.matrix as a block argument of '" << op->getName()
                << "' is not supported by this lowering";
            failed = true;
          }
    // The runtime works on buffers.
    if (isa<MXFPDialect>(op->getDialect()) &&
        (llvm::any_of(op->getOperandTypes(), llvm::IsaPred<TensorType>) ||
         llvm::any_of(op->getResultTypes(), llvm::IsaPred<TensorType>))) {
      op->emitError() << "is in its tensor form, which the runtime library "
                         "does not take: run mxfp-decompose-to-tilescale "
                         "first";
      failed = true;
      return;
    }
    bool touchesMatrix = llvm::any_of(op->getOperandTypes(), isOurs) ||
                         llvm::any_of(op->getResultTypes(), isOurs);
    if (isa<MXFPDialect>(op->getDialect()) ||
        (touchesMatrix &&
         isa<func::CallOp, func::ReturnOp, cf::BranchOp, cf::CondBranchOp>(
             op))) {
      work.push_back(op);
    } else if (touchesMatrix) {
      op->emitError() << "!mxfp.matrix used or defined by '" << op->getName()
                      << "' is not supported by this lowering";
      failed = true;
    }
  });
  if (failed)
    return failure();

  // Block arguments first: everything else may refer to them.
  for (func::FuncOp function : functions)
    for (Block &block : function.getBody())
      expandBlockArguments(block);

  for (Operation *op : work) {
    if (auto pack = dyn_cast<PackOp>(op))
      define(pack);
    else if (auto quantize = dyn_cast<QuantizeOp>(op))
      define(quantize);
    else if (auto call = dyn_cast<func::CallOp>(op))
      define(call);
    else if (auto toDevice = dyn_cast<ToDeviceOp>(op))
      define(toDevice);
    else if (auto keep = dyn_cast<DeviceMatmulTransposedKeepOp>(op))
      define(keep);
    else if (auto deviceQuantize = dyn_cast<DeviceQuantizeOp>(op))
      define(deviceQuantize);
    else if (auto bf16ToDevice = dyn_cast<BF16ToDeviceOp>(op))
      define(bf16ToDevice);
    else if (auto bf16Keep = dyn_cast<DeviceBF16MatmulTransposedKeepOp>(op))
      define(bf16Keep);
    else if (auto toBF16 = dyn_cast<DeviceToBF16Op>(op))
      define(toBF16);
    else if (auto fromDevice = dyn_cast<FromDeviceOp>(op))
      lower(fromDevice);
    else if (auto bf16T = dyn_cast<BF16MatmulTransposedOp>(op))
      lower(bf16T);
    else if (auto bf16 = dyn_cast<BF16MatmulOp>(op))
      lower(bf16);
    else if (auto release = dyn_cast<ReleaseOp>(op))
      lower(release);
    else if (auto deviceMatmul = dyn_cast<DeviceMatmulTransposedOp>(op))
      lower(deviceMatmul);
    else if (auto dequantize = dyn_cast<DequantizeOp>(op))
      lower(dequantize);
    else if (auto global = dyn_cast<GlobalScaleOp>(op))
      lower(global);
    else if (auto matmul = dyn_cast<MatmulTransposedOp>(op))
      lower(matmul);
    else if (auto dot = dyn_cast<DotOp>(op))
      lower(dot);
    else if (auto ret = dyn_cast<func::ReturnOp>(op))
      lower(ret);
    else if (auto branch = dyn_cast<cf::BranchOp>(op))
      lower(branch);
    else if (auto condBranch = dyn_cast<cf::CondBranchOp>(op))
      lower(condBranch);
    else
      llvm_unreachable("unhandled operation");
  }

  // Nothing but the replaced operations refers to a matrix any more.
  for (Operation *op : replaced)
    op->dropAllReferences();
  for (Operation *op : replaced)
    op->erase();
  for (func::FuncOp function : functions) {
    for (Block &block : function.getBody())
      block.eraseArguments(
          [](BlockArgument arg) { return isOurs(arg.getType()); });
    FunctionType type = function.getFunctionType();
    function.setType(FunctionType::get(ctx(), expandTypes(type.getInputs()),
                                       expandTypes(type.getResults())));
  }
  return success();
}

namespace {
struct LowerToRuntimeCallsPass
    : public mxfp::impl::LowerToRuntimeCallsPassBase<LowerToRuntimeCallsPass> {
  void runOnOperation() override {
    if (failed(Lowering(getOperation()).run()))
      signalPassFailure();
  }
};
} // namespace
