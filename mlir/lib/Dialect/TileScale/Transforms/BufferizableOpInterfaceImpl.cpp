//===- BufferizableOpInterfaceImpl.cpp - Bufferize tilescale --------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The tensor form of an operation becomes its memref form: the operands are
// replaced by their buffers, and the buffer of the destination stands for
// the result.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/TileScale/Transforms/BufferizableOpInterfaceImpl.h"

#include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"
#include "mlir/Dialect/Bufferization/IR/DstBufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/TileScale/IR/TileScale.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/Operation.h"

using namespace mlir;
using namespace mlir::bufferization;
using namespace mlir::tilescale;

namespace {

template <typename OpTy>
struct TileScaleOpInterface
    : public DstBufferizableOpInterfaceExternalModel<TileScaleOpInterface<OpTy>,
                                                     OpTy> {
  /// Every element of the destination is written and none is read: its
  /// contents before the operation do not matter.
  bool bufferizesToMemoryRead(Operation *op, OpOperand &opOperand,
                              const AnalysisState &state) const {
    return !cast<DestinationStyleOpInterface>(op).isDpsInit(&opOperand);
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options,
                          BufferizationState &state) const {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(op);
    auto dps = cast<DestinationStyleOpInterface>(op);
    if (dps.hasPureBufferSemantics())
      return success();

    SmallVector<Value> operands;
    Value destination;
    for (OpOperand &operand : op->getOpOperands()) {
      Value value = operand.get();
      if (isa<TensorType>(value.getType())) {
        FailureOr<Value> buffer = getBuffer(rewriter, value, options, state);
        if (failed(buffer))
          return failure();
        value = *buffer;
      }
      if (dps.isDpsInit(&operand))
        destination = value;
      operands.push_back(value);
    }

    // The same operation on the buffers; it has no result.
    rewriter.setInsertionPoint(op);
    OperationState opState(op->getLoc(), op->getName(), operands, TypeRange{},
                           op->getAttrs());
    rewriter.insert(Operation::create(opState));
    replaceOpWithBufferizedValues(rewriter, op, destination);
    return success();
  }
};

template <typename... Ops>
struct Registrar {
  static void attach(MLIRContext *ctx) {
    (Ops::template attachInterface<TileScaleOpInterface<Ops>>(*ctx), ...);
  }
};

} // namespace

void mlir::tilescale::registerBufferizableOpInterfaceExternalModels(
    DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *ctx, TileScaleDialect *dialect) {
    Registrar<
#define GET_OP_LIST
#include "mlir/Dialect/TileScale/IR/TileScaleOps.cpp.inc"
        >::attach(ctx);
  });
}
