//===- MXFP.h - MXFP dialect ------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_MXFP_IR_MXFP_H
#define MLIR_DIALECT_MXFP_IR_MXFP_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "mlir/Dialect/MXFP/IR/MXFPOpsDialect.h.inc"

#include "mlir/Dialect/MXFP/IR/MXFPEnums.h.inc"

#define GET_TYPEDEF_CLASSES
#include "mlir/Dialect/MXFP/IR/MXFPOpsTypes.h.inc"

#define GET_OP_CLASSES
#include "mlir/Dialect/MXFP/IR/MXFPOps.h.inc"

#endif // MLIR_DIALECT_MXFP_IR_MXFP_H
