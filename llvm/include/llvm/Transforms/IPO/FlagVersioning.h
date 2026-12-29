//===- FlagVersioning.h - A version of a function for unset flags -*- C++
//-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A program often tests global flags that are almost never set: is tracing
// on, is error correction on, is a fault being simulated.  A function that
// calls several small routines, each of which tests such flags around its
// loop, has after inlining a row of loops with flag tests and rarely made
// calls between them, and those keep the loops apart: they cannot be fused,
// and what one loop loaded is not known to the next.
//
// This pass makes a second version of such a function for the case in which
// the flags have the values they were initialized with, and enters it when
// they do.  In that version the tests are gone, and so is the code that only
// runs when a flag is set.  The version is kept only if nothing that is left
// in it can change one of the flags, which is what makes testing them once
// enough.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TRANSFORMS_IPO_FLAGVERSIONING_H
#define LLVM_TRANSFORMS_IPO_FLAGVERSIONING_H

#include "llvm/IR/PassManager.h"
#include "llvm/Support/Compiler.h"

namespace llvm {

class FlagVersioningPass : public PassInfoMixin<FlagVersioningPass> {
public:
  LLVM_ABI PreservedAnalyses run(Module &M, ModuleAnalysisManager &AM);
};

} // namespace llvm

#endif // LLVM_TRANSFORMS_IPO_FLAGVERSIONING_H
