//===- LoopFuse.h - Loop Fusion Pass ----------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file implements the Loop Fusion pass.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_TRANSFORMS_SCALAR_LOOPFUSE_H
#define LLVM_TRANSFORMS_SCALAR_LOOPFUSE_H

#include "llvm/IR/PassManager.h"

namespace llvm {

class Function;

class LoopFusePass : public OptionalPassInfoMixin<LoopFusePass> {
public:
  LLVM_ABI PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM);
};

/// Loop fusion for the loop nests that ask for it with
/// "llvm.loop.fuse.group" ("#pragma loopopt fuse_group(N)"): loops with the
/// same group are fused, and no others.  Does nothing for a function
/// without such a loop.
class LoopFuseGroupsPass : public PassInfoMixin<LoopFuseGroupsPass> {
public:
  LLVM_ABI PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM);
};

} // end namespace llvm

#endif // LLVM_TRANSFORMS_SCALAR_LOOPFUSE_H
