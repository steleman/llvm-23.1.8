//===- LoopInterchange.h - Loop interchange pass --------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TRANSFORMS_SCALAR_LOOPINTERCHANGE_H
#define LLVM_TRANSFORMS_SCALAR_LOOPINTERCHANGE_H

#include "llvm/Analysis/LoopAnalysisManager.h"
#include "llvm/IR/PassManager.h"

namespace llvm {

class LPMUpdater;
class LoopNest;

struct LoopInterchangePass : public OptionalPassInfoMixin<LoopInterchangePass> {
  LLVM_ABI PreservedAnalyses run(LoopNest &L, LoopAnalysisManager &AM,
                                 LoopStandardAnalysisResults &AR,
                                 LPMUpdater &U);
};

/// The same pass for the loop nests that ask for it only: those with a loop
/// that has "llvm.loop.interchange.enable" ("#pragma loopopt interchange" in
/// Clang). It is in the default pipeline where the pass itself is not. A nest
/// with a loop that has "llvm.loop.interchange.disable" is taken by neither.
struct LoopInterchangeMarkedPass
    : public OptionalPassInfoMixin<LoopInterchangeMarkedPass> {
  LLVM_ABI PreservedAnalyses run(LoopNest &L, LoopAnalysisManager &AM,
                                 LoopStandardAnalysisResults &AR,
                                 LPMUpdater &U);
};

} // end namespace llvm

#endif // LLVM_TRANSFORMS_SCALAR_LOOPINTERCHANGE_H
