//===- LoopUnrollAndJamPass.h -----------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TRANSFORMS_SCALAR_LOOPUNROLLANDJAMPASS_H
#define LLVM_TRANSFORMS_SCALAR_LOOPUNROLLANDJAMPASS_H

#include "llvm/Analysis/LoopAnalysisManager.h"
#include "llvm/IR/PassManager.h"

namespace llvm {
class LPMUpdater;
class LoopNest;

/// A simple loop rotation transformation.
class LoopUnrollAndJamPass
    : public OptionalPassInfoMixin<LoopUnrollAndJamPass> {
  const int OptLevel;

public:
  explicit LoopUnrollAndJamPass(int OptLevel = 2) : OptLevel(OptLevel) {}
  LLVM_ABI PreservedAnalyses run(LoopNest &L, LoopAnalysisManager &AM,
                                 LoopStandardAnalysisResults &AR,
                                 LPMUpdater &U);
};

/// The same pass for the loops that ask for it only: those with
/// "llvm.loop.unroll_and_jam.count" or "llvm.loop.unroll_and_jam.enable"
/// ("#pragma unroll_and_jam" in Clang). It is in the default pipeline in
/// front of the vectorizer, after loop interchange: behind the vectorizer the
/// inner loop no longer has the form that the pass takes.
class LoopUnrollAndJamForcedPass
    : public OptionalPassInfoMixin<LoopUnrollAndJamForcedPass> {
  const int OptLevel;

public:
  explicit LoopUnrollAndJamForcedPass(int OptLevel = 2) : OptLevel(OptLevel) {}
  LLVM_ABI PreservedAnalyses run(LoopNest &L, LoopAnalysisManager &AM,
                                 LoopStandardAnalysisResults &AR,
                                 LPMUpdater &U);
};

} // end namespace llvm

#endif // LLVM_TRANSFORMS_SCALAR_LOOPUNROLLANDJAMPASS_H
