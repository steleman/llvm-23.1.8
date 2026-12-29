//===- LoopDeferToLink.cpp - Loops to leave for the link -------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// See the header.
//
//===----------------------------------------------------------------------===//

#include "llvm/Transforms/Scalar/LoopDeferToLink.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Transforms/Utils/LoopUtils.h"

using namespace llvm;

#define DEBUG_TYPE "loop-defer-to-link"

STATISTIC(NumDeferred, "Number of loops left for the link");

static cl::opt<unsigned> RoutineSize(
    "loop-defer-routine-size", cl::Hidden, cl::init(400),
    cl::desc("The most instructions in a function for it to count as a "
             "routine that is a loop"));

namespace {

/// The memory that a loop walks and stores to.
struct Walk {
  /// Where the pointer comes from: for one that is loaded, the address it
  /// is loaded from, so that two loads of one pointer are one origin.
  const SCEV *Origin = nullptr;
  int64_t Step = 0;
};

} // namespace

/// Whether \p L is a loop that could be fused: it can be counted, calls
/// nothing, and stores to memory that it walks in constant steps.
static bool walksAndStores(Loop *L, ScalarEvolution &SE, Walk &W) {
  if (!L->isInnermost() || isa<SCEVCouldNotCompute>(SE.getBackedgeTakenCount(L)))
    return false;
  bool Found = false;
  for (BasicBlock *BB : L->blocks())
    for (Instruction &I : *BB) {
      if (auto *CB = dyn_cast<CallBase>(&I)) {
        if (!isa<IntrinsicInst>(CB))
          return false;
        continue;
      }
      auto *SI = dyn_cast<StoreInst>(&I);
      if (!SI || Found)
        continue;
      const SCEV *Addr = SE.getSCEV(SI->getPointerOperand());
      auto *AR = dyn_cast<SCEVAddRecExpr>(Addr);
      if (!AR || AR->getLoop() != L || !AR->isAffine())
        continue;
      auto *Step = dyn_cast<SCEVConstant>(AR->getStepRecurrence(SE));
      auto *Base = dyn_cast<SCEVUnknown>(SE.getPointerBase(Addr));
      if (!Step || !Base || Step->getAPInt().isZero())
        continue;
      W.Step = Step->getAPInt().getSExtValue();
      if (auto *LI = dyn_cast<LoadInst>(Base->getValue()))
        W.Origin = SE.getSCEV(LI->getPointerOperand());
      else
        W.Origin = Base;
      Found = true;
    }
  return Found;
}

PreservedAnalyses LoopDeferToLinkPass::run(Function &F,
                                           FunctionAnalysisManager &AM) {
  LoopInfo &LI = AM.getResult<LoopAnalysis>(F);
  if (LI.empty())
    return PreservedAnalyses::all();
  ScalarEvolution &SE = AM.getResult<ScalarEvolutionAnalysis>(F);

  SmallVector<std::pair<Loop *, Walk>, 8> Walking;
  unsigned Innermost = 0;
  for (Loop *L : LI.getLoopsInPreorder()) {
    Innermost += L->isInnermost();
    Walk W;
    if (walksAndStores(L, SE, W))
      Walking.push_back({L, W});
  }
  if (Walking.empty())
    return PreservedAnalyses::all();

  SmallVector<Loop *, 8> Deferred;
  // A routine: the function is this loop and little else.
  if (Innermost == 1 && LI.getTopLevelLoops().size() == 1 &&
      F.getInstructionCount() <= RoutineSize) {
    Deferred.push_back(Walking.front().first);
  } else {
    // Rows: loops next to one another in the same loop, or in none, that
    // store to the same memory in the same steps.
    using Key = std::tuple<const SCEV *, int64_t, const Loop *>;
    MapVector<Key, SmallVector<Loop *, 4>> Rows;
    for (auto &[L, W] : Walking)
      Rows[{W.Origin, W.Step, L->getParentLoop()}].push_back(L);
    for (auto &[K, Members] : Rows)
      if (Members.size() >= 2)
        Deferred.append(Members.begin(), Members.end());
  }
  if (Deferred.empty())
    return PreservedAnalyses::all();

  // The loops around a marked loop are marked with it: unrolling one of
  // them makes copies of it.
  SmallPtrSet<Loop *, 8> Marked;
  for (Loop *L : Deferred)
    for (Loop *Around = L; Around; Around = Around->getParentLoop()) {
      if (!Marked.insert(Around).second)
        break;
      if (!getBooleanLoopAttribute(Around, LoopDeferToLinkAttribute))
        addStringMetadataToLoop(Around, LoopDeferToLinkAttribute, 1);
    }
  NumDeferred += Deferred.size();
  LLVM_DEBUG(dbgs() << "loop-defer-to-link: " << Deferred.size()
                    << " loop(s) of " << F.getName()
                    << " are left for the link\n");
  return PreservedAnalyses::all();
}
