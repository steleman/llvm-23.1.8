//===- UnconditionalStores.cpp - Store what was loaded
//---------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// See the header.  The shape that is rewritten:
//
//   B:  ...
//       %old = load T, ptr %p        ; nothing after it in B writes memory
//       ...
//       br i1 %c, label %Then, label %Join
//   Then:                            ; only B comes here
//       ...                          ; computations without effects
//       store T %new, ptr %p
//       br label %Join
//
// becomes
//
//   B:  ...
//       %sel = select i1 %c, T %new, T %old
//       store T %sel, ptr %p
//       br label %Join
//
//===----------------------------------------------------------------------===//

#include "llvm/Transforms/Scalar/UnconditionalStores.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/LoopUtils.h"

using namespace llvm;

#define DEBUG_TYPE "unconditional-stores"

STATISTIC(NumStores, "Number of stores made unconditional");

/// Rewrites the store that \p B leads to, if it has the shape.  Returns the
/// block that was removed, or null.
static BasicBlock *rewrite(BasicBlock *B) {
  auto *BI = dyn_cast<CondBrInst>(B->getTerminator());
  if (!BI)
    return nullptr;
  for (unsigned Side = 0; Side < 2; ++Side) {
    BasicBlock *Then = BI->getSuccessor(Side);
    BasicBlock *Join = BI->getSuccessor(1 - Side);
    if (Then == Join || Then->getSinglePredecessor() != B ||
        Then->getSingleSuccessor() != Join || Then == B)
      continue;

    // One store at the end, after computations that may be done anyway.
    auto *SI =
        dyn_cast_or_null<StoreInst>(Then->getTerminator()->getPrevNode());
    if (!SI || !SI->isSimple())
      continue;
    bool Movable = true;
    unsigned Count = 0;
    for (Instruction &I : *Then) {
      if (&I == SI || I.isTerminator() || I.isDebugOrPseudoInst())
        continue;
      Movable &= isSafeToSpeculativelyExecute(&I) && ++Count <= 16;
    }
    if (!Movable)
      continue;

    // The same memory, loaded in B with no write after it.
    LoadInst *Old = nullptr;
    for (Instruction &I : reverse(*B)) {
      if (auto *LI = dyn_cast<LoadInst>(&I)) {
        if (LI->getPointerOperand() == SI->getPointerOperand() &&
            LI->getType() == SI->getValueOperand()->getType() &&
            LI->isSimple() && LI->getAlign() >= SI->getAlign()) {
          Old = LI;
          break;
        }
        continue;
      }
      if (I.mayWriteToMemory() || I.mayThrow())
        break;
    }
    if (!Old)
      continue;

    // Nothing in Join may depend on which way was taken.
    bool HasPHI = false;
    for (PHINode &PN : Join->phis()) {
      (void)PN;
      HasPHI = true;
    }
    if (HasPHI)
      continue;

    Instruction *Term = B->getTerminator();
    for (Instruction &I : make_early_inc_range(*Then))
      if (!I.isTerminator())
        I.moveBefore(Term->getIterator());
    IRBuilder<> Builder(SI);
    Value *Cond = BI->getCondition();
    Value *New = SI->getValueOperand();
    Value *Sel = Side == 0 ? Builder.CreateSelect(Cond, New, Old)
                           : Builder.CreateSelect(Cond, Old, New);
    SI->setOperand(0, Sel);
    Then->removePredecessor(B);
    UncondBrInst::Create(Join, Term->getIterator());
    Term->eraseFromParent();
    DeleteDeadBlock(Then);
    ++NumStores;
    return Then;
  }
  return nullptr;
}

void UnconditionalStoresPass::printPipeline(
    raw_ostream &OS, function_ref<StringRef(StringRef)> MapClassName2PassName) {
  static_cast<PassInfoMixin<UnconditionalStoresPass> *>(this)->printPipeline(
      OS, MapClassName2PassName);
  OS << '<' << (OnlyMarked ? "only-marked" : "") << '>';
}

PreservedAnalyses UnconditionalStoresPass::run(Function &F,
                                               FunctionAnalysisManager &AM) {
  LoopInfo &LI = AM.getResult<LoopAnalysis>(F);
  bool AllOfFunction = !OnlyMarked || F.hasFnAttribute("unconditional-stores");
  SmallVector<BasicBlock *, 16> Blocks;
  for (Loop *L : LI.getLoopsInPreorder())
    if (L->isInnermost() &&
        (AllOfFunction ||
         getBooleanLoopAttribute(L, "llvm.loop.unconditional_stores.enable")))
      for (BasicBlock *BB : L->blocks())
        Blocks.push_back(BB);
  SmallPtrSet<BasicBlock *, 8> Removed;
  for (BasicBlock *BB : Blocks)
    if (!Removed.count(BB))
      if (BasicBlock *Then = rewrite(BB))
        Removed.insert(Then);
  return Removed.empty() ? PreservedAnalyses::all() : PreservedAnalyses::none();
}
