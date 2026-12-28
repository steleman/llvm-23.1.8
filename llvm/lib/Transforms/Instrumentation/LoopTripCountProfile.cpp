//===- LoopTripCountProfile.cpp - Histograms of loop trip counts ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// See the header.  What the insertion makes of a loop with one way out:
//
//   header:
//     %tc = phi i64 [ 0, %entering ], [ %tc.next, %latch ]
//     ...
//   latch:
//     %tc.next = add i64 %tc, 1
//     br i1 %again, label %header, label %tc.exit
//   tc.exit:                         ; on the edge out of the loop
//     %bucket = ...                  ; %tc.next, or 32 or 33 for the ranges
//     switch i64 %bucket, label %tc.over [ i64 0, label %tc.0 ... ]
//   tc.0: br label %tc.join  ...     ; one empty block for each bucket
//   tc.join:
//     br label %exit
//
// The blocks are empty: all that matters is that each is its own edge, which
// the instrumentation that follows counts.
//
//===----------------------------------------------------------------------===//

#include "llvm/Transforms/Instrumentation/LoopTripCountProfile.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/ProfDataUtils.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/LoopUtils.h"

using namespace llvm;
using namespace llvm::looptripprofile;

#define DEBUG_TYPE "loop-trip-profile"

/// Marks the switches that this file makes, so that it finds them again.
static const char *LadderMetadata = "loop.trip.ladder";

/// Whether the loop can be counted: one latch, and every way out an ordinary
/// edge that can be split.
static bool canInstrument(const Loop *L) {
  if (!L->isInnermost() || !L->getLoopLatch() || L->getHeader()->isEHPad())
    return false;
  if (!isa<UncondBrInst, CondBrInst, SwitchInst>(
          L->getLoopLatch()->getTerminator()))
    return false;
  SmallVector<std::pair<BasicBlock *, BasicBlock *>, 4> Exits;
  L->getExitEdges(Exits);
  if (Exits.empty())
    return false;
  for (auto &[Exiting, Exit] : Exits)
    if (!isa<CondBrInst, SwitchInst>(Exiting->getTerminator()) ||
        Exit->isEHPad())
      return false;
  return true;
}

PreservedAnalyses
LoopTripCountProfileInsertPass::run(Function &F, FunctionAnalysisManager &AM) {
  LoopInfo &LI = AM.getResult<LoopAnalysis>(F);
  LLVMContext &Ctx = F.getContext();
  Type *I64 = Type::getInt64Ty(Ctx);
  unsigned Kind = Ctx.getMDKindID(LadderMetadata);
  bool Changed = false;

  for (Loop *L : LI.getLoopsInPreorder()) {
    if (!canInstrument(L))
      continue;
    BasicBlock *Header = L->getHeader(), *Latch = L->getLoopLatch();
    SmallVector<std::pair<BasicBlock *, BasicBlock *>, 4> Exits;
    L->getExitEdges(Exits);
    // One ladder for an edge, whatever the number of ways it is taken.
    llvm::sort(Exits);
    Exits.erase(llvm::unique(Exits), Exits.end());

    // The number of times the latch has run.
    PHINode *TC = PHINode::Create(I64, pred_size(Header), "tc");
    TC->insertBefore(Header->begin());
    Instruction *Next = BinaryOperator::CreateAdd(
        TC, ConstantInt::get(I64, 1), "tc.next", Latch->getTerminator()->getIterator());
    for (BasicBlock *Pred : predecessors(Header))
      TC->addIncoming(Pred == Latch ? static_cast<Value *>(Next)
                                    : ConstantInt::get(I64, 0),
                      Pred);

    for (auto &[Exiting, Exit] : Exits) {
      BasicBlock *Ladder = SplitEdge(Exiting, Exit);
      Ladder->setName("tc.exit");
      BasicBlock *Join = SplitBlock(Ladder, Ladder->getTerminator());
      Join->setName("tc.join");
      Instruction *Old = Ladder->getTerminator();
      IRBuilder<> B(Old);
      // Leaving from the latch, it has run once more.
      Value *Count = Exiting == Latch ? static_cast<Value *>(Next) : TC;
      Value *Range = B.CreateSelect(
          B.CreateICmpULT(Count, ConstantInt::get(I64, 2 * FirstRangeBucket)),
          ConstantInt::get(I64, FirstRangeBucket),
          ConstantInt::get(I64, FirstRangeBucket + 1));
      Value *Bucket = B.CreateSelect(
          B.CreateICmpULT(Count, ConstantInt::get(I64, FirstRangeBucket)),
          Count, Range, "tc.bucket");
      auto Block = [&](const Twine &Name) {
        BasicBlock *BB = BasicBlock::Create(Ctx, Name, &F, Join);
        UncondBrInst::Create(Join, BB);
        return BB;
      };
      // The last bucket is where every other value goes.
      SwitchInst *SI = B.CreateSwitch(Bucket, Block("tc.over"), NumBuckets - 1);
      for (unsigned I = 0; I < NumBuckets - 1; ++I)
        SI->addCase(ConstantInt::get(cast<IntegerType>(I64), I),
                    Block("tc." + Twine(I)));
      SI->setMetadata(Kind, MDNode::get(Ctx, {}));
      Old->eraseFromParent();
    }
    Changed = true;
  }
  return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

PreservedAnalyses
LoopTripCountProfileCollectPass::run(Function &F,
                                     FunctionAnalysisManager &AM) {
  LLVMContext &Ctx = F.getContext();
  unsigned Kind = Ctx.getMDKindID(LadderMetadata);
  SmallVector<SwitchInst *, 8> Ladders;
  for (BasicBlock &BB : F)
    if (auto *SI = dyn_cast<SwitchInst>(BB.getTerminator()))
      if (SI->getMetadata(Kind))
        Ladders.push_back(SI);
  if (Ladders.empty())
    return PreservedAnalyses::all();
  LoopInfo &LI = AM.getResult<LoopAnalysis>(F);

  // The histogram of a loop is the sum over its ways out.
  MapVector<Loop *, SmallVector<uint64_t, NumBuckets>> Histograms;
  SmallVector<PHINode *, 8> Counters;
  SmallVector<BasicBlock *, 64> Dead;
  for (SwitchInst *SI : Ladders) {
    BasicBlock *Ladder = SI->getParent();
    BasicBlock *Exiting = Ladder->getSinglePredecessor();
    Loop *L = Exiting ? LI.getLoopFor(Exiting) : nullptr;
    SmallVector<uint32_t, NumBuckets> Weights;
    if (L && extractBranchWeights(*SI, Weights) &&
        Weights.size() == NumBuckets) {
      auto &H = Histograms[L];
      H.resize(NumBuckets);
      // The successors are the last bucket, then the others in order.
      H[NumBuckets - 1] += Weights[0];
      for (unsigned I = 0; I < NumBuckets - 1; ++I)
        H[I] += Weights[I + 1];
    }

    // The counter, through the selects of the bucket.
    Value *Count = SI->getCondition();
    if (auto *Sel = dyn_cast<SelectInst>(Count))
      if (auto *Cmp = dyn_cast<ICmpInst>(Sel->getCondition()))
        Count = Cmp->getOperand(0);
    if (auto *Add = dyn_cast<BinaryOperator>(Count))
      Count = Add->getOperand(0);
    if (auto *TC = dyn_cast<PHINode>(Count))
      Counters.push_back(TC);

    // Past the ladder, straight on.
    BasicBlock *Join = SI->getDefaultDest()->getSingleSuccessor();
    for (BasicBlock *Succ : successors(Ladder))
      Dead.push_back(Succ);
    Value *Cond = SI->getCondition();
    UncondBrInst::Create(Join, SI->getIterator());
    SI->eraseFromParent();
    RecursivelyDeleteTriviallyDeadInstructions(Cond);
  }
  llvm::sort(Dead);
  Dead.erase(llvm::unique(Dead), Dead.end());
  DeleteDeadBlocks(Dead);
  for (PHINode *TC : Counters)
    RecursivelyDeleteDeadPHINode(TC);

  for (auto &[L, H] : Histograms) {
    if (llvm::all_of(H, [](uint64_t C) { return C == 0; }))
      continue;
    SmallVector<Metadata *, NumBuckets + 1> Ops;
    Ops.push_back(MDString::get(Ctx, MetadataName));
    for (uint64_t C : H)
      Ops.push_back(ConstantAsMetadata::get(
          ConstantInt::get(Type::getInt64Ty(Ctx), C)));
    MDNode *Histogram = MDNode::get(Ctx, Ops);
    L->setLoopID(makePostTransformationMetadata(
        Ctx, L->getLoopID(), {MetadataName}, {Histogram}));
    LLVM_DEBUG(dbgs() << "Trip count histogram for loop "
                      << L->getHeader()->getName() << " in " << F.getName()
                      << "\n");
  }
  return PreservedAnalyses::none();
}
