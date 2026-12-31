//===- LoopSplit.cpp - Splitting loops on tests that stop changing ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// See the header for what the pass does. How it finds the test, and how it
// splits.
//
// The test. A condition in an innermost loop, of a conditional branch or of
// selects (which is what an "if" with a small body has become by the time
// this pass runs), that is computed, without reading memory, from invariant
// values and from phi nodes of the header. For one of its two values, every
// one of those phi nodes must get back, at the end of an iteration in which
// the condition has that value, the value it had: its next value, with the
// condition replaced by that value and simplified, is the phi node itself.
// At the join of a conditional, what comes in from blocks that are reached
// only the other way does not count. Then an iteration in which the
// condition has that value leaves the condition as it was, and so does
// every iteration after it.
//
// The split. If the condition is one of selects, the block is cut after it
// and gets a branch on it. The blocks of the loop are copied. In the copy
// the condition is the one value, and the branch goes the one way
// unconditionally. In the loop, the edge that goes that way is made to
// enter the copy at the corresponding block, so the iteration is finished
// there; behind the other edge the condition is the other value. The copy is entered in no other way. A value that the
// loop has computed in this iteration before the branch is, in the copy, the
// loop's value when the copy is entered and the copy's own after that; the
// phi nodes for this are placed by the SSA updater.
//
//===----------------------------------------------------------------------===//

#include "llvm/Transforms/Scalar/LoopSplit.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/InstructionSimplify.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/OptimizationRemarkEmitter.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/LoopSimplify.h"
#include "llvm/Transforms/Utils/LoopUtils.h"
#include "llvm/Transforms/Utils/SSAUpdater.h"
#include "llvm/Transforms/Utils/ValueMapper.h"

using namespace llvm;

#define DEBUG_TYPE "loop-split"

STATISTIC(NumSplit, "Number of loops split on a test that stops changing");

static cl::opt<unsigned> MaxSize(
    "loop-split-max-size", cl::Hidden, cl::init(80),
    cl::desc("The most instructions in a loop for it to be split"));

static cl::opt<unsigned> MaxSplits(
    "loop-split-max-splits", cl::Hidden, cl::init(2),
    cl::desc("How many times a loop, and the loops made of it, are split"));

static const char *SplitCountAttribute = "llvm.loop.split.count";

namespace {

/// A condition to split a loop on.
struct Candidate {
  Instruction *Cond = nullptr;
  /// The branch on it, or null if it is the condition of selects only.
  CondBrInst *Branch = nullptr;
  /// The successor that, once taken, is taken in every later iteration: 0 if
  /// the condition stays true, 1 if it stays false.
  unsigned Stays = 0;
};

class Splitter {
public:
  /// \p LI, \p AC and \p ORE are needed to split, not to look.
  Splitter(Function &F, DominatorTree &DT, LoopInfo *LI, AssumptionCache *AC,
           OptimizationRemarkEmitter *ORE, bool OnlyMarked = false)
      : F(F), DT(DT), LI(LI), AC(AC), ORE(ORE), OnlyMarked(OnlyMarked) {}
  /// Whether \p L may be split at all, by what it says itself.
  static bool wanted(const Loop &L, bool OnlyMarked) {
    if (getBooleanLoopAttribute(&L, "llvm.loop.split.disable"))
      return false;
    return !OnlyMarked || getBooleanLoopAttribute(&L, "llvm.loop.split.enable");
  }
  bool run();
  bool find(Loop &L, Candidate &C);
  static bool takes(const Loop &L);

private:
  bool dependsOnHeaderPhis(Value *Cond, const Loop &L,
                           SmallPtrSetImpl<PHINode *> &Phis);
  Value *valueUnder(Value *V, const Loop &L, const Candidate &C,
                    DenseMap<Value *, Value *> &Known, unsigned Depth);
  BasicBlock *split(Loop &L, const Candidate &C);

  Function &F;
  DominatorTree &DT;
  LoopInfo *LI;
  AssumptionCache *AC;
  OptimizationRemarkEmitter *ORE;
  bool OnlyMarked;
};

/// Whether \p L is small enough, and can be copied.
bool Splitter::takes(const Loop &L) {
  unsigned Size = 0;
  for (BasicBlock *BB : L.blocks()) {
    Size += BB->size();
    if (isa<IndirectBrInst>(BB->getTerminator()) || BB->isEHPad())
      return false;
    for (Instruction &I : *BB)
      if (auto *CB = dyn_cast<CallBase>(&I))
        if (CB->cannotDuplicate() || CB->isConvergent())
          return false;
  }
  return Size <= MaxSize;
}

/// Collects the phi nodes of the header of \p L that \p Cond is computed
/// from. False if it is computed from anything but those and invariant
/// values, or if computing it reads memory.
bool Splitter::dependsOnHeaderPhis(Value *Cond, const Loop &L,
                                   SmallPtrSetImpl<PHINode *> &Phis) {
  SmallVector<Value *, 8> Worklist{Cond};
  SmallPtrSet<Value *, 8> Seen;
  while (!Worklist.empty()) {
    Value *V = Worklist.pop_back_val();
    if (!Seen.insert(V).second)
      continue;
    auto *I = dyn_cast<Instruction>(V);
    if (!I || !L.contains(I))
      continue;
    if (auto *Phi = dyn_cast<PHINode>(I)) {
      if (Phi->getParent() != L.getHeader())
        return false;
      Phis.insert(Phi);
      continue;
    }
    if (I->mayReadOrWriteMemory() || isa<CallBase>(I) || I->isTerminator() ||
        Seen.size() > 16)
      return false;
    append_range(Worklist, I->operands());
  }
  return !Phis.empty();
}

/// What \p V is in an iteration of \p L in which the condition of \p C has
/// the value that stays: a simpler value, \p V itself, or null if that is
/// not known.
Value *Splitter::valueUnder(Value *V, const Loop &L, const Candidate &C,
                            DenseMap<Value *, Value *> &Known,
                            unsigned Depth) {
  if (V == C.Cond)
    return ConstantInt::getBool(V->getType(), C.Stays == 0);
  auto *I = dyn_cast<Instruction>(V);
  if (!I || !L.contains(I))
    return V;
  auto It = Known.find(V);
  if (It != Known.end())
    return It->second;
  if (Depth > 12)
    return nullptr;
  // Until it is known, a value stands for itself: a cycle goes through a
  // phi node of the header, which does.
  Known[V] = V;
  Value *Result = V;
  if (auto *Phi = dyn_cast<PHINode>(I)) {
    if (Phi->getParent() != L.getHeader()) {
      // The join of a conditional. What comes in only when the branch went
      // the other way does not count.
      Result = nullptr;
      bool Same = true;
      for (unsigned N = 0; N < Phi->getNumIncomingValues() && Same; ++N) {
        BasicBlock *Pred = Phi->getIncomingBlock(N);
        if (C.Branch) {
          BasicBlock *B = C.Branch->getParent();
          BasicBlockEdge Other(B, C.Branch->getSuccessor(1 - C.Stays));
          if ((Pred == B && Phi->getParent() == Other.getEnd()) ||
              DT.dominates(Other, Pred))
            continue;
        }
        Value *In = valueUnder(Phi->getIncomingValue(N), L, C, Known, Depth + 1);
        if (!In || (Result && In != Result))
          Same = false;
        Result = In;
      }
      if (!Same)
        Result = nullptr;
    }
  } else if (I->mayReadOrWriteMemory() || isa<CallBase>(I) ||
             I->isTerminator()) {
    Result = V;
  } else {
    SmallVector<Value *, 4> Ops;
    bool Changed = false, Unknown = false;
    for (Value *Op : I->operands()) {
      Value *New = valueUnder(Op, L, C, Known, Depth + 1);
      Unknown |= !New;
      Changed |= New != Op;
      Ops.push_back(New);
    }
    if (Unknown)
      Result = nullptr;
    else if (Changed)
      Result = simplifyInstructionWithOperands(
          I, Ops, SimplifyQuery(F.getDataLayout()));
  }
  Known[V] = Result;
  return Result;
}

bool Splitter::find(Loop &L, Candidate &C) {
  BasicBlock *Header = L.getHeader();
  BasicBlock *Latch = L.getLoopLatch();
  for (BasicBlock *BB : L.blocks())
    for (Instruction &I : *BB) {
      if (!I.getType()->isIntegerTy(1) || isa<PHINode>(I) ||
          I.mayReadOrWriteMemory() || isa<CallBase>(I))
        continue;
      // A use as the condition of a branch whose two ways stay in the loop,
      // and neither is the back edge; or as the condition of selects.
      CondBrInst *Branch = nullptr;
      bool Selects = false;
      for (User *U : I.users()) {
        auto *UI = dyn_cast<Instruction>(U);
        if (!UI || !L.contains(UI))
          continue;
        if (auto *Br = dyn_cast<CondBrInst>(UI)) {
          if (Br->getCondition() == &I &&
              Br->getSuccessor(0) != Br->getSuccessor(1) &&
              L.contains(Br->getSuccessor(0)) &&
              L.contains(Br->getSuccessor(1)) &&
              Br->getSuccessor(0) != Header && Br->getSuccessor(1) != Header)
            Branch = Br;
        } else if (auto *Sel = dyn_cast<SelectInst>(UI)) {
          Selects |= Sel->getCondition() == &I;
        }
      }
      if (!Branch && !Selects)
        continue;
      SmallPtrSet<PHINode *, 4> Phis;
      if (!dependsOnHeaderPhis(&I, L, Phis))
        continue;
      for (unsigned Stays : {1u, 0u}) {
        Candidate Try;
        Try.Cond = &I;
        Try.Branch = Branch;
        Try.Stays = Stays;
        // The other way of a branch has to do something: there is a block
        // that is reached only that way.
        if (Branch && !Branch->getSuccessor(1 - Stays)->getSinglePredecessor())
          continue;
        DenseMap<Value *, Value *> Known;
        if (all_of(Phis, [&](PHINode *Phi) {
              return valueUnder(Phi->getIncomingValueForBlock(Latch), L, Try,
                                Known, 0) == Phi;
            })) {
          C = Try;
          return true;
        }
      }
    }
  return false;
}

/// Splits \p L on \p C. Returns the copy of the latch.
BasicBlock *Splitter::split(Loop &L, const Candidate &C) {
  BasicBlock *Header = L.getHeader();
  BasicBlock *Preheader = L.getLoopPreheader();

  LLVM_DEBUG(dbgs() << "loop-split: splitting the loop at "
                    << Header->getName() << " in " << F.getName() << " on "
                    << *C.Cond << ", which stays "
                    << (C.Stays == 0 ? "true" : "false") << "\n");
  ORE->emit([&]() {
    return OptimizationRemark(DEBUG_TYPE, "Split", C.Cond)
           << "loop split on a test that stays "
           << (C.Stays == 0 ? "true" : "false") << " once it is";
  });

  // The block that the loop is left from, and where the two ways lead. For
  // a condition of selects the block is cut after the condition; the two
  // ways are then the same block.
  BasicBlock *B, *Stay, *Other;
  if (C.Branch) {
    B = C.Branch->getParent();
    Stay = C.Branch->getSuccessor(C.Stays);
    Other = C.Branch->getSuccessor(1 - C.Stays);
  } else {
    B = C.Cond->getParent();
    Stay = Other = SplitBlock(B, std::next(C.Cond->getIterator()), &DT, LI);
  }

  // The values of this iteration that are there when the loop is left.
  SmallVector<Instruction *, 32> Before;
  for (BasicBlock *BB : L.blocks())
    if (DT.dominates(BB, B))
      for (Instruction &I : *BB)
        if (!I.getType()->isVoidTy() && !I.getType()->isTokenTy())
          Before.push_back(&I);

  // The uses of the condition where the loop goes on: it has the other
  // value there.
  SmallVector<Use *, 8> UsesBehind;
  for (Use &U : C.Cond->uses()) {
    auto *User = dyn_cast<Instruction>(U.getUser());
    if (!User || !L.contains(User) || User == C.Branch)
      continue;
    BasicBlock *At = User->getParent();
    if (auto *Phi = dyn_cast<PHINode>(User))
      At = Phi->getIncomingBlock(U);
    if (C.Branch ? DT.dominates(BasicBlockEdge(B, Other), At)
                 : DT.dominates(Other, At))
      UsesBehind.push_back(&U);
  }

  // Copy the blocks.
  ValueToValueMapTy VMap;
  SmallVector<BasicBlock *, 16> Copies;
  BasicBlock *InsertBefore = L.getBlocksVector().back()->getNextNode();
  for (BasicBlock *BB : L.blocks()) {
    BasicBlock *Copy = CloneBasicBlock(BB, VMap, ".split", &F);
    Copy->moveBefore(InsertBefore ? InsertBefore->getIterator() : F.end());
    VMap[BB] = Copy;
    Copies.push_back(Copy);
  }
  remapInstructionsInBlocks(Copies, VMap);
  for (BasicBlock *Copy : Copies)
    for (Instruction &I : *Copy)
      if (auto *Assume = dyn_cast<AssumeInst>(&I))
        AC->registerAssumption(Assume);

  auto *HeaderCopy = cast<BasicBlock>(VMap[Header]);
  auto *BCopy = cast<BasicBlock>(VMap[B]);
  auto *StayCopy = cast<BasicBlock>(VMap[Stay]);

  // The copy is not entered from the preheader.
  for (PHINode &Phi : HeaderCopy->phis())
    Phi.removeIncomingValue(Preheader, /*DeletePHIIfEmpty=*/false);

  // The exits of the copy are the exits of the loop.
  SmallVector<BasicBlock *, 4> Exits;
  L.getUniqueExitBlocks(Exits);
  for (BasicBlock *Exit : Exits)
    for (PHINode &Phi : Exit->phis())
      for (unsigned I = 0, E = Phi.getNumIncomingValues(); I < E; ++I) {
        BasicBlock *From = Phi.getIncomingBlock(I);
        if (!L.contains(From))
          continue;
        Value *V = Phi.getIncomingValue(I);
        if (Value *Mapped = VMap.lookup(V))
          V = Mapped;
        Phi.addIncoming(V, cast<BasicBlock>(VMap[From]));
      }

  // In the copy the condition has the value that stays, and a branch on it
  // goes the one way.
  Constant *Stayed = ConstantInt::getBool(C.Cond->getType(), C.Stays == 0);
  Constant *NotStayed = ConstantInt::getBool(C.Cond->getType(), C.Stays != 0);
  if (C.Branch) {
    cast<BasicBlock>(VMap[Other])->removePredecessor(BCopy);
    Instruction *OldBranch = BCopy->getTerminator();
    UncondBrInst::Create(StayCopy, OldBranch->getIterator());
    OldBranch->eraseFromParent();
  }
  cast<Instruction>(VMap[C.Cond])->replaceAllUsesWith(Stayed);

  // In the loop that way leads into the copy, with the values that the loop
  // has on that edge.
  if (C.Branch) {
    auto CopyPhi = StayCopy->phis().begin();
    for (PHINode &Phi : Stay->phis()) {
      CopyPhi->addIncoming(Phi.getIncomingValueForBlock(B), B);
      ++CopyPhi;
    }
    Stay->removePredecessor(B);
    C.Branch->setSuccessor(C.Stays, StayCopy);
  } else {
    Instruction *OldBranch = B->getTerminator();
    CondBrInst::Create(C.Cond, C.Stays == 0 ? StayCopy : Other,
                       C.Stays == 0 ? Other : StayCopy,
                       OldBranch->getIterator());
    OldBranch->eraseFromParent();
  }
  for (Use *U : UsesBehind)
    U->set(NotStayed);

  // A value from before the branch is, in the copy, the loop's when the
  // copy is entered and the copy's own from then on.
  for (Instruction *V : Before) {
    // The copy of the condition is gone: it is the value that stays.
    auto *Copy = dyn_cast<Instruction>(VMap[V]);
    if (!Copy)
      continue;
    SmallVector<Use *, 8> Uses;
    for (Use &U : Copy->uses()) {
      auto *User = cast<Instruction>(U.getUser());
      if (!isa<PHINode>(User) && User->getParent() == Copy->getParent())
        continue;
      Uses.push_back(&U);
    }
    if (Uses.empty())
      continue;
    SSAUpdater SSA;
    SSA.Initialize(V->getType(), V->getName());
    SSA.AddAvailableValue(B, V);
    SSA.AddAvailableValue(Copy->getParent(), Copy);
    for (Use *U : Uses)
      SSA.RewriteUse(*U);
  }

  ++NumSplit;
  return cast<BasicBlock>(VMap[L.getLoopLatch()]);
}

bool Splitter::run() {
  bool Changed = false;
  // After a split the loops are found again; each split adds to a count
  // that the loops carry, so this ends.
  for (bool Again = true; Again;) {
    Again = false;
    for (Loop *L : LI->getLoopsInPreorder()) {
      if (!L->isInnermost() || !wanted(*L, OnlyMarked))
        continue;
      unsigned Splits =
          getOptionalIntLoopAttribute(L, SplitCountAttribute).value_or(0);
      if (Splits >= MaxSplits)
        continue;
      // A copy made by an earlier split is entered from the middle of
      // another loop, and has no preheader until it is given one.
      if (!L->isLoopSimplifyForm() || !L->isLCSSAForm(DT)) {
        simplifyLoop(L, &DT, LI, nullptr, AC, nullptr, false);
        formLCSSARecursively(*L, DT, LI, nullptr);
        Changed = true;
        if (!L->isLoopSimplifyForm() || !L->isLCSSAForm(DT))
          continue;
      }
      if (!L->getLoopLatch() || !L->getLoopPreheader())
        continue;
      if (!takes(*L))
        continue;
      Candidate C;
      if (!find(*L, C))
        continue;

      BasicBlock *Latch = L->getLoopLatch();
      SmallVector<BasicBlock *, 16> Blocks(L->blocks());
      BasicBlock *LatchCopy = split(*L, C);
      removeUnreachableBlocks(F);
      // What the two values of the condition have made constant or dead, in
      // the loop and in its copy. Other passes would do this too, but then
      // they would have to run on every function for the sake of the few
      // that have such a loop.
      SimplifyQuery SQ(F.getDataLayout());
      for (BasicBlock &BB : F) {
        if (!BB.getName().contains(".split") && !is_contained(Blocks, &BB))
          continue;
        for (Instruction &I : make_early_inc_range(BB)) {
          if (Value *Simple = simplifyInstruction(&I, SQ))
            if (Simple != &I) {
              I.replaceAllUsesWith(Simple);
              if (isInstructionTriviallyDead(&I))
                I.eraseFromParent();
              continue;
            }
        }
        for (Instruction &I : make_early_inc_range(reverse(BB)))
          if (isInstructionTriviallyDead(&I))
            I.eraseFromParent();
      }
      DT.recalculate(F);
      LI->releaseMemory();
      LI->analyze(DT);
      // Both loops have been split once more. The copy of the latch is the
      // block after it that the splitting made.
      SmallPtrSet<Loop *, 2> Parts;
      for (BasicBlock *BB : {Latch, LatchCopy})
        if (Loop *Part = LI->getLoopFor(BB))
          Parts.insert(Part);
      for (Loop *Part : Parts)
        if (Part->getLoopLatch())
          addStringMetadataToLoop(Part, SplitCountAttribute, Splits + 1);
      Changed = Again = true;
      break;
    }
  }
  return Changed;
}

} // namespace

bool llvm::hasTestThatStopsChanging(Loop &L, DominatorTree &DT,
                                    bool &StaysTrue) {
  if (!L.isInnermost() || !L.getLoopLatch() || !Splitter::takes(L) ||
      !Splitter::wanted(L, false))
    return false;
  Candidate C;
  Function &F = *L.getHeader()->getParent();
  if (!Splitter(F, DT, nullptr, nullptr, nullptr).find(L, C))
    return false;
  StaysTrue = C.Stays == 0;
  return true;
}

void LoopSplitPass::printPipeline(
    raw_ostream &OS, function_ref<StringRef(StringRef)> MapClassName2PassName) {
  static_cast<PassInfoMixin<LoopSplitPass> *>(this)->printPipeline(
      OS, MapClassName2PassName);
  OS << '<' << (OnlyMarked ? "only-marked" : "") << '>';
}

PreservedAnalyses LoopSplitPass::run(Function &F, FunctionAnalysisManager &AM) {
  LoopInfo &LI = AM.getResult<LoopAnalysis>(F);
  if (LI.empty())
    return PreservedAnalyses::all();
  if (OnlyMarked &&
      none_of(LI.getLoopsInPreorder(),
              [](const Loop *L) { return Splitter::wanted(*L, true); }))
    return PreservedAnalyses::all();
  DominatorTree &DT = AM.getResult<DominatorTreeAnalysis>(F);
  AssumptionCache &AC = AM.getResult<AssumptionAnalysis>(F);
  OptimizationRemarkEmitter &ORE =
      AM.getResult<OptimizationRemarkEmitterAnalysis>(F);
  if (!Splitter(F, DT, &LI, &AC, &ORE, OnlyMarked).run())
    return PreservedAnalyses::all();
  PreservedAnalyses PA;
  PA.preserve<DominatorTreeAnalysis>();
  PA.preserve<LoopAnalysis>();
  return PA;
}
