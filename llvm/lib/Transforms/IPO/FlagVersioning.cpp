//===- FlagVersioning.cpp - A version of a function for unset flags -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// See the header for what this does.  How:
//
// A flag is a global variable of an integer type with local linkage whose
// address is not taken: it is only loaded and stored, by name.  So every
// store to it in the program is known.  A function is given a version only
// for the flags that it tests and does nothing else with, and of those only
// the ones whose being unset removes a call.
//
// For a function with at least two loops that loads flags, a copy is made
// in which each load of a flag gives the flag's initial value, and what
// follows from that is folded: the tests, and the blocks they no longer
// lead to.  The copy is correct as long as the flags keep those values
// while it runs.  That is checked on what is left of it: it must not store
// a flag, and whatever it still calls must not either, directly or through
// its own calls.  A flag that fails the check is dropped and the copy is
// made again without it.
//
// The function then begins by loading the flags, and calls the copy if all
// of them have their initial values.
//
//===----------------------------------------------------------------------===//

#include "llvm/Transforms/IPO/FlagVersioning.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/Analysis/ConstantFolding.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/Local.h"
#include <functional>

using namespace llvm;

#define DEBUG_TYPE "flag-versioning"

STATISTIC(NumVersioned, "Number of functions given a version for unset flags");
STATISTIC(NumFlags, "Number of flags that versions were made for");

static cl::opt<unsigned> SmallVersion(
    "flag-versioning-small", cl::init(24), cl::Hidden,
    cl::desc("The most instructions in a version for unset flags that is "
             "inlined into the versions that call it"));

static cl::opt<unsigned> MinLoops(
    "flag-versioning-min-loops", cl::init(2), cl::Hidden,
    cl::desc("The least number of loops in a function for which a version "
             "for unset flags is made"));

namespace {

using FlagSet = SmallPtrSet<GlobalVariable *, 8>;

/// What a function may do to the flags.
struct Effects {
  FlagSet Stores;
  /// It makes a call that may come back into the program anywhere that the
  /// outside can: it may store what those functions store.
  bool Outside = false;
};

class FlagVersioning {
public:
  FlagVersioning(Module &M, FunctionAnalysisManager &FAM) : M(M), FAM(FAM) {}
  bool run();

private:
  void findFlags();
  void findEffects();
  bool safeCall(const CallBase &CB, const FlagSet &Assumed, FlagSet &Bad);
  Function *makeVersion(Function &F, const FlagSet &Assumed, FlagSet &Bad);
  FlagSet storesOf(Function &F);
  bool version(Function &F);

  Module &M;
  FunctionAnalysisManager &FAM;
  FlagSet Flags;
  DenseMap<const Function *, Effects> EffectsOf;
  /// The flags that code outside the program may store, by calling one of
  /// its functions that is visible to it or whose address is taken.
  FlagSet OutsideStores;
  /// The versions made so far, and the flags each is for.
  DenseMap<const Function *, std::pair<Function *, FlagSet>> Versions;
};

void FlagVersioning::findFlags() {
  for (GlobalVariable &GV : M.globals()) {
    if (!GV.hasLocalLinkage() || !GV.hasInitializer() || GV.isConstant() ||
        !GV.getValueType()->isIntegerTy() ||
        !isa<ConstantInt>(GV.getInitializer()) || GV.isThreadLocal())
      continue;
    bool Simple = true;
    for (const User *U : GV.users()) {
      if (auto *LI = dyn_cast<LoadInst>(U)) {
        Simple &= !LI->isVolatile() && LI->getType() == GV.getValueType();
      } else if (auto *SI = dyn_cast<StoreInst>(U)) {
        Simple &= !SI->isVolatile() && SI->getPointerOperand() == &GV &&
                  SI->getValueOperand() != &GV;
      } else {
        Simple = false;
      }
      if (!Simple)
        break;
    }
    if (Simple)
      Flags.insert(&GV);
  }
}

/// A call to something outside the program that cannot come back into it,
/// and so cannot store a flag: flags have local linkage and their addresses
/// are not taken.
static bool cannotReenter(const CallBase &CB, const TargetLibraryInfo &TLI) {
  // What it does no longer matters to the caller.
  if (CB.doesNotReturn())
    return true;
  const Function *Callee = CB.getCalledFunction();
  if (!Callee)
    return false;
  if (Callee->isIntrinsic())
    return true;
  // A function that is given a function may call it.
  for (const Use &Arg : CB.args())
    if (isa<Function>(Arg->stripPointerCasts()))
      return false;
  if (Callee->hasFnAttribute(Attribute::NoCallback))
    return true;
  LibFunc LF;
  return TLI.getLibFunc(*Callee, LF);
}

/// Is the address of \p F given to something that may call it while the
/// program runs on?  A function that is only registered to be called when
/// the program exits is not: the call that exits does not return.
static bool addressGoesOutside(const Function &F) {
  for (const Use &U : F.uses()) {
    const auto *CB = dyn_cast<CallBase>(U.getUser());
    if (!CB)
      return true;
    if (CB->isCallee(&U))
      continue;
    const Function *Callee = CB->getCalledFunction();
    if (!Callee || !Callee->isDeclaration() ||
        (Callee->getName() != "atexit" && Callee->getName() != "at_quick_exit"))
      return true;
  }
  return false;
}

void FlagVersioning::findEffects() {
  // What each function does itself.
  DenseMap<const Function *, SmallPtrSet<const Function *, 8>> Callees;
  for (Function &F : M) {
    if (F.isDeclaration())
      continue;
    Effects &E = EffectsOf[&F];
    const TargetLibraryInfo &TLI = FAM.getResult<TargetLibraryAnalysis>(F);
    for (Instruction &I : instructions(F)) {
      if (auto *SI = dyn_cast<StoreInst>(&I)) {
        if (auto *GV = dyn_cast<GlobalVariable>(SI->getPointerOperand()))
          if (Flags.count(GV))
            E.Stores.insert(GV);
      } else if (auto *CB = dyn_cast<CallBase>(&I)) {
        const Function *Callee = CB->getCalledFunction();
        if (Callee && !Callee->isDeclaration())
          Callees[&F].insert(Callee);
        else if (!cannotReenter(*CB, TLI))
          E.Outside = true;
      }
    }
  }
  // And through what it calls, and what the outside can call.
  bool Changed = true;
  while (Changed) {
    Changed = false;
    for (auto &[F, Called] : Callees) {
      Effects &E = EffectsOf[F];
      for (const Function *Callee : Called) {
        const Effects &CE = EffectsOf[Callee];
        if (CE.Outside && !E.Outside) {
          E.Outside = true;
          Changed = true;
        }
        for (GlobalVariable *GV : CE.Stores)
          Changed |= E.Stores.insert(GV).second;
      }
    }
    for (Function &F : M) {
      if (F.isDeclaration() || (F.hasLocalLinkage() && !addressGoesOutside(F)))
        continue;
      // What is outside a hosted program does not call its main.
      if (F.getName() == "main" && !addressGoesOutside(F))
        continue;
      for (GlobalVariable *GV : EffectsOf[&F].Stores)
        Changed |= OutsideStores.insert(GV).second;
    }
    for (auto &[F, E] : EffectsOf)
      if (E.Outside)
        for (GlobalVariable *GV : OutsideStores)
          Changed |= E.Stores.insert(GV).second;
  }
}

/// Can the call \p CB be made while the flags in \p Assumed are assumed to
/// keep their values?  The flags that it may store are added to \p Bad.
/// False if it may store any of them.
bool FlagVersioning::safeCall(const CallBase &CB, const FlagSet &Assumed,
                              FlagSet &Bad) {
  const Function *Callee = CB.getCalledFunction();
  const FlagSet *Stores;
  if (!Callee || Callee->isDeclaration()) {
    if (cannotReenter(CB, FAM.getResult<TargetLibraryAnalysis>(
                              const_cast<Function &>(*CB.getFunction()))))
      return true;
    Stores = &OutsideStores;
  } else {
    auto It = EffectsOf.find(Callee);
    if (It == EffectsOf.end())
      return false;
    Stores = &It->second.Stores;
  }
  for (GlobalVariable *GV : *Stores)
    if (Assumed.count(GV))
      Bad.insert(GV);
  return true;
}

/// Folds what has become constant in \p F, and removes the blocks that are
/// no longer reached.
static void fold(Function &F) {
  const DataLayout &DL = F.getDataLayout();
  bool Changed = true;
  while (Changed) {
    Changed = false;
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      if (I.isTerminator() || I.use_empty())
        continue;
      if (Constant *C = ConstantFoldInstruction(&I, DL)) {
        I.replaceAllUsesWith(C);
        if (isInstructionTriviallyDead(&I))
          I.eraseFromParent();
        Changed = true;
      }
    }
    for (BasicBlock &BB : F)
      Changed |= ConstantFoldTerminator(&BB, /*DeleteDeadConditions=*/true);
    Changed |= removeUnreachableBlocks(F);
  }
}

/// If \p F does nothing but return a constant, or nothing at all, the
/// constant, or poison for a function that returns nothing.
static Constant *returnsOnlyConstant(const Function &F) {
  if (F.size() != 1)
    return nullptr;
  for (const Instruction &I : F.getEntryBlock()) {
    if (auto *RI = dyn_cast<ReturnInst>(&I)) {
      if (!RI->getReturnValue())
        return PoisonValue::get(Type::getInt1Ty(F.getContext()));
      return dyn_cast<Constant>(RI->getReturnValue());
    }
    if (I.isDebugOrPseudoInst() || I.isLifetimeStartOrEnd() ||
        wouldInstructionBeTriviallyDead(&I))
      continue;
    return nullptr;
  }
  return nullptr;
}

/// Makes the version of \p F in which the flags in \p Assumed have their
/// initial values.  Returns null if it is not correct, with the flags that
/// are to blame in \p Bad; if there are none, no version can be made.
Function *FlagVersioning::makeVersion(Function &F, const FlagSet &Assumed,
                                      FlagSet &Bad) {
  ValueToValueMapTy VMap;
  Function *Fast = CloneFunction(&F, VMap);
  Fast->setLinkage(GlobalValue::InternalLinkage);
  Fast->setComdat(nullptr);
  Fast->setName(F.getName() + ".unset");

  // The flags are what they were initialized with.
  for (Instruction &I : make_early_inc_range(instructions(*Fast)))
    if (auto *LI = dyn_cast<LoadInst>(&I))
      if (auto *GV = dyn_cast<GlobalVariable>(LI->getPointerOperand()))
        if (Assumed.count(GV)) {
          LI->replaceAllUsesWith(GV->getInitializer());
          LI->eraseFromParent();
        }

  fold(*Fast);

  // Where a function that is called has a version for flags that are unset
  // here, that is the one to call.  A small one is inlined, since what it
  // returns may decide a branch here: a routine that does nothing unless a
  // flag is set has become a constant.
  SmallVector<CallBase *, 8> Small;
  for (Instruction &I : instructions(*Fast))
    if (auto *CB = dyn_cast<CallBase>(&I))
      if (const Function *Callee = CB->getCalledFunction()) {
        auto It = Versions.find(Callee);
        if (It != Versions.end() &&
            all_of(It->second.second,
                   [&](GlobalVariable *GV) { return Assumed.count(GV); })) {
          CB->setCalledFunction(It->second.first);
          if (It->second.first->getInstructionCount() <= SmallVersion)
            Small.push_back(CB);
        }
      }
  for (CallBase *CB : Small) {
    // A version that only returns a constant is that constant; it may take
    // a variable number of arguments, which cannot be inlined.
    if (Constant *C = returnsOnlyConstant(*CB->getCalledFunction())) {
      if (!CB->getType()->isVoidTy())
        CB->replaceAllUsesWith(C);
      CB->eraseFromParent();
      continue;
    }
    InlineFunctionInfo IFI;
    InlineFunction(*CB, IFI);
  }
  if (!Small.empty())
    fold(*Fast);

  // Nothing that is left may change a flag.
  bool Unknown = false;
  for (Instruction &I : instructions(*Fast)) {
    if (auto *SI = dyn_cast<StoreInst>(&I)) {
      if (auto *GV = dyn_cast<GlobalVariable>(SI->getPointerOperand()))
        if (Assumed.count(GV))
          Bad.insert(GV);
    } else if (auto *CB = dyn_cast<CallBase>(&I)) {
      unsigned Before = Bad.size();
      bool Safe = safeCall(*CB, Assumed, Bad);
      if (Bad.size() != Before)
        LLVM_DEBUG(dbgs() << "flag-versioning: " << F.getName()
                          << ": may set a flag: " << I << "\n");
      if (!Safe) {
        LLVM_DEBUG(dbgs() << "flag-versioning: " << F.getName()
                          << ": a call that cannot be followed: " << I << "\n");
        Unknown = true;
        break;
      }
    }
  }
  if (Unknown || !Bad.empty()) {
    if (Unknown)
      Bad.clear();
    Fast->eraseFromParent();
    return nullptr;
  }
  return Fast;
}

/// Is \p V only tested: compared, or branched or selected on?  A counter
/// is loaded too, but it is not a flag.
static bool onlyTested(const Value *V, unsigned Depth = 0) {
  if (Depth > 4)
    return false;
  for (const User *U : V->users()) {
    if (isa<ICmpInst>(U) || isa<BranchInst>(U) || isa<SwitchInst>(U))
      continue;
    if (auto *Sel = dyn_cast<SelectInst>(U)) {
      if (Sel->getCondition() == V)
        continue;
      return false;
    }
    // Carried to a test: through a conversion, or as one of the values
    // that meet where paths join.
    if (isa<ZExtInst>(U) || isa<TruncInst>(U) || isa<FreezeInst>(U) ||
        isa<PHINode>(U) || isa<SelectInst>(U) ||
        (isa<BinaryOperator>(U) && U->getType()->isIntegerTy(1))) {
      if (onlyTested(U, Depth + 1))
        continue;
    }
    return false;
  }
  return true;
}

/// The flags that \p F may store, by itself or through what it calls.
FlagSet FlagVersioning::storesOf(Function &F) {
  FlagSet Stores;
  for (Instruction &I : instructions(F)) {
    if (auto *SI = dyn_cast<StoreInst>(&I)) {
      if (auto *GV = dyn_cast<GlobalVariable>(SI->getPointerOperand()))
        if (Flags.count(GV))
          Stores.insert(GV);
    } else if (auto *CB = dyn_cast<CallBase>(&I)) {
      safeCall(*CB, Flags, Stores);
    }
  }
  return Stores;
}

static unsigned countCalls(const Function &F) {
  unsigned N = 0;
  for (const Instruction &I : instructions(F))
    if (auto *CB = dyn_cast<CallBase>(&I))
      N += !isa<IntrinsicInst>(CB);
  return N;
}

bool FlagVersioning::version(Function &F) {
  if (F.isDeclaration() || F.hasFnAttribute(Attribute::Naked) ||
      F.hasFnAttribute(Attribute::OptimizeNone) || F.hasPersonalityFn() ||
      F.getName().ends_with(".unset"))
    return false;

  // The flags that it loads and does not itself store.
  // The flags that it tests.  One that is tested somewhere may also be
  // saved and put back somewhere else; one that is never just tested is a
  // counter or a limit.
  FlagSet Assumed, NotTested;
  for (Instruction &I : instructions(F))
    if (auto *LI = dyn_cast<LoadInst>(&I))
      if (auto *GV = dyn_cast<GlobalVariable>(LI->getPointerOperand()))
        if (Flags.count(GV)) {
          NotTested.insert(GV);
          if (onlyTested(LI))
            Assumed.insert(GV);
        }
  for (GlobalVariable *GV : Assumed)
    NotTested.erase(GV);
  // And the flags that the versions of what it calls are for: a routine
  // that was not inlined tests its flags itself.
  for (Instruction &I : instructions(F))
    if (auto *CB = dyn_cast<CallBase>(&I))
      if (const Function *Callee = CB->getCalledFunction()) {
        auto It = Versions.find(Callee);
        if (It != Versions.end())
          for (GlobalVariable *GV : It->second.second)
            if (!NotTested.count(GV))
              Assumed.insert(GV);
      }
  if (Assumed.empty())
    return false;

  // It is for loops that the tests keep apart.  A function without them
  // gets a version only for the versions of its callers to call.
  LoopInfo &LI = FAM.getResult<LoopAnalysis>(F);
  bool Enter = LI.getLoopsInPreorder().size() >= MinLoops && !F.isVarArg();

  Function *Fast = nullptr;
  while (!Assumed.empty()) {
    FlagSet Bad;
    Fast = makeVersion(F, Assumed, Bad);
    if (Fast || Bad.empty())
      break;
    LLVM_DEBUG({
      dbgs() << "flag-versioning: " << F.getName() << ": may set";
      for (GlobalVariable *GV : Bad)
        dbgs() << " " << GV->getName();
      dbgs() << "\n";
    });
    for (GlobalVariable *GV : Bad)
      Assumed.erase(GV);
  }
  if (!Fast) {
    LLVM_DEBUG(dbgs() << "flag-versioning: " << F.getName()
                      << ": no version: what is left may set the flags\n");
    return false;
  }

  // It has to be rid of something that stood between the loops.
  unsigned Calls = countCalls(*Fast);
  if (Calls >= countCalls(F)) {
    LLVM_DEBUG(dbgs() << "flag-versioning: " << F.getName()
                      << ": no version: it would not have fewer calls\n");
    Fast->eraseFromParent();
    return false;
  }

  // Only for the flags that matter: a version that asks for less can be
  // called from more places.
  if (Assumed.size() > 1) {
    SmallVector<GlobalVariable *, 8> Ordered;
    for (GlobalVariable &GV : M.globals())
      if (Assumed.count(&GV))
        Ordered.push_back(&GV);
    for (GlobalVariable *GV : Ordered) {
      FlagSet Fewer = Assumed, Bad;
      Fewer.erase(GV);
      if (Fewer.empty())
        break;
      Function *Other = makeVersion(F, Fewer, Bad);
      if (!Other)
        continue;
      // No worse: no more calls, and nothing more that it may set.
      if (countCalls(*Other) == Calls &&
          storesOf(*Other).size() <= storesOf(*Fast).size()) {
        Fast->eraseFromParent();
        Fast = Other;
        Assumed = Fewer;
      } else {
        Other->eraseFromParent();
      }
    }
  }

  LLVM_DEBUG({
    dbgs() << "flag-versioning: " << F.getName() << ": a version for";
    for (GlobalVariable *GV : Assumed)
      dbgs() << " " << GV->getName();
    dbgs() << " unset: " << countCalls(F) << " calls, " << countCalls(*Fast)
           << " left\n";
  });

  // What the version itself may do to the other flags.
  EffectsOf[Fast].Stores = storesOf(*Fast);
  Versions[&F] = {Fast, Assumed};
  if (!Enter)
    return true;

  // Enter the version if the flags are unset.
  BasicBlock *Entry = &F.getEntryBlock();
  BasicBlock *Check =
      BasicBlock::Create(F.getContext(), "flags.check", &F, Entry);
  // Allocas of a fixed size stay in the first block.
  for (Instruction &I : make_early_inc_range(*Entry))
    if (auto *AI = dyn_cast<AllocaInst>(&I))
      if (AI->isStaticAlloca() || isa<ConstantInt>(AI->getArraySize()))
        AI->moveBefore(*Check, Check->end());
  BasicBlock *CallBB =
      BasicBlock::Create(F.getContext(), "flags.unset", &F, Entry);

  IRBuilder<> B(Check);
  Value *Cond = nullptr;
  // In an order that does not depend on addresses.
  SmallVector<GlobalVariable *, 8> Ordered;
  for (GlobalVariable &GV : M.globals())
    if (Assumed.count(&GV))
      Ordered.push_back(&GV);
  for (GlobalVariable *GV : Ordered) {
    Value *V = B.CreateLoad(GV->getValueType(), GV);
    Value *Eq = B.CreateICmpEQ(V, GV->getInitializer());
    Cond = Cond ? B.CreateAnd(Cond, Eq) : Eq;
  }
  B.CreateCondBr(Cond, CallBB, Entry);

  B.SetInsertPoint(CallBB);
  SmallVector<Value *, 8> Args;
  for (Argument &A : F.args())
    Args.push_back(&A);
  CallInst *Call = B.CreateCall(Fast, Args);
  Call->setCallingConv(Fast->getCallingConv());
  Call->setTailCall();
  if (F.getReturnType()->isVoidTy())
    B.CreateRetVoid();
  else
    B.CreateRet(Call);

  ++NumVersioned;
  NumFlags += Assumed.size();
  return true;
}

bool FlagVersioning::run() {
  findFlags();
  if (Flags.empty())
    return false;
  findEffects();
  // What a function calls first, so that its version can call theirs.
  bool Changed = false;
  SmallVector<Function *, 32> Order;
  SmallPtrSet<Function *, 32> Visited;
  std::function<void(Function *)> Visit = [&](Function *F) {
    if (F->isDeclaration() || !Visited.insert(F).second)
      return;
    for (Instruction &I : instructions(*F))
      if (auto *CB = dyn_cast<CallBase>(&I))
        if (Function *Callee = CB->getCalledFunction())
          Visit(Callee);
    Order.push_back(F);
  };
  for (Function &F : M)
    Visit(&F);
  for (Function *F : Order)
    Changed |= version(*F);
  // The versions that nothing came to call.
  for (auto &[F, V] : Versions)
    if (V.first->use_empty())
      V.first->eraseFromParent();
  return Changed;
}

} // namespace

PreservedAnalyses FlagVersioningPass::run(Module &M,
                                          ModuleAnalysisManager &AM) {
  FunctionAnalysisManager &FAM =
      AM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();
  FlagVersioning FV(M, FAM);
  return FV.run() ? PreservedAnalyses::none() : PreservedAnalyses::all();
}
