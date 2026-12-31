//===- ArrayRemapping.cpp - Arrays of records as records of arrays --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// See the header for what this does.  How:
//
// 1. Tracking.  Starting from the calls of malloc with a constant size, the
//    set of pointer values that may point into such memory is closed over
//    their uses.  A use is one of: pointer arithmetic, a PHI or a select; a
//    load or a store of a value that is not a pointer, through the pointer
//    (an access); a store of the pointer into an internal global variable or
//    an alloca that is only loaded and stored, which then holds such
//    pointers and nothing else; an argument of an internal function, whose
//    parameter is then such a pointer at every call; a return from one; a
//    comparison with null or with another such pointer; free.  Anything
//    else ends the attempt.  Allocations that meet in a PHI or in such a
//    variable are remapped together and must have one size.
//
// 2. Addresses.  Scalar evolution gives each address as a base, which is a
//    tracked value that is not arithmetic (an argument, a loaded pointer,
//    an allocation, a PHI), and an offset in bytes, a constant plus terms
//    that vary.  The greatest number that divides all the terms that vary,
//    and every constant by which a pointer is moved that is not an access,
//    is the size of a record, CB.  The largest access is an element, ES.
//
// 3. Remapping.  A base is at a whole number of records from the start of
//    its allocation and stays what it is: it now stands for the same number
//    of elements from the start.  A pointer that is CB * C bytes from its
//    base becomes one that is ES * C from it.  An access at CB * C + B
//    bytes, with B below CB, is to element E = B / ES of record C, and goes
//    to ES * (E * F + C) + B % ES bytes from the base, for the F records of
//    the allocation.  Seen from the start of the allocation that is a
//    permutation of its elements, which is why margins before and after the
//    records need no thought.
//
// A load or a store of a vector of elements, which an earlier vectorizer
// may have made of neighbouring elements of one record, becomes a load or a
// store for each element.
//
//===----------------------------------------------------------------------===//

#include "llvm/Transforms/IPO/ArrayRemapping.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/Analysis/MemoryBuiltins.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionDivision.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/Debug.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/ScalarEvolutionExpander.h"
#include <numeric>

using namespace llvm;

#define DEBUG_TYPE "array-remapping"

STATISTIC(NumRemapped, "Number of groups of arrays that were remapped");
STATISTIC(NumAccesses, "Number of loads and stores that were remapped");

namespace {

/// Somewhere a tracked pointer is used.
struct Site {
  Instruction *User;
  unsigned Operand;
  /// A load or a store through the pointer, of Lanes values of ElementTy;
  /// otherwise the pointer itself goes somewhere.
  bool IsAccess;
  Type *ElementTy = nullptr;
  unsigned Lanes = 1;

  // From scalar evolution: the address is Base + Constant + Varying.
  Value *Base = nullptr;
  int64_t Constant = 0;
  const SCEV *Varying = nullptr;
};

/// One attempt: the allocations that have to be remapped together.
class Remapper {
public:
  Remapper(Module &M, FunctionAnalysisManager &FAM)
      : M(M), FAM(FAM), DL(M.getDataLayout()) {}

  /// Remaps the arrays that the allocation \p Seed belongs to.  Returns
  /// false, with nothing changed, if they cannot be.
  /// \p OnlyMarked: the arrays of the program are chosen with
  /// "#pragma loopopt remap", and only those are taken.
  bool run(CallInst *Seed, bool OnlyMarked);

  /// The allocations that this attempt looked at.
  ArrayRef<CallInst *> seeds() const { return Seeds; }

  /// Whether the arrays that \p Seed belongs to can be remapped, without
  /// changing anything; what was found is in \p V.
  bool analyze(CallInst *Seed, ArrayRemappingVerdict &V);

private:
  bool fail(const Twine &Why, const Value *V = nullptr) {
    Reason = Why.str();
    if (V) {
      raw_string_ostream OS(Reason);
      OS << ": ";
      if (auto *F = dyn_cast<Function>(V))
        OS << F->getName();
      else
        OS << *V;
    }
    LLVM_DEBUG({
      dbgs() << "array-remapping: no: " << Why;
      if (V)
        dbgs() << ": " << *V;
      dbgs() << "\n";
    });
    return false;
  }

  const TargetLibraryInfo &tli(Function &F) {
    return FAM.getResult<TargetLibraryAnalysis>(F);
  }
  static bool isNull(const Value *V) {
    return isa<ConstantPointerNull>(V) || isa<UndefValue>(V);
  }

  bool addSeed(CallInst *Call);
  void track(Value *V) {
    if (Tracked.insert(V).second)
      Worklist.push_back(V);
  }
  bool visitUses(Value *V);
  bool addSlot(Value *Slot);
  bool trackResults(Function *F);
  /// A value that has to be tracked for the others to be: true if it is, or
  /// becomes so as a further allocation.
  bool require(Value *V, bool &Changed);
  bool close();

  bool locate(Site &S);
  bool plan();
  Value *remapped(const Site &S, unsigned Lane, SCEVExpander &Exp,
                  Instruction *At);
  void rewrite();
  void dropPromises();

  Module &M;
  FunctionAnalysisManager &FAM;
  const DataLayout &DL;

  SmallVector<CallInst *, 2> Seeds;
  uint64_t AllocBytes = 0;
  SmallPtrSet<Value *, 32> Tracked;
  SmallVector<Value *, 64> Worklist;
  /// Internal globals and allocas that hold tracked pointers.
  SmallSetVector<Value *, 4> Slots;
  /// Functions that return tracked pointers.
  SmallSetVector<Function *, 4> Returning;
  /// Parameters that are tracked pointers.
  SmallSetVector<Argument *, 8> Parameters;
  /// Values whose other operands have to be tracked or null as well.
  SmallSetVector<Instruction *, 16> Joins;
  std::vector<Site> Sites;
  /// Bases whose operands were made sites of.
  SmallPtrSet<Value *, 8> ExpandedBases;

  uint64_t RecordBytes = 0, ElementBytes = 0, Records = 0;
  std::string Reason;
};

bool Remapper::addSeed(CallInst *Call) {
  if (is_contained(Seeds, Call))
    return true;
  Function *Callee = Call->getCalledFunction();
  LibFunc Func;
  if (!Callee || !tli(*Call->getFunction()).getLibFunc(*Callee, Func) ||
      Func != LibFunc_malloc)
    return fail("not an allocation that is understood", Call);
  auto *Size = dyn_cast<ConstantInt>(Call->getArgOperand(0));
  if (!Size)
    return fail("the size of the allocation is not a constant", Call);
  if (AllocBytes && AllocBytes != Size->getZExtValue())
    return fail("allocations of different sizes meet", Call);
  AllocBytes = Size->getZExtValue();
  Seeds.push_back(Call);
  track(Call);
  return true;
}

bool Remapper::addSlot(Value *Slot) {
  if (Slots.contains(Slot))
    return true;
  if (auto *GV = dyn_cast<GlobalVariable>(Slot)) {
    if (!GV->hasLocalLinkage() || !GV->getValueType()->isPointerTy() ||
        !GV->hasInitializer() || !isNull(GV->getInitializer()))
      return fail("a pointer is stored in a variable that others may see", GV);
  } else if (auto *AI = dyn_cast<AllocaInst>(Slot)) {
    if (!AI->getAllocatedType()->isPointerTy() || AI->isArrayAllocation())
      return fail("a pointer is stored in memory that is not a pointer", AI);
  } else {
    return fail("a pointer is stored where it cannot be followed", Slot);
  }
  // Only ever loaded from and stored to.
  for (User *U : Slot->users()) {
    if (auto *LI = dyn_cast<LoadInst>(U)) {
      if (!LI->getType()->isPointerTy())
        return fail("a pointer variable is read as something else", LI);
      track(LI);
    } else if (auto *SI = dyn_cast<StoreInst>(U)) {
      if (SI->getPointerOperand() != Slot ||
          !SI->getValueOperand()->getType()->isPointerTy())
        return fail("the address of a pointer variable is used", SI);
      Joins.insert(SI);
    } else {
      return fail("the address of a pointer variable is used", U);
    }
  }
  Slots.insert(Slot);
  return true;
}

bool Remapper::trackResults(Function *F) {
  if (!Returning.insert(F))
    return true;
  if (!F->hasLocalLinkage() || F->hasAddressTaken())
    return fail("a pointer is returned by a function that others may call", F);
  for (User *U : F->users()) {
    auto *Call = dyn_cast<CallInst>(U);
    if (!Call || Call->getCalledFunction() != F)
      return fail("a function that returns a pointer is not just called", U);
    track(Call);
  }
  for (BasicBlock &BB : *F)
    if (auto *RI = dyn_cast<ReturnInst>(BB.getTerminator()))
      Joins.insert(RI);
  return true;
}

bool Remapper::visitUses(Value *V) {
  for (Use &U : V->uses()) {
    auto *I = dyn_cast<Instruction>(U.getUser());
    if (!I)
      return fail("a pointer is used in a constant", U.getUser());
    unsigned Op = U.getOperandNo();

    if (auto *GEP = dyn_cast<GetElementPtrInst>(I)) {
      if (Op != GetElementPtrInst::getPointerOperandIndex() ||
          GEP->getType()->isVectorTy())
        return fail("pointer arithmetic that is not understood", I);
      track(I);
    } else if (isa<PHINode>(I)) {
      track(I);
      Joins.insert(I);
    } else if (isa<SelectInst>(I)) {
      if (Op == 0)
        return fail("a pointer is a condition", I);
      track(I);
      Joins.insert(I);
    } else if (auto *LI = dyn_cast<LoadInst>(I)) {
      Type *Ty = LI->getType();
      if (LI->isVolatile() || LI->isAtomic() ||
          Ty->getScalarType()->isPointerTy())
        return fail("a load that is not understood", I);
      Site S{I, Op, /*IsAccess=*/true, Ty->getScalarType()};
      if (auto *VT = dyn_cast<FixedVectorType>(Ty))
        S.Lanes = VT->getNumElements();
      else if (Ty->isVectorTy() || !Ty->isSingleValueType())
        return fail("a load that is not understood", I);
      Sites.push_back(S);
    } else if (auto *SI = dyn_cast<StoreInst>(I)) {
      if (Op == StoreInst::getPointerOperandIndex()) {
        Type *Ty = SI->getValueOperand()->getType();
        if (SI->isVolatile() || SI->isAtomic() ||
            Ty->getScalarType()->isPointerTy())
          return fail("a store that is not understood", I);
        Site S{I, Op, /*IsAccess=*/true, Ty->getScalarType()};
        if (auto *VT = dyn_cast<FixedVectorType>(Ty))
          S.Lanes = VT->getNumElements();
        else if (Ty->isVectorTy() || !Ty->isSingleValueType())
          return fail("a store that is not understood", I);
        Sites.push_back(S);
      } else {
        // The pointer itself is stored: into a variable that holds such.
        if (!addSlot(SI->getPointerOperand()))
          return false;
        Sites.push_back({I, Op, /*IsAccess=*/false});
      }
    } else if (auto *RI = dyn_cast<ReturnInst>(I)) {
      if (!trackResults(RI->getFunction()))
        return false;
      Sites.push_back({I, Op, /*IsAccess=*/false});
    } else if (auto *Cmp = dyn_cast<ICmpInst>(I)) {
      Joins.insert(Cmp);
      Sites.push_back({I, Op, /*IsAccess=*/false});
    } else if (auto *Call = dyn_cast<CallBase>(I)) {
      if (!Call->isArgOperand(&U))
        return fail("a pointer is called", I);
      if (auto *II = dyn_cast<IntrinsicInst>(I)) {
        if (II->isLifetimeStartOrEnd() || II->isAssumeLikeIntrinsic())
          continue;
        return fail("an intrinsic that is not understood", I);
      }
      Function *Callee = Call->getCalledFunction();
      if (!Callee)
        return fail("a pointer goes to a function that is not known", I);
      LibFunc Func;
      if (Callee->isDeclaration()) {
        if (!tli(*I->getFunction()).getLibFunc(*Callee, Func) ||
            Func != LibFunc_free)
          return fail("a pointer goes to a function that is not here", I);
        Sites.push_back({I, Op, /*IsAccess=*/false});
        continue;
      }
      if (!Callee->hasLocalLinkage() || Callee->hasAddressTaken() ||
          Callee->isVarArg() ||
          Call->getFunctionType() != Callee->getFunctionType())
        return fail("a pointer goes to a function that others may call", I);
      Argument *Arg = Callee->getArg(Call->getArgOperandNo(&U));
      Parameters.insert(Arg);
      track(Arg);
      Sites.push_back({I, Op, /*IsAccess=*/false});
    } else {
      return fail("a use of a pointer that is not understood", I);
    }
  }
  return true;
}

bool Remapper::require(Value *V, bool &Changed) {
  if (Tracked.count(V) || isNull(V))
    return true;
  // Another allocation, perhaps moved: it is remapped with the others.
  if (auto *Call = dyn_cast<CallInst>(V->stripInBoundsOffsets())) {
    if (!addSeed(Call))
      return false;
    Changed = true;
    return true;
  }
  return fail("a pointer meets something that is not one of these arrays", V);
}

bool Remapper::close() {
  bool Changed = true;
  while (Changed) {
    while (!Worklist.empty())
      if (!visitUses(Worklist.pop_back_val()))
        return false;
    Changed = false;
    // Whatever meets a tracked pointer is one, or null.
    for (unsigned I = 0; I < Joins.size(); ++I) {
      Instruction *J = Joins[I];
      if (auto *PN = dyn_cast<PHINode>(J)) {
        for (Value *In : PN->incoming_values())
          if (!require(In, Changed))
            return false;
      } else if (auto *Sel = dyn_cast<SelectInst>(J)) {
        if (!require(Sel->getTrueValue(), Changed) ||
            !require(Sel->getFalseValue(), Changed))
          return false;
      } else if (auto *SI = dyn_cast<StoreInst>(J)) {
        if (!require(SI->getValueOperand(), Changed))
          return false;
      } else if (auto *RI = dyn_cast<ReturnInst>(J)) {
        if (!require(RI->getReturnValue(), Changed))
          return false;
      } else if (auto *Cmp = dyn_cast<ICmpInst>(J)) {
        if (!require(Cmp->getOperand(0), Changed) ||
            !require(Cmp->getOperand(1), Changed))
          return false;
      }
    }
    for (unsigned I = 0; I < Parameters.size(); ++I) {
      Argument *Arg = Parameters[I];
      for (User *U : Arg->getParent()->users()) {
        auto *Call = dyn_cast<CallBase>(U);
        if (!Call || Call->getCalledFunction() != Arg->getParent())
          return fail("a function that takes such a pointer is not just "
                      "called",
                      U);
        if (!require(Call->getArgOperand(Arg->getArgNo()), Changed))
          return false;
      }
    }
    // Stores into the variables may have been found before the variable.
    for (Value *Slot : Slots)
      for (User *U : Slot->users())
        if (auto *SI = dyn_cast<StoreInst>(U))
          Joins.insert(SI);
  }
  return true;
}

/// The greatest constant that an expression is known to be a multiple of;
/// 0 for zero, which is a multiple of everything.  Scalar evolution has
/// this for powers of two only.
static uint64_t knownMultiple(const SCEV *S) {
  const uint64_t Limit = uint64_t(1) << 40;
  if (auto *C = dyn_cast<SCEVConstant>(S)) {
    APInt V = C->getAPInt().abs();
    return V.getActiveBits() > 40 ? 1 : V.getZExtValue();
  }
  if (isa<SCEVAddExpr>(S) || isa<SCEVAddRecExpr>(S)) {
    uint64_t G = 0;
    for (const SCEV *Op : S->operands())
      G = std::gcd(G, knownMultiple(Op));
    return G;
  }
  if (auto *Mul = dyn_cast<SCEVMulExpr>(S)) {
    uint64_t P = 1;
    for (const SCEV *Op : Mul->operands()) {
      uint64_t M = knownMultiple(Op);
      if (M == 0)
        return 0;
      if (P > Limit / M)
        return P;
      P *= M;
    }
    return P;
  }
  return 1;
}

/// Takes the constant out of an offset: returns it, and leaves in \p Rest
/// what varies, which has no constant term then.  The constant can be in a
/// sum or at the start of a recurrence.
static int64_t takeConstant(ScalarEvolution &SE, const SCEV *S,
                            const SCEV *&Rest) {
  if (auto *C = dyn_cast<SCEVConstant>(S)) {
    Rest = SE.getZero(S->getType());
    return C->getAPInt().getSExtValue();
  }
  if (auto *Add = dyn_cast<SCEVAddExpr>(S)) {
    int64_t Constant = 0;
    SmallVector<SCEVUse, 4> Ops;
    for (const SCEV *Op : Add->operands()) {
      const SCEV *OpRest;
      Constant += takeConstant(SE, Op, OpRest);
      Ops.push_back(OpRest);
    }
    Rest = SE.getAddExpr(Ops);
    return Constant;
  }
  if (auto *AR = dyn_cast<SCEVAddRecExpr>(S)) {
    const SCEV *Start;
    int64_t Constant = takeConstant(SE, AR->getStart(), Start);
    SmallVector<SCEVUse, 4> Ops(AR->operands());
    Ops[0] = Start;
    Rest = SE.getAddRecExpr(Ops, AR->getLoop(), SCEV::FlagAnyWrap);
    return Constant;
  }
  Rest = S;
  return 0;
}

/// The address at a site as a base and an offset from it.
bool Remapper::locate(Site &S) {
  Function &F = *S.User->getFunction();
  ScalarEvolution &SE = FAM.getResult<ScalarEvolutionAnalysis>(F);
  Value *Ptr = S.User->getOperand(S.Operand);
  if (isNull(Ptr))
    return true; // nothing to remap
  const SCEV *Addr = SE.getSCEV(Ptr);
  auto *BaseS = dyn_cast<SCEVUnknown>(SE.getPointerBase(Addr));
  if (!BaseS || !Tracked.count(BaseS->getValue()) ||
      isa<GetElementPtrInst>(BaseS->getValue()))
    return fail("an address that is not understood", S.User);
  S.Base = BaseS->getValue();
  const SCEV *Offset = SE.getMinusSCEV(Addr, BaseS);
  if (isa<SCEVCouldNotCompute>(Offset))
    return fail("an address that is not understood", S.User);

  S.Constant = takeConstant(SE, Offset, S.Varying);
  if (S.Varying->isZero())
    S.Varying = nullptr;

  // A base that is not an argument, a loaded pointer or an allocation is a
  // PHI or a select: what goes into it has to be remapped as well.
  if (isa<PHINode, SelectInst>(S.Base) && ExpandedBases.insert(S.Base).second) {
    auto *I = cast<Instruction>(S.Base);
    for (unsigned Op = isa<SelectInst>(I) ? 1 : 0, E = I->getNumOperands();
         Op < E; ++Op)
      if (isa<PHINode>(I) ? Op < cast<PHINode>(I)->getNumIncomingValues()
                          : true)
        Sites.push_back({I, Op, /*IsAccess=*/false});
  }
  return true;
}

bool Remapper::plan() {
  // Sites are added while they are located.
  for (unsigned I = 0; I < Sites.size(); ++I)
    if (!locate(Sites[I]))
      return false;

  // The record: what all the steps of the addresses are multiples of, and
  // all the constants by which a pointer itself is moved.
  uint64_t Step = 0;
  for (const Site &S : Sites) {
    if (!S.Base)
      continue;
    if (S.Varying) {
      uint64_t Before = Step;
      Step = std::gcd(Step, knownMultiple(S.Varying));
      if (Step != Before)
        LLVM_DEBUG(dbgs() << "array-remapping: step " << Step << " from "
                          << *S.Varying << " at " << *S.User << " in "
                          << S.User->getFunction()->getName() << "\n");
    }
    if (!S.IsAccess && S.Constant) {
      uint64_t Before = Step;
      Step = std::gcd(Step, static_cast<uint64_t>(std::abs(S.Constant)));
      if (Step != Before)
        LLVM_DEBUG(dbgs() << "array-remapping: step " << Step
                          << " from a pointer moved by " << S.Constant << " at "
                          << *S.User << "\n");
    }
    if (S.IsAccess)
      ElementBytes =
          std::max<uint64_t>(ElementBytes, DL.getTypeStoreSize(S.ElementTy));
  }
  if (!Step || !ElementBytes)
    return fail("the arrays are not walked");
  RecordBytes = std::gcd(Step, AllocBytes);
  if (RecordBytes % ElementBytes != 0 || RecordBytes / ElementBytes < 2)
    return fail("the arrays are not arrays of records");
  Records = AllocBytes / RecordBytes;

  // Every site has to fit that.
  for (const Site &S : Sites) {
    if (!S.Base)
      continue;
    if (S.Varying) {
      ScalarEvolution &SE =
          FAM.getResult<ScalarEvolutionAnalysis>(*S.User->getFunction());
      const SCEV *Quotient, *Remainder;
      SCEVDivision::divide(SE, S.Varying,
                           SE.getConstant(S.Varying->getType(), RecordBytes),
                           &Quotient, &Remainder);
      if (!Remainder->isZero())
        return fail("an address does not step by whole records", S.User);
    }
    if (!S.IsAccess) {
      if (S.Constant % static_cast<int64_t>(RecordBytes) != 0)
        return fail("a pointer is not at a whole record", S.User);
      continue;
    }
    uint64_t Size = DL.getTypeStoreSize(S.ElementTy);
    for (unsigned Lane = 0; Lane < S.Lanes; ++Lane) {
      int64_t Byte = S.Constant + static_cast<int64_t>(Lane * Size);
      uint64_t InRecord =
          ((Byte % static_cast<int64_t>(RecordBytes)) + RecordBytes) %
          RecordBytes;
      if (InRecord % ElementBytes + Size > ElementBytes)
        return fail("an access is not within one element", S.User);
    }
  }
  return true;
}

/// The pointer that takes the place of the one at a site: for an access, to
/// its element; otherwise the pointer itself, counted in elements.
Value *Remapper::remapped(const Site &S, unsigned Lane, SCEVExpander &Exp,
                          Instruction *At) {
  ScalarEvolution &SE =
      FAM.getResult<ScalarEvolutionAnalysis>(*S.User->getFunction());
  Type *IntTy = DL.getIndexType(S.Base->getType());
  int64_t RB = RecordBytes, EB = ElementBytes;
  int64_t Byte = S.Constant;
  if (S.IsAccess)
    Byte += Lane * DL.getTypeStoreSize(S.ElementTy);
  // Floor division: the record that the constant is in, and where in it.
  int64_t Record = Byte >= 0 ? Byte / RB : -((-Byte + RB - 1) / RB);
  int64_t InRecord = Byte - Record * RB;
  int64_t NewConstant = EB * Record +
                        EB * (InRecord / EB) * static_cast<int64_t>(Records) +
                        InRecord % EB;

  const SCEV *New = SE.getConstant(IntTy, NewConstant, /*isSigned=*/true);
  if (S.Varying) {
    const SCEV *Quotient, *Remainder;
    SCEVDivision::divide(SE, S.Varying,
                         SE.getConstant(S.Varying->getType(), RecordBytes),
                         &Quotient, &Remainder);
    New = SE.getAddExpr(
        New, SE.getMulExpr(SE.getTruncateOrSignExtend(Quotient, IntTy),
                           SE.getConstant(IntTy, EB)));
  }
  if (New->isZero())
    return S.Base;
  Value *Offset = Exp.expandCodeFor(New, IntTy, At->getIterator());
  return GetElementPtrInst::Create(Type::getInt8Ty(M.getContext()), S.Base,
                                   Offset, "remap", At->getIterator());
}

void Remapper::rewrite() {
  // One expander for a function: it shares what it makes.
  MapVector<Function *, std::vector<const Site *>> ByFunction;
  for (const Site &S : Sites)
    if (S.Base)
      ByFunction[S.User->getFunction()].push_back(&S);

  for (auto &[F, FSites] : ByFunction) {
    ScalarEvolution &SE = FAM.getResult<ScalarEvolutionAnalysis>(*F);
    SCEVExpander Exp(SE, "remap");
    SmallVector<WeakTrackingVH, 64> Old;
    for (const Site *SP : FSites) {
      const Site &S = *SP;
      Instruction *I = S.User;
      Old.push_back(I->getOperand(S.Operand));
      // What a PHI takes is computed where it comes from.
      Instruction *At = I;
      if (auto *PN = dyn_cast<PHINode>(I))
        At = PN->getIncomingBlock(S.Operand)->getTerminator();

      if (!S.IsAccess || S.Lanes == 1) {
        I->setOperand(S.Operand, remapped(S, 0, Exp, At));
        NumAccesses += S.IsAccess;
        // An element is where the allocator put the start of the array plus
        // a number of elements: no better aligned than an element is.
        if (S.IsAccess) {
          Align Most =
              commonAlignment(Align(PowerOf2Ceil(ElementBytes)),
                              ElementBytes | (S.Constant & (ElementBytes - 1)));
          if (auto *LI = dyn_cast<LoadInst>(I))
            LI->setAlignment(std::min(LI->getAlign(), Most));
          else
            cast<StoreInst>(I)->setAlignment(
                std::min(cast<StoreInst>(I)->getAlign(), Most));
        }
        continue;
      }

      // The elements of a vector are no longer next to one another.
      IRBuilder<> B(I);
      Align Alignment = DL.getABITypeAlign(S.ElementTy);
      if (auto *LI = dyn_cast<LoadInst>(I)) {
        Value *Vec = PoisonValue::get(LI->getType());
        for (unsigned Lane = 0; Lane < S.Lanes; ++Lane) {
          LoadInst *Elt = B.CreateAlignedLoad(
              S.ElementTy, remapped(S, Lane, Exp, I),
              commonAlignment(std::min(LI->getAlign(), Alignment),
                              Lane * DL.getTypeStoreSize(S.ElementTy)));
          Elt->copyMetadata(*LI, {LLVMContext::MD_tbaa});
          Vec = B.CreateInsertElement(Vec, Elt, Lane);
        }
        LI->replaceAllUsesWith(Vec);
        LI->eraseFromParent();
      } else {
        auto *SI = cast<StoreInst>(I);
        for (unsigned Lane = 0; Lane < S.Lanes; ++Lane) {
          Value *Elt = B.CreateExtractElement(SI->getValueOperand(), Lane);
          StoreInst *New = B.CreateAlignedStore(
              Elt, remapped(S, Lane, Exp, I),
              commonAlignment(std::min(SI->getAlign(), Alignment),
                              Lane * DL.getTypeStoreSize(S.ElementTy)));
          New->copyMetadata(*SI, {LLVMContext::MD_tbaa});
        }
        SI->eraseFromParent();
      }
      NumAccesses += S.Lanes;
    }
    // The arithmetic that made the old addresses.
    for (WeakTrackingVH &VH : Old)
      if (auto *I = dyn_cast_or_null<Instruction>(VH))
        RecursivelyDeleteTriviallyDeadInstructions(I);
  }
}

/// What was promised about the pointers and does not hold for where they
/// point now: an alignment greater than that of an element, and ranges of
/// bytes.
void Remapper::dropPromises() {
  for (Value *V : Tracked) {
    if (auto *Arg = dyn_cast<Argument>(V)) {
      Arg->removeAttr(Attribute::Alignment);
      Arg->removeAttr(Attribute::Initializes);
    } else if (auto *LI = dyn_cast<LoadInst>(V)) {
      LI->setMetadata(LLVMContext::MD_align, nullptr);
    } else if (auto *Call = dyn_cast<CallBase>(V)) {
      // The start of an allocation stays where it is; what a function of
      // the program returns need not be one.
      if (!is_contained(Seeds, Call))
        Call->removeRetAttr(Attribute::Alignment);
    }
  }
  for (const Site &S : Sites)
    if (auto *Call = dyn_cast<CallBase>(S.User))
      if (!S.IsAccess && Call->isArgOperand(&Call->getOperandUse(S.Operand))) {
        unsigned ArgNo = Call->getArgOperandNo(&Call->getOperandUse(S.Operand));
        Call->removeParamAttr(ArgNo, Attribute::Alignment);
        Call->removeParamAttr(ArgNo, Attribute::Initializes);
      }
  for (Function *F : Returning)
    F->removeRetAttr(Attribute::Alignment);
}

bool Remapper::analyze(CallInst *Seed, ArrayRemappingVerdict &V) {
  V.Possible = addSeed(Seed) && close() && plan();
  V.Reason = Reason;
  V.Allocations.assign(Seeds.begin(), Seeds.end());
  V.AllocBytes = AllocBytes;
  V.RecordBytes = RecordBytes;
  V.ElementBytes = ElementBytes;
  V.Records = Records;
  for (const Site &S : Sites)
    if (S.IsAccess)
      V.Accesses.push_back(S.User);
  return V.Possible;
}

bool Remapper::run(CallInst *Seed, bool OnlyMarked) {
  if (!addSeed(Seed) || !close() || !plan())
    return false;
  // "#pragma loopopt noremap" on one of the allocations of the array keeps
  // it as it is.
  auto Has = [&](const char *Kind) {
    return any_of(Seeds, [&](CallInst *Call) {
      return Call->getMetadata(Kind) != nullptr;
    });
  };
  if (Has("loopopt.noremap") || (OnlyMarked && !Has("loopopt.remap"))) {
    LLVM_DEBUG(dbgs() << "array-remapping: left as it is by "
                         "'#pragma loopopt'\n");
    return false;
  }
  LLVM_DEBUG(dbgs() << "array-remapping: " << Seeds.size()
                    << " allocation(s) of " << AllocBytes
                    << " bytes: " << Records << " records of "
                    << RecordBytes / ElementBytes << " elements of "
                    << ElementBytes << " bytes; " << Sites.size() << " uses\n");
  // First, while every instruction that was looked at is still there.
  dropPromises();
  rewrite();
  ++NumRemapped;
  return true;
}

} // namespace

void llvm::analyzeArrayRemapping(
    Module &M, FunctionAnalysisManager &FAM,
    SmallVectorImpl<ArrayRemappingVerdict> &Verdicts) {
  SmallPtrSet<CallInst *, 8> Done;
  for (Function &F : M)
    for (Instruction &I : instructions(F)) {
      auto *Call = dyn_cast<CallInst>(&I);
      if (!Call || !Call->getType()->isPointerTy() ||
          !Call->getCalledFunction() ||
          Call->getCalledFunction()->getName() != "malloc" ||
          Done.count(Call))
        continue;
      Remapper R(M, FAM);
      ArrayRemappingVerdict V;
      R.analyze(Call, V);
      if (V.Allocations.empty())
        V.Allocations.push_back(Call);
      Done.insert(V.Allocations.begin(), V.Allocations.end());
      Done.insert(Call);
      Verdicts.push_back(std::move(V));
    }
}

PreservedAnalyses ArrayRemappingPass::run(Module &M,
                                          ModuleAnalysisManager &AM) {
  FunctionAnalysisManager &FAM =
      AM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();

  SmallVector<CallInst *, 8> Candidates;
  for (Function &F : M)
    for (Instruction &I : instructions(F))
      if (auto *Call = dyn_cast<CallInst>(&I))
        if (Call->getType()->isPointerTy() && Call->getCalledFunction() &&
            Call->getCalledFunction()->getName() == "malloc")
          Candidates.push_back(Call);

  bool OnlyMarked = any_of(Candidates, [](CallInst *Call) {
    return Call->getMetadata("loopopt.remap") != nullptr;
  });

  bool Changed = false;
  SmallPtrSet<CallInst *, 8> Done;
  for (CallInst *Seed : Candidates) {
    if (Done.count(Seed))
      continue;
    Remapper R(M, FAM);
    bool Remapped = R.run(Seed, OnlyMarked);
    Done.insert(R.seeds().begin(), R.seeds().end());
    Done.insert(Seed);
    if (!Remapped)
      continue;
    Changed = true;
    // What scalar evolution knew of the functions is out of date.
    for (Function &F : M)
      if (!F.isDeclaration())
        FAM.invalidate(F, PreservedAnalyses::none());
  }
  return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}
