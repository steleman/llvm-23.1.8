//===- LoopAdvisor.cpp - Which loops are worth what ------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// See the header.  The rules, and where they come from:
//
// Fusion.  Loops that walk the same data pay for each walk when the data
// does not fit in a cache: on libquantum, nine loops over 2 MB fused into
// one made the program twice as fast, and nothing else did.  So: worth
// trying if the data is known to be larger than the second-level cache,
// not worth trying if it fits in the first, and otherwise it cannot be
// told.
//
// Array remapping.  A loop that sweeps records in order and reads and
// writes the same few elements of each can be vectorized with plain loads
// and stores once each element has an array of its own: 2.5 times on
// 519.lbm_r.  A loop that takes whole records at scattered places would
// pay one cache miss for each element.  So: worth trying if a loop sweeps
// the records, by a step of one record.
//
// A least trip count for a loop unrolled at run time.  It removes a second
// mispredicted branch from loops that mostly run a few iterations of
// varying number, and costs instructions for the others.  So: only from a
// histogram of trip counts, by the rule of the unroller.
//
// Unconditional stores.  They made a fused loop faster only where the
// vectorizer then took it and could not have used a masked store.
//
//===----------------------------------------------------------------------===//

#include "llvm/Transforms/IPO/LoopAdvisor.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/Analysis/BlockFrequencyInfo.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/PostDominators.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/IPO/ArrayRemapping.h"
#include "llvm/Transforms/Scalar/LoopSplit.h"
#include "llvm/Transforms/Utils/LoopPeel.h"
#include "llvm/Transforms/Utils/LoopTripCountHistogram.h"
#include "llvm/Transforms/Utils/LoopUtils.h"

using namespace llvm;

static cl::opt<std::string> AdvisorOutput(
    "loop-advisor-output", cl::Hidden, cl::init(""),
    cl::desc("The file that the loop advisor writes its report to; the "
             "standard error stream if not given"));

static cl::opt<bool> AdvisorAll(
    "loop-advisor-all", cl::Hidden, cl::init(false),
    cl::desc("Report every innermost loop, not only the ones for which "
             "there is something to say"));

static cl::opt<unsigned> RoutineSize(
    "loop-advisor-routine-size", cl::Hidden, cl::init(400),
    cl::desc("The most instructions in a function for it to count as a "
             "routine that is a loop"));

namespace {

enum Verdict { NotApplicable, WorthTrying, NotWorth, CannotTell };

static const char *verdictName(Verdict V) {
  switch (V) {
  case NotApplicable:
    return "does not apply";
  case WorthTrying:
    return "worth trying";
  case NotWorth:
    return "not worth trying";
  case CannotTell:
    return "cannot tell";
  }
  return "";
}

/// Memory that a loop walks from one base in one step.
struct Stream {
  const Value *Base = nullptr;
  /// Where the base comes from: for a pointer that is loaded, the address
  /// it is loaded from, so that two loads of one pointer are one origin.
  const SCEV *Origin = nullptr;
  int64_t Step = 0;
  /// The bytes of a step that are read or written.
  SmallSet<int64_t, 8> Offsets;
  uint64_t BytesUsed = 0;
  bool Stored = false;
};

/// What is known of one innermost loop.
struct LoopFacts {
  Loop *L = nullptr;
  Function *F = nullptr;
  std::string Where;
  /// The number of iterations: a constant, or an average from a profile.
  std::optional<uint64_t> Trips;
  bool TripsFromProfile = false;
  bool HasHistogram = false;
  SmallVector<uint64_t, 34> Histogram;
  const SCEV *BackedgeTaken = nullptr;
  SmallVector<Stream, 4> Streams;
  /// Loads and stores at addresses that do not move by a constant step.
  unsigned Scattered = 0;
  unsigned Calls = 0;
  /// Stores that are done under a condition to memory that every
  /// iteration loads.
  unsigned ConditionalStores = 0;
  bool MaskedStoreLegal = false;
  /// With a profile: the instructions that the loop executed.
  std::optional<uint64_t> Executed;
  /// The iterations to peel for the variables that the loop carries, as
  /// loop unfolding finds them and as peeling does by default.
  unsigned Unfold = 0, PeelByDefault = 0;
  /// A test that goes one way for good once it has gone that way.
  bool HasSettlingTest = false, TestStaysTrue = false;
};

class Advisor {
public:
  Advisor(Module &M, FunctionAnalysisManager &FAM, raw_ostream &OS)
      : M(M), FAM(FAM), OS(OS) {}
  void run();

private:
  void collect(Function &F);
  void facts(Loop *L, Function &F, unsigned Number, LoopFacts &LF);
  bool cold(ArrayRef<unsigned> Indices, std::string &Why) const;
  std::optional<uint64_t> footprint(const LoopFacts &LF) const;
  Verdict sizeVerdict(std::optional<uint64_t> Bytes, std::string &Why) const;
  void printLoop(const LoopFacts &LF);
  void printLargest(ArrayRef<unsigned> Indices);
  void reportRows();
  void reportRoutines();
  void reportRemapping();
  void reportLoops();
  void reportNests();

  Module &M;
  FunctionAnalysisManager &FAM;
  raw_ostream &OS;
  std::vector<LoopFacts> Loops;
  DenseMap<const Loop *, unsigned> IndexOf;
  uint64_t L1Bytes = 32 * 1024, L2Bytes = 1024 * 1024;
  bool CachesKnown = false;
  /// With a profile: the instructions that the program executed.
  bool HasProfile = false;
  uint64_t Executed = 0;
  unsigned Advice = 0;
};

static std::string bytesText(uint64_t Bytes) {
  std::string S;
  raw_string_ostream OS(S);
  if (Bytes >= 10 * 1024 * 1024)
    OS << Bytes / (1024 * 1024) << " MB";
  else if (Bytes >= 1024 * 1024)
    OS << format("%.1f MB", Bytes / (1024.0 * 1024.0));
  else if (Bytes >= 10 * 1024)
    OS << Bytes / 1024 << " KB";
  else
    OS << Bytes << " bytes";
  return S;
}

/// The function, the line if there is debug information, and the name of
/// the first block of the loop or, where names were not kept, its number
/// among the innermost loops of the function.
static std::string whereIs(const Loop *L, const Function &F, unsigned Number) {
  std::string S;
  raw_string_ostream OS(S);
  OS << F.getName();
  if (DebugLoc DL = L->getStartLoc()) {
    OS << ", ";
    if (auto *Scope = dyn_cast_or_null<DIScope>(DL.getScope()))
      OS << Scope->getFilename() << ":";
    OS << DL.getLine();
  }
  if (L->getHeader()->hasName())
    OS << ", loop at " << L->getHeader()->getName();
  else
    OS << ", innermost loop " << Number;
  return S;
}

void Advisor::facts(Loop *L, Function &F, unsigned Number, LoopFacts &LF) {
  ScalarEvolution &SE = FAM.getResult<ScalarEvolutionAnalysis>(F);
  DominatorTree &DT = FAM.getResult<DominatorTreeAnalysis>(F);
  TargetTransformInfo &TTI = FAM.getResult<TargetIRAnalysis>(F);
  const DataLayout &DL = M.getDataLayout();
  LF.L = L;
  LF.F = &F;
  LF.Where = whereIs(L, F, Number);
  if (F.hasProfileData()) {
    BlockFrequencyInfo &BFI = FAM.getResult<BlockFrequencyAnalysis>(F);
    uint64_t Sum = 0;
    for (BasicBlock *BB : L->blocks())
      Sum += BFI.getBlockProfileCount(BB).value_or(0) * BB->size();
    LF.Executed = Sum;
  }

  if (unsigned Constant = SE.getSmallConstantTripCount(L))
    LF.Trips = Constant;
  else if (auto Estimate = getLoopEstimatedTripCount(L)) {
    LF.Trips = *Estimate;
    LF.TripsFromProfile = true;
  }
  LF.HasHistogram = looptripprofile::getHistogram(L, LF.Histogram);
  LF.Unfold = iterationsToDeterminedPhis(*L, 7, /*Unfold=*/true);
  LF.PeelByDefault = iterationsToDeterminedPhis(*L, 7, /*Unfold=*/false);
  LF.HasSettlingTest = hasTestThatStopsChanging(*L, DT, LF.TestStaysTrue);
  const SCEV *BTC = SE.getBackedgeTakenCount(L);
  LF.BackedgeTaken = isa<SCEVCouldNotCompute>(BTC) ? nullptr : BTC;

  BasicBlock *Latch = L->getLoopLatch();
  SmallPtrSet<const SCEV *, 8> LoadedAlways;
  SmallVector<StoreInst *, 4> Conditional;
  for (BasicBlock *BB : L->blocks())
    for (Instruction &I : *BB) {
      if (auto *CB = dyn_cast<CallBase>(&I)) {
        LF.Calls += !isa<IntrinsicInst>(CB);
        continue;
      }
      Value *Ptr = getLoadStorePointerOperand(&I);
      if (!Ptr)
        continue;
      bool Always = Latch && DT.dominates(BB, Latch);
      const SCEV *Addr = SE.getSCEV(Ptr);
      if (isa<LoadInst>(I) && Always)
        LoadedAlways.insert(Addr);
      if (auto *SI = dyn_cast<StoreInst>(&I))
        if (!Always)
          Conditional.push_back(SI);

      auto *AR = dyn_cast<SCEVAddRecExpr>(Addr);
      const SCEVConstant *Step =
          AR && AR->getLoop() == L && AR->isAffine()
              ? dyn_cast<SCEVConstant>(AR->getStepRecurrence(SE))
              : nullptr;
      auto *BaseS = dyn_cast<SCEVUnknown>(SE.getPointerBase(Addr));
      if (!Step || !BaseS || Step->getAPInt().isZero()) {
        // The same place in every iteration is not a walk.
        if (!SE.isLoopInvariant(Addr, L))
          ++LF.Scattered;
        continue;
      }
      int64_t StepBytes = Step->getAPInt().getSExtValue();
      Stream *S = nullptr;
      for (Stream &Known : LF.Streams)
        if (Known.Base == BaseS->getValue() && Known.Step == StepBytes)
          S = &Known;
      if (!S) {
        LF.Streams.emplace_back();
        S = &LF.Streams.back();
        S->Base = BaseS->getValue();
        S->Step = StepBytes;
        if (auto *LI = dyn_cast<LoadInst>(BaseS->getValue()))
          S->Origin = SE.getSCEV(LI->getPointerOperand());
        else
          S->Origin = BaseS;
      }
      S->Stored |= isa<StoreInst>(I);
      // Where in a step this access is.
      int64_t Offset = 0;
      if (auto *C = dyn_cast<SCEVConstant>(
              SE.getMinusSCEV(AR->getStart(), BaseS)))
        Offset = C->getAPInt().getSExtValue();
      else
        Offset = reinterpret_cast<intptr_t>(
            static_cast<const SCEV *>(AR->getStart()));
      if (S->Offsets.insert(Offset).second)
        S->BytesUsed += DL.getTypeStoreSize(getLoadStoreType(&I));
    }
  for (StoreInst *SI : Conditional)
    if (LoadedAlways.count(SE.getSCEV(SI->getPointerOperand()))) {
      ++LF.ConditionalStores;
      LF.MaskedStoreLegal |= TTI.isLegalMaskedStore(
          SI->getValueOperand()->getType(), SI->getAlign(),
          SI->getPointerAddressSpace());
    }
}

void Advisor::collect(Function &F) {
  if (F.isDeclaration())
    return;
  LoopInfo &LI = FAM.getResult<LoopAnalysis>(F);
  TargetTransformInfo &TTI = FAM.getResult<TargetIRAnalysis>(F);
  if (auto L1 = TTI.getCacheSize(TargetTransformInfo::CacheLevel::L1D)) {
    L1Bytes = *L1;
    CachesKnown = true;
  }
  if (auto L2 = TTI.getCacheSize(TargetTransformInfo::CacheLevel::L2D))
    L2Bytes = *L2;
  if (F.hasProfileData()) {
    HasProfile = true;
    BlockFrequencyInfo &BFI = FAM.getResult<BlockFrequencyAnalysis>(F);
    for (BasicBlock &BB : F)
      Executed += BFI.getBlockProfileCount(&BB).value_or(0) * BB.size();
  }
  unsigned Number = 0;
  for (Loop *L : LI.getLoopsInPreorder()) {
    if (!L->isInnermost())
      continue;
    Loops.emplace_back();
    facts(L, F, ++Number, Loops.back());
  }
}

/// Whether a profile says that the loops are not where the program spends
/// its time: together less than a hundredth of the instructions executed.
bool Advisor::cold(ArrayRef<unsigned> Indices, std::string &Why) const {
  if (!HasProfile || !Executed)
    return false;
  uint64_t Sum = 0;
  for (unsigned I : Indices) {
    if (!Loops[I].Executed)
      return false;
    Sum += *Loops[I].Executed;
  }
  if (Sum >= Executed / 100)
    return false;
  raw_string_ostream OS(Why);
  OS << "by the profile the loops are "
     << format("%.2f", 100.0 * Sum / Executed)
     << "% of the instructions that the program executed";
  return true;
}

/// The memory that the loop walks over all its iterations, if that is
/// known.
std::optional<uint64_t> Advisor::footprint(const LoopFacts &LF) const {
  if (!LF.Trips || LF.Streams.empty())
    return std::nullopt;
  // Streams from one base in one step are one piece of memory.
  SmallSet<std::pair<const Value *, int64_t>, 4> Seen;
  uint64_t Bytes = 0;
  for (const Stream &S : LF.Streams)
    if (Seen.insert({S.Base, S.Step}).second)
      Bytes += *LF.Trips * (S.Step < 0 ? -S.Step : S.Step);
  return Bytes;
}

Verdict Advisor::sizeVerdict(std::optional<uint64_t> Bytes,
                             std::string &Why) const {
  raw_string_ostream OS(Why);
  if (!Bytes) {
    OS << "how much data the loops walk is not known; a profile would say";
    return CannotTell;
  }
  OS << "the loops walk " << bytesText(*Bytes) << ", ";
  if (*Bytes > L2Bytes) {
    OS << "more than the second-level cache (" << bytesText(L2Bytes) << ")";
    return WorthTrying;
  }
  if (*Bytes <= L1Bytes) {
    OS << "which fits in the first-level cache (" << bytesText(L1Bytes)
       << ")";
    return NotWorth;
  }
  OS << "between the first-level and the second-level cache";
  return CannotTell;
}

void Advisor::printLoop(const LoopFacts &LF) {
  OS << "  loop: " << LF.Where << "\n";
  OS << "    iterations: ";
  if (LF.Trips)
    OS << *LF.Trips << (LF.TripsFromProfile ? " on average (profile)" : "");
  else if (LF.BackedgeTaken)
    OS << "known only when it runs";
  else
    OS << "not countable";
  OS << "\n";
  for (const Stream &S : LF.Streams) {
    uint64_t Step = S.Step < 0 ? -S.Step : S.Step;
    OS << "    walks memory in steps of " << Step << " bytes, uses "
       << std::min<uint64_t>(S.BytesUsed, Step) << " of each"
       << (S.Stored ? ", stores" : "") << "\n";
  }
  if (LF.Scattered)
    OS << "    " << LF.Scattered
       << " loads or stores at addresses that do not move in steps\n";
  if (LF.Calls)
    OS << "    " << LF.Calls << " calls\n";
  if (auto Bytes = footprint(LF))
    OS << "    data walked: " << bytesText(*Bytes) << "\n";
  if (LF.Executed && Executed)
    OS << "    share of the instructions executed: "
       << format("%.1f", 100.0 * *LF.Executed / Executed) << "% (profile)\n";
}

/// Prints the loops that walk the most data, and says how many are left.
void Advisor::printLargest(ArrayRef<unsigned> Indices) {
  SmallVector<unsigned, 8> Order(Indices.begin(), Indices.end());
  llvm::stable_sort(Order, [&](unsigned A, unsigned B) {
    return footprint(Loops[A]).value_or(0) > footprint(Loops[B]).value_or(0);
  });
  const unsigned Shown = AdvisorAll ? Order.size() : 4;
  for (unsigned I = 0; I < Order.size() && I < Shown; ++I)
    printLoop(Loops[Order[I]]);
  if (Order.size() > Shown)
    OS << "  and " << Order.size() - Shown
       << " more that walk less data (-loop-advisor-all lists them)\n";
}

/// Loops of one function that run the same number of times over the same
/// memory: what loop fusion is for.
void Advisor::reportRows() {
  // By the memory that they store to, and the loop that they are in.  The
  // number of iterations is not compared: loops that are kept apart by
  // calls each load their bound again.
  using RowKey = std::tuple<Function *, const SCEV *, int64_t, const Loop *>;
  MapVector<RowKey, SmallVector<unsigned, 4>> Rows;
  for (unsigned I = 0; I < Loops.size(); ++I) {
    const LoopFacts &LF = Loops[I];
    if (!LF.BackedgeTaken || LF.Calls)
      continue;
    for (const Stream &S : LF.Streams)
      if (S.Stored) {
        Rows[{LF.F, S.Origin, S.Step, LF.L->getParentLoop()}].push_back(I);
        break;
      }
  }
  // One entry for a function.
  struct Entry {
    unsigned Groups = 0;
    SmallVector<unsigned, 8> Members;
  };
  MapVector<Function *, Entry> Functions;
  for (auto &[Key, Same] : Rows) {
    if (Same.size() < 2)
      continue;
    Entry &E = Functions[std::get<0>(Key)];
    ++E.Groups;
    E.Members.append(Same.begin(), Same.end());
  }
  for (auto &[F, E] : Functions) {
    // The most data that one of them walks decides.
    std::optional<uint64_t> Most;
    for (unsigned I : E.Members)
      if (auto Bytes = footprint(Loops[I]))
        Most = std::max(Most.value_or(0), *Bytes);
    std::string Why;
    Verdict V = cold(E.Members, Why) ? NotWorth : sizeVerdict(Most, Why);
    if (V == NotWorth && !AdvisorAll)
      continue;
    // What else the function does: calls stand between loops until the
    // tests that guard them are out of the way.
    unsigned Calls = 0;
    for (Instruction &I : instructions(*F))
      if (auto *CB = dyn_cast<CallBase>(&I))
        Calls += !isa<IntrinsicInst>(CB);
    ++Advice;
    OS << "\nLoop fusion: " << verdictName(V) << "\n";
    OS << "  " << E.Members.size() << " loops in " << F->getName();
    if (E.Groups == 1)
      OS << " walk and change the same memory in the same steps.\n";
    else
      OS << ", in " << E.Groups
         << " groups; the loops of a group walk and change the same memory "
            "in the same steps.\n";
    OS << "  " << Why << ".\n";
    if (Calls)
      OS << "  The function also makes " << Calls
         << " calls. Where they stand between the loops and are made only "
            "when a global flag is set, -flto-loop-fusion makes a version "
            "of the function without them.\n";
    if (V != NotWorth)
      OS << "  Option: -flto-loop-fusion (loops are fused if they follow "
            "one another and run the same number of times).\n";
      OS << "  In the source, to choose where: \"#pragma loopopt fuse\" in "
            "front of the function that calls the routines, or \"nofuse\".\n";
    printLargest(E.Members);
  }
}

/// A function that is one loop, and the functions that call such in a row:
/// what -flto-loop-fusion as a whole is for.
void Advisor::reportRoutines() {
  // A routine: small, one loop at the top level, which walks memory in
  // steps and calls nothing.
  DenseMap<const Function *, const LoopFacts *> Routines;
  DenseMap<const Function *, unsigned> LoopsIn;
  for (const LoopFacts &LF : Loops)
    ++LoopsIn[LF.F];
  for (const LoopFacts &LF : Loops) {
    if (LF.L->getParentLoop() || LF.Streams.empty() || LF.Calls ||
        LoopsIn[LF.F] != 1 || LF.F->getInstructionCount() > RoutineSize)
      continue;
    // It changes what it walks: a loop that only reads computes a value
    // for after it, and such loops are not fused.
    if (none_of(LF.Streams, [](const Stream &S) { return S.Stored; }))
      continue;
    LoopInfo &LI = FAM.getResult<LoopAnalysis>(*LF.F);
    if (LI.getTopLevelLoops().size() == 1)
      Routines[LF.F] = &LF;
  }
  if (Routines.empty())
    return;

  for (Function &F : M) {
    if (F.isDeclaration())
      continue;
    // Calls that follow one another in a block with no other call
    // between them.
    MapVector<const Function *, unsigned> Called;
    unsigned Total = 0, Rows = 0, Longest = 0;
    for (BasicBlock &BB : F) {
      SmallVector<const Function *, 8> Row;
      auto EndRow = [&]() {
        if (Row.size() >= 2) {
          ++Rows;
          Total += Row.size();
          Longest = std::max<unsigned>(Longest, Row.size());
          for (const Function *Callee : Row)
            ++Called[Callee];
        }
        Row.clear();
      };
      for (Instruction &I : BB) {
        auto *CB = dyn_cast<CallBase>(&I);
        if (!CB || isa<IntrinsicInst>(CB))
          continue;
        const Function *Callee = CB->getCalledFunction();
        if (Callee && Routines.count(Callee))
          Row.push_back(Callee);
        else
          EndRow();
      }
      EndRow();
    }
    if (!Rows)
      continue;
    const LoopFacts &Example = *Routines[Called.begin()->first];
    std::string Why;
    Verdict V = sizeVerdict(footprint(Example), Why);
    if (V == NotWorth && !AdvisorAll)
      continue;
    ++Advice;
    OS << "\nLoop fusion across calls: " << verdictName(V) << "\n";
    OS << "  " << F.getName() << " calls routines that are each one loop "
          "over memory one after another, in "
       << Rows << (Rows == 1 ? " row" : " rows") << " of up to " << Longest
       << " calls:";
    for (auto &[Callee, N] : Called)
      OS << " " << Callee->getName() << " (" << N << ")";
    OS << ".\n  Inlined and fused, a row walks the memory once.\n";
    OS << "  " << Why << ".\n";
    if (V != NotWorth)
      OS << "  Option: -flto-loop-fusion.\n";
      OS << "  In the source, to choose where: \"#pragma loopopt fuse\" in "
            "front of the function that calls the routines, or \"nofuse\".\n";
    printLoop(Example);
  }
}

void Advisor::reportRemapping() {
  SmallVector<ArrayRemappingVerdict, 4> Verdicts;
  analyzeArrayRemapping(M, FAM, Verdicts);
  for (const ArrayRemappingVerdict &V : Verdicts) {
    Function *Where = V.Allocations.front()->getFunction();
    if (!V.Possible) {
      if (!AdvisorAll)
        continue;
      OS << "\nArray remapping: " << verdictName(NotApplicable) << "\n";
      OS << "  The array allocated in " << Where->getName()
         << " cannot be remapped: " << V.Reason << ".\n";
      continue;
    }
    // The loops that sweep the records: accesses that move by one record.
    SmallSetVector<unsigned, 4> Sweeping;
    SmallPtrSet<const Instruction *, 32> Accesses(V.Accesses.begin(),
                                                  V.Accesses.end());
    for (unsigned I = 0; I < Loops.size(); ++I) {
      const LoopFacts &LF = Loops[I];
      bool Touches = false;
      for (BasicBlock *BB : LF.L->blocks())
        for (Instruction &Inst : *BB)
          Touches |= Accesses.count(&Inst);
      if (!Touches)
        continue;
      for (const Stream &S : LF.Streams)
        if (static_cast<uint64_t>(S.Step < 0 ? -S.Step : S.Step) ==
            V.RecordBytes)
          Sweeping.insert(I);
    }
    std::string Cold;
    bool IsCold = !Sweeping.empty() && cold(Sweeping.getArrayRef(), Cold);
    Verdict Result = Sweeping.empty() || IsCold ? NotWorth : WorthTrying;
    if (Result == NotWorth && !AdvisorAll)
      continue;
    ++Advice;
    OS << "\nArray remapping: " << verdictName(Result) << "\n";
    OS << "  " << V.Allocations.size() << " array"
       << (V.Allocations.size() == 1 ? "" : "s") << " of "
       << bytesText(V.AllocBytes) << " allocated in " << Where->getName()
       << ": " << V.Records << " records of "
       << V.RecordBytes / V.ElementBytes << " elements of " << V.ElementBytes
       << " bytes. Every use is understood.\n";
    if (Sweeping.empty()) {
      OS << "  No loop sweeps the records in order: with each element in "
            "an array of its own, a record would cost one cache miss for "
            "each element.\n";
      continue;
    }
    OS << "  " << Sweeping.size() << " loop"
       << (Sweeping.size() == 1 ? " sweeps" : "s sweep")
       << " the records in order; with each element in an array of its "
          "own they walk plain arrays.\n";
    if (IsCold)
      OS << "  But " << Cold << ".\n";
    else
      OS << "  Option: -farray-remapping.\n";
      OS << "  In the source, to choose the arrays: \"#pragma loopopt remap\" "
            "in front of the statement that allocates one, or \"noremap\".\n";
    printLargest(Sweeping.getArrayRef());
  }
}

/// What can be said of a loop by itself.
void Advisor::reportLoops() {
  for (const LoopFacts &LF : Loops) {
    // A least trip count for the unrolled loop, by the unroller's rule.
    if (LF.HasHistogram) {
      uint64_t Total = 0, Short = 0, Largest = 0;
      for (unsigned I = 0; I < LF.Histogram.size(); ++I) {
        Total += LF.Histogram[I];
        if (I < looptripprofile::FirstRangeBucket) {
          Short += LF.Histogram[I];
          Largest = std::max(Largest, LF.Histogram[I]);
        }
      }
      if (Total && 2 * Short >= Total && 2 * Largest < Short) {
        ++Advice;
        OS << "\nA least trip count for the unrolled loop: "
           << verdictName(WorthTrying) << "\n";
        OS << "  " << format("%.0f", 100.0 * Short / Total)
           << "% of its executions run fewer than "
           << looptripprofile::FirstRangeBucket
           << " iterations, and no one count is half of those.\n";
        OS << "  Option: -funroll-runtime-min-trip=32 (chosen by itself "
              "with the profile).\n";
        OS << "  In the source, for this loop only: \"#pragma loopopt "
              "unroll_min_trip(32)\".\n";
        printLoop(LF);
      }
    }
  }

  // Variables that are irregular in the first iterations only.
  for (unsigned I = 0; I < Loops.size(); ++I) {
    const LoopFacts &LF = Loops[I];
    if (LF.Unfold <= LF.PeelByDefault)
      continue;
    std::string Cold;
    Verdict V = cold({I}, Cold)          ? NotWorth
                : LF.Streams.empty() || LF.Calls ? CannotTell
                                                 : WorthTrying;
    if (V == NotWorth && !AdvisorAll)
      continue;
    ++Advice;
    OS << "\nLoop unfolding: " << verdictName(V) << "\n";
    OS << "  After " << LF.Unfold << " iteration"
       << (LF.Unfold == 1 ? "" : "s")
       << " the variables that the loop carries are invariant or linear in "
          "its counter";
    OS << ".\n";
    if (LF.PeelByDefault)
      OS << "  Without the option " << LF.PeelByDefault << " iteration"
         << (LF.PeelByDefault == 1 ? " is" : "s are")
         << " peeled, for the variables that become invariant.\n";
    if (V == NotWorth)
      OS << "  But " << Cold << ".\n";
    else if (V == WorthTrying)
      OS << "  The loop walks memory in steps and calls nothing: with those "
            "iterations done ahead of it, it may be vectorized.\n";
    else
      OS << "  Whether the loop that remains is any faster is not known.\n";
    if (V != NotWorth)
      OS << "  Option: -floop-unfolding. It makes the code larger by the "
            "peeled iterations.\n";
      OS << "  In the source, for this loop only: \"#pragma loopopt "
            "unfold\".\n";
    printLoop(LF);
  }

  // Tests that go one way for good once they have gone that way.
  for (unsigned I = 0; I < Loops.size(); ++I) {
    const LoopFacts &LF = Loops[I];
    if (!LF.HasSettlingTest)
      continue;
    std::string Cold;
    Verdict V = cold({I}, Cold) ? NotWorth : WorthTrying;
    if (V == NotWorth && !AdvisorAll)
      continue;
    ++Advice;
    OS << "\nLoop splitting: " << verdictName(V) << "\n";
    OS << "  The loop has a test that, once it is "
       << (LF.TestStaysTrue ? "true" : "false") << ", stays "
       << (LF.TestStaysTrue ? "true" : "false")
       << ": what it depends on changes only on the other side.\n";
    if (V == NotWorth) {
      OS << "  But " << Cold << ".\n";
    } else {
      OS << "  Split, the loop runs without the test, and without what the "
            "test guarded, from the iteration in which the test settles. How "
            "much that saves depends on how early that is.\n";
      OS << "  Option: -fsplit-loops. It makes the code larger by a copy of "
            "the loop.\n";
      OS << "  In the source, for this loop only: \"#pragma loopopt "
            "split\".\n";
    }
    printLoop(LF);
  }

  // Stores under a condition that keep loops from being vectorized.
  SmallVector<unsigned, 8> Needs, Masked;
  for (unsigned I = 0; I < Loops.size(); ++I) {
    const LoopFacts &LF = Loops[I];
    if (!LF.ConditionalStores || LF.Calls || LF.Scattered)
      continue;
    bool Strided = false;
    for (const Stream &S : LF.Streams)
      Strided |= S.Stored &&
                 S.BytesUsed <
                     static_cast<uint64_t>(S.Step < 0 ? -S.Step : S.Step);
    (!LF.MaskedStoreLegal || Strided ? Needs : Masked).push_back(I);
  }
  if (!Needs.empty()) {
    ++Advice;
    OS << "\nUnconditional stores: " << verdictName(CannotTell) << "\n";
    OS << "  " << Needs.size() << " loop"
       << (Needs.size() == 1 ? " stores" : "s store")
       << " under a condition to memory that every iteration loads, where "
          "the vectorizer cannot use a masked store (the target has none, "
          "or the data is not contiguous).\n";
    OS << "  Stored always, such a loop has no branch. That was a gain only "
          "where the loop was then vectorized, and it writes memory that "
          "the program did not write.\n";
    OS << "  Option: -fallow-store-data-races, which acts on fused loops "
          "only.\n";
    OS << "  In the source, for one loop or the loops of one function: "
          "\"#pragma loopopt unconditional_stores\".\n";
    printLargest(Needs);
  }
  if (!Masked.empty() && AdvisorAll) {
    OS << "\nUnconditional stores: " << verdictName(NotWorth) << "\n";
    OS << "  " << Masked.size()
       << " loops store under a condition where the target has masked "
          "stores, which the vectorizer uses.\n";
    printLargest(Masked);
  }
}

/// The least and the greatest value that \p S takes in the loop nest of
/// \p Top, if it is built from affine recurrences of its loops whose steps
/// have a known sign and whose counts do not change in the nest.
static bool rangeInNest(const SCEV *S, const Loop &Top, ScalarEvolution &SE,
                        const SCEV *&Low, const SCEV *&High) {
  if (SE.isLoopInvariant(S, &Top)) {
    Low = High = S;
    return true;
  }
  auto *AR = dyn_cast<SCEVAddRecExpr>(S);
  if (!AR || !AR->isAffine() || !Top.contains(AR->getLoop()))
    return false;
  const SCEV *Step = AR->getStepRecurrence(SE);
  const SCEV *Count = SE.getBackedgeTakenCount(AR->getLoop());
  if (isa<SCEVCouldNotCompute>(Count) || !SE.isLoopInvariant(Step, &Top) ||
      !SE.isLoopInvariant(Count, &Top))
    return false;
  const SCEV *First = AR->getStart();
  const SCEV *Last = AR->evaluateAtIteration(Count, SE);
  if (SE.isKnownNonPositive(Step))
    std::swap(First, Last);
  else if (!SE.isKnownNonNegative(Step))
    return false;
  const SCEV *Unused;
  return rangeInNest(First, Top, SE, Low, Unused) &&
         rangeInNest(Last, Top, SE, Unused, High);
}

namespace {
/// An array as one loop nest uses it.
struct NestArray {
  const Value *Base;
  bool Read = false, Written = false;
  /// The bytes from the first that the nest touches to the last, if they
  /// are a constant.
  std::optional<uint64_t> Bytes;
  const SCEV *Low = nullptr, *High = nullptr;
};

/// A loop nest at the top level of a function.
struct NestFacts {
  Loop *Top;
  /// The loops from the outermost inwards, as long as each has one loop
  /// inside it, with their iteration counts; 0 where it is not a constant.
  SmallVector<uint64_t, 4> Trips;
  SmallVector<NestArray, 4> Arrays;
  /// Whether every load and store is accounted for.
  bool Complete = true;
};
} // namespace

static void nestFacts(Loop *Top, ScalarEvolution &SE, NestFacts &NF) {
  NF.Top = Top;
  for (Loop *L = Top;; L = L->getSubLoops().front()) {
    NF.Trips.push_back(SE.getSmallConstantTripCount(L));
    if (L->getSubLoops().size() != 1)
      break;
  }
  const DataLayout &DL = Top->getHeader()->getDataLayout();
  for (BasicBlock *BB : Top->blocks())
    for (Instruction &I : *BB) {
      const Value *Ptr = nullptr;
      Type *Ty = nullptr;
      if (auto *Load = dyn_cast<LoadInst>(&I)) {
        Ptr = Load->getPointerOperand();
        Ty = Load->getType();
      } else if (auto *Store = dyn_cast<StoreInst>(&I)) {
        Ptr = Store->getPointerOperand();
        Ty = Store->getValueOperand()->getType();
      } else {
        if (I.mayReadOrWriteMemory())
          NF.Complete = false;
        continue;
      }
      const SCEV *S = SE.getSCEV(const_cast<Value *>(Ptr));
      auto *BaseS = dyn_cast<SCEVUnknown>(SE.getPointerBase(S));
      const SCEV *Low, *High;
      if (!BaseS || !Top->isLoopInvariant(BaseS->getValue()) ||
          Ty->isScalableTy() || !rangeInNest(S, *Top, SE, Low, High)) {
        NF.Complete = false;
        continue;
      }
      High = SE.getAddExpr(
          High, SE.getConstant(SE.getEffectiveSCEVType(High->getType()),
                               DL.getTypeStoreSize(Ty).getFixedValue()));
      NestArray *A = find_if(NF.Arrays, [&](const NestArray &X) {
        return X.Base == BaseS->getValue();
      });
      if (A == NF.Arrays.end()) {
        NF.Arrays.push_back({BaseS->getValue()});
        A = &NF.Arrays.back();
        A->Low = Low;
        A->High = High;
      } else {
        A->Low = SE.getUMinExpr(A->Low, Low);
        A->High = SE.getUMaxExpr(A->High, High);
      }
      (isa<StoreInst>(I) ? A->Written : A->Read) = true;
    }
  for (NestArray &A : NF.Arrays)
    if (auto *C = dyn_cast<SCEVConstant>(SE.getMinusSCEV(A.High, A.Low)))
      A.Bytes = C->getAPInt().getZExtValue();
}

static std::string arrayName(const Value *Base) {
  if (Base->hasName())
    return Base->getName().str();
  return isa<Argument>(Base) ? "an argument" : "a pointer";
}

/// Loop nests of one function that follow one another, and the ways to
/// group them into fused nests. Which nests share a loop is one decision
/// with how their loops are ordered, and the best answer depends on the
/// machine (Pouchet et al., "Loop Transformations: Convexity, Pruning and
/// Optimization", POPL 2011), so the report lists the groupings with what
/// the sizes of the caches say of each, for the user to try. It does not
/// check the dependences: the fusion pass does that when it is asked.
void Advisor::reportNests() {
  for (Function &F : M) {
    if (F.isDeclaration())
      continue;
    LoopInfo &LI = FAM.getResult<LoopAnalysis>(F);
    if (LI.empty())
      continue;
    ScalarEvolution &SE = FAM.getResult<ScalarEvolutionAnalysis>(F);
    DominatorTree &DT = FAM.getResult<DominatorTreeAnalysis>(F);
    PostDominatorTree &PDT = FAM.getResult<PostDominatorTreeAnalysis>(F);

    // The nests at the top level in the order in which they run, cut into
    // runs in which each is executed exactly when the one before it is.
    SmallVector<Loop *, 8> Tops(LI.rbegin(), LI.rend());
    llvm::stable_sort(Tops, [&](Loop *A, Loop *B) {
      return A != B && DT.dominates(A->getHeader(), B->getHeader());
    });
    for (unsigned Begin = 0; Begin < Tops.size();) {
      unsigned End = Begin + 1;
      while (End < Tops.size() && End - Begin < 4 &&
             DT.dominates(Tops[End - 1]->getHeader(), Tops[End]->getHeader()) &&
             PDT.dominates(Tops[End]->getHeader(), Tops[End - 1]->getHeader()))
        ++End;
      unsigned N = End - Begin;
      if (N < 2) {
        Begin = End;
        continue;
      }
      SmallVector<NestFacts, 4> Nests(N);
      for (unsigned I = 0; I < N; ++I)
        nestFacts(Tops[Begin + I], SE, Nests[I]);
      Begin = End;

      // What a group of nests costs in memory: apart, every nest brings
      // its arrays through the cache; fused, each array comes through
      // once.
      struct Grouping {
        unsigned Cuts;
        Verdict V;
        std::string Text;
        uint64_t Saved = 0;
      };
      SmallVector<Grouping, 8> Groupings;
      for (unsigned Cuts = 0; Cuts + 1 < (1u << (N - 1)); ++Cuts) {
        // Bit I of Cuts: nests I and I + 1 are in different groups. All
        // bits set is the program as it is, and is left out.
        Grouping G{Cuts, WorthTrying, ""};
        raw_string_ostream Text(G.Text);
        bool Possible = true, Unknown = false, Interchange = false;
        uint64_t Apart = 0, Together = 0, Largest = 0;
        bool Shared = false;
        for (unsigned First = 0; First < N;) {
          unsigned Last = First;
          while (Last + 1 < N && !(Cuts & (1u << Last)))
            ++Last;
          {
            MapVector<const Value *, uint64_t> Union;
            for (unsigned I = First; I <= Last; ++I) {
              // The counts of the loops must be the same, in this order
              // or in another.
              auto A = Nests[First].Trips, B = Nests[I].Trips;
              if (A != B) {
                llvm::sort(A);
                llvm::sort(B);
                if (A != B || is_contained(A, 0))
                  Possible = false;
                else
                  Interchange = true;
              } else if (is_contained(A, 0)) {
                Unknown = true;
              }
              if (!Nests[I].Complete)
                Unknown = true;
              for (const NestArray &Arr : Nests[I].Arrays) {
                if (!Arr.Bytes) {
                  Unknown = true;
                  continue;
                }
                Apart += *Arr.Bytes;
                auto [It, New] = Union.insert({Arr.Base, *Arr.Bytes});
                if (!New) {
                  Shared = true;
                  It->second = std::max(It->second, *Arr.Bytes);
                }
              }
            }
            uint64_t Sum = 0;
            for (auto &KV : Union)
              Sum += KV.second;
            Together += Sum;
            Largest = std::max(Largest, Sum);
          }
          First = Last + 1;
        }
        for (unsigned First = 0; First < N;) {
          unsigned Last = First;
          while (Last + 1 < N && !(Cuts & (1u << Last)))
            ++Last;
          Text << (First ? " " : "") << "{";
          for (unsigned I = First; I <= Last; ++I)
            Text << (I > First ? " " : "") << I + 1;
          Text << "}";
          First = Last + 1;
        }
        Text << ": ";
        if (!Possible) {
          G.V = NotApplicable;
          Text << "not possible, the loops of the nests of a group have "
                  "different iteration counts";
        } else if (Unknown) {
          G.V = CannotTell;
          Text << "cannot tell, an iteration count or the extent of an "
                  "array is not a constant";
        } else if (!Shared) {
          G.V = NotWorth;
          Text << "not worth it, the nests of a group share no array";
        } else if (Largest <= L1Bytes) {
          G.V = NotWorth;
          Text << "not worth it, " << bytesText(Largest)
               << " stay in the first-level cache either way";
        } else {
          G.Saved = Apart - Together;
          Text << "worth trying, " << bytesText(Together)
               << " come through the cache where apart "
               << bytesText(Apart) << " do";
          if (Largest <= L2Bytes)
            Text << " (all of it fits the second-level cache)";
        }
        if (Possible && Interchange)
          Text << "; the loops of one nest have to be interchanged first";
        Groupings.push_back(std::move(G));
      }
      bool Any = any_of(Groupings, [](const Grouping &G) {
        return G.V == WorthTrying || G.V == CannotTell;
      });
      if (!Any && !AdvisorAll)
        continue;
      bool Worth = any_of(Groupings, [](const Grouping &G) {
        return G.V == WorthTrying;
      });
      ++Advice;
      OS << "\nLoop nests in a row: "
         << verdictName(Worth ? WorthTrying : Any ? CannotTell : NotWorth)
         << "\n";
      OS << "  In " << F.getName() << ", " << N
         << " loop nests follow one another:\n";
      for (unsigned I = 0; I < N; ++I) {
        const NestFacts &NF = Nests[I];
        OS << "    nest " << I + 1 << " (";
        if (DebugLoc DL = NF.Top->getStartLoc())
          OS << "line " << DL.getLine() << ", ";
        if (NF.Top->getHeader()->hasName())
          OS << "loop at " << NF.Top->getHeader()->getName();
        else
          OS << "loop nest " << I + 1 << " of the function";
        OS << "): ";
        for (unsigned D = 0; D < NF.Trips.size(); ++D) {
          OS << (D ? " x " : "");
          if (NF.Trips[D])
            OS << NF.Trips[D];
          else
            OS << "?";
        }
        OS << " iterations;";
        for (const NestArray &A : NF.Arrays) {
          OS << " " << (A.Written ? (A.Read ? "updates " : "writes ") : "reads ")
             << arrayName(A.Base);
          if (A.Bytes)
            OS << " (" << bytesText(*A.Bytes) << ")";
          OS << ";";
        }
        if (!NF.Complete)
          OS << " and memory that the advisor cannot follow";
        OS << "\n";
      }
      OS << "  Ways to group them, other than as they are:\n";
      llvm::stable_sort(Groupings, [](const Grouping &A, const Grouping &B) {
        return A.Saved > B.Saved;
      });
      for (const Grouping &G : Groupings)
        OS << "    " << G.Text << "\n";
      OS << "  In the source: \"#pragma loopopt fuse_group(1)\" in front of "
            "each nest of a group,\n  with another number for another "
            "group. The nests are fused if the dependences\n  allow it; the "
            "advisor does not check them, and which grouping is fastest "
            "has\n  to be measured.\n";
    }
  }
}

void Advisor::run() {
  for (Function &F : M)
    collect(F);
  OS << "Loop advisor: " << Loops.size() << " innermost loops in "
     << M.getName() << "\n";
  OS << "Caches: first level " << bytesText(L1Bytes) << ", second level "
     << bytesText(L2Bytes) << (CachesKnown ? "" : " (assumed)") << "\n";
  OS << "Profile: "
     << (HasProfile ? "yes"
                    : "none; how often loops run and how many iterations "
                      "is known only where it is constant")
     << "\n";
  reportRemapping();
  reportRows();
  reportRoutines();
  reportLoops();
  reportNests();
  if (AdvisorAll) {
    OS << "\nAll innermost loops:\n";
    for (const LoopFacts &LF : Loops)
      printLoop(LF);
  }
  if (!Advice)
    OS << "\nNothing to suggest.\n";
}

} // namespace

PreservedAnalyses LoopAdvisorPass::run(Module &M, ModuleAnalysisManager &AM) {
  FunctionAnalysisManager &FAM =
      AM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();
  if (AdvisorOutput.empty()) {
    Advisor(M, FAM, errs()).run();
  } else {
    std::error_code EC;
    raw_fd_ostream File(AdvisorOutput, EC, sys::fs::OF_Text);
    if (EC)
      errs() << "loop-advisor: cannot write " << AdvisorOutput << ": "
             << EC.message() << "\n";
    else
      Advisor(M, FAM, File).run();
  }
  return PreservedAnalyses::all();
}
