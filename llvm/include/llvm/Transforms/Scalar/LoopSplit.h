//===- LoopSplit.h - Splitting loops on tests that stop changing -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A test inside a loop that, once it has gone one way, goes that way in
// every later iteration:
//
//   while (n >= 1) {
//     blend *= n; n--;
//     if (k > 1) { blend /= k; k--; }
//   }
//
// k changes only where the test is true, so when it is false once it stays
// false. The pass makes two loops of the one. The first is left for the
// second at the moment the test is false, in the middle of the iteration;
// the second has no test and nothing of what the test guarded:
//
//   while (n >= 1) {
//     blend *= n; n--;
//     if (!(k > 1)) goto rest;
//     blend /= k; k--;
//   }
//   ...
//   while (n >= 1) {
//     blend *= n; n--;
//   rest: ;
//   }
//
// This is what GCC calls splitting a loop on a semi-invariant condition
// (-fsplit-loops). Loop unswitching does not do it: the test is not
// invariant, and what it depends on is not memory.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TRANSFORMS_SCALAR_LOOPSPLIT_H
#define LLVM_TRANSFORMS_SCALAR_LOOPSPLIT_H

#include "llvm/IR/PassManager.h"
#include "llvm/Support/Compiler.h"

namespace llvm {

class DominatorTree;
class Loop;

/// Whether the pass would split \p L: it has a test that goes one way for
/// good once it has gone that way, and is a loop that the pass takes.
/// \p StaysTrue says which way. Nothing is changed.
LLVM_ABI bool hasTestThatStopsChanging(Loop &L, DominatorTree &DT,
                                       bool &StaysTrue);

/// With \p OnlyMarked the pass takes only the loops that ask for it
/// ("llvm.loop.split.enable"). A loop that refuses ("llvm.loop.split.disable")
/// is never taken.
class LoopSplitPass : public PassInfoMixin<LoopSplitPass> {
  bool OnlyMarked;

public:
  LoopSplitPass(bool OnlyMarked = false) : OnlyMarked(OnlyMarked) {}
  LLVM_ABI void
  printPipeline(raw_ostream &OS,
                function_ref<StringRef(StringRef)> MapClassName2PassName);
  LLVM_ABI PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM);
};

} // namespace llvm

#endif // LLVM_TRANSFORMS_SCALAR_LOOPSPLIT_H
