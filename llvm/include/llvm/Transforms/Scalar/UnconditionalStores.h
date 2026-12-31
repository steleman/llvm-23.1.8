//===- UnconditionalStores.h - Store what was loaded ------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// In an innermost loop, a store that is done under a condition to memory
// that the same iteration has loaded is made unconditional: when the
// condition is false, what was loaded is stored back.  The loop body is
// then one block, which a vectorizer can take without masked stores.
//
// This writes memory that the program did not write.  It is wrong if
// another thread writes that memory at the same time, or if the memory can
// be read but not written, so it is done only when asked for.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TRANSFORMS_SCALAR_UNCONDITIONALSTORES_H
#define LLVM_TRANSFORMS_SCALAR_UNCONDITIONALSTORES_H

#include "llvm/IR/PassManager.h"
#include "llvm/Support/Compiler.h"

namespace llvm {

/// With \p OnlyMarked the pass takes only the loops that ask for it
/// ("llvm.loop.unconditional_stores.enable") and the loops of functions that
/// do (the attribute "unconditional-stores").
class UnconditionalStoresPass : public PassInfoMixin<UnconditionalStoresPass> {
  bool OnlyMarked;

public:
  UnconditionalStoresPass(bool OnlyMarked = false) : OnlyMarked(OnlyMarked) {}
  LLVM_ABI void
  printPipeline(raw_ostream &OS,
                function_ref<StringRef(StringRef)> MapClassName2PassName);
  LLVM_ABI PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM);
};

} // namespace llvm

#endif // LLVM_TRANSFORMS_SCALAR_UNCONDITIONALSTORES_H
