//===- LoopAdvisor.h - Which loops are worth what ----------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A report, made at link time, of what the loop transformations of this
// tree could do for the loops of a program: array remapping, loop fusion,
// a least trip count for unrolled loops, and unconditional stores.  The
// pass changes nothing.
//
// For every innermost loop it collects what the answers depend on: how
// often it runs, what memory it walks and in what steps, how much of that
// memory it uses, whether it stores under a condition, and what stands next
// to it.  From these it says, for each transformation, whether it can be
// applied, and whether it is worth trying, not worth trying, or cannot be
// told, with the reason.  The rules for "worth trying" are the ones that
// measurements gave; they are in the source next to where they are used.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TRANSFORMS_IPO_LOOPADVISOR_H
#define LLVM_TRANSFORMS_IPO_LOOPADVISOR_H

#include "llvm/IR/PassManager.h"
#include "llvm/Support/Compiler.h"

namespace llvm {

class LoopAdvisorPass : public PassInfoMixin<LoopAdvisorPass> {
public:
  LLVM_ABI PreservedAnalyses run(Module &M, ModuleAnalysisManager &AM);
};

} // namespace llvm

#endif // LLVM_TRANSFORMS_IPO_LOOPADVISOR_H
