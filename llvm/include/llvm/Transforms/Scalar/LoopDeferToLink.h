//===- LoopDeferToLink.h - Loops to leave for the link -----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// With -flto-loop-fusion loops are fused at link time, and a loop that was
// vectorized or unrolled when its file was compiled no longer has the shape
// of the loop next to it.  Leaving every loop for the link is safe but not
// free: after link-time inlining there are more copies of each loop to
// vectorize and unroll, and the link has a shorter loop pipeline.
//
// This pass, which runs when a file is compiled, marks the loops that may
// be fused at link time with the loop attribute llvm.loop.defer_to_link:
//
//   - the loop of a routine: a small function that is one loop which walks
//     memory in constant steps, stores to it and calls nothing.  Such
//     functions are what gets inlined in a row at link time;
//   - loops of one function that walk and store to the same memory in the
//     same steps: a row that is already there.
//
// With -defer-candidate-loops-to-link the loop vectorizer, the loop
// unroller and the SLP vectorizer leave marked loops alone (the SLP
// vectorizer the whole function).  The link does not give that option, so
// there the mark means nothing and every loop is taken.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TRANSFORMS_SCALAR_LOOPDEFERTOLINK_H
#define LLVM_TRANSFORMS_SCALAR_LOOPDEFERTOLINK_H

#include "llvm/IR/PassManager.h"
#include "llvm/Support/Compiler.h"

namespace llvm {

class LoopDeferToLinkPass : public PassInfoMixin<LoopDeferToLinkPass> {
public:
  LLVM_ABI PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM);
};

} // namespace llvm

#endif // LLVM_TRANSFORMS_SCALAR_LOOPDEFERTOLINK_H
