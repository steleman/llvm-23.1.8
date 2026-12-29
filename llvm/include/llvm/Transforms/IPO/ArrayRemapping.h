//===- ArrayRemapping.h - Arrays of records as records of arrays -*- C++
//-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A heap array that the program uses as an array of records of K elements,
// element E of record C at index K * C + E, is laid out again with the
// elements E of all the records next to one another: index E * F + C, for F
// records.  A loop over the records that reads and writes the same few
// elements of each then walks a few arrays one element at a time, where it
// walked one array a record at a time, and can be vectorized.
//
// Nothing in the program may see the difference, so the pass has to find
// every use of the memory, in the whole program: it is for link-time
// optimization.  It follows the pointers to such arrays from where they are
// allocated through pointer arithmetic, PHIs, internal functions, and
// internal global variables and allocas that only hold such pointers, and
// gives up on anything it does not understand, changing nothing.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TRANSFORMS_IPO_ARRAYREMAPPING_H
#define LLVM_TRANSFORMS_IPO_ARRAYREMAPPING_H

#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Support/Compiler.h"
#include <string>

namespace llvm {

class CallInst;
class Instruction;

/// What the pass would do with a group of allocations that have to be
/// remapped together.
struct ArrayRemappingVerdict {
  /// The calls that allocate them.
  SmallVector<CallInst *, 2> Allocations;
  bool Possible = false;
  /// If not: the first thing that was not understood.
  std::string Reason;
  uint64_t AllocBytes = 0, RecordBytes = 0, ElementBytes = 0, Records = 0;
  /// The loads and stores of the arrays, in the whole program.
  SmallVector<Instruction *, 32> Accesses;
};

/// Looks at every allocation of the module as the pass would, and changes
/// nothing.
LLVM_ABI void
analyzeArrayRemapping(Module &M, FunctionAnalysisManager &FAM,
                      SmallVectorImpl<ArrayRemappingVerdict> &Verdicts);

class ArrayRemappingPass : public PassInfoMixin<ArrayRemappingPass> {
public:
  LLVM_ABI PreservedAnalyses run(Module &M, ModuleAnalysisManager &AM);
};

} // namespace llvm

#endif // LLVM_TRANSFORMS_IPO_ARRAYREMAPPING_H
