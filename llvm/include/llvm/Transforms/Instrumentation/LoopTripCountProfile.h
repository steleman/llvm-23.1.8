//===- LoopTripCountProfile.h - Histograms of loop trip counts --*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// An instrumentation profile gives the mean trip count of a loop, from the
// weights of its latch.  It does not say whether the loop always runs that
// many iterations or anything from one to twice as many, which is what
// decides how the loop is best unrolled.
//
// These two passes get a histogram of the trip counts of each innermost
// loop out of the ordinary edge counters of an instrumentation profile,
// with no change to the profile or to its runtime:
//
//  * LoopTripCountProfileInsertPass counts the iterations of the loop and
//    puts, on every way out of it, a switch on that count with a block for
//    each bucket of the histogram.  It runs just before the edges are
//    instrumented, in the build that makes the profile, and just before the
//    profile is read, in the build that uses it, so that the two have the
//    same control flow.
//
//  * LoopTripCountProfileCollectPass runs just after the profile is read.
//    The counts of the edges out of each switch are the histogram.  It
//    attaches them to the loop as the loop metadata
//    "llvm.loop.trip_histogram" and removes the switches and the counter.
//
// The histogram is described in llvm/Transforms/Utils/
// LoopTripCountHistogram.h, which is where its readers find it.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TRANSFORMS_INSTRUMENTATION_LOOPTRIPCOUNTPROFILE_H
#define LLVM_TRANSFORMS_INSTRUMENTATION_LOOPTRIPCOUNTPROFILE_H

#include "llvm/IR/PassManager.h"
#include "llvm/Support/Compiler.h"
#include "llvm/Transforms/Utils/LoopTripCountHistogram.h"

namespace llvm {

class Loop;

class LoopTripCountProfileInsertPass
    : public PassInfoMixin<LoopTripCountProfileInsertPass> {
public:
  LLVM_ABI PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM);
};

class LoopTripCountProfileCollectPass
    : public PassInfoMixin<LoopTripCountProfileCollectPass> {
public:
  LLVM_ABI PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM);
};

} // namespace llvm

#endif // LLVM_TRANSFORMS_INSTRUMENTATION_LOOPTRIPCOUNTPROFILE_H
