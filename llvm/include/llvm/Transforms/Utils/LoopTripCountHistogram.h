//===- LoopTripCountHistogram.h - Trip counts from a profile ----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The histogram of the trip counts of a loop that
// LoopTripCountProfileCollectPass attaches to it, as the loop metadata
// "llvm.loop.trip_histogram", from an instrumentation profile.
//
// It has NumBuckets counts.  Count I, for I below FirstRangeBucket, is the
// number of times the loop ran its latch exactly I times, which is its trip
// count once it is rotated; the last two are for 32 to 63 and for 64 and
// above.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TRANSFORMS_UTILS_LOOPTRIPCOUNTHISTOGRAM_H
#define LLVM_TRANSFORMS_UTILS_LOOPTRIPCOUNTHISTOGRAM_H

#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Compiler.h"
#include <cstdint>

namespace llvm {

class Loop;

namespace looptripprofile {

/// Trip counts below this have a bucket each.
constexpr unsigned FirstRangeBucket = 32;
/// 0 .. 31, 32 .. 63, and 64 and above.
constexpr unsigned NumBuckets = FirstRangeBucket + 2;
/// The name of the loop metadata that holds the histogram.
constexpr const char *MetadataName = "llvm.loop.trip_histogram";

/// The histogram of the trip counts of a loop, if it has one: NumBuckets
/// counts.  Returns false if it has none.
LLVM_ABI bool getHistogram(const Loop *L, SmallVectorImpl<uint64_t> &Counts);

} // namespace looptripprofile

} // namespace llvm

#endif // LLVM_TRANSFORMS_UTILS_LOOPTRIPCOUNTHISTOGRAM_H
