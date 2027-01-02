//===- LoopOptPragma.h - What "#pragma loopopt" says ------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// "#pragma loopopt" turns the loop transformations that have options of
// their own on or off for one loop, for the loops of one function, or for a
// region of a file:
//
//   #pragma loopopt <item>...        inside a function: the next loop
//                                    outside: the next function definition
//   #pragma loopopt push <item>...   from here to the matching pop
//   #pragma loopopt pop
//
// The items:
//
//   unroll_remainder(loop|chain|binary|table)   -funroll-remainder=
//   unroll_min_trip(N)                          -funroll-runtime-min-trip=
//   split, nosplit                              -fsplit-loops
//   unfold, nounfold                            -floop-unfolding
//   interchange, nointerchange                  -floop-interchange
//   polyhedral, nopolyhedral                    Polly (-mllvm -polly)
//   unconditional_stores                        -fallow-store-data-races
//   fuse, nofuse                                -flto-loop-fusion
//   fuse_group(N)                               (loop nests that follow one
//                                                another are fused)
//   remap, noremap                              -farray-remapping
//   overlap_checks(N)                           (GCC; accepted and ignored)
//
// "remap" and "noremap" are about an array, not a loop: inside a function
// they apply to the allocations in the next statement, outside to those in
// the next function definition.
//
// The spelling is shared with GCC, so that a source file needs no #ifdef.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_BASIC_LOOPOPTPRAGMA_H
#define LLVM_CLANG_BASIC_LOOPOPTPRAGMA_H

namespace clang {

struct LoopOptInfo {
  enum Tri : unsigned char { Unset, On, Off };
  enum Remainder : unsigned char {
    RemUnset,
    RemLoop,
    RemChain,
    RemBinary,
    RemTable
  };

  Remainder UnrollRemainder = RemUnset;
  unsigned UnrollMinTrip = 0;
  /// The group of loop nests to fuse this one with, plus one; 0: none.
  unsigned FuseGroup = 0;
  Tri Split = Unset;
  Tri Unfold = Unset;
  Tri Interchange = Unset;
  Tri Polyhedral = Unset;
  Tri Fuse = Unset;
  /// 0: nothing said; 1: remap; 2: noremap.
  unsigned char Remap = 0;
  bool UnconditionalStores = false;

  /// Whether anything is said about a loop.
  bool anyForLoop() const {
    return UnrollRemainder != RemUnset || UnrollMinTrip || FuseGroup ||
           Split != Unset ||
           Unfold != Unset || Interchange != Unset || Polyhedral != Unset ||
           UnconditionalStores;
  }
  /// Whether anything is said about a function.
  bool anyForFunction() const { return Fuse != Unset || UnconditionalStores; }
  bool any() const { return anyForLoop() || anyForFunction() || Remap; }

  /// What \p O says comes on top of what this says.
  void add(const LoopOptInfo &O) {
    if (O.UnrollRemainder != RemUnset)
      UnrollRemainder = O.UnrollRemainder;
    if (O.UnrollMinTrip)
      UnrollMinTrip = O.UnrollMinTrip;
    if (O.FuseGroup)
      FuseGroup = O.FuseGroup;
    if (O.Split != Unset)
      Split = O.Split;
    if (O.Unfold != Unset)
      Unfold = O.Unfold;
    if (O.Interchange != Unset)
      Interchange = O.Interchange;
    if (O.Polyhedral != Unset)
      Polyhedral = O.Polyhedral;
    if (O.Fuse != Unset)
      Fuse = O.Fuse;
    if (O.Remap)
      Remap = O.Remap;
    UnconditionalStores |= O.UnconditionalStores;
  }
};

} // namespace clang

#endif // LLVM_CLANG_BASIC_LOOPOPTPRAGMA_H
