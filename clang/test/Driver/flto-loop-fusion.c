// -flto-loop-fusion needs the whole program: it does its work in full
// link-time optimization, and until then loops are neither vectorized nor
// unrolled.

// When compiling for full LTO, the loop passes wait for the link.
// RUN: %clang -### -c -O2 -flto %s 2>&1 | FileCheck %s --check-prefix=VEC
// RUN: %clang -### -c -O2 -flto -flto-loop-fusion %s 2>&1 | FileCheck %s --check-prefix=WAIT
// RUN: %clang -### -c -O2 -flto=full -flto-loop-fusion %s 2>&1 | FileCheck %s --check-prefix=WAIT
// RUN: %clang -### -c -O2 -flto -flto-loop-fusion -fno-lto-loop-fusion %s 2>&1 | FileCheck %s --check-prefix=VEC

// Unless they are asked for.
// RUN: %clang -### -c -O2 -flto -flto-loop-fusion -fvectorize -fslp-vectorize -funroll-loops %s 2>&1 | FileCheck %s --check-prefixes=VEC,UNROLL

// When linking, the link-time optimizer is told.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fuse-ld=lld -flto -flto-loop-fusion %s 2>&1 | FileCheck %s --check-prefix=LINK
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fuse-ld=lld -flto %s 2>&1 | FileCheck %s --check-prefix=NOLINK

// The cost of storing vector elements one by one is an x86 matter.
// RUN: %clang -### --target=aarch64-unknown-linux-gnu -fuse-ld=lld -flto -flto-loop-fusion %s 2>&1 | FileCheck %s --check-prefix=ARM

// Stores that the program did not make are allowed only when asked for.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fuse-ld=lld -flto -flto-loop-fusion -fallow-store-data-races %s 2>&1 | FileCheck %s --check-prefixes=LINK,RACES
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fuse-ld=lld -flto -flto-loop-fusion %s 2>&1 | FileCheck %s --check-prefix=NORACES
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fuse-ld=lld -flto -fallow-store-data-races %s 2>&1 | FileCheck %s --check-prefix=NORACES

// Without full LTO it has no effect, and says so.
// RUN: %clang -### -c -O2 -flto-loop-fusion %s 2>&1 | FileCheck %s --check-prefixes=WARN,VEC
// RUN: %clang -### -c -O2 -flto=thin -flto-loop-fusion %s 2>&1 | FileCheck %s --check-prefixes=WARN,VEC
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fuse-ld=lld -flto=thin -flto-loop-fusion %s 2>&1 | FileCheck %s --check-prefixes=WARN,NOLINK

// WARN: warning: '-flto-loop-fusion' has an effect only with full link-time optimization ('-flto'); ignored
// WARN-NOT: warning: '-flto-loop-fusion'
// UNROLL: "-funroll-loops"
// VEC: "-vectorize-loops"
// VEC: "-vectorize-slp"
// WAIT-NOT: warning:
// WAIT: "-fno-unroll-loops"
// WAIT-NOT: "-vectorize-loops"
// WAIT-NOT: "-vectorize-slp"
// LINK: "-plugin-opt=-lto-loop-fusion"
// LINK: "-plugin-opt=-inline-keep-recursion-apart"
// LINK: "-plugin-opt=-x86-fold-extract-into-store-cost"
// NOLINK-NOT: "-plugin-opt=-lto-loop-fusion"
// RACES: "-plugin-opt=-lto-loop-fusion-unconditional-stores"
// NORACES-NOT: "-plugin-opt=-lto-loop-fusion-unconditional-stores"
// ARM: "-plugin-opt=-lto-loop-fusion"
// ARM-NOT: x86-fold-extract-into-store-cost
