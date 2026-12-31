// -flto-loop-fusion needs the whole program: it does its work in full
// link-time optimization. Until then the loops that may be fused are
// neither vectorized nor unrolled: the compilation marks them
// (-defer-candidate-loops-to-link). The other loops are compiled as always.

// RUN: %clang -### -c -O2 -flto %s 2>&1 | FileCheck %s --check-prefixes=VEC,NOMARK
// RUN: %clang -### -c -O2 -flto -flto-loop-fusion %s 2>&1 | FileCheck %s --check-prefixes=VEC,MARK
// RUN: %clang -### -c -O2 -flto=full -flto-loop-fusion %s 2>&1 | FileCheck %s --check-prefixes=VEC,MARK
// RUN: %clang -### -c -O2 -flto -flto-loop-fusion -fno-lto-loop-fusion %s 2>&1 | FileCheck %s --check-prefixes=VEC,NOMARK

// Together with -farray-remapping, or for the report of -flto-loop-advisor,
// every loop waits for the link.
// RUN: %clang -### -c -O2 -flto -flto-loop-fusion -farray-remapping %s 2>&1 | FileCheck %s --check-prefixes=WAIT,NOMARK
// RUN: %clang -### -c -O2 -flto -flto-loop-fusion -flto-loop-advisor %s 2>&1 | FileCheck %s --check-prefixes=WAIT,NOMARK

// Unless they are asked for.
// RUN: %clang -### -c -O2 -flto -flto-loop-fusion -farray-remapping -fvectorize -fslp-vectorize -funroll-loops %s 2>&1 | FileCheck %s --check-prefixes=VEC,UNROLL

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
// RUN: %clang -### -c -O2 -flto-loop-fusion %s 2>&1 | FileCheck %s --check-prefixes=WARN,VEC,NOMARK
// RUN: %clang -### -c -O2 -flto=thin -flto-loop-fusion %s 2>&1 | FileCheck %s --check-prefixes=WARN,VEC,NOMARK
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
// LINK: "-plugin-opt=-inline-keep-callers-inlinable"
// LINK: "-plugin-opt=-x86-fold-extract-into-store-cost"
// NOLINK-NOT: "-plugin-opt=-lto-loop-fusion"
// RACES: "-plugin-opt=-lto-loop-fusion-unconditional-stores"
// NORACES-NOT: "-plugin-opt=-lto-loop-fusion-unconditional-stores"
// ARM: "-plugin-opt=-lto-loop-fusion"
// ARM: "-plugin-opt=-aarch64-fold-extract-into-store-cost"
// ARM-NOT: x86-fold-extract-into-store-cost
// MARK-NOT: "-fno-unroll-loops"
// MARK: "-mllvm" "-defer-candidate-loops-to-link"
// NOMARK-NOT: "-defer-candidate-loops-to-link"

// The compiler is told that the option was given: "#pragma loopopt fuse"
// warns where it was not.
// RUN: %clang -### -c -O2 -flto -flto-loop-fusion %s 2>&1 | FileCheck %s --check-prefix=CC1
// RUN: %clang -### -c -O2 -flto %s 2>&1 | FileCheck %s --check-prefix=NOCC1
// RUN: %clang -### -c -O2 -flto -flto-loop-fusion -fno-lto-loop-fusion %s 2>&1 | FileCheck %s --check-prefix=NOCC1
// CC1: "-cc1"{{.*}} "-flto-loop-fusion"
// NOCC1-NOT: "-flto-loop-fusion"
