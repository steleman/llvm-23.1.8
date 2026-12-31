// -farray-remapping needs the whole program: it does its work in full
// link-time optimization, and until then loops are not vectorized.

// When compiling for full LTO, the vectorizers wait for the link.
// RUN: %clang -### -c -O2 -flto %s 2>&1 | FileCheck %s --check-prefix=VEC
// RUN: %clang -### -c -O2 -flto -farray-remapping %s 2>&1 | FileCheck %s --check-prefix=NOVEC
// RUN: %clang -### -c -O2 -flto=full -farray-remapping %s 2>&1 | FileCheck %s --check-prefix=NOVEC
// RUN: %clang -### -c -O2 -flto -farray-remapping -fno-array-remapping %s 2>&1 | FileCheck %s --check-prefix=VEC

// Unless they are asked for.
// RUN: %clang -### -c -O2 -flto -farray-remapping -fvectorize -fslp-vectorize %s 2>&1 | FileCheck %s --check-prefix=VEC

// When linking, the transformation is turned on in the link-time optimizer.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fuse-ld=lld -flto -farray-remapping %s 2>&1 | FileCheck %s --check-prefix=LINK
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fuse-ld=lld -flto %s 2>&1 | FileCheck %s --check-prefix=NOLINK

// Without full LTO it has no effect, and says so.
// RUN: %clang -### -c -O2 -farray-remapping %s 2>&1 | FileCheck %s --check-prefixes=WARN,VEC
// RUN: %clang -### -c -O2 -flto=thin -farray-remapping %s 2>&1 | FileCheck %s --check-prefixes=WARN,VEC
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fuse-ld=lld -flto=thin -farray-remapping %s 2>&1 | FileCheck %s --check-prefixes=WARN,NOLINK

// WARN: warning: '-farray-remapping' has an effect only with full link-time optimization ('-flto'); ignored
// WARN-NOT: warning: '-farray-remapping'
// VEC: "-vectorize-loops"
// VEC: "-vectorize-slp"
// NOVEC-NOT: "-vectorize-loops"
// NOVEC-NOT: "-vectorize-slp"
// NOVEC-NOT: warning:
// LINK: "-plugin-opt=-array-remapping"
// NOLINK-NOT: "-plugin-opt=-array-remapping"

// The compiler is told that the option was given: "#pragma loopopt remap"
// warns where it was not.
// RUN: %clang -### -c -O2 -flto -farray-remapping %s 2>&1 | FileCheck %s --check-prefix=CC1
// RUN: %clang -### -c -O2 -flto %s 2>&1 | FileCheck %s --check-prefix=NOCC1
// RUN: %clang -### -c -O2 -flto -farray-remapping -fno-array-remapping %s 2>&1 | FileCheck %s --check-prefix=NOCC1
// CC1: "-cc1"{{.*}} "-farray-remapping"
// NOCC1-NOT: "-farray-remapping"
