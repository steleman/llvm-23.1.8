// -floop-unfolding turns on the loop unfolding of LLVM's loop peeling, when
// compiling and, with link-time optimization, when linking.

// RUN: %clang -### -c -O2 -floop-unfolding %s 2>&1 | FileCheck %s --check-prefix=ON
// RUN: %clang -### -c -O2 %s 2>&1 | FileCheck %s --check-prefix=OFF
// RUN: %clang -### -c -O2 -floop-unfolding -fno-loop-unfolding %s 2>&1 | FileCheck %s --check-prefix=OFF
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fuse-ld=lld -flto -floop-unfolding %s 2>&1 | FileCheck %s --check-prefixes=ON,LINK
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fuse-ld=lld -flto %s 2>&1 | FileCheck %s --check-prefixes=OFF,NOLINK

// ON: "-mllvm" "-loop-unfolding"
// OFF-NOT: "-loop-unfolding"
// LINK: "-plugin-opt=-loop-unfolding"
// NOLINK-NOT: "-plugin-opt=-loop-unfolding"
