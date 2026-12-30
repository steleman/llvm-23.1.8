// -fsplit-loops turns on LLVM's splitting of loops on tests that stop
// changing, when a file is compiled.

// RUN: %clang -### -c -O2 -fsplit-loops %s 2>&1 | FileCheck %s --check-prefix=ON
// RUN: %clang -### -c -O2 %s 2>&1 | FileCheck %s --check-prefix=OFF
// RUN: %clang -### -c -O2 -fsplit-loops -fno-split-loops %s 2>&1 | FileCheck %s --check-prefix=OFF

// ON: "-mllvm" "-enable-loop-split"
// OFF-NOT: "-enable-loop-split"
