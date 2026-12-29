// -flto-loop-advisor writes a report on the loops of the whole program at
// link time. So that it sees them as they were written, loops are neither
// vectorized nor unrolled before, as with -flto-loop-fusion.

// RUN: %clang -### -c -O2 -flto %s 2>&1 | FileCheck %s --check-prefix=VEC
// RUN: %clang -### -c -O2 -flto -flto-loop-advisor %s 2>&1 | FileCheck %s --check-prefix=WAIT
// RUN: %clang -### -c -O2 -flto=full -flto-loop-advisor=report.txt %s 2>&1 | FileCheck %s --check-prefix=WAIT
// RUN: %clang -### -c -O2 -flto -flto-loop-advisor -fno-lto-loop-advisor %s 2>&1 | FileCheck %s --check-prefix=VEC

// When linking, the link-time optimizer is told, and where to write.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fuse-ld=lld -flto -flto-loop-advisor %s 2>&1 | FileCheck %s --check-prefixes=LINK,NOFILE
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fuse-ld=lld -flto -flto-loop-advisor=report.txt %s 2>&1 | FileCheck %s --check-prefixes=LINK,FILE
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fuse-ld=lld -flto %s 2>&1 | FileCheck %s --check-prefix=NOLINK
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fuse-ld=lld -flto -flto-loop-advisor=report.txt -fno-lto-loop-advisor %s 2>&1 | FileCheck %s --check-prefix=NOLINK

// It does not turn loop fusion on.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fuse-ld=lld -flto -flto-loop-advisor %s 2>&1 | FileCheck %s --check-prefix=NOFUSE

// Without full LTO it has no effect, and says so.
// RUN: %clang -### -c -O2 -flto-loop-advisor %s 2>&1 | FileCheck %s --check-prefixes=WARN,VEC
// RUN: %clang -### -c -O2 -flto=thin -flto-loop-advisor=report.txt %s 2>&1 | FileCheck %s --check-prefixes=WARN,VEC
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fuse-ld=lld -flto=thin -flto-loop-advisor %s 2>&1 | FileCheck %s --check-prefixes=WARN,NOLINK

// WARN: warning: '-flto-loop-advisor' has an effect only with full link-time optimization ('-flto'); ignored
// WARN-NOT: warning: '-flto-loop-advisor'
// VEC: "-vectorize-loops"
// VEC: "-vectorize-slp"
// WAIT-NOT: warning:
// WAIT: "-fno-unroll-loops"
// WAIT-NOT: "-vectorize-loops"
// WAIT-NOT: "-vectorize-slp"
// LINK: "-plugin-opt=-lto-loop-advisor"
// FILE: "-plugin-opt=-loop-advisor-output=report.txt"
// NOFILE-NOT: "-plugin-opt=-loop-advisor-output
// NOLINK-NOT: "-plugin-opt=-lto-loop-advisor"
// NOFUSE-NOT: "-plugin-opt=-lto-loop-fusion"
