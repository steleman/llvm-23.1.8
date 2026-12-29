// The options for the remainder of loops that are unrolled at run time
// become options of LLVM's loop unroller.

// RUN: %clang -### -c %s 2>&1 | FileCheck %s --check-prefix=NONE
// RUN: %clang -### -c -funroll-remainder %s 2>&1 | FileCheck %s --check-prefix=CHAIN
// RUN: %clang -### -c -funroll-remainder=chain %s 2>&1 | FileCheck %s --check-prefix=CHAIN
// RUN: %clang -### -c -funroll-remainder=binary %s 2>&1 | FileCheck %s --check-prefix=BINARY
// RUN: %clang -### -c -funroll-remainder=table %s 2>&1 | FileCheck %s --check-prefix=TABLE
// RUN: %clang -### -c -fno-unroll-remainder %s 2>&1 | FileCheck %s --check-prefix=OFF
// RUN: %clang -### -c -funroll-runtime-min-trip=32 %s 2>&1 | FileCheck %s --check-prefix=MIN

// The last one decides.
// RUN: %clang -### -c -funroll-remainder=table -fno-unroll-remainder %s 2>&1 | FileCheck %s --check-prefix=OFF
// RUN: %clang -### -c -fno-unroll-remainder -funroll-remainder=binary %s 2>&1 | FileCheck %s --check-prefix=BINARY
// RUN: %clang -### -c -funroll-remainder=binary -funroll-remainder %s 2>&1 | FileCheck %s --check-prefix=CHAIN
// RUN: %clang -### -c -funroll-runtime-min-trip=8 -funroll-runtime-min-trip=32 %s 2>&1 | FileCheck %s --check-prefix=MIN

// Both together.
// RUN: %clang -### -c -funroll-remainder=table -funroll-runtime-min-trip=32 %s 2>&1 | FileCheck %s --check-prefixes=TABLE,MIN

// Histograms of trip counts from a profile.
// RUN: %clang -### -c -fprofile-generate -fprofile-loop-trip-histogram %s 2>&1 | FileCheck %s --check-prefix=HIST
// RUN: %clang -### -c -fprofile-loop-trip-histogram %s 2>&1 | FileCheck %s --check-prefix=HIST
// RUN: %clang -### -c -fprofile-generate %s 2>&1 | FileCheck %s --check-prefix=NONE

// RUN: not %clang -### -c -funroll-remainder=duff %s 2>&1 | FileCheck %s --check-prefix=BAD-STYLE
// RUN: not %clang -### -c -funroll-runtime-min-trip=many %s 2>&1 | FileCheck %s --check-prefix=BAD-TRIP

// NONE-NOT: "-unroll-remainder
// NONE-NOT: "-unroll-runtime-min-trip
// NONE-NOT: "-pgo-loop-trip-histogram

// HIST: "-mllvm" "-pgo-loop-trip-histogram"

// CHAIN: "-mllvm" "-unroll-remainder"
// CHAIN-NOT: unroll-remainder-binary
// CHAIN-NOT: unroll-remainder-table

// BINARY: "-mllvm" "-unroll-remainder" "-mllvm" "-unroll-remainder-binary"
// BINARY-NOT: unroll-remainder-table

// TABLE: "-mllvm" "-unroll-remainder" "-mllvm" "-unroll-remainder-table"
// TABLE-NOT: unroll-remainder-binary

// OFF: "-mllvm" "-unroll-remainder=false"
// OFF-NOT: "-unroll-remainder"

// MIN: "-mllvm" "-unroll-runtime-min-trip=32"
// MIN-NOT: unroll-runtime-min-trip=8

// BAD-STYLE: error: invalid value 'duff' in '-funroll-remainder=duff'
// BAD-TRIP: error: invalid value 'many' in '-funroll-runtime-min-trip=many'
