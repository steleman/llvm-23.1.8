// The diagnostics of "#pragma loopopt". All are warnings: a pragma that is
// not understood is ignored.
//
// RUN: %clang_cc1 -fsyntax-only -verify %s
// RUN: %clang_cc1 -fsyntax-only -verify=options -flto-loop-fusion \
// RUN:   -farray-remapping -DOPTIONS %s

void *malloc(unsigned long);

#ifdef OPTIONS
// options-no-diagnostics
#pragma loopopt fuse
void fused(void) {}
void allocate(double **p) {
#pragma loopopt remap
  *p = malloc(800);
}
#else

#pragma loopopt fuse // expected-warning {{'#pragma loopopt fuse' has no effect without '-flto-loop-fusion'}}
void fused(void) {}
#pragma loopopt nofuse // expected-warning {{'#pragma loopopt nofuse' has no effect without '-flto-loop-fusion'}}
void not_fused(void) {}

void allocate(double **p) {
#pragma loopopt remap // expected-warning {{'#pragma loopopt remap' has no effect without '-farray-remapping'}}
  *p = malloc(800);
#pragma loopopt noremap // expected-warning {{'#pragma loopopt noremap' has no effect without '-farray-remapping'}}
  *p = malloc(800);
}

#pragma loopopt // expected-warning {{malformed '#pragma loopopt': expected an item; pragma ignored}}
#pragma loopopt push // expected-warning {{malformed '#pragma loopopt': expected an item; pragma ignored}}
#pragma loopopt pop // expected-warning {{'#pragma loopopt pop' without a matching 'push'; pragma ignored}}
#pragma loopopt vectorize // expected-warning {{unknown item 'vectorize' in '#pragma loopopt'; pragma ignored}}
#pragma loopopt unroll_remainder // expected-warning {{malformed '#pragma loopopt': expected 'unroll_remainder(loop|chain|binary|table)'; pragma ignored}}
#pragma loopopt unroll_remainder(ternary) // expected-warning {{malformed '#pragma loopopt': expected 'unroll_remainder(loop|chain|binary|table)'; pragma ignored}}
#pragma loopopt unroll_min_trip(0) // expected-warning {{malformed '#pragma loopopt': expected 'unroll_min_trip(N)' with N a positive number; pragma ignored}}
#pragma loopopt unroll_min_trip(32 // expected-warning {{malformed '#pragma loopopt': expected ')'; pragma ignored}}
#pragma loopopt split(2) // expected-warning {{malformed '#pragma loopopt': expected no argument for this item; pragma ignored}}
#pragma loopopt 12 // expected-warning {{malformed '#pragma loopopt': expected an item; pragma ignored}}

#pragma loopopt push split
#pragma loopopt pop split // expected-warning {{malformed '#pragma loopopt': expected nothing after 'pop'; pragma ignored}}
#pragma loopopt pop
#pragma loopopt push remap // expected-warning {{malformed '#pragma loopopt': expected 'remap' and 'noremap' without 'push'; pragma ignored}}

int no_loop(int x) {
#pragma loopopt split // expected-warning {{'#pragma loopopt' is not followed by a loop in this function; pragma ignored}}
  return x + 1;
}

// One that follows the closing brace of a function is for the next one.
void before(void) {}
#pragma loopopt unfold
void next(int *x, int n) {
  for (int i = 0; i < n; i++)
    x[i]++;
}
#endif
