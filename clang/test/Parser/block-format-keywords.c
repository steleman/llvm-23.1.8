// RUN: %clang_cc1 -fsyntax-only -verify -x c %s
// RUN: %clang_cc1 -fsyntax-only -verify -x c++ %s
// RUN: %clang_cc1 -fsyntax-only -verify -x objective-c %s
// RUN: %clang_cc1 -fsyntax-only -verify -x objective-c++ %s
// RUN: %clang_cc1 -fsyntax-only -verify -triple aarch64-linux-gnu %s
// RUN: %clang_cc1 -fsyntax-only -verify -triple riscv64-linux-gnu %s

// MXFP8, MXFP4 and NVFP4 are block formats: an element has no value without
// the scale that its block shares, so there is nothing to declare one of.
// The names are reserved, and using one as a type says why.

__mxfp8 a; // expected-error {{'__mxfp8' cannot be used as a type: MXFP8 is a block format in which 32 elements share one scale factor, so it has no single values; keep the data in byte buffers and use a block-level library such as libmxfp}}
__mxfp4 b; // expected-error {{'__mxfp4' cannot be used as a type: MXFP4 is a block format in which 32 elements share one scale factor, so it has no single values; keep the data in byte buffers and use a block-level library such as libmxfp}}
__nvfp4 c; // expected-error {{'__nvfp4' cannot be used as a type: NVFP4 is a block format in which 16 elements share one scale factor, so it has no single values; keep the data in byte buffers and use a block-level library such as libmxfp}}

// Not only variables: the names are not types anywhere.
__nvfp4 *pointer;     // expected-error {{'__nvfp4' cannot be used as a type}}
__nvfp4 array[16];    // expected-error {{'__nvfp4' cannot be used as a type}}
typedef __mxfp8 alias; // expected-error {{'__mxfp8' cannot be used as a type}}
const __mxfp4 constant = 0; // expected-error {{'__mxfp4' cannot be used as a type}}
static __mxfp8 internal;    // expected-error {{'__mxfp8' cannot be used as a type}}

__mxfp8 result(void);      // expected-error {{'__mxfp8' cannot be used as a type}}
void parameter(__mxfp4 x); // expected-error {{'__mxfp4' cannot be used as a type}}
void unnamed(__nvfp4);     // expected-error {{'__nvfp4' cannot be used as a type}}

struct S {
  int before;
  __nvfp4 member; // expected-error {{'__nvfp4' cannot be used as a type}}
  int after;
};

void body(float f, void *p) {
  __mxfp8 local;                 // expected-error {{'__mxfp8' cannot be used as a type}}
  (void)sizeof(__nvfp4);         // expected-error {{'__nvfp4' cannot be used as a type}}
  (void)_Alignof(__mxfp4);       // expected-error {{'__mxfp4' cannot be used as a type}}
  (void)(__mxfp8)f;              // expected-error {{'__mxfp8' cannot be used as a type}}
  (void)(__nvfp4 *)p;            // expected-error {{'__nvfp4' cannot be used as a type}}
  for (__mxfp4 i = 0;;) {}       // expected-error {{'__mxfp4' cannot be used as a type}}
}

// One error for each use, and the rest of the file is still checked.
int ok = 1;
int wrong = undeclared; // expected-error {{use of undeclared identifier 'undeclared'}}

// The names are keywords, so they cannot be redefined either.
#ifndef __cplusplus
int __mxfp8; // expected-error {{'__mxfp8' cannot be used as a type}}
#endif

// bfloat16 is an ordinary scalar type.
__bf16 half = 1.5f;
__bf16 twice(__bf16 x) { return x + x; }
