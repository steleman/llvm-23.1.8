// RUN: %clang_cc1 -fsyntax-only -verify -std=c++17 %s
// RUN: %clang_cc1 -fsyntax-only -verify -std=c++17 -x objective-c++ %s

// The C++-only places where a type can be written.

template <typename T> struct Box { T value; };
template <typename T> T identity(T x) { return x; }

Box<__mxfp8> box;                       // expected-error {{'__mxfp8' cannot be used as a type: MXFP8 is a block format in which 32 elements share one scale factor}}
auto functional = __nvfp4(1.0f);        // expected-error {{'__nvfp4' cannot be used as a type}}
auto braced = __mxfp4{};                // expected-error {{'__mxfp4' cannot be used as a type}}
auto *allocated = new __mxfp8;          // expected-error {{'__mxfp8' cannot be used as a type}}
auto *allocated_array = new __nvfp4[16]; // expected-error {{'__nvfp4' cannot be used as a type}}
using alias = __mxfp4;                  // expected-error {{'__mxfp4' cannot be used as a type}}

void body(float f) {
  (void)static_cast<__mxfp8>(f);        // expected-error {{'__mxfp8' cannot be used as a type}}
  (void)identity<__nvfp4>(f);           // expected-error {{'__nvfp4' cannot be used as a type}}
  (void)sizeof(__mxfp4);                // expected-error {{'__mxfp4' cannot be used as a type}}
  if (__mxfp8 x = 0) {}                 // expected-error {{'__mxfp8' cannot be used as a type}}
}

struct Members {
  __nvfp4 field;                        // expected-error {{'__nvfp4' cannot be used as a type}}
  __mxfp8 method(__mxfp4);              // expected-error {{'__mxfp8' cannot be used as a type}} expected-error {{'__mxfp4' cannot be used as a type}}
  operator __nvfp4() const;             // expected-error {{'__nvfp4' cannot be used as a type}}
};

__mxfp8 operator""_mx(long double);     // expected-error {{'__mxfp8' cannot be used as a type}}

// bfloat16 is an ordinary scalar type.
__bf16 half = 1.5f;
Box<__bf16> half_box;
