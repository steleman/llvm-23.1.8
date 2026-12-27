// The bfloat16 products of the mxfp dialect, written in the tilescale
// dialect and lowered to loops, against the same products computed by the
// libmxfp runtime library on the processor: the same bits.

// As loops; no runtime library is loaded.
// RUN: mlir-opt %s --mxfp-decompose-to-tilescale --convert-tilescale-to-loops \
// RUN:   --mxfp-lower-to-runtime-calls --test-lower-to-llvm -o %t.loops.mlir
// RUN: not grep mxfp_rt %t.loops.mlir
// RUN: mlir-runner %t.loops.mlir -e main -entry-point-result=void \
// RUN:   -shared-libs=%mlir_runner_utils,%mlir_c_runner_utils | FileCheck %s

// With the runtime library, where there is one.
// RUN: %if mxfp-runtime %{ mlir-opt %s --mxfp-lower-to-runtime-calls \
// RUN:   --test-lower-to-llvm -o %t.rt.mlir %}
// RUN: %if mxfp-runtime %{ grep -q mxfp_rt_bf16_matmul_f32 %t.rt.mlir %}
// RUN: %if mxfp-runtime %{ mlir-runner %t.rt.mlir -e main \
// RUN:   -entry-point-result=void \
// RUN:   -shared-libs=%mlir_mxfp_runtime,%mlir_runner_utils,%mlir_c_runner_utils \
// RUN:   | FileCheck %s %}

func.func private @printI64(i64)
func.func private @printNewline()

// The bits of a value, so that the last one counts.
func.func @bits(%v: f32) {
  %b = arith.bitcast %v : f32 to i32
  %w = arith.extui %b : i32 to i64
  call @printI64(%w) : (i64) -> ()
  call @printNewline() : () -> ()
  return
}

func.func @print(%c: memref<6x5xf32>) {
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %c4 = arith.constant 4 : index
  %c5 = arith.constant 5 : index
  %v0 = memref.load %c[%c0, %c0] : memref<6x5xf32>
  call @bits(%v0) : (f32) -> ()
  %v1 = memref.load %c[%c3, %c2] : memref<6x5xf32>
  call @bits(%v1) : (f32) -> ()
  %v2 = memref.load %c[%c5, %c4] : memref<6x5xf32>
  call @bits(%v2) : (f32) -> ()
  return
}

// A value for row i and column k of an operand: magnitudes from 3^0 to
// 3^6 along a row, so that the sums are not exact in single precision.
func.func @value(%i: index, %k: index, %step: index) -> bf16 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c7 = arith.constant 7 : index
  %c613 = arith.constant 613 : index
  %a = arith.muli %i, %step : index
  %kk = arith.muli %k, %k : index
  %b = arith.muli %kk, %c7 : index
  %s0 = arith.addi %a, %b : index
  %s1 = arith.addi %s0, %k : index
  %r = arith.remui %s1, %c613 : index
  %ri = arith.index_cast %r : index to i32
  %c306 = arith.constant 306 : i32
  %centered = arith.subi %ri, %c306 : i32
  %f = arith.sitofp %centered : i32 to f32
  %e = arith.remui %k, %c7 : index
  %three = arith.constant 3.0 : f32
  %one = arith.constant 1.0 : f32
  %p = scf.for %x = %c0 to %e step %c1 iter_args(%acc = %one) -> (f32) {
    %next = arith.mulf %acc, %three : f32
    scf.yield %next : f32
  }
  %unit = arith.constant 0.0137 : f32
  %f1 = arith.mulf %f, %unit : f32
  %v = arith.mulf %f1, %p : f32
  %h = arith.truncf %v : f32 to bf16
  return %h : bf16
}

func.func @main() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c5 = arith.constant 5 : index
  %c6 = arith.constant 6 : index
  %c17 = arith.constant 17 : index
  %c29 = arith.constant 29 : index
  %c100 = arith.constant 100 : index
  // 100 columns: three groups of 32 and a short one.  b is the same matrix
  // as bt, the other way round.
  %a = memref.alloc() : memref<6x100xbf16>
  %bt = memref.alloc() : memref<5x100xbf16>
  %b = memref.alloc() : memref<100x5xbf16>
  %c = memref.alloc() : memref<6x5xf32>
  scf.for %k = %c0 to %c100 step %c1 {
    scf.for %i = %c0 to %c6 step %c1 {
      %x = func.call @value(%i, %k, %c17) : (index, index, index) -> bf16
      memref.store %x, %a[%i, %k] : memref<6x100xbf16>
    }
    scf.for %j = %c0 to %c5 step %c1 {
      %y = func.call @value(%j, %k, %c29) : (index, index, index) -> bf16
      memref.store %y, %bt[%j, %k] : memref<5x100xbf16>
      memref.store %y, %b[%k, %j] : memref<100x5xbf16>
    }
  }

  // Three entries of a * transpose(bt), then the same three of a * b.
  // CHECK:      {{^}}1276265008{{$}}
  // CHECK-NEXT: {{^}}1275332054{{$}}
  // CHECK-NEXT: {{^}}1276108238{{$}}
  // CHECK-NEXT: {{^}}1276265008{{$}}
  // CHECK-NEXT: {{^}}1275332054{{$}}
  // CHECK-NEXT: {{^}}1276108238{{$}}
  mxfp.bf16_matmul_transposed %a, %bt into %c
      : memref<6x100xbf16>, memref<5x100xbf16>, memref<6x5xf32>
  call @print(%c) : (memref<6x5xf32>) -> ()
  mxfp.bf16_matmul %a, %b into %c
      : memref<6x100xbf16>, memref<100x5xbf16>, memref<6x5xf32>
  call @print(%c) : (memref<6x5xf32>) -> ()

  memref.dealloc %a : memref<6x100xbf16>
  memref.dealloc %bt : memref<5x100xbf16>
  memref.dealloc %b : memref<100x5xbf16>
  memref.dealloc %c : memref<6x5xf32>
  return
}
