// The ordinary product a * b: the second operand quantized down its columns
// with mxfp.quantize ... transposed, written in the tilescale dialect and
// lowered to loops, against the libmxfp runtime library on the processor:
// the same bits.

// As loops; no runtime library is loaded.
// RUN: mlir-opt %s --mxfp-decompose-to-tilescale --convert-tilescale-to-loops \
// RUN:   --mxfp-lower-to-runtime-calls --test-lower-to-llvm -o %t.loops.mlir
// RUN: not grep mxfp_rt %t.loops.mlir
// RUN: mlir-runner %t.loops.mlir -e main -entry-point-result=void \
// RUN:   -shared-libs=%mlir_runner_utils,%mlir_c_runner_utils | FileCheck %s

// With the runtime library, where there is one.
// RUN: %if mxfp-runtime %{ mlir-opt %s --mxfp-lower-to-runtime-calls \
// RUN:   --test-lower-to-llvm -o %t.rt.mlir %}
// RUN: %if mxfp-runtime %{ grep -q mxfp_rt_quantize_transposed_f32 %t.rt.mlir %}
// RUN: %if mxfp-runtime %{ mlir-runner %t.rt.mlir -e main \
// RUN:   -entry-point-result=void \
// RUN:   -shared-libs=%mlir_mxfp_runtime,%mlir_runner_utils,%mlir_c_runner_utils \
// RUN:   | FileCheck %s %}

func.func private @printI64(i64)
func.func private @printNewline()

// Values of very different magnitudes along a row, so that the scales of
// the blocks differ and the sums are not exact in single precision.
func.func @fill(%m: memref<?x?xf32>, %step: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %rows = memref.dim %m, %c0 : memref<?x?xf32>
  %cols = memref.dim %m, %c1 : memref<?x?xf32>
  scf.for %i = %c0 to %rows step %c1 {
    scf.for %j = %c0 to %cols step %c1 {
      %c7 = arith.constant 7 : index
      %c613 = arith.constant 613 : index
      %a = arith.muli %i, %step : index
      %jj = arith.muli %j, %j : index
      %b = arith.muli %jj, %c7 : index
      %s0 = arith.addi %a, %b : index
      %s1 = arith.addi %s0, %j : index
      %r = arith.remui %s1, %c613 : index
      %ri = arith.index_cast %r : index to i32
      %c306 = arith.constant 306 : i32
      %centered = arith.subi %ri, %c306 : i32
      %f = arith.sitofp %centered : i32 to f32
      // Times 3^(j mod 5): up to 81.
      %c5 = arith.constant 5 : index
      %e = arith.remui %j, %c5 : index
      %three = arith.constant 3.0 : f32
      %one = arith.constant 1.0 : f32
      %p = scf.for %k = %c0 to %e step %c1 iter_args(%acc = %one) -> (f32) {
        %next = arith.mulf %acc, %three : f32
        scf.yield %next : f32
      }
      %unit = arith.constant 0.0137 : f32
      %f1 = arith.mulf %f, %unit : f32
      %v = arith.mulf %f1, %p : f32
      memref.store %v, %m[%i, %j] : memref<?x?xf32>
    }
  }
  return
}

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

func.func @main() {
  %c17 = arith.constant 17 : index
  %c29 = arith.constant 29 : index
  // a is 6 x 100 and b is 100 x 5: c = a * b is 6 x 5.
  %a = memref.alloc() : memref<6x100xf32>
  %b = memref.alloc() : memref<100x5xf32>
  %c = memref.alloc() : memref<6x5xf32>
  %ad = memref.cast %a : memref<6x100xf32> to memref<?x?xf32>
  %bd = memref.cast %b : memref<100x5xf32> to memref<?x?xf32>
  call @fill(%ad, %c17) : (memref<?x?xf32>, index) -> ()
  call @fill(%bd, %c29) : (memref<?x?xf32>, index) -> ()

  // NVFP4: a by rows, b down its columns, which makes 5 rows of 100.
  %d0 = memref.alloc() : memref<300xi8>
  %s0 = memref.alloc() : memref<42xi8>
  %d1 = memref.alloc() : memref<250xi8>
  %s1 = memref.alloc() : memref<35xi8>
  %m0 = mxfp.quantize %a into %d0, %s0
      : memref<6x100xf32>, memref<300xi8>, memref<42xi8>
        to !mxfp.matrix<nvfp4, 6x100>
  %m1 = mxfp.quantize %b into %d1, %s1 transposed
      : memref<100x5xf32>, memref<250xi8>, memref<35xi8>
        to !mxfp.matrix<nvfp4, 5x100>
  mxfp.matmul_transposed %m0, %m1 into %c
      : !mxfp.matrix<nvfp4, 6x100>, !mxfp.matrix<nvfp4, 5x100>,
        memref<6x5xf32>
  // CHECK:      {{^}}1143104426{{$}}
  // CHECK-NEXT: {{^}}3328092747{{$}}
  // CHECK-NEXT: {{^}}1204425595{{$}}
  call @print(%c) : (memref<6x5xf32>) -> ()

  // Blocks of 32: a as MXFP4, and b as MXFP8 with E5M2 elements, with
  // stochastic rounding and scales shared by two rows of the transpose.
  %s2 = memref.alloc() : memref<24xi8>
  %d3 = memref.alloc() : memref<500xi8>
  %s3 = memref.alloc() : memref<20xi8>
  %seed = arith.constant 20261227 : i64
  %m2 = mxfp.quantize %a into %d0, %s2
      : memref<6x100xf32>, memref<300xi8>, memref<24xi8>
        to !mxfp.matrix<mxfp4, 6x100>
  %m3 = mxfp.quantize %b into %d3, %s3 stochastic(%seed) tile_rows(2) transposed
      : memref<100x5xf32>, memref<500xi8>, memref<20xi8>
        to !mxfp.matrix<mxfp8_e5m2, 5x100>
  mxfp.matmul_transposed %m2, %m3 into %c
      : !mxfp.matrix<mxfp4, 6x100>, !mxfp.matrix<mxfp8_e5m2, 5x100>,
        memref<6x5xf32>
  // CHECK-NEXT: {{^}}3282786304{{$}}
  // CHECK-NEXT: {{^}}3325375488{{$}}
  // CHECK-NEXT: {{^}}1206145024{{$}}
  call @print(%c) : (memref<6x5xf32>) -> ()

  memref.dealloc %a : memref<6x100xf32>
  memref.dealloc %b : memref<100x5xf32>
  memref.dealloc %c : memref<6x5xf32>
  memref.dealloc %d0 : memref<300xi8>
  memref.dealloc %s0 : memref<42xi8>
  memref.dealloc %d1 : memref<250xi8>
  memref.dealloc %s1 : memref<35xi8>
  memref.dealloc %s2 : memref<24xi8>
  memref.dealloc %d3 : memref<500xi8>
  memref.dealloc %s3 : memref<20xi8>
  return
}
