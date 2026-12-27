// Products of the mxfp dialect, written as tiles and scales and lowered to
// loops, against the same products computed by the libmxfp runtime library
// on the processor: the same bits.

// As loops; no runtime library is loaded.
// RUN: mlir-opt %s --mxfp-decompose-to-tilescale --convert-tilescale-to-loops \
// RUN:   --mxfp-lower-to-runtime-calls --test-lower-to-llvm -o %t.loops.mlir
// RUN: not grep mxfp_rt %t.loops.mlir
// RUN: mlir-runner %t.loops.mlir -e main -entry-point-result=void \
// RUN:   -shared-libs=%mlir_runner_utils,%mlir_c_runner_utils | FileCheck %s

// With the runtime library, where there is one.
// RUN: %if mxfp-runtime %{ mlir-opt %s --mxfp-lower-to-runtime-calls \
// RUN:   --test-lower-to-llvm -o %t.rt.mlir %}
// RUN: %if mxfp-runtime %{ grep -q mxfp_rt_gemm_f32 %t.rt.mlir %}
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

func.func @print(%c: memref<6x5xf32>, %dot: f32) {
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
  call @bits(%dot) : (f32) -> ()
  return
}

func.func @main() {
  %c3 = arith.constant 3 : index
  %c2 = arith.constant 2 : index
  %c17 = arith.constant 17 : index
  %c29 = arith.constant 29 : index
  // 100 columns: three blocks of 32 and a short one, or six of 16 and one.
  %a = memref.alloc() : memref<6x100xf32>
  %b = memref.alloc() : memref<5x100xf32>
  %c = memref.alloc() : memref<6x5xf32>
  %ad = memref.cast %a : memref<6x100xf32> to memref<?x?xf32>
  %bd = memref.cast %b : memref<5x100xf32> to memref<?x?xf32>
  call @fill(%ad, %c17) : (memref<?x?xf32>, index) -> ()
  call @fill(%bd, %c29) : (memref<?x?xf32>, index) -> ()

  // NVFP4 with NVFP4: groups of 16, 50 bytes and 7 scales a row.
  %d0 = memref.alloc() : memref<300xi8>
  %s0 = memref.alloc() : memref<42xi8>
  %d1 = memref.alloc() : memref<250xi8>
  %s1 = memref.alloc() : memref<35xi8>
  %m0 = mxfp.quantize %a into %d0, %s0
      : memref<6x100xf32>, memref<300xi8>, memref<42xi8>
        to !mxfp.matrix<nvfp4, 6x100>
  %m1 = mxfp.quantize %b into %d1, %s1
      : memref<5x100xf32>, memref<250xi8>, memref<35xi8>
        to !mxfp.matrix<nvfp4, 5x100>
  mxfp.matmul_transposed %m0, %m1 into %c
      : !mxfp.matrix<nvfp4, 6x100>, !mxfp.matrix<nvfp4, 5x100>,
        memref<6x5xf32>
  %dot0 = mxfp.dot %m0[%c3], %m1[%c2]
      : !mxfp.matrix<nvfp4, 6x100>, !mxfp.matrix<nvfp4, 5x100>
  // Three entries of the product; then the dot product of rows 3 and 2,
  // which is the second of them.
  // CHECK:      {{^}}1228507154{{$}}
  // CHECK-NEXT: {{^}}1228255753{{$}}
  // CHECK-NEXT: {{^}}1224486829{{$}}
  // CHECK-NEXT: {{^}}1228255753{{$}}
  call @print(%c, %dot0) : (memref<6x5xf32>, f32) -> ()

  // MXFP8 with E5M2 elements and MXFP4: different element formats in
  // blocks of 32; 100 and 50 bytes and 4 scales a row.
  %d2 = memref.alloc() : memref<600xi8>
  %s2 = memref.alloc() : memref<24xi8>
  %s3 = memref.alloc() : memref<20xi8>
  %m2 = mxfp.quantize %a into %d2, %s2
      : memref<6x100xf32>, memref<600xi8>, memref<24xi8>
        to !mxfp.matrix<mxfp8_e5m2, 6x100>
  %m3 = mxfp.quantize %b into %d1, %s3
      : memref<5x100xf32>, memref<250xi8>, memref<20xi8>
        to !mxfp.matrix<mxfp4, 5x100>
  mxfp.matmul_transposed %m2, %m3 into %c
      : !mxfp.matrix<mxfp8_e5m2, 6x100>, !mxfp.matrix<mxfp4, 5x100>,
        memref<6x5xf32>
  %dot1 = mxfp.dot %m2[%c3], %m3[%c2]
      : !mxfp.matrix<mxfp8_e5m2, 6x100>, !mxfp.matrix<mxfp4, 5x100>
  // CHECK-NEXT: {{^}}1227943936{{$}}
  // CHECK-NEXT: {{^}}1227812864{{$}}
  // CHECK-NEXT: {{^}}1223976960{{$}}
  // CHECK-NEXT: {{^}}1227812864{{$}}
  call @print(%c, %dot1) : (memref<6x5xf32>, f32) -> ()

  memref.dealloc %a : memref<6x100xf32>
  memref.dealloc %b : memref<5x100xf32>
  memref.dealloc %c : memref<6x5xf32>
  memref.dealloc %d0 : memref<300xi8>
  memref.dealloc %s0 : memref<42xi8>
  memref.dealloc %d1 : memref<250xi8>
  memref.dealloc %s1 : memref<35xi8>
  memref.dealloc %d2 : memref<600xi8>
  memref.dealloc %s2 : memref<24xi8>
  memref.dealloc %s3 : memref<20xi8>
  return
}
