// The conversions of the mxfp dialect, written as tiles and scales and
// lowered to loops, against the same conversions done by the libmxfp
// runtime library: the bytes are the same.

// As loops; no runtime library is loaded.
// RUN: mlir-opt %s --mxfp-decompose-to-tilescale --convert-tilescale-to-loops \
// RUN:   --mxfp-lower-to-runtime-calls --test-lower-to-llvm -o %t.loops.mlir
// RUN: not grep mxfp_rt %t.loops.mlir
// RUN: mlir-runner %t.loops.mlir -e main -entry-point-result=void \
// RUN:   -shared-libs=%mlir_runner_utils,%mlir_c_runner_utils | FileCheck %s

// With the runtime library, where there is one.
// RUN: %if mxfp-runtime %{ mlir-opt %s --mxfp-lower-to-runtime-calls \
// RUN:   --test-lower-to-llvm -o %t.rt.mlir %}
// RUN: %if mxfp-runtime %{ grep -q mxfp_rt_quantize_f32 %t.rt.mlir %}
// RUN: %if mxfp-runtime %{ mlir-runner %t.rt.mlir -e main \
// RUN:   -entry-point-result=void \
// RUN:   -shared-libs=%mlir_mxfp_runtime,%mlir_runner_utils,%mlir_c_runner_utils \
// RUN:   | FileCheck %s %}

func.func private @printI64(i64)
func.func private @printF32(f32)
func.func private @printNewline()

// A sum over the bytes that depends on where each one is.
func.func @checksum(%bytes: memref<?xi8>) -> i64 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0 : i64
  %k = arith.constant 1000003 : i64
  %n = memref.dim %bytes, %c0 : memref<?xi8>
  %sum = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zero) -> (i64) {
    %b = memref.load %bytes[%i] : memref<?xi8>
    %wide = arith.extui %b : i8 to i64
    %scaled = arith.muli %acc, %k : i64
    %next = arith.addi %scaled, %wide : i64
    %one = arith.constant 1 : i64
    %next1 = arith.addi %next, %one : i64
    scf.yield %next1 : i64
  }
  return %sum : i64
}

func.func @print(%data: memref<?xi8>, %scales: memref<?xi8>, %global: f32,
                 %values: memref<9x70xf32>) {
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5 : index
  %c8 = arith.constant 8 : index
  %c33 = arith.constant 33 : index
  %c69 = arith.constant 69 : index
  %d = call @checksum(%data) : (memref<?xi8>) -> i64
  call @printI64(%d) : (i64) -> ()
  call @printNewline() : () -> ()
  %s = call @checksum(%scales) : (memref<?xi8>) -> i64
  call @printI64(%s) : (i64) -> ()
  call @printNewline() : () -> ()
  call @printF32(%global) : (f32) -> ()
  call @printNewline() : () -> ()
  %v0 = memref.load %values[%c0, %c0] : memref<9x70xf32>
  call @printF32(%v0) : (f32) -> ()
  call @printNewline() : () -> ()
  %v1 = memref.load %values[%c5, %c33] : memref<9x70xf32>
  call @printF32(%v1) : (f32) -> ()
  call @printNewline() : () -> ()
  %v2 = memref.load %values[%c8, %c69] : memref<9x70xf32>
  call @printF32(%v2) : (f32) -> ()
  call @printNewline() : () -> ()
  return
}

func.func @main() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c9 = arith.constant 9 : index
  %c70 = arith.constant 70 : index
  %x = memref.alloc() : memref<9x70xf32>
  %y = memref.alloc() : memref<9x70xf32>
  // Nine rows of 70: blocks that are short at the end of a row, rows that
  // do not fill the last group of four, magnitudes that differ by rows.
  scf.for %i = %c0 to %c9 step %c1 {
    scf.for %j = %c0 to %c70 step %c1 {
      %c11 = arith.constant 11 : index
      %c37 = arith.constant 37 : index
      %c1021 = arith.constant 1021 : index
      %a = arith.muli %i, %c37 : index
      %jj = arith.muli %j, %j : index
      %b = arith.muli %jj, %c11 : index
      %ij = arith.muli %i, %j : index
      %s0 = arith.addi %a, %b : index
      %s1 = arith.addi %s0, %ij : index
      %m = arith.remui %s1, %c1021 : index
      %mi = arith.index_cast %m : index to i32
      %c510 = arith.constant 510 : i32
      %centered = arith.subi %mi, %c510 : i32
      %f = arith.sitofp %centered : i32 to f32
      %ii = arith.index_cast %i : index to i32
      %one = arith.constant 1 : i32
      %i1 = arith.addi %ii, %one : i32
      %row = arith.sitofp %i1 : i32 to f32
      %unit = arith.constant 0.0173 : f32
      %f1 = arith.mulf %f, %unit : f32
      %v = arith.mulf %f1, %row : f32
      memref.store %v, %x[%i, %j] : memref<9x70xf32>
    }
  }

  // NVFP4, scales shared by four rows: 35 bytes and 5 scales a row.
  %d0 = memref.alloc() : memref<315xi8>
  %s0 = memref.alloc() : memref<45xi8>
  %m0 = mxfp.quantize %x into %d0, %s0 tile_rows(4)
      : memref<9x70xf32>, memref<315xi8>, memref<45xi8>
        to !mxfp.matrix<nvfp4, 9x70>
  %g0 = mxfp.global_scale %m0 : !mxfp.matrix<nvfp4, 9x70>
  mxfp.dequantize %m0 into %y : !mxfp.matrix<nvfp4, 9x70>, memref<9x70xf32>
  %d0d = memref.cast %d0 : memref<315xi8> to memref<?xi8>
  %s0d = memref.cast %s0 : memref<45xi8> to memref<?xi8>
  // The checksums of the data and of the scales, the global scale, and
  // three values read back.
  // CHECK:      {{^}}-458292634732955320{{$}}
  // CHECK-NEXT: {{^}}8141390747445561817{{$}}
  // CHECK-NEXT: {{^}}0.0289041{{$}}
  // CHECK-NEXT: {{^}}-9.01809{{$}}
  // CHECK-NEXT: {{^}}-40.697{{$}}
  // CHECK-NEXT: {{^}}-66.5951{{$}}
  call @print(%d0d, %s0d, %g0, %y)
      : (memref<?xi8>, memref<?xi8>, f32, memref<9x70xf32>) -> ()

  // MXFP8 with E5M2, stochastic rounding: 70 bytes and 3 scales a row.
  %d1 = memref.alloc() : memref<630xi8>
  %s1 = memref.alloc() : memref<27xi8>
  %seed = arith.constant 20261227 : i64
  %m1 = mxfp.quantize %x into %d1, %s1 stochastic(%seed)
      : memref<9x70xf32>, memref<630xi8>, memref<27xi8>
        to !mxfp.matrix<mxfp8_e5m2, 9x70>
  %g1 = mxfp.global_scale %m1 : !mxfp.matrix<mxfp8_e5m2, 9x70>
  mxfp.dequantize %m1 into %y
      : !mxfp.matrix<mxfp8_e5m2, 9x70>, memref<9x70xf32>
  %d1d = memref.cast %d1 : memref<630xi8> to memref<?xi8>
  %s1d = memref.cast %s1 : memref<27xi8> to memref<?xi8>
  // CHECK-NEXT: {{^}}1922645563732107888{{$}}
  // CHECK-NEXT: {{^}}8232154231824829118{{$}}
  // CHECK-NEXT: {{^}}1{{$}}
  // CHECK-NEXT: {{^}}-8{{$}}
  // CHECK-NEXT: {{^}}-48{{$}}
  // CHECK-NEXT: {{^}}-56{{$}}
  call @print(%d1d, %s1d, %g1, %y)
      : (memref<?xi8>, memref<?xi8>, f32, memref<9x70xf32>) -> ()

  // FP8 with E4M3 and one scale for the matrix; no block scales.
  %s2 = memref.alloc() : memref<0xi8>
  %m2 = mxfp.quantize %x into %d1, %s2
      : memref<9x70xf32>, memref<630xi8>, memref<0xi8>
        to !mxfp.matrix<fp8_e4m3, 9x70>
  %g2 = mxfp.global_scale %m2 : !mxfp.matrix<fp8_e4m3, 9x70>
  mxfp.dequantize %m2 into %y : !mxfp.matrix<fp8_e4m3, 9x70>, memref<9x70xf32>
  %s2d = memref.cast %s2 : memref<0xi8> to memref<?xi8>
  // CHECK-NEXT: {{^}}-1045208833314357705{{$}}
  // CHECK-NEXT: {{^}}0{{$}}
  // CHECK-NEXT: {{^}}0.173425{{$}}
  // CHECK-NEXT: {{^}}-9.01809{{$}}
  // CHECK-NEXT: {{^}}-44.3967{{$}}
  // CHECK-NEXT: {{^}}-61.0455{{$}}
  call @print(%d1d, %s2d, %g2, %y)
      : (memref<?xi8>, memref<?xi8>, f32, memref<9x70xf32>) -> ()

  memref.dealloc %x : memref<9x70xf32>
  memref.dealloc %y : memref<9x70xf32>
  memref.dealloc %d0 : memref<315xi8>
  memref.dealloc %s0 : memref<45xi8>
  memref.dealloc %d1 : memref<630xi8>
  memref.dealloc %s1 : memref<27xi8>
  memref.dealloc %s2 : memref<0xi8>
  return
}
