// REQUIRES: mxfp-runtime

// RUN: mlir-opt %s --mxfp-lower-to-runtime-calls --test-lower-to-llvm | \
// RUN: mlir-runner -e main -entry-point-result=void \
// RUN:   -shared-libs=%mlir_mxfp_runtime,%mlir_runner_utils,%mlir_c_runner_utils | \
// RUN: FileCheck %s

// Quantizes a 2 x 32 matrix to NVFP4, decodes it again, multiplies it by
// itself and takes dot products, through the mxfp dialect and the libmxfp
// runtime. The expected values are those of the same steps written in C
// against the library.

func.func private @printMemrefF32(memref<*xf32>)
func.func private @printF32(f32)
func.func private @printNewline()

// A matrix as a function argument: the square of the norm of a row.
func.func @row_norm_squared(%m: !mxfp.matrix<nvfp4, ?x?>, %row: index) -> f32 {
  %d = mxfp.dot %m[%row], %m[%row]
      : !mxfp.matrix<nvfp4, ?x?>, !mxfp.matrix<nvfp4, ?x?>
  return %d : f32
}

func.func @main() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c32 = arith.constant 32 : index
  %src = memref.alloc() : memref<2x32xf32>
  %dec = memref.alloc() : memref<2x32xf32>
  %prod = memref.alloc() : memref<2x2xf32>
  // 2 rows of 32 four-bit elements, and of 2 blocks of 16.
  %data = memref.alloc() : memref<32xi8>
  %scales = memref.alloc() : memref<4xi8>

  // src[i][j] = (j - 12) / 4 * (i + 1)
  scf.for %i = %c0 to %c2 step %c1 {
    scf.for %j = %c0 to %c32 step %c1 {
      %ji = arith.index_cast %j : index to i32
      %ii = arith.index_cast %i : index to i32
      %jf = arith.sitofp %ji : i32 to f32
      %if = arith.sitofp %ii : i32 to f32
      %twelve = arith.constant 12.0 : f32
      %quarter = arith.constant 0.25 : f32
      %one = arith.constant 1.0 : f32
      %a = arith.subf %jf, %twelve : f32
      %b = arith.mulf %a, %quarter : f32
      %c = arith.addf %if, %one : f32
      %v = arith.mulf %b, %c : f32
      memref.store %v, %src[%i, %j] : memref<2x32xf32>
    }
  }

  %m = mxfp.quantize %src into %data, %scales
      : memref<2x32xf32>, memref<32xi8>, memref<4xi8>
        to !mxfp.matrix<nvfp4, 2x32>

  // The largest magnitude is 9.5, so the global scale is 9.5 / (6 * 448).
  // CHECK: 0.00353423
  %g = mxfp.global_scale %m : !mxfp.matrix<nvfp4, 2x32>
  call @printF32(%g) : (f32) -> ()
  call @printNewline() : () -> ()

  // Each block of 16 has its own scale: the steps of the first are finer
  // than those of the second.
  // CHECK: sizes = [2, 32]
  // CHECK-NEXT: {{\[}}[-3.05357, -3.05357, -2.03571, -2.03571, -2.03571, -1.52679, -1.52679, -1.01786, -1.01786, -0.763393, -0.508929, -0.254464, 0, 0.254464, 0.508929, 0.763393, 1.1875, 1.1875, 1.58333, 1.58333, 2.375, 2.375, 2.375, 2.375, 3.16667, 3.16667, 3.16667, 3.16667, 4.75, 4.75, 4.75, 4.75],
  // CHECK-NEXT: [-6.10714, -6.10714, -4.07143, -4.07143, -4.07143, -3.05357, -3.05357, -2.03571, -2.03571, -1.52679, -1.01786, -0.508929, 0, 0.508929, 1.01786, 1.52679, 2.375, 2.375, 3.16667, 3.16667, 4.75, 4.75, 4.75, 4.75, 6.33333, 6.33333, 6.33333, 6.33333, 9.5, 9.5, 9.5, 9.5]]
  mxfp.dequantize %m into %dec : !mxfp.matrix<nvfp4, 2x32>, memref<2x32xf32>
  %dec_u = memref.cast %dec : memref<2x32xf32> to memref<*xf32>
  call @printMemrefF32(%dec_u) : (memref<*xf32>) -> ()

  // CHECK: sizes = [2, 2]
  // CHECK-NEXT: {{\[}}[200.386, 400.772],
  // CHECK-NEXT: [400.772, 801.544]]
  mxfp.matmul_transposed %m, %m into %prod
      : !mxfp.matrix<nvfp4, 2x32>, !mxfp.matrix<nvfp4, 2x32>, memref<2x2xf32>
  %prod_u = memref.cast %prod : memref<2x2xf32> to memref<*xf32>
  call @printMemrefF32(%prod_u) : (memref<*xf32>) -> ()

  // CHECK: 400.772
  %d = mxfp.dot %m[%c0], %m[%c1]
      : !mxfp.matrix<nvfp4, 2x32>, !mxfp.matrix<nvfp4, 2x32>
  call @printF32(%d) : (f32) -> ()
  call @printNewline() : () -> ()

  // The same matrix again from its buffers, with dynamic sizes, passed to a
  // function.
  // CHECK: 801.544
  %p = mxfp.pack %data, %scales, %g [%c2, %c32]
      : memref<32xi8>, memref<4xi8> to !mxfp.matrix<nvfp4, ?x?>
  %n = call @row_norm_squared(%p, %c1)
      : (!mxfp.matrix<nvfp4, ?x?>, index) -> f32
  call @printF32(%n) : (f32) -> ()
  call @printNewline() : () -> ()

  memref.dealloc %src : memref<2x32xf32>
  memref.dealloc %dec : memref<2x32xf32>
  memref.dealloc %prod : memref<2x2xf32>
  memref.dealloc %data : memref<32xi8>
  memref.dealloc %scales : memref<4xi8>
  return
}
