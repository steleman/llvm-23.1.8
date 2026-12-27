// REQUIRES: mxfp-cuda-runtime

// The same program, compiled once, run on the processor and then on a
// graphics processor. The only difference between the two runs is that
// libmxfp_cuda is loaded for the second.

// RUN: mlir-opt %s --mxfp-lower-to-runtime-calls --test-lower-to-llvm -o %t.mlir

// RUN: env MXFP_RT_VERBOSE=1 mlir-runner %t.mlir -e main \
// RUN:   -entry-point-result=void \
// RUN:   -shared-libs=%mlir_mxfp_runtime,%mlir_runner_utils,%mlir_c_runner_utils \
// RUN:   2>&1 | FileCheck %s --implicit-check-not=libmxfp_cuda

// RUN: env MXFP_RT_VERBOSE=1 mlir-runner %t.mlir -e main \
// RUN:   -entry-point-result=void \
// RUN:   -shared-libs=%mlir_mxfp_cuda_runtime,%mlir_mxfp_runtime,%mlir_runner_utils,%mlir_c_runner_utils \
// RUN:   2>&1 | FileCheck %s --check-prefixes=GPU,CHECK

// Two 128 x 256 matrices of the values 0, 0.5, 1 and 1.5. With the largest
// magnitude 1.5 in every block, MXFP4 holds them exactly, and every dot
// product is a sum of multiples of a quarter far below 2^24, which a float
// holds exactly whatever the order of the additions. The results are
// therefore the same on a processor and on a GPU, to the last bit, and can
// be checked as text.

func.func private @printF32(f32)
func.func private @printF64(f64)
func.func private @printNewline()

func.func @fill(%m: memref<128x256xf32>, %step: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c128 = arith.constant 128 : index
  %c256 = arith.constant 256 : index
  %half = arith.constant 0.5 : f32
  scf.for %i = %c0 to %c128 step %c1 {
    scf.for %j = %c0 to %c256 step %c1 {
      // ((i * step + j) mod 4) / 2
      %a = arith.muli %i, %step : index
      %b = arith.addi %a, %j : index
      %c = arith.remui %b, %c4 : index
      %ci = arith.index_cast %c : index to i32
      %cf = arith.sitofp %ci : i32 to f32
      %v = arith.mulf %cf, %half : f32
      memref.store %v, %m[%i, %j] : memref<128x256xf32>
    }
  }
  return
}

func.func @main() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %c5 = arith.constant 5 : index
  %c77 = arith.constant 77 : index
  %c127 = arith.constant 127 : index
  %c128 = arith.constant 128 : index
  %a = memref.alloc() : memref<128x256xf32>
  %b = memref.alloc() : memref<128x256xf32>
  %c = memref.alloc() : memref<128x128xf32>
  // 128 rows of 256 four-bit elements, and of 8 blocks of 32.
  %adata = memref.alloc() : memref<16384xi8>
  %ascales = memref.alloc() : memref<1024xi8>
  %bdata = memref.alloc() : memref<16384xi8>
  %bscales = memref.alloc() : memref<1024xi8>
  call @fill(%a, %c1) : (memref<128x256xf32>, index) -> ()
  call @fill(%b, %c3) : (memref<128x256xf32>, index) -> ()

  %ma = mxfp.quantize %a into %adata, %ascales
      : memref<128x256xf32>, memref<16384xi8>, memref<1024xi8>
        to !mxfp.matrix<mxfp4, 128x256>
  %mb = mxfp.quantize %b into %bdata, %bscales
      : memref<128x256xf32>, memref<16384xi8>, memref<1024xi8>
        to !mxfp.matrix<mxfp4, 128x256>

  // 128 * 128 * 256 element products: enough for the GPU to take it.
  // GPU: libmxfp_cuda: 128 x 128 x 256 product of mxfp4 and mxfp4: {{.+}}
  mxfp.matmul_transposed %ma, %mb into %c
      : !mxfp.matrix<mxfp4, 128x256>, !mxfp.matrix<mxfp4, 128x256>,
        memref<128x128xf32>

  // CHECK: 224
  // CHECK-NEXT: 96
  // CHECK-NEXT: 96
  %e0 = memref.load %c[%c0, %c0] : memref<128x128xf32>
  call @printF32(%e0) : (f32) -> ()
  call @printNewline() : () -> ()
  %e1 = memref.load %c[%c5, %c77] : memref<128x128xf32>
  call @printF32(%e1) : (f32) -> ()
  call @printNewline() : () -> ()
  %e2 = memref.load %c[%c127, %c127] : memref<128x128xf32>
  call @printF32(%e2) : (f32) -> ()
  call @printNewline() : () -> ()

  // The sum of all the results, in double.
  // CHECK-NEXT: 2.3593e+06
  %zero = arith.constant 0.0 : f64
  %sum = scf.for %i = %c0 to %c128 step %c1 iter_args(%s0 = %zero) -> (f64) {
    %s2 = scf.for %j = %c0 to %c128 step %c1 iter_args(%s1 = %s0) -> (f64) {
      %x = memref.load %c[%i, %j] : memref<128x128xf32>
      %xd = arith.extf %x : f32 to f64
      %s = arith.addf %s1, %xd : f64
      scf.yield %s : f64
    }
    scf.yield %s2 : f64
  }
  call @printF64(%sum) : (f64) -> ()
  call @printNewline() : () -> ()

  memref.dealloc %a : memref<128x256xf32>
  memref.dealloc %b : memref<128x256xf32>
  memref.dealloc %c : memref<128x128xf32>
  memref.dealloc %adata : memref<16384xi8>
  memref.dealloc %ascales : memref<1024xi8>
  memref.dealloc %bdata : memref<16384xi8>
  memref.dealloc %bscales : memref<1024xi8>
  return
}
