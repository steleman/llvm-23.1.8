// REQUIRES: mxfp-runtime

// A matrix that is kept for products, and multiplied twice. Without
// libmxfp_cuda the runtime keeps it in host memory; with it, on the GPU,
// where the products then run without copying the operands again.

// RUN: mlir-opt %s --mxfp-lower-to-runtime-calls --test-lower-to-llvm -o %t.mlir

// RUN: env MXFP_RT_VERBOSE=1 mlir-runner %t.mlir -e main \
// RUN:   -entry-point-result=void \
// RUN:   -shared-libs=%mlir_mxfp_runtime,%mlir_runner_utils,%mlir_c_runner_utils \
// RUN:   2>&1 | FileCheck %s --implicit-check-not=libmxfp_cuda

// RUN: %if mxfp-cuda-runtime %{ env MXFP_RT_VERBOSE=1 mlir-runner %t.mlir \
// RUN:   -e main -entry-point-result=void \
// RUN:   -shared-libs=%mlir_mxfp_cuda_runtime,%mlir_mxfp_runtime,%mlir_runner_utils,%mlir_c_runner_utils \
// RUN:   2>&1 | FileCheck %s --check-prefixes=ONGPU,CHECK %}

// The matrices hold the values 0, 0.5, 1 and 1.5, which MXFP4 represents
// exactly, so that every result is exact in a float whatever the order of
// the additions and the two runs print the same text.

func.func private @printF32(f32)
func.func private @printNewline()

func.func @fill(%m: memref<8x64xf32>, %step: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %c64 = arith.constant 64 : index
  %half = arith.constant 0.5 : f32
  scf.for %i = %c0 to %c8 step %c1 {
    scf.for %j = %c0 to %c64 step %c1 {
      %a = arith.muli %i, %step : index
      %b = arith.addi %a, %j : index
      %c = arith.remui %b, %c4 : index
      %ci = arith.index_cast %c : index to i32
      %cf = arith.sitofp %ci : i32 to f32
      %v = arith.mulf %cf, %half : f32
      memref.store %v, %m[%i, %j] : memref<8x64xf32>
    }
  }
  return
}

// A device matrix as a function argument.
func.func @multiply(%x: !mxfp.device_matrix<mxfp4, 8x64>,
                    %w: !mxfp.device_matrix<mxfp4, 8x64>,
                    %c: memref<8x8xf32>) {
  mxfp.device_matmul_transposed %x, %w into %c
      : !mxfp.device_matrix<mxfp4, 8x64>, !mxfp.device_matrix<mxfp4, 8x64>,
        memref<8x8xf32>
  return
}

func.func @main() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %c7 = arith.constant 7 : index
  %a = memref.alloc() : memref<8x64xf32>
  %b = memref.alloc() : memref<8x64xf32>
  %c = memref.alloc() : memref<8x8xf32>
  // 8 rows of 64 four-bit elements, and of 2 blocks of 32.
  %adata = memref.alloc() : memref<256xi8>
  %ascales = memref.alloc() : memref<16xi8>
  %bdata = memref.alloc() : memref<256xi8>
  %bscales = memref.alloc() : memref<16xi8>
  call @fill(%a, %c1) : (memref<8x64xf32>, index) -> ()
  call @fill(%b, %c3) : (memref<8x64xf32>, index) -> ()
  %ma = mxfp.quantize %a into %adata, %ascales
      : memref<8x64xf32>, memref<256xi8>, memref<16xi8>
        to !mxfp.matrix<mxfp4, 8x64>
  %mb = mxfp.quantize %b into %bdata, %bscales
      : memref<8x64xf32>, memref<256xi8>, memref<16xi8>
        to !mxfp.matrix<mxfp4, 8x64>

  %x = mxfp.to_device %ma
      : !mxfp.matrix<mxfp4, 8x64> to !mxfp.device_matrix<mxfp4, 8x64>
  %w = mxfp.to_device %mb
      : !mxfp.matrix<mxfp4, 8x64> to !mxfp.device_matrix<mxfp4, 8x64>

  // Small as they are, products of matrices that are on the device run
  // there: both of the ones below. (The reports are on stderr, which comes
  // out before the buffered results.)
  // ONGPU-COUNT-2: libmxfp_cuda: 8 x 8 x 64 product of mxfp4 and mxfp4 on the device: {{.+}}
  // CHECK: 56
  // CHECK-NEXT: 24
  call @multiply(%x, %w, %c)
      : (!mxfp.device_matrix<mxfp4, 8x64>, !mxfp.device_matrix<mxfp4, 8x64>,
         memref<8x8xf32>) -> ()
  %e0 = memref.load %c[%c0, %c0] : memref<8x8xf32>
  call @printF32(%e0) : (f32) -> ()
  call @printNewline() : () -> ()
  %e1 = memref.load %c[%c3, %c7] : memref<8x8xf32>
  call @printF32(%e1) : (f32) -> ()
  call @printNewline() : () -> ()

  // The same operands again, the other way round, with nothing copied to
  // the device in between.
  // CHECK-NEXT: 24
  call @multiply(%w, %x, %c)
      : (!mxfp.device_matrix<mxfp4, 8x64>, !mxfp.device_matrix<mxfp4, 8x64>,
         memref<8x8xf32>) -> ()
  %e2 = memref.load %c[%c7, %c3] : memref<8x8xf32>
  call @printF32(%e2) : (f32) -> ()
  call @printNewline() : () -> ()

  mxfp.release %x : !mxfp.device_matrix<mxfp4, 8x64>
  mxfp.release %w : !mxfp.device_matrix<mxfp4, 8x64>
  memref.dealloc %a : memref<8x64xf32>
  memref.dealloc %b : memref<8x64xf32>
  memref.dealloc %c : memref<8x8xf32>
  memref.dealloc %adata : memref<256xi8>
  memref.dealloc %ascales : memref<16xi8>
  memref.dealloc %bdata : memref<256xi8>
  memref.dealloc %bscales : memref<16xi8>
  return
}
