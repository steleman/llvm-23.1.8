// REQUIRES: mxfp-runtime

// Two products in a row with nothing copied to host memory in between: the
// result of the first is quantized where it is and becomes an operand of the
// second. Without libmxfp_cuda all of it happens in the runtime's memory;
// with it, on the GPU.

// RUN: mlir-opt %s --mxfp-lower-to-runtime-calls --test-lower-to-llvm -o %t.mlir

// RUN: env MXFP_RT_VERBOSE=1 mlir-runner %t.mlir -e main \
// RUN:   -entry-point-result=void \
// RUN:   -shared-libs=%mlir_mxfp_runtime,%mlir_runner_utils,%mlir_c_runner_utils \
// RUN:   2>&1 | FileCheck %s --implicit-check-not=libmxfp_cuda

// RUN: %if mxfp-cuda-runtime %{ env MXFP_RT_VERBOSE=1 mlir-runner %t.mlir \
// RUN:   -e main -entry-point-result=void \
// RUN:   -shared-libs=%mlir_mxfp_cuda_runtime,%mlir_mxfp_runtime,%mlir_runner_utils,%mlir_c_runner_utils \
// RUN:   2>&1 | FileCheck %s --check-prefixes=ONGPU,CHECK %}

// x is 8 x 64 and w is 64 x 64, both of the values 0, 0.5, 1 and 1.5, which
// MXFP4 holds exactly. The first product, 8 x 64, has entries that are
// multiples of a quarter; quantized to MXFP8 they are rounded, the same way
// on a processor and on a GPU, since the quantized bytes are the same. The
// second product then sums values that are exact in a float in any order
// (multiples of 2^-7 or coarser, far below 2^24), so both runs print the same
// text.

func.func private @printF32(f32)
func.func private @printNewline()

func.func @fill(%m: memref<?x64xf32>, %step: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c64 = arith.constant 64 : index
  %rows = memref.dim %m, %c0 : memref<?x64xf32>
  %half = arith.constant 0.5 : f32
  scf.for %i = %c0 to %rows step %c1 {
    scf.for %j = %c0 to %c64 step %c1 {
      %a = arith.muli %i, %step : index
      %b = arith.addi %a, %j : index
      %c = arith.remui %b, %c4 : index
      %ci = arith.index_cast %c : index to i32
      %cf = arith.sitofp %ci : i32 to f32
      %v = arith.mulf %cf, %half : f32
      memref.store %v, %m[%i, %j] : memref<?x64xf32>
    }
  }
  return
}

func.func @main() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %c5 = arith.constant 5 : index
  %c7 = arith.constant 7 : index
  %c63 = arith.constant 63 : index
  %xf = memref.alloc() : memref<8x64xf32>
  %wf = memref.alloc() : memref<64x64xf32>
  %out = memref.alloc() : memref<8x64xf32>
  %xdata = memref.alloc() : memref<256xi8>
  %xscales = memref.alloc() : memref<16xi8>
  %wdata = memref.alloc() : memref<2048xi8>
  %wscales = memref.alloc() : memref<128xi8>
  %xd = memref.cast %xf : memref<8x64xf32> to memref<?x64xf32>
  %wd = memref.cast %wf : memref<64x64xf32> to memref<?x64xf32>
  call @fill(%xd, %c1) : (memref<?x64xf32>, index) -> ()
  call @fill(%wd, %c3) : (memref<?x64xf32>, index) -> ()
  %mx = mxfp.quantize %xf into %xdata, %xscales
      : memref<8x64xf32>, memref<256xi8>, memref<16xi8>
        to !mxfp.matrix<mxfp4, 8x64>
  %mw = mxfp.quantize %wf into %wdata, %wscales
      : memref<64x64xf32>, memref<2048xi8>, memref<128xi8>
        to !mxfp.matrix<mxfp4, 64x64>
  %x = mxfp.to_device %mx
      : !mxfp.matrix<mxfp4, 8x64> to !mxfp.device_matrix<mxfp4, 8x64>
  %w = mxfp.to_device %mw
      : !mxfp.matrix<mxfp4, 64x64> to !mxfp.device_matrix<mxfp4, 64x64>

  // Everything below happens on the device. (The reports are on stderr,
  // which comes out before the buffered results.)
  // ONGPU: libmxfp_cuda: 8 x 64 x 64 product of mxfp4 and mxfp4 kept on the device
  // ONGPU-NEXT: libmxfp_cuda: 8 x 64 quantized to mxfp8-e4m3 on the device
  // ONGPU-NEXT: libmxfp_cuda: 64 x 64 x 64 product of mxfp4 and mxfp4 kept on the device
  // ONGPU-NEXT: libmxfp_cuda: 64 x 64 quantized to mxfp8-e4m3 on the device
  // ONGPU-NEXT: libmxfp_cuda: 8 x 64 x 64 product of mxfp8-e4m3 and mxfp8-e4m3 kept on the device
  %r1 = mxfp.device_matmul_transposed_keep %x, %w
      : !mxfp.device_matrix<mxfp4, 8x64>, !mxfp.device_matrix<mxfp4, 64x64>
        to !mxfp.device_values<8x64>
  // The first result becomes an operand, as MXFP8, where it is ...
  %h = mxfp.device_quantize %r1
      : !mxfp.device_values<8x64> to !mxfp.device_matrix<mxfp8_e4m3, 8x64>
  mxfp.release %r1 : !mxfp.device_values<8x64>
  // ... and so does a second weight matrix, made the same way from it, with
  // stochastic rounding and with scales shared down 16 rows: both give the
  // same bytes on a processor and on a GPU.
  %h2 = mxfp.device_matmul_transposed_keep %w, %w
      : !mxfp.device_matrix<mxfp4, 64x64>, !mxfp.device_matrix<mxfp4, 64x64>
        to !mxfp.device_values<64x64>
  %seed = arith.constant 2026 : i64
  %w2 = mxfp.device_quantize %h2 stochastic(%seed) tile_rows(16)
      : !mxfp.device_values<64x64> to !mxfp.device_matrix<mxfp8_e4m3, 64x64>
  mxfp.release %h2 : !mxfp.device_values<64x64>
  %r2 = mxfp.device_matmul_transposed_keep %h, %w2
      : !mxfp.device_matrix<mxfp8_e4m3, 8x64>,
        !mxfp.device_matrix<mxfp8_e4m3, 64x64> to !mxfp.device_values<8x64>

  // Only the final result comes to host memory.
  mxfp.from_device %r2 into %out : !mxfp.device_values<8x64>, memref<8x64xf32>
  // CHECK: 92160
  // CHECK-NEXT: 92160
  // CHECK-NEXT: 75776
  %e0 = memref.load %out[%c0, %c0] : memref<8x64xf32>
  call @printF32(%e0) : (f32) -> ()
  call @printNewline() : () -> ()
  %e1 = memref.load %out[%c5, %c63] : memref<8x64xf32>
  call @printF32(%e1) : (f32) -> ()
  call @printNewline() : () -> ()
  %e2 = memref.load %out[%c7, %c3] : memref<8x64xf32>
  call @printF32(%e2) : (f32) -> ()
  call @printNewline() : () -> ()

  mxfp.release %r2 : !mxfp.device_values<8x64>
  mxfp.release %h : !mxfp.device_matrix<mxfp8_e4m3, 8x64>
  mxfp.release %w2 : !mxfp.device_matrix<mxfp8_e4m3, 64x64>
  mxfp.release %x : !mxfp.device_matrix<mxfp4, 8x64>
  mxfp.release %w : !mxfp.device_matrix<mxfp4, 64x64>
  memref.dealloc %xf : memref<8x64xf32>
  memref.dealloc %wf : memref<64x64xf32>
  memref.dealloc %out : memref<8x64xf32>
  memref.dealloc %xdata : memref<256xi8>
  memref.dealloc %xscales : memref<16xi8>
  memref.dealloc %wdata : memref<2048xi8>
  memref.dealloc %wscales : memref<128xi8>
  return
}
