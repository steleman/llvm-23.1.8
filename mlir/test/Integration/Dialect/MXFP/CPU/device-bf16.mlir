// REQUIRES: mxfp-runtime

// bfloat16 matrices that stay on the device through two products, the
// result of the first rounded to bfloat16 there; on the processor, and
// with libmxfp_cuda on the GPU.

// RUN: mlir-opt %s --mxfp-lower-to-runtime-calls --test-lower-to-llvm -o %t.mlir

// RUN: env MXFP_RT_VERBOSE=1 mlir-runner %t.mlir -e main \
// RUN:   -entry-point-result=void \
// RUN:   -shared-libs=%mlir_mxfp_runtime,%mlir_runner_utils,%mlir_c_runner_utils \
// RUN:   2>&1 | FileCheck %s --implicit-check-not=libmxfp_cuda

// RUN: %if mxfp-cuda-runtime %{ env MXFP_RT_VERBOSE=1 mlir-runner %t.mlir \
// RUN:   -e main -entry-point-result=void \
// RUN:   -shared-libs=%mlir_mxfp_cuda_runtime,%mlir_mxfp_runtime,%mlir_runner_utils,%mlir_c_runner_utils \
// RUN:   2>&1 | FileCheck %s --check-prefixes=ONGPU,CHECK %}

// a and b are 128 x 128 of zeros and ones. Every entry of r = a * b^T is a
// count of at most 128, which bfloat16 holds exactly, and every entry of
// r * r^T is an integer below 2^24, exact in a float in any order: the
// processor and the GPU print the same text, and the same as the products
// computed from memrefs in host memory.

func.func private @printF32(f32)
func.func private @printNewline()

func.func @value(%i: index, %j: index, %step: index) -> f32 {
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %a = arith.muli %i, %step : index
  %jj = arith.muli %j, %j : index
  %ij = arith.muli %i, %j : index
  %ij3 = arith.divui %ij, %c3 : index
  %b0 = arith.addi %a, %jj : index
  %b = arith.addi %b0, %ij3 : index
  %c = arith.remui %b, %c2 : index
  %ci = arith.index_cast %c : index to i32
  %v = arith.sitofp %ci : i32 to f32
  return %v : f32
}

func.func @main() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %c5 = arith.constant 5 : index
  %c77 = arith.constant 77 : index
  %c127 = arith.constant 127 : index
  %c128 = arith.constant 128 : index
  %a = memref.alloc() : memref<128x128xbf16>
  %b = memref.alloc() : memref<128x128xbf16>
  %r = memref.alloc() : memref<128x128xf32>
  %rh = memref.alloc() : memref<128x128xbf16>
  %want = memref.alloc() : memref<128x128xf32>
  %got = memref.alloc() : memref<128x128xf32>
  scf.for %i = %c0 to %c128 step %c1 {
    scf.for %j = %c0 to %c128 step %c1 {
      %x = func.call @value(%i, %j, %c1) : (index, index, index) -> f32
      %xh = arith.truncf %x : f32 to bf16
      memref.store %xh, %a[%i, %j] : memref<128x128xbf16>
      %y = func.call @value(%j, %i, %c3) : (index, index, index) -> f32
      %yh = arith.truncf %y : f32 to bf16
      memref.store %yh, %b[%i, %j] : memref<128x128xbf16>
    }
  }

  // In host memory, as the reference.  Too small for the GPU to be asked.
  mxfp.bf16_matmul_transposed %a, %b into %r
      : memref<128x128xbf16>, memref<128x128xbf16>, memref<128x128xf32>
  scf.for %i = %c0 to %c128 step %c1 {
    scf.for %j = %c0 to %c128 step %c1 {
      %x = memref.load %r[%i, %j] : memref<128x128xf32>
      %xh = arith.truncf %x : f32 to bf16
      memref.store %xh, %rh[%i, %j] : memref<128x128xbf16>
    }
  }
  mxfp.bf16_matmul_transposed %rh, %rh into %want
      : memref<128x128xbf16>, memref<128x128xbf16>, memref<128x128xf32>

  // ONGPU: libmxfp_cuda: 128 x 128 x 128 product of bfloat16 kept on the device
  // ONGPU: libmxfp_cuda: 128 x 128 rounded to bfloat16 on the device
  // ONGPU: libmxfp_cuda: 128 x 128 x 128 product of bfloat16 kept on the device
  %da = mxfp.bf16_to_device %a
      : memref<128x128xbf16> to !mxfp.device_bf16<128x128>
  %db = mxfp.bf16_to_device %b
      : memref<128x128xbf16> to !mxfp.device_bf16<128x128>
  %v = mxfp.device_bf16_matmul_transposed_keep %da, %db
      : !mxfp.device_bf16<128x128>, !mxfp.device_bf16<128x128>
        to !mxfp.device_values<128x128>
  %h = mxfp.device_to_bf16 %v
      : !mxfp.device_values<128x128> to !mxfp.device_bf16<128x128>
  %v2 = mxfp.device_bf16_matmul_transposed_keep %h, %h
      : !mxfp.device_bf16<128x128>, !mxfp.device_bf16<128x128>
        to !mxfp.device_values<128x128>
  mxfp.from_device %v2 into %got
      : !mxfp.device_values<128x128>, memref<128x128xf32>
  mxfp.release %v : !mxfp.device_values<128x128>
  mxfp.release %v2 : !mxfp.device_values<128x128>
  mxfp.release %h : !mxfp.device_bf16<128x128>
  mxfp.release %da : !mxfp.device_bf16<128x128>
  mxfp.release %db : !mxfp.device_bf16<128x128>

  // Three entries of the reference, then the same of the device's.
  // CHECK: 329638
  // CHECK-NEXT: 467861
  // CHECK-NEXT: 462400
  // CHECK-NEXT: 329638
  // CHECK-NEXT: 467861
  // CHECK-NEXT: 462400
  %e0 = memref.load %want[%c0, %c0] : memref<128x128xf32>
  call @printF32(%e0) : (f32) -> ()
  call @printNewline() : () -> ()
  %e1 = memref.load %want[%c5, %c77] : memref<128x128xf32>
  call @printF32(%e1) : (f32) -> ()
  call @printNewline() : () -> ()
  %e2 = memref.load %want[%c127, %c127] : memref<128x128xf32>
  call @printF32(%e2) : (f32) -> ()
  call @printNewline() : () -> ()
  %f0 = memref.load %got[%c0, %c0] : memref<128x128xf32>
  call @printF32(%f0) : (f32) -> ()
  call @printNewline() : () -> ()
  %f1 = memref.load %got[%c5, %c77] : memref<128x128xf32>
  call @printF32(%f1) : (f32) -> ()
  call @printNewline() : () -> ()
  %f2 = memref.load %got[%c127, %c127] : memref<128x128xf32>
  call @printF32(%f2) : (f32) -> ()
  call @printNewline() : () -> ()

  memref.dealloc %a : memref<128x128xbf16>
  memref.dealloc %b : memref<128x128xbf16>
  memref.dealloc %r : memref<128x128xf32>
  memref.dealloc %rh : memref<128x128xbf16>
  memref.dealloc %want : memref<128x128xf32>
  memref.dealloc %got : memref<128x128xf32>
  return
}
