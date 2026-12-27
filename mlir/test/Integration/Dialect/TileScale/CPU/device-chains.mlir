// Chains on matrices that stay on a device, written in the tilescale dialect
// with the meaning they have without a device and lowered to loops, against
// the same chains run by the libmxfp runtime library on the processor: the
// same bits.

// As loops; no runtime library is loaded.
// RUN: mlir-opt %s --mxfp-decompose-to-tilescale --convert-tilescale-to-loops \
// RUN:   --mxfp-lower-to-runtime-calls --test-lower-to-llvm -o %t.loops.mlir
// RUN: not grep mxfp_rt %t.loops.mlir
// RUN: mlir-runner %t.loops.mlir -e main -entry-point-result=void \
// RUN:   -shared-libs=%mlir_runner_utils,%mlir_c_runner_utils | FileCheck %s

// With the runtime library, where there is one; without libmxfp_cuda, so
// on the processor.
// RUN: %if mxfp-runtime %{ mlir-opt %s --mxfp-lower-to-runtime-calls \
// RUN:   --test-lower-to-llvm -o %t.rt.mlir %}
// RUN: %if mxfp-runtime %{ grep -q mxfp_rt_values_quantize %t.rt.mlir %}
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

// The bits of three entries, so that the last bit counts.
func.func @print(%c: memref<6x6xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %c4 = arith.constant 4 : index
  %c5 = arith.constant 5 : index
  %v0 = memref.load %c[%c0, %c1] : memref<6x6xf32>
  %b0 = arith.bitcast %v0 : f32 to i32
  %w0 = arith.extui %b0 : i32 to i64
  call @printI64(%w0) : (i64) -> ()
  call @printNewline() : () -> ()
  %v1 = memref.load %c[%c3, %c4] : memref<6x6xf32>
  %b1 = arith.bitcast %v1 : f32 to i32
  %w1 = arith.extui %b1 : i32 to i64
  call @printI64(%w1) : (i64) -> ()
  call @printNewline() : () -> ()
  %v2 = memref.load %c[%c5, %c5] : memref<6x6xf32>
  %b2 = arith.bitcast %v2 : f32 to i32
  %w2 = arith.extui %b2 : i32 to i64
  call @printI64(%w2) : (i64) -> ()
  call @printNewline() : () -> ()
  return
}

func.func @main() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c5 = arith.constant 5 : index
  %c6 = arith.constant 6 : index
  %c17 = arith.constant 17 : index
  %c29 = arith.constant 29 : index
  %c100 = arith.constant 100 : index
  %a = memref.alloc() : memref<6x100xf32>
  %w = memref.alloc() : memref<5x100xf32>
  %out = memref.alloc() : memref<6x6xf32>
  %ad = memref.cast %a : memref<6x100xf32> to memref<?x?xf32>
  %wd = memref.cast %w : memref<5x100xf32> to memref<?x?xf32>
  call @fill(%ad, %c17) : (memref<?x?xf32>, index) -> ()
  call @fill(%wd, %c29) : (memref<?x?xf32>, index) -> ()

  // NVFP4 operands; the product is kept, quantized where it is to MXFP8
  // with stochastic rounding and scales shared by two rows, and multiplied
  // by itself.
  %d0 = memref.alloc() : memref<300xi8>
  %s0 = memref.alloc() : memref<42xi8>
  %d1 = memref.alloc() : memref<250xi8>
  %s1 = memref.alloc() : memref<35xi8>
  %m0 = mxfp.quantize %a into %d0, %s0
      : memref<6x100xf32>, memref<300xi8>, memref<42xi8>
        to !mxfp.matrix<nvfp4, 6x100>
  %m1 = mxfp.quantize %w into %d1, %s1
      : memref<5x100xf32>, memref<250xi8>, memref<35xi8>
        to !mxfp.matrix<nvfp4, 5x100>
  %x = mxfp.to_device %m0
      : !mxfp.matrix<nvfp4, 6x100> to !mxfp.device_matrix<nvfp4, 6x100>
  %y = mxfp.to_device %m1
      : !mxfp.matrix<nvfp4, 5x100> to !mxfp.device_matrix<nvfp4, 5x100>
  %r = mxfp.device_matmul_transposed_keep %x, %y
      : !mxfp.device_matrix<nvfp4, 6x100>, !mxfp.device_matrix<nvfp4, 5x100>
        to !mxfp.device_values<6x5>
  %seed = arith.constant 20261227 : i64
  %h = mxfp.device_quantize %r stochastic(%seed) tile_rows(2)
      : !mxfp.device_values<6x5> to !mxfp.device_matrix<mxfp8_e4m3, 6x5>
  mxfp.device_matmul_transposed %h, %h into %out
      : !mxfp.device_matrix<mxfp8_e4m3, 6x5>,
        !mxfp.device_matrix<mxfp8_e4m3, 6x5>, memref<6x6xf32>
  mxfp.release %h : !mxfp.device_matrix<mxfp8_e4m3, 6x5>
  mxfp.release %r : !mxfp.device_values<6x5>
  mxfp.release %y : !mxfp.device_matrix<nvfp4, 5x100>
  mxfp.release %x : !mxfp.device_matrix<nvfp4, 6x100>
  // CHECK:      {{^}}1401688064{{$}}
  // CHECK-NEXT: {{^}}1403314176{{$}}
  // CHECK-NEXT: {{^}}1402292224{{$}}
  // CHECK-NEXT: {{^}}1402414129{{$}}
  // CHECK-NEXT: {{^}}1402451264{{$}}
  // CHECK-NEXT: {{^}}1401938056{{$}}
  call @print(%out) : (memref<6x6xf32>) -> ()

  // bfloat16: the product is kept, rounded to bfloat16 where it is, and
  // multiplied by itself.
  %ah = memref.alloc() : memref<6x100xbf16>
  %wh = memref.alloc() : memref<5x100xbf16>
  scf.for %k = %c0 to %c100 step %c1 {
    scf.for %i = %c0 to %c6 step %c1 {
      %v = memref.load %a[%i, %k] : memref<6x100xf32>
      %t = arith.truncf %v : f32 to bf16
      memref.store %t, %ah[%i, %k] : memref<6x100xbf16>
    }
    scf.for %j = %c0 to %c5 step %c1 {
      %v = memref.load %w[%j, %k] : memref<5x100xf32>
      %t = arith.truncf %v : f32 to bf16
      memref.store %t, %wh[%j, %k] : memref<5x100xbf16>
    }
  }
  %xa = mxfp.bf16_to_device %ah
      : memref<6x100xbf16> to !mxfp.device_bf16<6x100>
  %xw = mxfp.bf16_to_device %wh
      : memref<5x100xbf16> to !mxfp.device_bf16<5x100>
  %rb = mxfp.device_bf16_matmul_transposed_keep %xa, %xw
      : !mxfp.device_bf16<6x100>, !mxfp.device_bf16<5x100>
        to !mxfp.device_values<6x5>
  %hb = mxfp.device_to_bf16 %rb
      : !mxfp.device_values<6x5> to !mxfp.device_bf16<6x5>
  %rb2 = mxfp.device_bf16_matmul_transposed_keep %hb, %hb
      : !mxfp.device_bf16<6x5>, !mxfp.device_bf16<6x5>
        to !mxfp.device_values<6x6>
  mxfp.from_device %rb2 into %out
      : !mxfp.device_values<6x6>, memref<6x6xf32>
  mxfp.release %rb2 : !mxfp.device_values<6x6>
  mxfp.release %hb : !mxfp.device_bf16<6x5>
  mxfp.release %rb : !mxfp.device_values<6x5>
  mxfp.release %xw : !mxfp.device_bf16<5x100>
  mxfp.release %xa : !mxfp.device_bf16<6x100>
  call @print(%out) : (memref<6x6xf32>) -> ()

  memref.dealloc %a : memref<6x100xf32>
  memref.dealloc %w : memref<5x100xf32>
  memref.dealloc %out : memref<6x6xf32>
  memref.dealloc %d0 : memref<300xi8>
  memref.dealloc %s0 : memref<42xi8>
  memref.dealloc %d1 : memref<250xi8>
  memref.dealloc %s1 : memref<35xi8>
  memref.dealloc %ah : memref<6x100xbf16>
  memref.dealloc %wh : memref<5x100xbf16>
  return
}
