// REQUIRES: mxfp-runtime

// The ordinary product c = a * b, for bfloat16 and for a block format, on
// the processor and, with libmxfp_cuda, on the GPU.

// RUN: mlir-opt %s --mxfp-lower-to-runtime-calls --test-lower-to-llvm -o %t.mlir

// RUN: env MXFP_RT_VERBOSE=1 mlir-runner %t.mlir -e main \
// RUN:   -entry-point-result=void \
// RUN:   -shared-libs=%mlir_mxfp_runtime,%mlir_runner_utils,%mlir_c_runner_utils \
// RUN:   2>&1 | FileCheck %s --implicit-check-not=libmxfp_cuda

// RUN: %if mxfp-cuda-runtime %{ env MXFP_RT_VERBOSE=1 mlir-runner %t.mlir \
// RUN:   -e main -entry-point-result=void \
// RUN:   -shared-libs=%mlir_mxfp_cuda_runtime,%mlir_mxfp_runtime,%mlir_runner_utils,%mlir_c_runner_utils \
// RUN:   2>&1 | FileCheck %s --check-prefixes=ONGPU,CHECK %}

// a is 128 x 256 and b is 256 x 128, of the values 0, 0.5, 1 and 1.5, which
// bfloat16 and MXFP4 both hold exactly; every entry of a * b is a sum of
// multiples of a quarter far below 2^24, exact in a float in any order, so
// the processor and the GPU print the same text. The same product is
// computed twice: from bfloat16, and from MXFP4 with b quantized down its
// columns.

func.func private @printF32(f32)
func.func private @printNewline()

func.func @value(%i: index, %j: index, %step: index) -> f32 {
  %c4 = arith.constant 4 : index
  %half = arith.constant 0.5 : f32
  // (i * step + j * j + i * j / 3) mod 4, halved: irregular enough for the
  // entries of the product to differ.
  %a = arith.muli %i, %step : index
  %jj = arith.muli %j, %j : index
  %ij = arith.muli %i, %j : index
  %c3 = arith.constant 3 : index
  %ij3 = arith.divui %ij, %c3 : index
  %b0 = arith.addi %a, %jj : index
  %b = arith.addi %b0, %ij3 : index
  %c = arith.remui %b, %c4 : index
  %ci = arith.index_cast %c : index to i32
  %cf = arith.sitofp %ci : i32 to f32
  %v = arith.mulf %cf, %half : f32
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
  %c256 = arith.constant 256 : index
  %af = memref.alloc() : memref<128x256xf32>
  %bf = memref.alloc() : memref<256x128xf32>
  %ah = memref.alloc() : memref<128x256xbf16>
  %bh = memref.alloc() : memref<256x128xbf16>
  %c = memref.alloc() : memref<128x128xf32>
  %q = memref.alloc() : memref<128x128xf32>
  scf.for %i = %c0 to %c128 step %c1 {
    scf.for %j = %c0 to %c256 step %c1 {
      %x = func.call @value(%i, %j, %c1) : (index, index, index) -> f32
      memref.store %x, %af[%i, %j] : memref<128x256xf32>
      %xh = arith.truncf %x : f32 to bf16
      memref.store %xh, %ah[%i, %j] : memref<128x256xbf16>
      %y = func.call @value(%j, %i, %c3) : (index, index, index) -> f32
      memref.store %y, %bf[%j, %i] : memref<256x128xf32>
      %yh = arith.truncf %y : f32 to bf16
      memref.store %yh, %bh[%j, %i] : memref<256x128xbf16>
    }
  }

  // ONGPU: libmxfp_cuda: 128 x 128 x 256 product of bfloat16
  // ONGPU: libmxfp_cuda: 128 x 128 x 256 product of mxfp4 and mxfp4
  mxfp.bf16_matmul %ah, %bh into %c
      : memref<128x256xbf16>, memref<256x128xbf16>, memref<128x128xf32>

  // a by rows, b down its columns: 128 rows of 256 four-bit elements each.
  %adata = memref.alloc() : memref<16384xi8>
  %ascales = memref.alloc() : memref<1024xi8>
  %bdata = memref.alloc() : memref<16384xi8>
  %bscales = memref.alloc() : memref<1024xi8>
  %ma = mxfp.quantize %af into %adata, %ascales
      : memref<128x256xf32>, memref<16384xi8>, memref<1024xi8>
        to !mxfp.matrix<mxfp4, 128x256>
  %mb = mxfp.quantize %bf into %bdata, %bscales transposed
      : memref<256x128xf32>, memref<16384xi8>, memref<1024xi8>
        to !mxfp.matrix<mxfp4, 128x256>
  mxfp.matmul_transposed %ma, %mb into %q
      : !mxfp.matrix<mxfp4, 128x256>, !mxfp.matrix<mxfp4, 128x256>,
        memref<128x128xf32>

  // Three entries of each, which must be the same.
  // CHECK: {{^}}64{{$}}
  // CHECK-NEXT: 192.25
  // CHECK-NEXT: 214.75
  // CHECK-NEXT: {{^}}64{{$}}
  // CHECK-NEXT: 192.25
  // CHECK-NEXT: 214.75
  %e0 = memref.load %c[%c0, %c0] : memref<128x128xf32>
  call @printF32(%e0) : (f32) -> ()
  call @printNewline() : () -> ()
  %e1 = memref.load %c[%c5, %c77] : memref<128x128xf32>
  call @printF32(%e1) : (f32) -> ()
  call @printNewline() : () -> ()
  %e2 = memref.load %c[%c127, %c127] : memref<128x128xf32>
  call @printF32(%e2) : (f32) -> ()
  call @printNewline() : () -> ()
  %f0 = memref.load %q[%c0, %c0] : memref<128x128xf32>
  call @printF32(%f0) : (f32) -> ()
  call @printNewline() : () -> ()
  %f1 = memref.load %q[%c5, %c77] : memref<128x128xf32>
  call @printF32(%f1) : (f32) -> ()
  call @printNewline() : () -> ()
  %f2 = memref.load %q[%c127, %c127] : memref<128x128xf32>
  call @printF32(%f2) : (f32) -> ()
  call @printNewline() : () -> ()

  memref.dealloc %af : memref<128x256xf32>
  memref.dealloc %bf : memref<256x128xf32>
  memref.dealloc %ah : memref<128x256xbf16>
  memref.dealloc %bh : memref<256x128xbf16>
  memref.dealloc %c : memref<128x128xf32>
  memref.dealloc %q : memref<128x128xf32>
  memref.dealloc %adata : memref<16384xi8>
  memref.dealloc %ascales : memref<1024xi8>
  memref.dealloc %bdata : memref<16384xi8>
  memref.dealloc %bscales : memref<1024xi8>
  return
}
