// RUN: mlir-opt %s --mxfp-decompose-to-tilescale=products=false | FileCheck %s

// With products=false the conversions are decomposed and the products are
// left for the runtime, and so for a GPU.

// CHECK-LABEL: func @both(
// CHECK:       tilescale.quantize
// CHECK:       mxfp.pack
// CHECK:       mxfp.matmul_transposed
// CHECK:       mxfp.dot
// CHECK:       mxfp.bf16_matmul
// CHECK-NOT:   tilescale.matmul_transposed
// CHECK-NOT:   tilescale.values_matmul
func.func @both(%src: memref<8x64xf32>, %data: memref<256xi8>,
                %scales: memref<16xi8>, %c: memref<8x8xf32>, %i: index,
                %h: memref<8x8xbf16>) -> f32 {
  %m = mxfp.quantize %src into %data, %scales
      : memref<8x64xf32>, memref<256xi8>, memref<16xi8>
        to !mxfp.matrix<mxfp4, 8x64>
  mxfp.matmul_transposed %m, %m into %c
      : !mxfp.matrix<mxfp4, 8x64>, !mxfp.matrix<mxfp4, 8x64>, memref<8x8xf32>
  %d = mxfp.dot %m[%i], %m[%i]
      : !mxfp.matrix<mxfp4, 8x64>, !mxfp.matrix<mxfp4, 8x64>
  mxfp.bf16_matmul %h, %h into %c
      : memref<8x8xbf16>, memref<8x8xbf16>, memref<8x8xf32>
  return %d : f32
}
