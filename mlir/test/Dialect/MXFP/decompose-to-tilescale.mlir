// RUN: mlir-opt %s --mxfp-decompose-to-tilescale | FileCheck %s

// MXFP4: blocks of 32 along the rows, a power of two for each that brings
// the block within the largest element, 6.

// CHECK-LABEL: func @mxfp4(
// CHECK-SAME:    %[[SRC:.*]]: memref<8x64xf32>, %[[DATA:.*]]: memref<256xi8>, %[[SCALES:.*]]: memref<16xi8>, %[[DST:.*]]: memref<8x64xf32>)
// CHECK:       %[[ONE:.*]] = arith.constant 1.000000e+00 : f32
// CHECK:       %[[D2:.*]] = memref.reinterpret_cast %[[DATA]] to offset: [0], sizes: [8, 32], strides: [32, 1]
// CHECK:       %[[AMAX:.*]] = memref.alloc() : memref<8x2xf32>
// CHECK:       tilescale.amax %[[SRC]] into %[[AMAX]] tile [1, 32]
// CHECK:       %[[SIXTH:.*]] = arith.constant 0.166666672 : f32
// CHECK:       %[[S2:.*]] = memref.reinterpret_cast %[[SCALES]] to offset: [0], sizes: [8, 2], strides: [2, 1]
// CHECK:       tilescale.encode_scales %[[AMAX]] into %[[S2]] as e8m0 times(%[[SIXTH]])
// CHECK:       %[[ENC:.*]] = memref.alloc
// CHECK:       tilescale.decode_scales %[[S2]] into %[[ENC]] as e8m0 reciprocal
// CHECK:       tilescale.quantize %[[SRC]], %[[ENC]] into %[[D2]] as e2m1 tile [1, 32] :
// CHECK-DAG:   memref.dealloc %[[AMAX]]
// CHECK-DAG:   memref.dealloc %[[ENC]]
// CHECK:       %[[M:.*]] = mxfp.pack %[[DATA]], %[[SCALES]], %[[ONE]] : memref<256xi8>, memref<16xi8> to !mxfp.matrix<mxfp4, 8x64>
// The reverse finds the buffers through the mxfp.pack.
// CHECK:       %[[DEC:.*]] = memref.alloc
// CHECK:       tilescale.decode_scales %{{.*}} into %[[DEC]] as e8m0 :
// CHECK:       tilescale.dequantize %{{.*}}, %[[DEC]] into %[[DST]] as e2m1 tile [1, 32]
// CHECK:       memref.dealloc %[[DEC]]
// CHECK-NOT:   mxfp.quantize
// CHECK-NOT:   mxfp.dequantize
func.func @mxfp4(%src: memref<8x64xf32>, %data: memref<256xi8>,
                 %scales: memref<16xi8>, %dst: memref<8x64xf32>) {
  %m = mxfp.quantize %src into %data, %scales
      : memref<8x64xf32>, memref<256xi8>, memref<16xi8>
        to !mxfp.matrix<mxfp4, 8x64>
  mxfp.dequantize %m into %dst : !mxfp.matrix<mxfp4, 8x64>, memref<8x64xf32>
  return
}

// NVFP4: a global scale from the largest magnitude of the matrix, then
// E4M3 scales for blocks of 16 relative to it.  With tile_rows the largest
// magnitudes are shared down the rows and then given to each row.

// CHECK-LABEL: func @nvfp4(
// CHECK-SAME:    %[[SRC:.*]]: memref<?x?xbf16>, %[[DATA:.*]]: memref<?xi8>, %[[SCALES:.*]]: memref<?xi8>, %[[SEED:.*]]: i64)
// CHECK:       tilescale.amax %[[SRC]] into %[[ALL:.*]] tile [0, 0]
// CHECK:       %[[A:.*]] = memref.load %[[ALL]]
// CHECK:       %[[RANGE:.*]] = arith.constant 2.688000e+03 : f32
// CHECK:       %[[Q:.*]] = arith.divf %[[RANGE]], %[[A]] : f32
// CHECK:       arith.select %{{.*}}, %[[Q]], %{{.*}} : f32
// CHECK:       %[[ENC:.*]] = arith.select %{{.*}}, %{{.*}}, %{{.*}} : f32
// CHECK:       %[[WIDE:.*]] = arith.extf %[[ENC]] : f32 to f64
// CHECK:       %[[RCP:.*]] = arith.divf %{{.*}}, %[[WIDE]] : f64
// CHECK:       %[[DEC:.*]] = arith.truncf %[[RCP]] : f64 to f32
// CHECK:       tilescale.amax %[[SRC]] into %[[TILES:.*]] tile [4, 16]
// CHECK:       tilescale.broadcast %[[TILES]] into %[[ROWS:.*]] tile [4, 1]
// CHECK:       %[[SIXTH:.*]] = arith.constant 0.166666672 : f32
// CHECK:       %[[MULT:.*]] = arith.mulf %[[ENC]], %[[SIXTH]] : f32
// CHECK:       tilescale.encode_scales %[[ROWS]] into %[[S2:.*]] as e4m3 times(%[[MULT]])
// CHECK:       tilescale.decode_scales %[[S2]] into %[[F:.*]] as e4m3 times(%[[DEC]]) reciprocal
// CHECK:       tilescale.quantize %[[SRC]], %[[F]] into %{{.*}} as e2m1 tile [1, 16] stochastic(%[[SEED]])
// CHECK:       %[[M:.*]] = mxfp.pack %[[DATA]], %[[SCALES]], %[[DEC]][%{{.*}}, %{{.*}}]
// CHECK:       return %[[M]]
func.func @nvfp4(%src: memref<?x?xbf16>, %data: memref<?xi8>,
                 %scales: memref<?xi8>, %seed: i64)
    -> !mxfp.matrix<nvfp4, ?x?> {
  %m = mxfp.quantize %src into %data, %scales stochastic(%seed) tile_rows(4)
      : memref<?x?xbf16>, memref<?xi8>, memref<?xi8>
        to !mxfp.matrix<nvfp4, ?x?>
  return %m : !mxfp.matrix<nvfp4, ?x?>
}

// FP8 with one scale: the whole matrix is one tile, and there are no scales
// to encode.

// CHECK-LABEL: func @fp8(
// CHECK:       tilescale.amax %{{.*}} into %{{.*}} tile [0, 0]
// CHECK-NOT:   tilescale.encode_scales
// CHECK:       memref.store %{{.*}}, %[[F:.*]][%{{.*}}, %{{.*}}]
// CHECK:       tilescale.quantize %{{.*}}, %[[F]] into %{{.*}} as e5m2 tile [0, 0]
// CHECK:       mxfp.pack
func.func @fp8(%src: memref<8x64xf32>, %data: memref<512xi8>,
               %scales: memref<0xi8>) -> !mxfp.matrix<fp8_e5m2, 8x64> {
  %m = mxfp.quantize %src into %data, %scales
      : memref<8x64xf32>, memref<512xi8>, memref<0xi8>
        to !mxfp.matrix<fp8_e5m2, 8x64>
  return %m : !mxfp.matrix<fp8_e5m2, 8x64>
}

// The transpose: the source is read down its columns, so the matrix has
// its columns as rows; nothing is copied.

// CHECK-LABEL: func @transposed(
// CHECK-SAME:    %[[SRC:.*]]: memref<64x8xf32>, %[[DATA:.*]]: memref<256xi8>, %[[SCALES:.*]]: memref<16xi8>)
// CHECK:       %[[D2:.*]] = memref.reinterpret_cast %[[DATA]] to offset: [0], sizes: [8, 32], strides: [32, 1]
// CHECK:       %[[AMAX:.*]] = memref.alloc() : memref<8x2xf32>
// CHECK:       tilescale.amax %[[SRC]] transposed into %[[AMAX]] tile [1, 32] : memref<64x8xf32>, memref<8x2xf32>
// CHECK:       tilescale.quantize %[[SRC]] transposed, %{{.*}} into %[[D2]] as e2m1 tile [1, 32] :
// CHECK:       mxfp.pack %[[DATA]], %[[SCALES]], %{{.*}} : memref<256xi8>, memref<16xi8> to !mxfp.matrix<mxfp4, 8x64>
// CHECK-NOT:   mxfp.quantize
func.func @transposed(%src: memref<64x8xf32>, %data: memref<256xi8>,
                      %scales: memref<16xi8>)
    -> !mxfp.matrix<mxfp4, 8x64> {
  %t = mxfp.quantize %src into %data, %scales transposed
      : memref<64x8xf32>, memref<256xi8>, memref<16xi8>
        to !mxfp.matrix<mxfp4, 8x64>
  return %t : !mxfp.matrix<mxfp4, 8x64>
}

// Left to the runtime: a matrix whose buffers are not at hand.

// CHECK-LABEL: func @left(
// CHECK:       mxfp.dequantize
// CHECK-NOT:   tilescale.
func.func @left(%m: !mxfp.matrix<mxfp4, 8x64>, %dst: memref<8x64xf32>) {
  mxfp.dequantize %m into %dst : !mxfp.matrix<mxfp4, 8x64>, memref<8x64xf32>
  return
}

// Products: the element data and the factors of the two operands.  Blocks
// of 128 are summed 32 elements at a time, as every 8-bit format is.

// CHECK-LABEL: func @products(
// CHECK-SAME:    %[[AD:.*]]: memref<?xi8>, %[[AS:.*]]: memref<?xi8>, %[[BD:.*]]: memref<?xi8>, %[[BS:.*]]: memref<?xi8>, %[[G:.*]]: f32, %[[C:.*]]: memref<8x4xf32>, %[[I:.*]]: index, %[[J:.*]]: index)
// CHECK:       %[[A2:.*]] = memref.reinterpret_cast %[[AD]] to offset: [0], sizes: [8, 256], strides: [256, 1]
// CHECK:       %[[AS2:.*]] = memref.reinterpret_cast %[[AS]] to offset: [0], sizes: [8, 2], strides: [2, 1]
// CHECK:       tilescale.decode_scales %[[AS2]] into %[[FA:.*]] as e8m0 :
// CHECK:       %[[B2:.*]] = memref.reinterpret_cast %[[BD]] to offset: [0], sizes: [4, 256], strides: [256, 1]
// CHECK:       tilescale.decode_scales %{{.*}} into %[[FB:.*]] as e8m0 :
// CHECK:       tilescale.matmul_transposed %[[A2]], %[[FA]], %[[B2]], %[[FB]] into %[[C]] inner(%{{.*}}) as e4m3, e5m2 tile [1, 128], [1, 128] group(32)
// CHECK-DAG:   memref.dealloc %[[FA]]
// CHECK-DAG:   memref.dealloc %[[FB]]
// A dot product is the product of two matrices of one row, each starting
// at its row.
// CHECK:       %[[OFF:.*]] = arith.muli %[[I]], %{{.*}}
// CHECK:       memref.reinterpret_cast %[[AD]] to offset: [%[[OFF]]], sizes: [1, 256], strides: [256, 1]
// CHECK:       tilescale.matmul_transposed {{.*}} into %[[D:.*]] inner(%{{.*}}) as e4m3, e5m2 tile [1, 128], [1, 128] group(32)
// CHECK:       %[[R:.*]] = memref.load %[[D]]
// CHECK:       return %[[R]]
// CHECK-NOT:   mxfp.matmul_transposed
// CHECK-NOT:   mxfp.dot
func.func @products(%ad: memref<?xi8>, %as: memref<?xi8>, %bd: memref<?xi8>,
                    %bs: memref<?xi8>, %g: f32, %c: memref<8x4xf32>,
                    %i: index, %j: index) -> f32 {
  %a = mxfp.pack %ad, %as, %g
      : memref<?xi8>, memref<?xi8> to !mxfp.matrix<fp8_b128_e4m3, 8x256>
  %b = mxfp.pack %bd, %bs, %g
      : memref<?xi8>, memref<?xi8> to !mxfp.matrix<fp8_b128_e5m2, 4x256>
  mxfp.matmul_transposed %a, %b into %c
      : !mxfp.matrix<fp8_b128_e4m3, 8x256>,
        !mxfp.matrix<fp8_b128_e5m2, 4x256>, memref<8x4xf32>
  %d = mxfp.dot %a[%i], %b[%j]
      : !mxfp.matrix<fp8_b128_e4m3, 8x256>, !mxfp.matrix<fp8_b128_e5m2, 4x256>
  return %d : f32
}

// NVFP4: groups of 16, and the global scale in the factors.

// CHECK-LABEL: func @nvfp4_product(
// CHECK:       tilescale.decode_scales %{{.*}} into %{{.*}} as e4m3 times(%{{.*}}) :
// CHECK:       tilescale.matmul_transposed {{.*}} as e2m1, e2m1 tile [1, 16], [1, 16] group(16)
func.func @nvfp4_product(%d: memref<?xi8>, %s: memref<?xi8>, %g: f32,
                         %c: memref<8x8xf32>) {
  %a = mxfp.pack %d, %s, %g
      : memref<?xi8>, memref<?xi8> to !mxfp.matrix<nvfp4, 8x64>
  mxfp.matmul_transposed %a, %a into %c
      : !mxfp.matrix<nvfp4, 8x64>, !mxfp.matrix<nvfp4, 8x64>,
        memref<8x8xf32>
  return
}

// bfloat16: no blocks and no scales, 32 elements at a time.

// CHECK-LABEL: func @bf16(
// CHECK-SAME:    %[[A:.*]]: memref<8x64xbf16>, %[[BT:.*]]: memref<4x64xbf16>, %[[B:.*]]: memref<64x4xbf16>, %[[C:.*]]: memref<8x4xf32>)
// CHECK-NEXT:  tilescale.values_matmul %[[A]], %[[BT]] transposed into %[[C]] group(32)
// CHECK-NEXT:  tilescale.values_matmul %[[A]], %[[B]] into %[[C]] group(32)
// CHECK-NEXT:  return
func.func @bf16(%a: memref<8x64xbf16>, %bt: memref<4x64xbf16>,
                %b: memref<64x4xbf16>, %c: memref<8x4xf32>) {
  mxfp.bf16_matmul_transposed %a, %bt into %c
      : memref<8x64xbf16>, memref<4x64xbf16>, memref<8x4xf32>
  mxfp.bf16_matmul %a, %b into %c
      : memref<8x64xbf16>, memref<64x4xbf16>, memref<8x4xf32>
  return
}
