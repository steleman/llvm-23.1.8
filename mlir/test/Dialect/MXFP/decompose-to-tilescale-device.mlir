// RUN: mlir-opt %s --mxfp-decompose-to-tilescale | FileCheck %s
// RUN: mlir-opt %s --mxfp-decompose-to-tilescale=products=false | FileCheck %s --check-prefix=KEPT

// Matrices that stay on a device, with the meaning they have without one:
// a kept matrix is the matrix, a kept result a buffer that mxfp.release
// frees, and quantizing a kept result fills buffers that belong to it.

// CHECK-LABEL: func @chain(
// CHECK-SAME:    %[[XD:.*]]: memref<?xi8>, %[[XS:.*]]: memref<?xi8>, %[[WD:.*]]: memref<?xi8>, %[[WS:.*]]: memref<?xi8>, %[[G:.*]]: f32, %[[OUT:.*]]: memref<8x8xf32>, %[[SEED:.*]]: i64)
// CHECK-NOT:   mxfp.to_device
// The first product, into a buffer for the kept result.
// CHECK:       %[[R:.*]] = memref.alloc() : memref<8x4xf32>
// CHECK:       tilescale.matmul_transposed %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} into %[[R]] inner(%{{.*}}) as e2m1, e2m1 tile [1, 16], [1, 16] group(16)
// The kept result quantized into buffers of its own: 8 rows of 4 elements
// in two bytes, with one scale.
// CHECK:       %[[HD:.*]] = memref.alloc(%{{.*}}) : memref<?xi8>
// CHECK:       %[[HS:.*]] = memref.alloc(%{{.*}}) : memref<?xi8>
// CHECK:       tilescale.amax %[[R]] into %{{.*}} tile [0, 0]
// CHECK:       tilescale.amax %[[R]] into %{{.*}} tile [2, 16]
// CHECK:       tilescale.quantize %[[R]], %{{.*}} into %{{.*}} as e2m1 tile [1, 16] stochastic(%[[SEED]])
// CHECK:       %[[H:.*]] = mxfp.pack %[[HD]], %[[HS]], %{{.*}} : memref<?xi8>, memref<?xi8> to !mxfp.matrix<nvfp4, 8x4>
// The second product, to host memory.
// CHECK:       tilescale.matmul_transposed {{.*}} into %[[OUT]] inner(
// What was kept is freed where it is released; the operands are not.
// CHECK:       memref.dealloc %[[HD]]
// CHECK-NEXT:  memref.dealloc %[[HS]]
// CHECK-NEXT:  memref.dealloc %[[R]]
// CHECK-NEXT:  return
// CHECK-NOT:   mxfp.device
// CHECK-NOT:   mxfp.release

// KEPT-LABEL:  func @chain(
// KEPT:        mxfp.to_device
// KEPT:        mxfp.device_matmul_transposed_keep
// KEPT:        mxfp.device_quantize
// KEPT:        mxfp.release
// KEPT-NOT:    tilescale.
func.func @chain(%xd: memref<?xi8>, %xs: memref<?xi8>, %wd: memref<?xi8>,
                 %ws: memref<?xi8>, %g: f32, %out: memref<8x8xf32>,
                 %seed: i64) {
  %x = mxfp.pack %xd, %xs, %g
      : memref<?xi8>, memref<?xi8> to !mxfp.matrix<nvfp4, 8x64>
  %w = mxfp.pack %wd, %ws, %g
      : memref<?xi8>, memref<?xi8> to !mxfp.matrix<nvfp4, 4x64>
  %dx = mxfp.to_device %x
      : !mxfp.matrix<nvfp4, 8x64> to !mxfp.device_matrix<nvfp4, 8x64>
  %dw = mxfp.to_device %w
      : !mxfp.matrix<nvfp4, 4x64> to !mxfp.device_matrix<nvfp4, 4x64>
  %r = mxfp.device_matmul_transposed_keep %dx, %dw
      : !mxfp.device_matrix<nvfp4, 8x64>, !mxfp.device_matrix<nvfp4, 4x64>
        to !mxfp.device_values<8x4>
  %h = mxfp.device_quantize %r stochastic(%seed) tile_rows(2)
      : !mxfp.device_values<8x4> to !mxfp.device_matrix<nvfp4, 8x4>
  mxfp.device_matmul_transposed %h, %h into %out
      : !mxfp.device_matrix<nvfp4, 8x4>, !mxfp.device_matrix<nvfp4, 8x4>,
        memref<8x8xf32>
  mxfp.release %h : !mxfp.device_matrix<nvfp4, 8x4>
  mxfp.release %r : !mxfp.device_values<8x4>
  mxfp.release %dw : !mxfp.device_matrix<nvfp4, 4x64>
  mxfp.release %dx : !mxfp.device_matrix<nvfp4, 8x64>
  return
}

// bfloat16: the kept matrix is the memref; a result rounded to bfloat16 is
// a buffer of its own.

// CHECK-LABEL: func @bf16(
// CHECK-SAME:    %[[A:.*]]: memref<8x64xbf16>, %[[B:.*]]: memref<4x64xbf16>, %[[OUT:.*]]: memref<8x8xf32>)
// CHECK:       %[[R:.*]] = memref.alloc() : memref<8x4xf32>
// CHECK:       tilescale.values_matmul %[[A]], %[[B]] transposed into %[[R]] group(32)
// CHECK:       %[[H:.*]] = memref.alloc() : memref<8x4xbf16>
// CHECK:       tilescale.convert %[[R]] into %[[H]]
// CHECK:       %[[R2:.*]] = memref.alloc() : memref<8x8xf32>
// CHECK:       tilescale.values_matmul %[[H]], %[[H]] transposed into %[[R2]] group(32)
// CHECK:       memref.copy %[[R2]], %[[OUT]]
// CHECK:       memref.dealloc %[[R2]]
// CHECK-NEXT:  memref.dealloc %[[H]]
// CHECK-NEXT:  memref.dealloc %[[R]]
// CHECK-NEXT:  return
func.func @bf16(%a: memref<8x64xbf16>, %b: memref<4x64xbf16>,
                %out: memref<8x8xf32>) {
  %da = mxfp.bf16_to_device %a : memref<8x64xbf16> to !mxfp.device_bf16<8x64>
  %db = mxfp.bf16_to_device %b : memref<4x64xbf16> to !mxfp.device_bf16<4x64>
  %r = mxfp.device_bf16_matmul_transposed_keep %da, %db
      : !mxfp.device_bf16<8x64>, !mxfp.device_bf16<4x64>
        to !mxfp.device_values<8x4>
  %h = mxfp.device_to_bf16 %r
      : !mxfp.device_values<8x4> to !mxfp.device_bf16<8x4>
  %r2 = mxfp.device_bf16_matmul_transposed_keep %h, %h
      : !mxfp.device_bf16<8x4>, !mxfp.device_bf16<8x4>
        to !mxfp.device_values<8x8>
  mxfp.from_device %r2 into %out : !mxfp.device_values<8x8>, memref<8x8xf32>
  mxfp.release %r2 : !mxfp.device_values<8x8>
  mxfp.release %h : !mxfp.device_bf16<8x4>
  mxfp.release %r : !mxfp.device_values<8x4>
  mxfp.release %db : !mxfp.device_bf16<4x64>
  mxfp.release %da : !mxfp.device_bf16<8x64>
  return
}

// A function through which a kept matrix passes is left as it is, all of
// it: the types cannot change for a part of a chain.

// CHECK-LABEL: func @passes(
// CHECK:       mxfp.device_matmul_transposed_keep
// CHECK:       mxfp.device_quantize
// CHECK:       mxfp.release
// CHECK:       return %{{.*}} : !mxfp.device_matrix<nvfp4, 8x4>
// CHECK-NOT:   tilescale.
func.func @passes(%x: !mxfp.device_matrix<nvfp4, 8x64>,
                  %w: !mxfp.device_matrix<nvfp4, 4x64>)
    -> !mxfp.device_matrix<nvfp4, 8x4> {
  %r = mxfp.device_matmul_transposed_keep %x, %w
      : !mxfp.device_matrix<nvfp4, 8x64>, !mxfp.device_matrix<nvfp4, 4x64>
        to !mxfp.device_values<8x4>
  %h = mxfp.device_quantize %r
      : !mxfp.device_values<8x4> to !mxfp.device_matrix<nvfp4, 8x4>
  mxfp.release %r : !mxfp.device_values<8x4>
  return %h : !mxfp.device_matrix<nvfp4, 8x4>
}

// So is one whose matrix does not come from an mxfp.pack.

// CHECK-LABEL: func @not_at_hand(
// CHECK:       mxfp.to_device
// CHECK:       mxfp.device_matmul_transposed
// CHECK-NOT:   tilescale.
func.func @not_at_hand(%m: !mxfp.matrix<nvfp4, 8x64>, %c: memref<8x8xf32>) {
  %d = mxfp.to_device %m
      : !mxfp.matrix<nvfp4, 8x64> to !mxfp.device_matrix<nvfp4, 8x64>
  mxfp.device_matmul_transposed %d, %d into %c
      : !mxfp.device_matrix<nvfp4, 8x64>, !mxfp.device_matrix<nvfp4, 8x64>,
        memref<8x8xf32>
  mxfp.release %d : !mxfp.device_matrix<nvfp4, 8x64>
  return
}
