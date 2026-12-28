// RUN: mlir-opt %s --canonicalize | FileCheck %s

// On constants the tensor forms fold.  The values here can be checked by
// hand; many more are compared with the operations as they run by the
// harness outside the tree.

// The largest magnitude of each pair, a NaN left out.

// CHECK-LABEL: func @amax(
// CHECK:       %[[C:.*]] = arith.constant dense<{{\[}}[3.000000e+00, 2.000000e+00], [7.000000e+00, 0.000000e+00]]> : tensor<2x2xf32>
// CHECK-NEXT:  return %[[C]]
func.func @amax() -> tensor<2x2xf32> {
  %x = arith.constant dense<[[1.0, -3.0, 2.0, 0.5], [-7.0, 0x7FC00000, 0x7FC00000, 0xFFC00000]]> : tensor<2x4xf32>
  %init = tensor.empty() : tensor<2x2xf32>
  %r = tilescale.amax %x into %init tile [1, 2]
      : tensor<2x4xf32>, tensor<2x2xf32> -> tensor<2x2xf32>
  return %r : tensor<2x2xf32>
}

// The transpose of 2x4 is 4x2; each of its rows is one tile.

// CHECK-LABEL: func @amax_transposed(
// CHECK:       arith.constant dense<{{\[}}[7.000000e+00], [3.000000e+00], [2.000000e+00], [5.000000e-01]]> : tensor<4x1xf32>
func.func @amax_transposed() -> tensor<4x1xf32> {
  %x = arith.constant dense<[[1.0, -3.0, 2.0, 0.5], [-7.0, 0.0, 0.0, 0.0]]> : tensor<2x4xf32>
  %init = tensor.empty() : tensor<4x1xf32>
  %r = tilescale.amax %x transposed into %init tile [1, 2]
      : tensor<2x4xf32>, tensor<4x1xf32> -> tensor<4x1xf32>
  return %r : tensor<4x1xf32>
}

// E8M0: 2^(code - 127), rounded up: 1 is 127, 3 goes to 4, 0.25 is 125,
// 0 is the smallest code.  As factors for encoding: the reciprocals.

// CHECK-LABEL: func @scales(
// CHECK-DAG:   %[[S:.*]] = arith.constant dense<{{\[}}[127, -127, 125, 0]]> : tensor<1x4xi8>
// CHECK-DAG:   %[[F:.*]] = arith.constant dense<{{\[}}[1.000000e+00, 2.500000e-01, 4.000000e+00, 1.70141183E+38]]> : tensor<1x4xf32>
// CHECK:       return %[[S]], %[[F]]
func.func @scales() -> (tensor<1x4xi8>, tensor<1x4xf32>) {
  %x = arith.constant dense<[[1.0, 3.0, 0.25, 0.0]]> : tensor<1x4xf32>
  %i0 = tensor.empty() : tensor<1x4xi8>
  %s = tilescale.encode_scales %x into %i0 as e8m0
      : tensor<1x4xf32>, tensor<1x4xi8> -> tensor<1x4xi8>
  %i1 = tensor.empty() : tensor<1x4xf32>
  %f = tilescale.decode_scales %s into %i1 as e8m0 reciprocal
      : tensor<1x4xi8>, tensor<1x4xf32> -> tensor<1x4xf32>
  return %s, %f : tensor<1x4xi8>, tensor<1x4xf32>
}

// E2M1, two elements in a byte, the first in the low four bits: 0.5 is 1,
// 1 is 2, -1.5 is 8 + 3, 6 is 7; 0.25 is a tie and goes to the even 0, 0.75
// a tie that goes to the even 1, 100 becomes the largest value, a NaN +6.
// Read back, and multiplied by itself: the sum of the squares.

// CHECK-LABEL: func @elements(
// CHECK-DAG:   %[[D:.*]] = arith.constant dense<{{\[}}[33, 123, 32, 119]]> : tensor<1x4xi8>
// CHECK-DAG:   %[[V:.*]] = arith.constant dense<{{\[}}[5.000000e-01, 1.000000e+00, -1.500000e+00, 6.000000e+00, 0.000000e+00, 1.000000e+00, 6.000000e+00, 6.000000e+00]]> : tensor<1x8xf32>
// CHECK-DAG:   %[[P:.*]] = arith.constant dense<1.125000e+02> : tensor<1x1xf32>
// CHECK:       return %[[D]], %[[V]], %[[P]]
func.func @elements() -> (tensor<1x4xi8>, tensor<1x8xf32>, tensor<1x1xf32>) {
  %x = arith.constant dense<[[0.5, 1.0, -1.5, 6.0, 0.25, 0.75, 100.0, 0x7FC00000]]> : tensor<1x8xf32>
  %one = arith.constant dense<1.0> : tensor<1x1xf32>
  %n = arith.constant 8 : index
  %i0 = tensor.empty() : tensor<1x4xi8>
  %d = tilescale.quantize %x, %one into %i0 as e2m1 tile [0, 0]
      : tensor<1x8xf32>, tensor<1x1xf32>, tensor<1x4xi8> -> tensor<1x4xi8>
  %i1 = tensor.empty() : tensor<1x8xf32>
  %v = tilescale.dequantize %d, %one into %i1 as e2m1 tile [0, 0]
      : tensor<1x4xi8>, tensor<1x1xf32>, tensor<1x8xf32> -> tensor<1x8xf32>
  %i2 = tensor.empty() : tensor<1x1xf32>
  %p = tilescale.matmul_transposed %d, %one, %d, %one into %i2 inner(%n)
      as e2m1, e2m1 tile [0, 0], [0, 0] group(16)
      : tensor<1x4xi8>, tensor<1x1xf32>, tensor<1x4xi8>, tensor<1x1xf32>,
        tensor<1x1xf32> -> tensor<1x1xf32>
  return %d, %v, %p : tensor<1x4xi8>, tensor<1x8xf32>, tensor<1x1xf32>
}

// Plain values: [1 2] times the column [3 4], and times the row [3 4]
// transposed; and f32 to bf16, where 1 + 2^-8 is a tie that goes to 1.

// CHECK-LABEL: func @values(
// CHECK-DAG:   %[[P:.*]] = arith.constant dense<1.100000e+01> : tensor<1x1xf32>
// CHECK-DAG:   %[[H:.*]] = arith.constant dense<{{\[}}[1.000000e+00, 3.000000e+00]]> : tensor<1x2xbf16>
// CHECK:       return %[[P]], %[[P]], %[[H]]
func.func @values() -> (tensor<1x1xf32>, tensor<1x1xf32>, tensor<1x2xbf16>) {
  %a = arith.constant dense<[[1.0, 2.0]]> : tensor<1x2xbf16>
  %b = arith.constant dense<[[3.0], [4.0]]> : tensor<2x1xbf16>
  %bt = arith.constant dense<[[3.0, 4.0]]> : tensor<1x2xbf16>
  %i0 = tensor.empty() : tensor<1x1xf32>
  %p = tilescale.values_matmul %a, %b into %i0 group(32)
      : tensor<1x2xbf16>, tensor<2x1xbf16>, tensor<1x1xf32> -> tensor<1x1xf32>
  %q = tilescale.values_matmul %a, %bt transposed into %i0 group(32)
      : tensor<1x2xbf16>, tensor<1x2xbf16>, tensor<1x1xf32> -> tensor<1x1xf32>
  %f = arith.constant dense<[[0x3F808000, 3.0]]> : tensor<1x2xf32>
  %i1 = tensor.empty() : tensor<1x2xbf16>
  %h = tilescale.convert %f into %i1
      : tensor<1x2xf32>, tensor<1x2xbf16> -> tensor<1x2xbf16>
  return %p, %q, %h : tensor<1x1xf32>, tensor<1x1xf32>, tensor<1x2xbf16>
}

// A value per tile repeated over its tile, whatever its type.

// CHECK-LABEL: func @broadcast(
// CHECK:       arith.constant dense<{{\[}}[5, 5, 9], [5, 5, 9]]> : tensor<2x3xi8>
func.func @broadcast() -> tensor<2x3xi8> {
  %x = arith.constant dense<[[5, 9]]> : tensor<1x2xi8>
  %init = tensor.empty() : tensor<2x3xi8>
  %r = tilescale.broadcast %x into %init tile [2, 2]
      : tensor<1x2xi8>, tensor<2x3xi8> -> tensor<2x3xi8>
  return %r : tensor<2x3xi8>
}

// Not folded: an input that is not a constant, a scalar that is not, and
// the memref form.

// CHECK-LABEL: func @not_folded(
// CHECK:       tilescale.amax %{{.*}} into
// CHECK:       tilescale.encode_scales %{{.*}} into %{{.*}} as e8m0 times(
// CHECK:       tilescale.amax %{{.*}} into %{{.*}} tile [1, 2] : memref<2x4xf32>, memref<2x2xf32>
func.func @not_folded(%x: tensor<2x4xf32>, %m: f32, %b: memref<2x4xf32>,
                      %t: memref<2x2xf32>)
    -> (tensor<2x2xf32>, tensor<1x2xi8>) {
  %init = tensor.empty() : tensor<2x2xf32>
  %r = tilescale.amax %x into %init tile [1, 2]
      : tensor<2x4xf32>, tensor<2x2xf32> -> tensor<2x2xf32>
  %c = arith.constant dense<[[1.0, 3.0]]> : tensor<1x2xf32>
  %i0 = tensor.empty() : tensor<1x2xi8>
  %s = tilescale.encode_scales %c into %i0 as e8m0 times(%m)
      : tensor<1x2xf32>, tensor<1x2xi8> -> tensor<1x2xi8>
  tilescale.amax %b into %t tile [1, 2] : memref<2x4xf32>, memref<2x2xf32>
  return %r, %s : tensor<2x2xf32>, tensor<1x2xi8>
}
