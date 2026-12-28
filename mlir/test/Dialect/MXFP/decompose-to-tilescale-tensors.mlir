// RUN: mlir-opt %s --mxfp-decompose-to-tilescale | FileCheck %s
// RUN: mlir-opt %s --mxfp-decompose-to-tilescale --canonicalize | FileCheck %s --check-prefix=FOLD

// The tensor forms become the tensor forms of the tilescale dialect.  The
// element data and the scales, tensors in one dimension, are rows by
// columns in between; the destinations of mxfp.quantize give sizes only.

// CHECK-LABEL: func @quantize(
// CHECK-SAME:    %[[X:.*]]: tensor<8x64xf32>) -> (tensor<256xi8>, tensor<16xi8>, f32, tensor<8x64xf32>)
// CHECK:       %[[A0:.*]] = tensor.empty() : tensor<8x2xf32>
// CHECK:       %[[AMAX:.*]] = tilescale.amax %[[X]] into %[[A0]] tile [1, 32] : tensor<8x64xf32>, tensor<8x2xf32> -> tensor<8x2xf32>
// CHECK:       %[[S0:.*]] = tensor.empty() : tensor<8x2xi8>
// CHECK:       %[[S:.*]] = tilescale.encode_scales %[[AMAX]] into %[[S0]] as e8m0 times(%{{.*}}) : tensor<8x2xf32>, tensor<8x2xi8> -> tensor<8x2xi8>
// CHECK:       %[[F:.*]] = tilescale.decode_scales %[[S]] into %{{.*}} as e8m0 reciprocal : tensor<8x2xi8>, tensor<8x2xf32> -> tensor<8x2xf32>
// CHECK:       %[[SFLAT:.*]] = tensor.collapse_shape %[[S]] {{\[}}[0, 1]] : tensor<8x2xi8> into tensor<16xi8>
// CHECK:       %[[D:.*]] = tilescale.quantize %[[X]], %[[F]] into %{{.*}} as e2m1 tile [1, 32] : tensor<8x64xf32>, tensor<8x2xf32>, tensor<8x32xi8> -> tensor<8x32xi8>
// CHECK:       %[[DFLAT:.*]] = tensor.collapse_shape %[[D]] {{\[}}[0, 1]] : tensor<8x32xi8> into tensor<256xi8>
// Read back: the bytes as rows again, and the factors of the scales.
// CHECK:       %[[D2:.*]] = tensor.expand_shape %[[DFLAT]] {{\[}}[0, 1]] output_shape [8, 32] : tensor<256xi8> into tensor<8x32xi8>
// CHECK:       %[[S2:.*]] = tensor.expand_shape %[[SFLAT]] {{\[}}[0, 1]] output_shape [8, 2] : tensor<16xi8> into tensor<8x2xi8>
// CHECK:       %[[DEC:.*]] = tilescale.decode_scales %[[S2]] into %{{.*}} as e8m0 : tensor<8x2xi8>, tensor<8x2xf32> -> tensor<8x2xf32>
// CHECK:       %[[V:.*]] = tilescale.dequantize %[[D2]], %[[DEC]] into %{{.*}} as e2m1 tile [1, 32] : tensor<8x32xi8>, tensor<8x2xf32>, tensor<8x64xf32> -> tensor<8x64xf32>
// The matrix is gone: its bytes are the tensors, its global scale the value.
// CHECK:       return %[[DFLAT]], %[[SFLAT]], %{{.*}}, %[[V]]
// CHECK-NOT:   mxfp.
func.func @quantize(%x: tensor<8x64xf32>)
    -> (tensor<256xi8>, tensor<16xi8>, f32, tensor<8x64xf32>) {
  %d0 = tensor.empty() : tensor<256xi8>
  %s0 = tensor.empty() : tensor<16xi8>
  %m = mxfp.quantize %x into %d0, %s0
      : tensor<8x64xf32>, tensor<256xi8>, tensor<16xi8>
        to !mxfp.matrix<mxfp4, 8x64>
  %d = mxfp.data %m : !mxfp.matrix<mxfp4, 8x64> -> tensor<256xi8>
  %s = mxfp.scales %m : !mxfp.matrix<mxfp4, 8x64> -> tensor<16xi8>
  %g = mxfp.global_scale %m : !mxfp.matrix<mxfp4, 8x64>
  %i = tensor.empty() : tensor<8x64xf32>
  %v = mxfp.dequantize %m into %i
      : !mxfp.matrix<mxfp4, 8x64>, tensor<8x64xf32> -> tensor<8x64xf32>
  return %d, %s, %g, %v : tensor<256xi8>, tensor<16xi8>, f32, tensor<8x64xf32>
}

// Constant weights are quantized by the compiler: two rows of sixteen in
// NVFP4, whose largest magnitude, 12, sets the global scale; the product
// with an argument is all that is left to compute.

// FOLD-LABEL:  func @weights(
// FOLD-SAME:     %[[X:.*]]: tensor<1x16xf32>)
// FOLD-NOT:    mxfp.
// FOLD-DAG:    %[[WD:.*]] = arith.constant dense<{{.*}}> : tensor<2x8xi8>
// FOLD-DAG:    %[[WF:.*]] = arith.constant dense<{{.*}}> : tensor<2x1xf32>
// FOLD-NOT:    tilescale.quantize %{{.*}}, %{{.*}} into %{{.*}} as e2m1 tile [1, 16] : tensor<2x16xf32>
// FOLD:        %[[XD:.*]] = tilescale.quantize %[[X]], %{{.*}} into %{{.*}} as e2m1 tile [1, 16] : tensor<1x16xf32>
// FOLD:        tilescale.matmul_transposed %[[XD]], %{{.*}}, %[[WD]], %[[WF]] into %{{.*}} inner(%{{.*}}) as e2m1, e2m1 tile [1, 16], [1, 16] group(16)
func.func @weights(%x: tensor<1x16xf32>) -> tensor<1x2xf32> {
  %w = arith.constant dense<[[0.5, 1.0, -1.5, 6.0, 0.25, 0.75, 12.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                             [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 1.0, 2.0, 3.0, 4.0]]> : tensor<2x16xf32>
  %wd = tensor.empty() : tensor<16xi8>
  %ws = tensor.empty() : tensor<2xi8>
  %mw = mxfp.quantize %w into %wd, %ws
      : tensor<2x16xf32>, tensor<16xi8>, tensor<2xi8>
        to !mxfp.matrix<nvfp4, 2x16>
  %xd = tensor.empty() : tensor<8xi8>
  %xs = tensor.empty() : tensor<1xi8>
  %mx = mxfp.quantize %x into %xd, %xs
      : tensor<1x16xf32>, tensor<8xi8>, tensor<1xi8>
        to !mxfp.matrix<nvfp4, 1x16>
  %c0 = tensor.empty() : tensor<1x2xf32>
  %c = mxfp.matmul_transposed %mx, %mw into %c0
      : !mxfp.matrix<nvfp4, 1x16>, !mxfp.matrix<nvfp4, 2x16>,
        tensor<1x2xf32> -> tensor<1x2xf32>
  return %c : tensor<1x2xf32>
}

// bfloat16 products on tensors.

// CHECK-LABEL: func @bf16(
// CHECK:       %[[C:.*]] = tilescale.values_matmul %{{.*}}, %{{.*}} transposed into %{{.*}} group(32) : tensor<8x64xbf16>, tensor<4x64xbf16>, tensor<8x4xf32> -> tensor<8x4xf32>
// CHECK:       return %[[C]]
func.func @bf16(%a: tensor<8x64xbf16>, %b: tensor<4x64xbf16>)
    -> tensor<8x4xf32> {
  %c0 = tensor.empty() : tensor<8x4xf32>
  %c = mxfp.bf16_matmul_transposed %a, %b into %c0
      : tensor<8x64xbf16>, tensor<4x64xbf16>, tensor<8x4xf32>
        -> tensor<8x4xf32>
  return %c : tensor<8x4xf32>
}

// A matrix whose bytes are not at hand keeps its operations, which no
// lowering then takes: the runtime library works on buffers.

// CHECK-LABEL: func @not_at_hand(
// CHECK:       mxfp.dequantize
func.func @not_at_hand(%m: !mxfp.matrix<mxfp4, 8x64>, %i: tensor<8x64xf32>)
    -> tensor<8x64xf32> {
  %v = mxfp.dequantize %m into %i
      : !mxfp.matrix<mxfp4, 8x64>, tensor<8x64xf32> -> tensor<8x64xf32>
  return %v : tensor<8x64xf32>
}

// A dot product of rows of constant matrices folds as well: each row is a
// part of the constant bytes.  Row 1 of w is 1 .. 12, 1 .. 4, which NVFP4
// stores as 1 2 3 4 4 6 8 8 8 8 12 12 1 2 3 4: its product with itself is
// 656, as the libmxfp runtime library computes it.

// FOLD-LABEL:  func @dot(
// FOLD-NEXT:   %[[D:.*]] = arith.constant 6.560000e+02 : f32
// FOLD-NEXT:   return %[[D]]
func.func @dot() -> f32 {
  %w = arith.constant dense<[[0.5, 1.0, -1.5, 6.0, 0.25, 0.75, 12.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                             [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 1.0, 2.0, 3.0, 4.0]]> : tensor<2x16xf32>
  %wd = tensor.empty() : tensor<16xi8>
  %ws = tensor.empty() : tensor<2xi8>
  %m = mxfp.quantize %w into %wd, %ws
      : tensor<2x16xf32>, tensor<16xi8>, tensor<2xi8>
        to !mxfp.matrix<nvfp4, 2x16>
  %c1 = arith.constant 1 : index
  %d = mxfp.dot %m[%c1], %m[%c1]
      : !mxfp.matrix<nvfp4, 2x16>, !mxfp.matrix<nvfp4, 2x16>
  return %d : f32
}
