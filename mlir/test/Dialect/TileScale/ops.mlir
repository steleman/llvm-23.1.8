// RUN: mlir-opt %s | mlir-opt | FileCheck %s
// RUN: mlir-opt %s --mlir-print-op-generic | mlir-opt | FileCheck %s

// CHECK-LABEL: func @quantize(
func.func @quantize(%x: memref<128x128xf32>, %amax: memref<128x4xf32>,
                    %scales: memref<128x4xi8>, %enc: memref<128x4xf32>,
                    %data: memref<128x64xi8>, %sixth: f32, %seed: i64) {
  // CHECK: tilescale.amax %{{.*}} into %{{.*}} tile [1, 32] : memref<128x128xf32>, memref<128x4xf32>
  tilescale.amax %x into %amax tile [1, 32]
      : memref<128x128xf32>, memref<128x4xf32>
  // CHECK: tilescale.encode_scales %{{.*}} into %{{.*}} as e8m0 times(%{{.*}}) : memref<128x4xf32>, memref<128x4xi8>
  tilescale.encode_scales %amax into %scales as e8m0 times(%sixth)
      : memref<128x4xf32>, memref<128x4xi8>
  // CHECK: tilescale.encode_scales %{{.*}} into %{{.*}} as e4m3 : memref<128x4xf32>, memref<128x4xi8>
  tilescale.encode_scales %amax into %scales as e4m3
      : memref<128x4xf32>, memref<128x4xi8>
  // CHECK: tilescale.decode_scales %{{.*}} into %{{.*}} as e8m0 reciprocal : memref<128x4xi8>, memref<128x4xf32>
  tilescale.decode_scales %scales into %enc as e8m0 reciprocal
      : memref<128x4xi8>, memref<128x4xf32>
  // CHECK: tilescale.decode_scales %{{.*}} into %{{.*}} as e4m3 times(%{{.*}}) : memref<128x4xi8>, memref<128x4xf32>
  tilescale.decode_scales %scales into %enc as e4m3 times(%sixth)
      : memref<128x4xi8>, memref<128x4xf32>
  // CHECK: tilescale.decode_scales %{{.*}} into %{{.*}} as e4m3 times(%{{.*}}) reciprocal : memref<128x4xi8>, memref<128x4xf32>
  tilescale.decode_scales %scales into %enc as e4m3 times(%sixth) reciprocal
      : memref<128x4xi8>, memref<128x4xf32>
  // CHECK: tilescale.quantize %{{.*}}, %{{.*}} into %{{.*}} as e2m1 tile [1, 32] : memref<128x128xf32>, memref<128x4xf32>, memref<128x64xi8>
  tilescale.quantize %x, %enc into %data as e2m1 tile [1, 32]
      : memref<128x128xf32>, memref<128x4xf32>, memref<128x64xi8>
  // CHECK: tilescale.quantize %{{.*}}, %{{.*}} into %{{.*}} as e2m1 tile [1, 32] stochastic(%{{.*}}) : memref<128x128xf32>, memref<128x4xf32>, memref<128x64xi8>
  tilescale.quantize %x, %enc into %data as e2m1 tile [1, 32] stochastic(%seed)
      : memref<128x128xf32>, memref<128x4xf32>, memref<128x64xi8>
  // CHECK: tilescale.dequantize %{{.*}}, %{{.*}} into %{{.*}} as e2m1 tile [1, 32] : memref<128x64xi8>, memref<128x4xf32>, memref<128x128xf32>
  tilescale.dequantize %data, %enc into %x as e2m1 tile [1, 32]
      : memref<128x64xi8>, memref<128x4xf32>, memref<128x128xf32>
  return
}

// Other tiles: shared by rows, the whole matrix, short last tiles, dynamic
// extents, eight-bit elements and bfloat16.

// CHECK-LABEL: func @tiles(
func.func @tiles(%x: memref<10x70xbf16>, %t: memref<3x3xf32>,
                 %all: memref<1x1xf32>, %rows: memref<10x3xf32>,
                 %d: memref<?x?xf32>, %dt: memref<?x?xf32>,
                 %data: memref<10x70xi8>, %odd: memref<10x35xi8>,
                 %ti: memref<3x3xi8>, %ri: memref<10x3xi8>) {
  // CHECK: tilescale.amax %{{.*}} into %{{.*}} tile [4, 32] : memref<10x70xbf16>, memref<3x3xf32>
  tilescale.amax %x into %t tile [4, 32] : memref<10x70xbf16>, memref<3x3xf32>
  // CHECK: tilescale.amax %{{.*}} into %{{.*}} tile [0, 0] : memref<10x70xbf16>, memref<1x1xf32>
  tilescale.amax %x into %all tile [0, 0]
      : memref<10x70xbf16>, memref<1x1xf32>
  // CHECK: tilescale.amax %{{.*}} into %{{.*}} tile [1, 128] : memref<?x?xf32>, memref<?x?xf32>
  tilescale.amax %d into %dt tile [1, 128] : memref<?x?xf32>, memref<?x?xf32>
  // CHECK: tilescale.broadcast %{{.*}} into %{{.*}} tile [4, 1] : memref<3x3xf32>, memref<10x3xf32>
  tilescale.broadcast %t into %rows tile [4, 1]
      : memref<3x3xf32>, memref<10x3xf32>
  // CHECK: tilescale.broadcast %{{.*}} into %{{.*}} tile [4, 1] : memref<3x3xi8>, memref<10x3xi8>
  tilescale.broadcast %ti into %ri tile [4, 1]
      : memref<3x3xi8>, memref<10x3xi8>
  // CHECK: tilescale.quantize %{{.*}}, %{{.*}} into %{{.*}} as e4m3 tile [4, 32] : memref<10x70xbf16>, memref<3x3xf32>, memref<10x70xi8>
  tilescale.quantize %x, %t into %data as e4m3 tile [4, 32]
      : memref<10x70xbf16>, memref<3x3xf32>, memref<10x70xi8>
  // CHECK: tilescale.quantize %{{.*}}, %{{.*}} into %{{.*}} as e5m2 tile [0, 0] : memref<10x70xbf16>, memref<1x1xf32>, memref<10x70xi8>
  tilescale.quantize %x, %all into %data as e5m2 tile [0, 0]
      : memref<10x70xbf16>, memref<1x1xf32>, memref<10x70xi8>
  // CHECK: tilescale.dequantize %{{.*}}, %{{.*}} into %{{.*}} as e2m1 tile [4, 32] : memref<10x35xi8>, memref<3x3xf32>, memref<10x70xbf16>
  tilescale.dequantize %odd, %t into %x as e2m1 tile [4, 32]
      : memref<10x35xi8>, memref<3x3xf32>, memref<10x70xbf16>
  return
}

// CHECK-LABEL: func @product(
func.func @product(%a: memref<128x2048xi8>, %fa: memref<128x256xf32>,
                   %b: memref<64x4096xi8>, %fb: memref<1x1xf32>,
                   %c: memref<128x64xf32>, %n: index) {
  // CHECK: tilescale.matmul_transposed %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} into %{{.*}} inner(%{{.*}}) as e2m1, e5m2 tile [1, 16], [0, 0] group(16) : memref<128x2048xi8>, memref<128x256xf32>, memref<64x4096xi8>, memref<1x1xf32>, memref<128x64xf32>
  tilescale.matmul_transposed %a, %fa, %b, %fb into %c inner(%n)
      as e2m1, e5m2 tile [1, 16], [0, 0] group(16)
      : memref<128x2048xi8>, memref<128x256xf32>,
        memref<64x4096xi8>, memref<1x1xf32>, memref<128x64xf32>
  return
}

// CHECK-LABEL: func @values(
func.func @values(%a: memref<8x64xbf16>, %b: memref<64x4xbf16>,
                  %bt: memref<4x64xbf16>, %c: memref<8x4xf32>,
                  %f: memref<?x?xf32>, %d: memref<?x?xf32>) {
  // CHECK: tilescale.values_matmul %{{.*}}, %{{.*}} into %{{.*}} group(32) : memref<8x64xbf16>, memref<64x4xbf16>, memref<8x4xf32>
  tilescale.values_matmul %a, %b into %c group(32)
      : memref<8x64xbf16>, memref<64x4xbf16>, memref<8x4xf32>
  // CHECK: tilescale.values_matmul %{{.*}}, %{{.*}} transposed into %{{.*}} group(32) : memref<8x64xbf16>, memref<4x64xbf16>, memref<8x4xf32>
  tilescale.values_matmul %a, %bt transposed into %c group(32)
      : memref<8x64xbf16>, memref<4x64xbf16>, memref<8x4xf32>
  // CHECK: tilescale.values_matmul %{{.*}}, %{{.*}} into %{{.*}} group(16) : memref<?x?xf32>, memref<?x?xf32>, memref<?x?xf32>
  tilescale.values_matmul %f, %f into %d group(16)
      : memref<?x?xf32>, memref<?x?xf32>, memref<?x?xf32>
  return
}

// CHECK-LABEL: func @convert(
func.func @convert(%f: memref<8x4xf32>, %h: memref<8x4xbf16>) {
  // CHECK: tilescale.convert %{{.*}} into %{{.*}} : memref<8x4xf32>, memref<8x4xbf16>
  tilescale.convert %f into %h : memref<8x4xf32>, memref<8x4xbf16>
  // CHECK: tilescale.convert %{{.*}} into %{{.*}} : memref<8x4xbf16>, memref<8x4xf32>
  tilescale.convert %h into %f : memref<8x4xbf16>, memref<8x4xf32>
  return
}

// CHECK-LABEL: func @transposed(
func.func @transposed(%b: memref<64x8xf32>, %t: memref<8x2xf32>,
                      %d: memref<8x32xi8>, %seed: i64) {
  // CHECK: tilescale.amax %{{.*}} transposed into %{{.*}} tile [1, 32] : memref<64x8xf32>, memref<8x2xf32>
  tilescale.amax %b transposed into %t tile [1, 32]
      : memref<64x8xf32>, memref<8x2xf32>
  // CHECK: tilescale.quantize %{{.*}} transposed, %{{.*}} into %{{.*}} as e2m1 tile [1, 32] stochastic(%{{.*}}) : memref<64x8xf32>, memref<8x2xf32>, memref<8x32xi8>
  tilescale.quantize %b transposed, %t into %d as e2m1 tile [1, 32]
      stochastic(%seed) : memref<64x8xf32>, memref<8x2xf32>, memref<8x32xi8>
  return
}

// The tensor forms: the destination gives the shape, and the operation
// returns the result.

// CHECK-LABEL: func @tensors(
func.func @tensors(%x: tensor<8x64xf32>, %h: tensor<8x64xbf16>, %m: f32,
                   %seed: i64, %n: index) -> tensor<8x8xf32> {
  %t0 = tensor.empty() : tensor<8x2xf32>
  // CHECK: %[[AMAX:.*]] = tilescale.amax %{{.*}} into %{{.*}} tile [1, 32] : tensor<8x64xf32>, tensor<8x2xf32> -> tensor<8x2xf32>
  %amax = tilescale.amax %x into %t0 tile [1, 32]
      : tensor<8x64xf32>, tensor<8x2xf32> -> tensor<8x2xf32>
  %t1 = tensor.empty() : tensor<8x2xi8>
  // CHECK: %[[S:.*]] = tilescale.encode_scales %[[AMAX]] into %{{.*}} as e8m0 times(%{{.*}}) : tensor<8x2xf32>, tensor<8x2xi8> -> tensor<8x2xi8>
  %s = tilescale.encode_scales %amax into %t1 as e8m0 times(%m)
      : tensor<8x2xf32>, tensor<8x2xi8> -> tensor<8x2xi8>
  // CHECK: %[[F:.*]] = tilescale.decode_scales %[[S]] into %{{.*}} as e8m0 reciprocal : tensor<8x2xi8>, tensor<8x2xf32> -> tensor<8x2xf32>
  %f = tilescale.decode_scales %s into %t0 as e8m0 reciprocal
      : tensor<8x2xi8>, tensor<8x2xf32> -> tensor<8x2xf32>
  %t2 = tensor.empty() : tensor<8x32xi8>
  // CHECK: %[[D:.*]] = tilescale.quantize %{{.*}}, %[[F]] into %{{.*}} as e2m1 tile [1, 32] stochastic(%{{.*}}) : tensor<8x64xf32>, tensor<8x2xf32>, tensor<8x32xi8> -> tensor<8x32xi8>
  %d = tilescale.quantize %x, %f into %t2 as e2m1 tile [1, 32]
      stochastic(%seed)
      : tensor<8x64xf32>, tensor<8x2xf32>, tensor<8x32xi8> -> tensor<8x32xi8>
  // CHECK: tilescale.dequantize %[[D]], %[[F]] into %{{.*}} as e2m1 tile [1, 32] : tensor<8x32xi8>, tensor<8x2xf32>, tensor<8x64xbf16> -> tensor<8x64xbf16>
  %back = tilescale.dequantize %d, %f into %h as e2m1 tile [1, 32]
      : tensor<8x32xi8>, tensor<8x2xf32>, tensor<8x64xbf16>
        -> tensor<8x64xbf16>
  %t3 = tensor.empty() : tensor<8x8xf32>
  // CHECK: tilescale.matmul_transposed %[[D]], %[[F]], %[[D]], %[[F]] into %{{.*}} inner(%{{.*}}) as e2m1, e2m1 tile [1, 32], [1, 32] group(32) : tensor<8x32xi8>, tensor<8x2xf32>, tensor<8x32xi8>, tensor<8x2xf32>, tensor<8x8xf32> -> tensor<8x8xf32>
  %c = tilescale.matmul_transposed %d, %f, %d, %f into %t3 inner(%n)
      as e2m1, e2m1 tile [1, 32], [1, 32] group(32)
      : tensor<8x32xi8>, tensor<8x2xf32>, tensor<8x32xi8>, tensor<8x2xf32>,
        tensor<8x8xf32> -> tensor<8x8xf32>
  // CHECK: tilescale.values_matmul %{{.*}}, %{{.*}} transposed into %{{.*}} group(32) : tensor<8x64xbf16>, tensor<8x64xbf16>, tensor<8x8xf32> -> tensor<8x8xf32>
  %v = tilescale.values_matmul %back, %h transposed into %t3 group(32)
      : tensor<8x64xbf16>, tensor<8x64xbf16>, tensor<8x8xf32>
        -> tensor<8x8xf32>
  // CHECK: tilescale.convert %{{.*}} into %{{.*}} : tensor<8x64xf32>, tensor<8x64xbf16> -> tensor<8x64xbf16>
  %cv = tilescale.convert %x into %h
      : tensor<8x64xf32>, tensor<8x64xbf16> -> tensor<8x64xbf16>
  // CHECK: tilescale.broadcast %{{.*}} into %{{.*}} tile [1, 32] : tensor<8x2xf32>, tensor<8x64xf32> -> tensor<8x64xf32>
  %b = tilescale.broadcast %f into %x tile [1, 32]
      : tensor<8x2xf32>, tensor<8x64xf32> -> tensor<8x64xf32>
  return %c : tensor<8x8xf32>
}
