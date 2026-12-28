// RUN: mlir-opt %s | mlir-opt | FileCheck %s
// RUN: mlir-opt %s --mlir-print-op-generic | mlir-opt | FileCheck %s

// CHECK-LABEL: func private @types(
// CHECK-SAME: !mxfp.matrix<mxfp8_e4m3, 128x4096>
// CHECK-SAME: !mxfp.matrix<mxfp8_e5m2, ?x64>
// CHECK-SAME: !mxfp.matrix<mxfp4, 2x?>
// CHECK-SAME: !mxfp.matrix<nvfp4, ?x?>
// CHECK-SAME: !mxfp.matrix<fp8_e4m3, 1x1>
// CHECK-SAME: !mxfp.matrix<fp8_e5m2, 0x7>
// CHECK-SAME: !mxfp.matrix<fp8_b128_e4m3, 128x256>
// CHECK-SAME: !mxfp.matrix<fp8_b128_e5m2, ?x?>
func.func private @types(!mxfp.matrix<mxfp8_e4m3, 128x4096>,
                         !mxfp.matrix<mxfp8_e5m2, ?x64>,
                         !mxfp.matrix<mxfp4, 2x?>,
                         !mxfp.matrix<nvfp4, ?x?>,
                         !mxfp.matrix<fp8_e4m3, 1x1>,
                         !mxfp.matrix<fp8_e5m2, 0x7>,
                         !mxfp.matrix<fp8_b128_e4m3, 128x256>,
                         !mxfp.matrix<fp8_b128_e5m2, ?x?>)

// CHECK-LABEL: func @quantize(
func.func @quantize(%src: memref<4x48xf32>, %half: memref<?x?xbf16>,
                    %data: memref<?xi8>, %scales: memref<12xi8>,
                    %seed: i64) {
  // CHECK: mxfp.quantize %{{.*}} into %{{.*}}, %{{.*}} : memref<4x48xf32>, memref<?xi8>, memref<12xi8> to !mxfp.matrix<nvfp4, 4x48>
  %0 = mxfp.quantize %src into %data, %scales
      : memref<4x48xf32>, memref<?xi8>, memref<12xi8>
        to !mxfp.matrix<nvfp4, 4x48>
  // CHECK: mxfp.quantize %{{.*}} into %{{.*}}, %{{.*}} stochastic(%{{.*}}) : memref<?x?xbf16>, memref<?xi8>, memref<12xi8> to !mxfp.matrix<mxfp8_e5m2, ?x?>
  %1 = mxfp.quantize %half into %data, %scales stochastic(%seed)
      : memref<?x?xbf16>, memref<?xi8>, memref<12xi8>
        to !mxfp.matrix<mxfp8_e5m2, ?x?>
  return
}

// CHECK-LABEL: func @pack(
func.func @pack(%data: memref<?xi8>, %scales: memref<?xi8>, %global: f32,
                %rows: index, %cols: index) {
  // CHECK: mxfp.pack %{{.*}}, %{{.*}}, %{{.*}} : memref<?xi8>, memref<?xi8> to !mxfp.matrix<mxfp4, 8x64>
  %0 = mxfp.pack %data, %scales, %global
      : memref<?xi8>, memref<?xi8> to !mxfp.matrix<mxfp4, 8x64>
  // CHECK: mxfp.pack %{{.*}}, %{{.*}}, %{{.*}}[%{{.*}}] : memref<?xi8>, memref<?xi8> to !mxfp.matrix<nvfp4, ?x4096>
  %1 = mxfp.pack %data, %scales, %global [%rows]
      : memref<?xi8>, memref<?xi8> to !mxfp.matrix<nvfp4, ?x4096>
  // CHECK: mxfp.pack %{{.*}}, %{{.*}}, %{{.*}}[%{{.*}}, %{{.*}}] : memref<?xi8>, memref<?xi8> to !mxfp.matrix<fp8_e4m3, ?x?>
  %2 = mxfp.pack %data, %scales, %global [%rows, %cols]
      : memref<?xi8>, memref<?xi8> to !mxfp.matrix<fp8_e4m3, ?x?>
  return
}

// CHECK-LABEL: func @use(
func.func @use(%data: memref<?xi8>, %scales: memref<?xi8>, %global: f32,
               %dst: memref<8x64xf32>, %half: memref<?x?xbf16>,
               %c: memref<8x8xf32>, %i: index) -> (f32, f32) {
  %a = mxfp.pack %data, %scales, %global
      : memref<?xi8>, memref<?xi8> to !mxfp.matrix<mxfp4, 8x64>
  %b = mxfp.pack %data, %scales, %global
      : memref<?xi8>, memref<?xi8> to !mxfp.matrix<mxfp8_e4m3, 8x64>
  // CHECK: mxfp.dequantize %{{.*}} into %{{.*}} : !mxfp.matrix<mxfp4, 8x64>, memref<8x64xf32>
  mxfp.dequantize %a into %dst : !mxfp.matrix<mxfp4, 8x64>, memref<8x64xf32>
  // CHECK: mxfp.dequantize %{{.*}} into %{{.*}} : !mxfp.matrix<mxfp4, 8x64>, memref<?x?xbf16>
  mxfp.dequantize %a into %half : !mxfp.matrix<mxfp4, 8x64>, memref<?x?xbf16>
  // CHECK: mxfp.matmul_transposed %{{.*}}, %{{.*}} into %{{.*}} : !mxfp.matrix<mxfp4, 8x64>, !mxfp.matrix<mxfp8_e4m3, 8x64>, memref<8x8xf32>
  mxfp.matmul_transposed %a, %b into %c
      : !mxfp.matrix<mxfp4, 8x64>, !mxfp.matrix<mxfp8_e4m3, 8x64>,
        memref<8x8xf32>
  // CHECK: mxfp.dot %{{.*}}[%{{.*}}], %{{.*}}[%{{.*}}] : !mxfp.matrix<mxfp4, 8x64>, !mxfp.matrix<mxfp8_e4m3, 8x64>
  %d = mxfp.dot %a[%i], %b[%i]
      : !mxfp.matrix<mxfp4, 8x64>, !mxfp.matrix<mxfp8_e4m3, 8x64>
  // CHECK: mxfp.global_scale %{{.*}} : !mxfp.matrix<mxfp4, 8x64>
  %g = mxfp.global_scale %a : !mxfp.matrix<mxfp4, 8x64>
  return %d, %g : f32, f32
}

// CHECK-LABEL: func @device(
// CHECK-SAME: !mxfp.device_matrix<nvfp4, ?x64>
func.func @device(%data: memref<?xi8>, %scales: memref<?xi8>, %global: f32,
                  %other: !mxfp.device_matrix<nvfp4, ?x64>,
                  %c: memref<8x?xf32>) {
  %m = mxfp.pack %data, %scales, %global
      : memref<?xi8>, memref<?xi8> to !mxfp.matrix<nvfp4, 8x64>
  // CHECK: mxfp.to_device %{{.*}} : !mxfp.matrix<nvfp4, 8x64> to !mxfp.device_matrix<nvfp4, 8x64>
  %d = mxfp.to_device %m
      : !mxfp.matrix<nvfp4, 8x64> to !mxfp.device_matrix<nvfp4, 8x64>
  // CHECK: mxfp.device_matmul_transposed %{{.*}}, %{{.*}} into %{{.*}} : !mxfp.device_matrix<nvfp4, 8x64>, !mxfp.device_matrix<nvfp4, ?x64>, memref<8x?xf32>
  mxfp.device_matmul_transposed %d, %other into %c
      : !mxfp.device_matrix<nvfp4, 8x64>, !mxfp.device_matrix<nvfp4, ?x64>,
        memref<8x?xf32>
  // CHECK: mxfp.release %{{.*}} : !mxfp.device_matrix<nvfp4, 8x64>
  mxfp.release %d : !mxfp.device_matrix<nvfp4, 8x64>
  return
}

// CHECK-LABEL: func @device_values(
// CHECK-SAME: !mxfp.device_values<?x64>
func.func @device_values(%a: !mxfp.device_matrix<nvfp4, 8x64>,
                         %b: !mxfp.device_matrix<nvfp4, 64x64>,
                         %other: !mxfp.device_values<?x64>,
                         %c: memref<8x64xf32>) {
  // CHECK: mxfp.device_matmul_transposed_keep %{{.*}}, %{{.*}} : !mxfp.device_matrix<nvfp4, 8x64>, !mxfp.device_matrix<nvfp4, 64x64> to !mxfp.device_values<8x64>
  %r = mxfp.device_matmul_transposed_keep %a, %b
      : !mxfp.device_matrix<nvfp4, 8x64>, !mxfp.device_matrix<nvfp4, 64x64>
        to !mxfp.device_values<8x64>
  // CHECK: mxfp.device_quantize %{{.*}} : !mxfp.device_values<8x64> to !mxfp.device_matrix<mxfp8_e4m3, 8x64>
  %q = mxfp.device_quantize %r
      : !mxfp.device_values<8x64> to !mxfp.device_matrix<mxfp8_e4m3, 8x64>
  // CHECK: mxfp.from_device %{{.*}} into %{{.*}} : !mxfp.device_values<8x64>, memref<8x64xf32>
  mxfp.from_device %r into %c : !mxfp.device_values<8x64>, memref<8x64xf32>
  // CHECK: mxfp.release %{{.*}} : !mxfp.device_values<8x64>
  mxfp.release %r : !mxfp.device_values<8x64>
  mxfp.release %q : !mxfp.device_matrix<mxfp8_e4m3, 8x64>
  return
}

// CHECK-LABEL: func @options(
func.func @options(%src: memref<32x64xf32>, %data: memref<?xi8>,
                   %scales: memref<?xi8>, %seed: i64,
                   %v: !mxfp.device_values<32x64>) {
  // CHECK: mxfp.quantize %{{.*}} into %{{.*}}, %{{.*}} tile_rows(16) : memref<32x64xf32>
  %0 = mxfp.quantize %src into %data, %scales tile_rows(16)
      : memref<32x64xf32>, memref<?xi8>, memref<?xi8>
        to !mxfp.matrix<nvfp4, 32x64>
  // CHECK: mxfp.quantize %{{.*}} into %{{.*}}, %{{.*}} stochastic(%{{.*}}) tile_rows(16) : memref<32x64xf32>
  %1 = mxfp.quantize %src into %data, %scales stochastic(%seed) tile_rows(16)
      : memref<32x64xf32>, memref<?xi8>, memref<?xi8>
        to !mxfp.matrix<nvfp4, 32x64>
  // CHECK: mxfp.device_quantize %{{.*}} stochastic(%{{.*}}) : !mxfp.device_values<32x64>
  %2 = mxfp.device_quantize %v stochastic(%seed)
      : !mxfp.device_values<32x64> to !mxfp.device_matrix<nvfp4, 32x64>
  // CHECK: mxfp.device_quantize %{{.*}} stochastic(%{{.*}}) tile_rows(8) : !mxfp.device_values<32x64>
  %3 = mxfp.device_quantize %v stochastic(%seed) tile_rows(8)
      : !mxfp.device_values<32x64> to !mxfp.device_matrix<nvfp4, 32x64>
  return
}

// CHECK-LABEL: func @ordinary_products(
func.func @ordinary_products(%a: memref<8x64xbf16>, %bt: memref<4x64xbf16>,
                             %b: memref<64x4xbf16>, %c: memref<8x4xf32>,
                             %f: memref<64x4xf32>, %data: memref<?xi8>,
                             %scales: memref<?xi8>) {
  // CHECK: mxfp.bf16_matmul_transposed %{{.*}}, %{{.*}} into %{{.*}} : memref<8x64xbf16>, memref<4x64xbf16>, memref<8x4xf32>
  mxfp.bf16_matmul_transposed %a, %bt into %c
      : memref<8x64xbf16>, memref<4x64xbf16>, memref<8x4xf32>
  // CHECK: mxfp.bf16_matmul %{{.*}}, %{{.*}} into %{{.*}} : memref<8x64xbf16>, memref<64x4xbf16>, memref<8x4xf32>
  mxfp.bf16_matmul %a, %b into %c
      : memref<8x64xbf16>, memref<64x4xbf16>, memref<8x4xf32>
  // CHECK: mxfp.quantize %{{.*}} into %{{.*}}, %{{.*}} transposed : memref<64x4xf32>, memref<?xi8>, memref<?xi8> to !mxfp.matrix<nvfp4, 4x64>
  %m = mxfp.quantize %f into %data, %scales transposed
      : memref<64x4xf32>, memref<?xi8>, memref<?xi8>
        to !mxfp.matrix<nvfp4, 4x64>
  return
}

// CHECK-LABEL: func @device_bf16(
func.func @device_bf16(%a: memref<8x64xbf16>, %b: memref<?x64xbf16>)
    -> !mxfp.device_bf16<8x?> {
  // CHECK: %[[A:.*]] = mxfp.bf16_to_device %{{.*}} : memref<8x64xbf16> to !mxfp.device_bf16<8x64>
  %da = mxfp.bf16_to_device %a : memref<8x64xbf16> to !mxfp.device_bf16<8x64>
  // CHECK: %[[B:.*]] = mxfp.bf16_to_device %{{.*}} : memref<?x64xbf16> to !mxfp.device_bf16<?x64>
  %db = mxfp.bf16_to_device %b : memref<?x64xbf16> to !mxfp.device_bf16<?x64>
  // CHECK: %[[R:.*]] = mxfp.device_bf16_matmul_transposed_keep %[[A]], %[[B]] : !mxfp.device_bf16<8x64>, !mxfp.device_bf16<?x64> to !mxfp.device_values<8x?>
  %r = mxfp.device_bf16_matmul_transposed_keep %da, %db
      : !mxfp.device_bf16<8x64>, !mxfp.device_bf16<?x64>
        to !mxfp.device_values<8x?>
  // CHECK: %[[H:.*]] = mxfp.device_to_bf16 %[[R]] : !mxfp.device_values<8x?> to !mxfp.device_bf16<8x?>
  %h = mxfp.device_to_bf16 %r
      : !mxfp.device_values<8x?> to !mxfp.device_bf16<8x?>
  // CHECK: mxfp.release %[[A]] : !mxfp.device_bf16<8x64>
  mxfp.release %da : !mxfp.device_bf16<8x64>
  mxfp.release %db : !mxfp.device_bf16<?x64>
  mxfp.release %r : !mxfp.device_values<8x?>
  return %h : !mxfp.device_bf16<8x?>
}

// The tensor forms: values, element data and scales are tensors, and an
// operation with a destination returns its result.

// CHECK-LABEL: func @tensors(
func.func @tensors(%x: tensor<8x64xf32>, %h: tensor<8x64xbf16>,
                   %ht: tensor<64x8xbf16>, %seed: i64, %g: f32, %i: index)
    -> (tensor<256xi8>, tensor<32xi8>, tensor<8x64xf32>, tensor<8x8xf32>, f32) {
  %d0 = tensor.empty() : tensor<256xi8>
  %s0 = tensor.empty() : tensor<32xi8>
  // CHECK: %[[M:.*]] = mxfp.quantize %{{.*}} into %{{.*}}, %{{.*}} stochastic(%{{.*}}) tile_rows(2) : tensor<8x64xf32>, tensor<256xi8>, tensor<32xi8> to !mxfp.matrix<nvfp4, 8x64>
  %m = mxfp.quantize %x into %d0, %s0 stochastic(%seed) tile_rows(2)
      : tensor<8x64xf32>, tensor<256xi8>, tensor<32xi8>
        to !mxfp.matrix<nvfp4, 8x64>
  // CHECK: %[[D:.*]] = mxfp.data %[[M]] : !mxfp.matrix<nvfp4, 8x64> -> tensor<256xi8>
  %d = mxfp.data %m : !mxfp.matrix<nvfp4, 8x64> -> tensor<256xi8>
  // CHECK: %[[S:.*]] = mxfp.scales %[[M]] : !mxfp.matrix<nvfp4, 8x64> -> tensor<32xi8>
  %s = mxfp.scales %m : !mxfp.matrix<nvfp4, 8x64> -> tensor<32xi8>
  // CHECK: %[[P:.*]] = mxfp.pack %[[D]], %[[S]], %{{.*}} : tensor<256xi8>, tensor<32xi8> to !mxfp.matrix<nvfp4, 8x64>
  %p = mxfp.pack %d, %s, %g
      : tensor<256xi8>, tensor<32xi8> to !mxfp.matrix<nvfp4, 8x64>
  // CHECK: mxfp.dequantize %[[P]] into %{{.*}} : !mxfp.matrix<nvfp4, 8x64>, tensor<8x64xf32> -> tensor<8x64xf32>
  %v = mxfp.dequantize %p into %x
      : !mxfp.matrix<nvfp4, 8x64>, tensor<8x64xf32> -> tensor<8x64xf32>
  %c0 = tensor.empty() : tensor<8x8xf32>
  // CHECK: mxfp.matmul_transposed %[[M]], %[[P]] into %{{.*}} : !mxfp.matrix<nvfp4, 8x64>, !mxfp.matrix<nvfp4, 8x64>, tensor<8x8xf32> -> tensor<8x8xf32>
  %c = mxfp.matmul_transposed %m, %p into %c0
      : !mxfp.matrix<nvfp4, 8x64>, !mxfp.matrix<nvfp4, 8x64>,
        tensor<8x8xf32> -> tensor<8x8xf32>
  // CHECK: mxfp.bf16_matmul_transposed %{{.*}}, %{{.*}} into %{{.*}} : tensor<8x64xbf16>, tensor<8x64xbf16>, tensor<8x8xf32> -> tensor<8x8xf32>
  %e = mxfp.bf16_matmul_transposed %h, %h into %c0
      : tensor<8x64xbf16>, tensor<8x64xbf16>, tensor<8x8xf32>
        -> tensor<8x8xf32>
  // CHECK: mxfp.bf16_matmul %{{.*}}, %{{.*}} into %{{.*}} : tensor<8x64xbf16>, tensor<64x8xbf16>, tensor<8x8xf32> -> tensor<8x8xf32>
  %f = mxfp.bf16_matmul %h, %ht into %c0
      : tensor<8x64xbf16>, tensor<64x8xbf16>, tensor<8x8xf32>
        -> tensor<8x8xf32>
  %dot = mxfp.dot %m[%i], %p[%i]
      : !mxfp.matrix<nvfp4, 8x64>, !mxfp.matrix<nvfp4, 8x64>
  return %d, %s, %v, %c, %dot
      : tensor<256xi8>, tensor<32xi8>, tensor<8x64xf32>, tensor<8x8xf32>, f32
}
