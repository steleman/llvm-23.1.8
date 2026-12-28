// RUN: mlir-opt %s --split-input-file --verify-diagnostics

// expected-error @+1 {{unknown format 'mxfp16'}}
func.func private @format(!mxfp.matrix<mxfp16, 4x4>)

// -----

// expected-error @+1 {{expected two dimensions, rows x columns, but got 3}}
func.func private @rank(!mxfp.matrix<nvfp4, 4x4x4>)

// -----

func.func @scalar(%data: memref<?xi8>, %scales: memref<?xi8>) {
  // The dialect has no element type: there is no such thing as one value.
  // expected-error @+1 {{expected '<'}}
  %0 = mxfp.pack %data, %scales, %data : memref<?xi8>, memref<?xi8> to !mxfp.matrix
  return
}

// -----

func.func @pack_sizes(%data: memref<?xi8>, %scales: memref<?xi8>, %g: f32) {
  // expected-error @+1 {{expected 1 dynamic sizes, one for each dynamic dimension of the result type, but got 0}}
  %0 = mxfp.pack %data, %scales, %g
      : memref<?xi8>, memref<?xi8> to !mxfp.matrix<nvfp4, ?x64>
  return
}

// -----

func.func @data_too_small(%data: memref<95xi8>, %scales: memref<?xi8>,
                          %g: f32) {
  // 4 rows of 48 four-bit elements take 4 * 24 bytes.
  // expected-error @+1 {{data buffer of 95 bytes is too small: '!mxfp.matrix<nvfp4, 4x48>' needs 96}}
  %0 = mxfp.pack %data, %scales, %g
      : memref<95xi8>, memref<?xi8> to !mxfp.matrix<nvfp4, 4x48>
  return
}

// -----

func.func @scales_too_small(%src: memref<4x40xf32>, %data: memref<?xi8>,
                            %scales: memref<7xi8>) {
  // 4 rows of 40 elements in blocks of 32 take 4 * 2 scales.
  // expected-error @+1 {{scales buffer of 7 bytes is too small: '!mxfp.matrix<mxfp8_e4m3, 4x40>' needs 8}}
  %0 = mxfp.quantize %src into %data, %scales
      : memref<4x40xf32>, memref<?xi8>, memref<7xi8>
        to !mxfp.matrix<mxfp8_e4m3, 4x40>
  return
}

// -----

func.func @quantize_shape(%src: memref<4x40xf32>, %data: memref<?xi8>,
                          %scales: memref<?xi8>) {
  // expected-error @+1 {{shape of the source (4x40) does not match the matrix type '!mxfp.matrix<mxfp8_e4m3, 4x48>'}}
  %0 = mxfp.quantize %src into %data, %scales
      : memref<4x40xf32>, memref<?xi8>, memref<?xi8>
        to !mxfp.matrix<mxfp8_e4m3, 4x48>
  return
}

// -----

func.func @quantize_strided(
    %src: memref<4x40xf32, strided<[80, 2], offset: 0>>,
    %data: memref<?xi8>, %scales: memref<?xi8>) {
  // expected-error @+1 {{expects the source to be a memref with the identity layout (contiguous)}}
  %0 = mxfp.quantize %src into %data, %scales
      : memref<4x40xf32, strided<[80, 2], offset: 0>>, memref<?xi8>,
        memref<?xi8> to !mxfp.matrix<mxfp8_e4m3, 4x40>
  return
}

// -----

func.func @quantize_element(%src: memref<4x40xf64>, %data: memref<?xi8>,
                            %scales: memref<?xi8>) {
  // expected-error @+1 {{operand #0 must be 2D memref of 32-bit float or bfloat16 type values}}
  %0 = mxfp.quantize %src into %data, %scales
      : memref<4x40xf64>, memref<?xi8>, memref<?xi8>
        to !mxfp.matrix<mxfp8_e4m3, 4x40>
  return
}

// -----

func.func @block_sizes(%data: memref<?xi8>, %scales: memref<?xi8>, %g: f32,
                       %c: memref<8x8xf32>) {
  %a = mxfp.pack %data, %scales, %g
      : memref<?xi8>, memref<?xi8> to !mxfp.matrix<nvfp4, 8x64>
  %b = mxfp.pack %data, %scales, %g
      : memref<?xi8>, memref<?xi8> to !mxfp.matrix<mxfp4, 8x64>
  // expected-error @+1 {{operands have different block sizes: nvfp4 has 16 and mxfp4 has 32}}
  mxfp.matmul_transposed %a, %b into %c
      : !mxfp.matrix<nvfp4, 8x64>, !mxfp.matrix<mxfp4, 8x64>, memref<8x8xf32>
  return
}

// -----

func.func @block_128(%data: memref<?xi8>, %scales: memref<2xi8>, %g: f32,
                     %c: memref<1x1xf32>) {
  // One row of 300 elements in blocks of 128 takes 3 scales.
  // expected-error @+1 {{scales buffer of 2 bytes is too small: '!mxfp.matrix<fp8_b128_e4m3, 1x300>' needs 3}}
  %a = mxfp.pack %data, %scales, %g
      : memref<?xi8>, memref<2xi8> to !mxfp.matrix<fp8_b128_e4m3, 1x300>
  return
}

// -----

func.func @block_128_product(%data: memref<?xi8>, %scales: memref<?xi8>,
                             %g: f32, %c: memref<1x1xf32>) {
  %a = mxfp.pack %data, %scales, %g
      : memref<?xi8>, memref<?xi8> to !mxfp.matrix<fp8_b128_e4m3, 1x256>
  %b = mxfp.pack %data, %scales, %g
      : memref<?xi8>, memref<?xi8> to !mxfp.matrix<mxfp8_e4m3, 1x256>
  // expected-error @+1 {{operands have different block sizes: fp8_b128_e4m3 has 128 and mxfp8_e4m3 has 32}}
  mxfp.matmul_transposed %a, %b into %c
      : !mxfp.matrix<fp8_b128_e4m3, 1x256>, !mxfp.matrix<mxfp8_e4m3, 1x256>,
        memref<1x1xf32>
  return
}

// -----

func.func @columns(%data: memref<?xi8>, %scales: memref<?xi8>, %g: f32,
                   %i: index) -> f32 {
  %a = mxfp.pack %data, %scales, %g
      : memref<?xi8>, memref<?xi8> to !mxfp.matrix<nvfp4, 8x64>
  %b = mxfp.pack %data, %scales, %g
      : memref<?xi8>, memref<?xi8> to !mxfp.matrix<nvfp4, 8x32>
  // expected-error @+1 {{operands have different numbers of columns: 64 and 32}}
  %d = mxfp.dot %a[%i], %b[%i]
      : !mxfp.matrix<nvfp4, 8x64>, !mxfp.matrix<nvfp4, 8x32>
  return %d : f32
}

// -----

func.func @product_shape(%data: memref<?xi8>, %scales: memref<?xi8>, %g: f32,
                         %c: memref<8x8xf32>) {
  %a = mxfp.pack %data, %scales, %g
      : memref<?xi8>, memref<?xi8> to !mxfp.matrix<nvfp4, 8x64>
  %b = mxfp.pack %data, %scales, %g
      : memref<?xi8>, memref<?xi8> to !mxfp.matrix<nvfp4, 4x64>
  // expected-error @+1 {{destination must have the rows of the first operand by the rows of the second (8x4) but has 8x8}}
  mxfp.matmul_transposed %a, %b into %c
      : !mxfp.matrix<nvfp4, 8x64>, !mxfp.matrix<nvfp4, 4x64>, memref<8x8xf32>
  return
}

// -----

func.func @dequantize_shape(%data: memref<?xi8>, %scales: memref<?xi8>,
                            %g: f32, %dst: memref<8x32xf32>) {
  %a = mxfp.pack %data, %scales, %g
      : memref<?xi8>, memref<?xi8> to !mxfp.matrix<nvfp4, 8x64>
  // expected-error @+1 {{shape of the destination (8x32) does not match the matrix type '!mxfp.matrix<nvfp4, 8x64>'}}
  mxfp.dequantize %a into %dst : !mxfp.matrix<nvfp4, 8x64>, memref<8x32xf32>
  return
}

// -----

func.func @to_device_format(%m: !mxfp.matrix<nvfp4, 8x64>) {
  // expected-error @+1 {{result must have the format and the shape of the operand, '!mxfp.matrix<nvfp4, 8x64>', but is '!mxfp.device_matrix<mxfp4, 8x64>'}}
  %d = mxfp.to_device %m
      : !mxfp.matrix<nvfp4, 8x64> to !mxfp.device_matrix<mxfp4, 8x64>
  return
}

// -----

func.func @to_device_shape(%m: !mxfp.matrix<nvfp4, 8x64>) {
  // expected-error @+1 {{result must have the format and the shape of the operand}}
  %d = mxfp.to_device %m
      : !mxfp.matrix<nvfp4, 8x64> to !mxfp.device_matrix<nvfp4, ?x64>
  return
}

// -----

func.func @device_block_sizes(%a: !mxfp.device_matrix<nvfp4, 8x64>,
                              %b: !mxfp.device_matrix<mxfp4, 8x64>,
                              %c: memref<8x8xf32>) {
  // expected-error @+1 {{operands have different block sizes: nvfp4 has 16 and mxfp4 has 32}}
  mxfp.device_matmul_transposed %a, %b into %c
      : !mxfp.device_matrix<nvfp4, 8x64>, !mxfp.device_matrix<mxfp4, 8x64>,
        memref<8x8xf32>
  return
}

// -----

func.func @device_product_shape(%a: !mxfp.device_matrix<nvfp4, 8x64>,
                                %b: !mxfp.device_matrix<nvfp4, 4x64>,
                                %c: memref<8x8xf32>) {
  // expected-error @+1 {{destination must have the rows of the first operand by the rows of the second (8x4) but has 8x8}}
  mxfp.device_matmul_transposed %a, %b into %c
      : !mxfp.device_matrix<nvfp4, 8x64>, !mxfp.device_matrix<nvfp4, 4x64>,
        memref<8x8xf32>
  return
}

// -----

// expected-error @+1 {{expected two dimensions, rows x columns, but got 1}}
func.func private @device_rank(!mxfp.device_matrix<nvfp4, 4>)

// -----

func.func @keep_shape(%a: !mxfp.device_matrix<nvfp4, 8x64>,
                      %b: !mxfp.device_matrix<nvfp4, 4x64>) {
  // expected-error @+1 {{result must have the rows of the first operand by the rows of the second (8x4) but is '!mxfp.device_values<8x8>'}}
  %r = mxfp.device_matmul_transposed_keep %a, %b
      : !mxfp.device_matrix<nvfp4, 8x64>, !mxfp.device_matrix<nvfp4, 4x64>
        to !mxfp.device_values<8x8>
  return
}

// -----

func.func @device_quantize_shape(%r: !mxfp.device_values<8x64>) {
  // expected-error @+1 {{result must have the shape of the operand, '!mxfp.device_values<8x64>', but is '!mxfp.device_matrix<nvfp4, 8x32>'}}
  %q = mxfp.device_quantize %r
      : !mxfp.device_values<8x64> to !mxfp.device_matrix<nvfp4, 8x32>
  return
}

// -----

func.func @from_device_shape(%r: !mxfp.device_values<8x64>,
                             %c: memref<8x32xf32>) {
  // expected-error @+1 {{shape of the destination (8x32) does not match '!mxfp.device_values<8x64>'}}
  mxfp.from_device %r into %c : !mxfp.device_values<8x64>, memref<8x32xf32>
  return
}

// -----

func.func @release_host(%m: !mxfp.matrix<nvfp4, 8x64>) {
  // expected-error @+1 {{operand #0 must be}}
  mxfp.release %m : !mxfp.matrix<nvfp4, 8x64>
  return
}

// -----

func.func @tile_rows(%src: memref<4x64xf32>, %data: memref<?xi8>,
                     %scales: memref<?xi8>) {
  // expected-error @+1 {{tile_rows must be at least 1 but is 0}}
  %0 = mxfp.quantize %src into %data, %scales tile_rows(0)
      : memref<4x64xf32>, memref<?xi8>, memref<?xi8>
        to !mxfp.matrix<nvfp4, 4x64>
  return
}

// -----

func.func @bf16_inner(%a: memref<8x64xbf16>, %b: memref<4x32xbf16>,
                      %c: memref<8x4xf32>) {
  // expected-error @+1 {{operands do not fit: the first has 64 columns and the second 32 columns}}
  mxfp.bf16_matmul_transposed %a, %b into %c
      : memref<8x64xbf16>, memref<4x32xbf16>, memref<8x4xf32>
  return
}

// -----

func.func @bf16_matmul_inner(%a: memref<8x64xbf16>, %b: memref<32x4xbf16>,
                             %c: memref<8x4xf32>) {
  // expected-error @+1 {{operands do not fit: the first has 64 columns and the second 32 rows}}
  mxfp.bf16_matmul %a, %b into %c
      : memref<8x64xbf16>, memref<32x4xbf16>, memref<8x4xf32>
  return
}

// -----

func.func @bf16_matmul_result(%a: memref<8x64xbf16>, %b: memref<64x4xbf16>,
                              %c: memref<8x8xf32>) {
  // expected-error @+1 {{destination must be 8x4 but is 8x8}}
  mxfp.bf16_matmul %a, %b into %c
      : memref<8x64xbf16>, memref<64x4xbf16>, memref<8x8xf32>
  return
}

// -----

func.func @quantize_transposed_shape(%src: memref<64x4xf32>,
                                     %data: memref<?xi8>,
                                     %scales: memref<?xi8>) {
  // expected-error @+1 {{shape of the source (64x4), transposed, does not match the matrix type '!mxfp.matrix<nvfp4, 64x4>'}}
  %m = mxfp.quantize %src into %data, %scales transposed
      : memref<64x4xf32>, memref<?xi8>, memref<?xi8>
        to !mxfp.matrix<nvfp4, 64x4>
  return
}

// -----

func.func @bf16_to_device_shape(%a: memref<8x64xbf16>) {
  // expected-error @+1 {{shape of the source (8x64) does not match '!mxfp.device_bf16<8x32>'}}
  %d = mxfp.bf16_to_device %a : memref<8x64xbf16> to !mxfp.device_bf16<8x32>
  return
}

// -----

func.func @device_bf16_inner(%a: !mxfp.device_bf16<8x64>,
                             %b: !mxfp.device_bf16<4x32>) {
  // expected-error @+1 {{operands do not fit: the first has 64 columns and the second 32 columns}}
  %r = mxfp.device_bf16_matmul_transposed_keep %a, %b
      : !mxfp.device_bf16<8x64>, !mxfp.device_bf16<4x32>
        to !mxfp.device_values<8x4>
  return
}

// -----

func.func @device_bf16_result(%a: !mxfp.device_bf16<8x64>,
                              %b: !mxfp.device_bf16<4x64>) {
  // expected-error @+1 {{result must have the rows of the first operand by the rows of the second (8x4) but is '!mxfp.device_values<4x8>'}}
  %r = mxfp.device_bf16_matmul_transposed_keep %a, %b
      : !mxfp.device_bf16<8x64>, !mxfp.device_bf16<4x64>
        to !mxfp.device_values<4x8>
  return
}

// -----

func.func @device_to_bf16_shape(%r: !mxfp.device_values<8x64>) {
  // expected-error @+1 {{result must have the shape of the operand, '!mxfp.device_values<8x64>', but is '!mxfp.device_bf16<8x32>'}}
  %h = mxfp.device_to_bf16 %r
      : !mxfp.device_values<8x64> to !mxfp.device_bf16<8x32>
  return
}

// -----

// expected-error @+1 {{expected two dimensions, rows x columns, but got 1}}
func.func private @device_bf16_rank(!mxfp.device_bf16<8>)

// -----

func.func @mixed(%x: tensor<8x64xf32>, %d: memref<256xi8>, %s: memref<16xi8>) {
  // expected-error @+1 {{operands must be all memrefs or all tensors, not a mix}}
  %m = mxfp.quantize %x into %d, %s
      : tensor<8x64xf32>, memref<256xi8>, memref<16xi8>
        to !mxfp.matrix<mxfp4, 8x64>
  return
}

// -----

func.func @no_result(%m: !mxfp.matrix<mxfp4, 8x64>, %x: tensor<8x64xf32>) {
  // expected-error @+1 {{with a tensor destination must have one result, of the type of the destination}}
  mxfp.dequantize %m into %x : !mxfp.matrix<mxfp4, 8x64>, tensor<8x64xf32>
  return
}

// -----

func.func @memref_result(%m: !mxfp.matrix<mxfp4, 8x64>, %c: memref<8x8xf32>) {
  // expected-error @+1 {{with a memref destination must not have a result}}
  %r = mxfp.matmul_transposed %m, %m into %c
      : !mxfp.matrix<mxfp4, 8x64>, !mxfp.matrix<mxfp4, 8x64>, memref<8x8xf32>
        -> tensor<8x8xf32>
  return
}

// -----

func.func @data_size(%m: !mxfp.matrix<mxfp4, 8x64>) {
  // expected-error @+1 {{result must hold the 256 bytes of element data of '!mxfp.matrix<mxfp4, 8x64>' but has 512 elements}}
  %d = mxfp.data %m : !mxfp.matrix<mxfp4, 8x64> -> tensor<512xi8>
  return
}

// -----

func.func @scales_size(%m: !mxfp.matrix<mxfp4, 8x64>) {
  // expected-error @+1 {{result must hold the 16 block scales of '!mxfp.matrix<mxfp4, 8x64>' but has 8 elements}}
  %s = mxfp.scales %m : !mxfp.matrix<mxfp4, 8x64> -> tensor<8xi8>
  return
}
