// RUN: mlir-opt %s --split-input-file --verify-diagnostics

func.func @tile_rank(%x: memref<8x64xf32>, %t: memref<8x2xf32>) {
  // expected-error @+1 {{expected a tile of two extents, [rows, cols], but got 1}}
  tilescale.amax %x into %t tile [32] : memref<8x64xf32>, memref<8x2xf32>
  return
}

// -----

func.func @tile_negative(%x: memref<8x64xf32>, %t: memref<8x2xf32>) {
  // expected-error @+1 {{invalid tile extent -1}}
  tilescale.amax %x into %t tile [1, -1] : memref<8x64xf32>, memref<8x2xf32>
  return
}

// -----

func.func @amax_shape(%x: memref<8x70xf32>, %t: memref<8x2xf32>) {
  // expected-error @+1 {{the destination must have one entry per tile, 8x3, but has 8x2}}
  tilescale.amax %x into %t tile [1, 32] : memref<8x70xf32>, memref<8x2xf32>
  return
}

// -----

func.func @amax_whole(%x: memref<8x70xf32>, %t: memref<8x1xf32>) {
  // expected-error @+1 {{the destination must have one entry per tile, 1x1, but has 8x1}}
  tilescale.amax %x into %t tile [0, 0] : memref<8x70xf32>, memref<8x1xf32>
  return
}

// -----

func.func @broadcast_shape(%t: memref<3x3xf32>, %r: memref<8x3xf32>) {
  // expected-error @+1 {{the source must have one entry per tile, 2x3, but has 3x3}}
  tilescale.broadcast %t into %r tile [4, 1] : memref<3x3xf32>, memref<8x3xf32>
  return
}

// -----

func.func @broadcast_type(%t: memref<2x3xf32>, %r: memref<8x3xi8>) {
  // expected-error @+1 {{source and destination must have the same element type}}
  tilescale.broadcast %t into %r tile [4, 1] : memref<2x3xf32>, memref<8x3xi8>
  return
}

// -----

func.func @encode_shape(%a: memref<8x3xf32>, %s: memref<8x2xi8>) {
  // expected-error @+1 {{source and destination must have the same shape, but have 8x3 and 8x2}}
  tilescale.encode_scales %a into %s as e8m0 : memref<8x3xf32>, memref<8x2xi8>
  return
}

// -----

func.func @quantize_factors(%x: memref<8x64xf32>, %f: memref<8x4xf32>,
                            %d: memref<8x32xi8>) {
  // expected-error @+1 {{the factors must have one entry per tile, 8x2, but has 8x4}}
  tilescale.quantize %x, %f into %d as e2m1 tile [1, 32]
      : memref<8x64xf32>, memref<8x4xf32>, memref<8x32xi8>
  return
}

// -----

func.func @quantize_data4(%x: memref<8x63xf32>, %f: memref<8x2xf32>,
                          %d: memref<8x63xi8>) {
  // expected-error @+1 {{element data must have the rows of the matrix and a byte for two elements, 8x32, but has 8x63}}
  tilescale.quantize %x, %f into %d as e2m1 tile [1, 32]
      : memref<8x63xf32>, memref<8x2xf32>, memref<8x63xi8>
  return
}

// -----

func.func @dequantize_data8(%x: memref<8x64xf32>, %f: memref<8x2xf32>,
                            %d: memref<8x32xi8>) {
  // expected-error @+1 {{element data must have the rows of the matrix and a byte per element, 8x64, but has 8x32}}
  tilescale.dequantize %d, %f into %x as e4m3 tile [1, 32]
      : memref<8x32xi8>, memref<8x2xf32>, memref<8x64xf32>
  return
}

// -----

func.func @element_type(%x: memref<8x64xf64>, %t: memref<8x2xf32>) {
  // expected-error @+1 {{must be 2D memref of 32-bit float or bfloat16 type values}}
  tilescale.amax %x into %t tile [1, 32] : memref<8x64xf64>, memref<8x2xf32>
  return
}

// -----

func.func @product_group(%a: memref<8x64xi8>, %fa: memref<8x4xf32>,
                         %c: memref<8x8xf32>, %n: index) {
  // expected-error @+1 {{a group of 32 elements crosses the tiles of the first operand, which have 16 columns}}
  tilescale.matmul_transposed %a, %fa, %a, %fa into %c inner(%n)
      as e4m3, e4m3 tile [1, 16], [1, 16] group(32)
      : memref<8x64xi8>, memref<8x4xf32>, memref<8x64xi8>, memref<8x4xf32>,
        memref<8x8xf32>
  return
}

// -----

func.func @product_rows(%a: memref<8x64xi8>, %fa: memref<8x2xf32>,
                        %b: memref<4x64xi8>, %fb: memref<4x2xf32>,
                        %c: memref<8x8xf32>, %n: index) {
  // expected-error @+1 {{the second operand has 4 rows but the destination is 8x8}}
  tilescale.matmul_transposed %a, %fa, %b, %fb into %c inner(%n)
      as e4m3, e4m3 tile [1, 32], [1, 32] group(32)
      : memref<8x64xi8>, memref<8x2xf32>, memref<4x64xi8>, memref<4x2xf32>,
        memref<8x8xf32>
  return
}

// -----

func.func @product_factors(%a: memref<8x64xi8>, %fa: memref<8x2xf32>,
                           %fb: memref<4x2xf32>, %c: memref<8x8xf32>,
                           %n: index) {
  // expected-error @+1 {{the factors of the second operand must have 8 rows, one per tile, but have 4}}
  tilescale.matmul_transposed %a, %fa, %a, %fb into %c inner(%n)
      as e4m3, e4m3 tile [1, 32], [1, 32] group(32)
      : memref<8x64xi8>, memref<8x2xf32>, memref<8x64xi8>, memref<4x2xf32>,
        memref<8x8xf32>
  return
}

// -----

func.func @product_no_group(%a: memref<8x64xi8>, %fa: memref<8x2xf32>,
                            %c: memref<8x8xf32>, %n: index) {
  // expected-error @+1 {{group must be at least 1 but is 0}}
  tilescale.matmul_transposed %a, %fa, %a, %fa into %c inner(%n)
      as e4m3, e4m3 tile [1, 32], [1, 32] group(0)
      : memref<8x64xi8>, memref<8x2xf32>, memref<8x64xi8>, memref<8x2xf32>,
        memref<8x8xf32>
  return
}

// -----

func.func @values_inner(%a: memref<8x64xbf16>, %b: memref<4x64xbf16>,
                        %c: memref<8x64xf32>) {
  // expected-error @+1 {{operands do not fit: the first has 64 columns and the second 4 rows}}
  tilescale.values_matmul %a, %b into %c group(32)
      : memref<8x64xbf16>, memref<4x64xbf16>, memref<8x64xf32>
  return
}

// -----

func.func @values_inner_transposed(%a: memref<8x64xbf16>,
                                   %b: memref<64x4xbf16>,
                                   %c: memref<8x64xf32>) {
  // expected-error @+1 {{operands do not fit: the first has 64 columns and the second 4 columns}}
  tilescale.values_matmul %a, %b transposed into %c group(32)
      : memref<8x64xbf16>, memref<64x4xbf16>, memref<8x64xf32>
  return
}

// -----

func.func @values_result(%a: memref<8x64xbf16>, %b: memref<4x64xbf16>,
                         %c: memref<4x8xf32>) {
  // expected-error @+1 {{destination must be 8x4 but is 4x8}}
  tilescale.values_matmul %a, %b transposed into %c group(32)
      : memref<8x64xbf16>, memref<4x64xbf16>, memref<4x8xf32>
  return
}

// -----

func.func @convert_shape(%f: memref<8x4xf32>, %h: memref<4x8xbf16>) {
  // expected-error @+1 {{source and destination must have the same shape, but have 8x4 and 4x8}}
  tilescale.convert %f into %h : memref<8x4xf32>, memref<4x8xbf16>
  return
}

// -----

func.func @amax_transposed(%b: memref<64x8xf32>, %t: memref<64x1xf32>) {
  // expected-error @+1 {{the destination must have one entry per tile, 8x2, but has 64x1}}
  tilescale.amax %b transposed into %t tile [1, 32]
      : memref<64x8xf32>, memref<64x1xf32>
  return
}

// -----

func.func @quantize_transposed(%b: memref<64x8xf32>, %f: memref<8x2xf32>,
                               %d: memref<64x4xi8>) {
  // expected-error @+1 {{element data must have the rows of the matrix and a byte for two elements, 8x32, but has 64x4}}
  tilescale.quantize %b transposed, %f into %d as e2m1 tile [1, 32]
      : memref<64x8xf32>, memref<8x2xf32>, memref<64x4xi8>
  return
}

// -----

func.func @mixed(%x: tensor<8x64xf32>, %t: memref<8x2xf32>) {
  // expected-error @+1 {{operands must be all memrefs or all tensors, not a mix}}
  tilescale.amax %x into %t tile [1, 32] : tensor<8x64xf32>, memref<8x2xf32>
  return
}

// -----

func.func @no_result(%x: tensor<8x64xf32>, %t: tensor<8x2xf32>) {
  // expected-error @+1 {{expected the number of tensor results (0) to be equal to the number of output tensors (1)}}
  tilescale.amax %x into %t tile [1, 32] : tensor<8x64xf32>, tensor<8x2xf32>
  return
}

// -----

func.func @result_type(%x: tensor<8x64xf32>, %t: tensor<8x2xf32>) {
  // expected-error @+1 {{expected type of operand #1 ('tensor<8x2xf32>') to match type of corresponding result ('tensor<?x?xf32>')}}
  %r = tilescale.amax %x into %t tile [1, 32]
      : tensor<8x64xf32>, tensor<8x2xf32> -> tensor<?x?xf32>
  return
}

// -----

func.func @memref_result(%x: memref<8x64xf32>, %t: memref<8x2xf32>) {
  // expected-error @+1 {{expected the number of tensor results (1) to be equal to the number of output tensors (0)}}
  %r = tilescale.amax %x into %t tile [1, 32]
      : memref<8x64xf32>, memref<8x2xf32> -> tensor<8x2xf32>
  return
}
