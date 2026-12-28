// RUN: mlir-opt %s --one-shot-bufferize="bufferize-function-boundaries" | FileCheck %s
// RUN: not mlir-opt %s --convert-tilescale-to-loops 2>&1 | FileCheck %s --check-prefix=TENSOR

// The tensor form becomes the memref form on the buffers of its operands;
// the buffer of the destination stands for the result.  The destination is
// only written, so a tensor.empty costs one allocation and no copy.

// CHECK-LABEL: func @quantize(
// CHECK-SAME:    %[[X:.*]]: memref<8x64xf32{{.*}}>) -> memref<8x32xi8> {
// CHECK:       %[[AMAX:.*]] = memref.alloc() {{.*}}: memref<8x2xf32>
// CHECK:       tilescale.amax %[[X]] into %[[AMAX]] tile [1, 32] : memref<8x64xf32{{.*}}>, memref<8x2xf32>
// CHECK:       %[[S:.*]] = memref.alloc() {{.*}}: memref<8x2xi8>
// CHECK:       tilescale.encode_scales %[[AMAX]] into %[[S]] as e8m0 times(%{{.*}}) : memref<8x2xf32>, memref<8x2xi8>
// CHECK:       %[[F:.*]] = memref.alloc() {{.*}}: memref<8x2xf32>
// CHECK:       tilescale.decode_scales %[[S]] into %[[F]] as e8m0 reciprocal : memref<8x2xi8>, memref<8x2xf32>
// CHECK:       %[[D:.*]] = memref.alloc() {{.*}}: memref<8x32xi8>
// CHECK:       tilescale.quantize %[[X]], %[[F]] into %[[D]] as e2m1 tile [1, 32] : memref<8x64xf32{{.*}}>, memref<8x2xf32>, memref<8x32xi8>
// CHECK-NOT:   memref.copy
// CHECK:       return %[[D]]
// CHECK-NOT:   tensor

// TENSOR: error: is in its tensor form: bufferize the program before lowering it to loops
func.func @quantize(%x: tensor<8x64xf32>) -> tensor<8x32xi8> {
  %sixth = arith.constant 0.166666672 : f32
  %t0 = tensor.empty() : tensor<8x2xf32>
  %amax = tilescale.amax %x into %t0 tile [1, 32]
      : tensor<8x64xf32>, tensor<8x2xf32> -> tensor<8x2xf32>
  %t1 = tensor.empty() : tensor<8x2xi8>
  %s = tilescale.encode_scales %amax into %t1 as e8m0 times(%sixth)
      : tensor<8x2xf32>, tensor<8x2xi8> -> tensor<8x2xi8>
  %t2 = tensor.empty() : tensor<8x2xf32>
  %f = tilescale.decode_scales %s into %t2 as e8m0 reciprocal
      : tensor<8x2xi8>, tensor<8x2xf32> -> tensor<8x2xf32>
  %t3 = tensor.empty() : tensor<8x32xi8>
  %d = tilescale.quantize %x, %f into %t3 as e2m1 tile [1, 32]
      : tensor<8x64xf32>, tensor<8x2xf32>, tensor<8x32xi8> -> tensor<8x32xi8>
  return %d : tensor<8x32xi8>
}

// A destination that is used afterwards is not written in place.

// CHECK-LABEL: func @keeps(
// CHECK-SAME:    %[[X:.*]]: memref<8x64xf32{{.*}}>, %[[T:.*]]: memref<8x2xf32{{.*}}>)
// CHECK:       %[[NEW:.*]] = memref.alloc() {{.*}}: memref<8x2xf32>
// CHECK:       tilescale.amax %[[X]] into %[[NEW]] tile [1, 32]
// CHECK:       return %[[NEW]], %[[T]]
func.func @keeps(%x: tensor<8x64xf32>, %t: tensor<8x2xf32>)
    -> (tensor<8x2xf32>, tensor<8x2xf32>) {
  %amax = tilescale.amax %x into %t tile [1, 32]
      : tensor<8x64xf32>, tensor<8x2xf32> -> tensor<8x2xf32>
  return %amax, %t : tensor<8x2xf32>, tensor<8x2xf32>
}
