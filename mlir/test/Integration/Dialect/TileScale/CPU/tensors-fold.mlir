// A matrix product of constant operands in a block format, written with the
// tensor forms of the tilescale dialect: MXFP4, blocks of 32 with a power of
// two for each.  It is computed twice, and must give the same bits: by
// running the operations, bufferized and lowered to loops, and by the
// compiler, which folds all of them away.

// Run.
// RUN: mlir-opt %s --one-shot-bufferize="bufferize-function-boundaries" \
// RUN:   --convert-tilescale-to-loops --test-lower-to-llvm -o %t.run.mlir
// RUN: mlir-runner %t.run.mlir -e main -entry-point-result=void \
// RUN:   -shared-libs=%mlir_runner_utils,%mlir_c_runner_utils | FileCheck %s

// Folded: of the operations on the constants none is left to run.
// RUN: mlir-opt %s --canonicalize -o %t.folded.mlir
// RUN: FileCheck %s --check-prefix=FOLDED --input-file=%t.folded.mlir
// RUN: mlir-opt %t.folded.mlir \
// RUN:   --one-shot-bufferize="bufferize-function-boundaries" \
// RUN:   --convert-tilescale-to-loops --test-lower-to-llvm -o %t.fold.mlir
// RUN: mlir-runner %t.fold.mlir -e main -entry-point-result=void \
// RUN:   -shared-libs=%mlir_runner_utils,%mlir_c_runner_utils | FileCheck %s

func.func private @printI64(i64)
func.func private @printNewline()

// The bits of a value, so that the last one counts.
func.func @bits(%v: f32) {
  %b = arith.bitcast %v : f32 to i32
  %w = arith.extui %b : i32 to i64
  call @printI64(%w) : (i64) -> ()
  call @printNewline() : () -> ()
  return
}

// The element data of a matrix of 40 columns, and the factors that its
// scales stand for.
func.func @quantize(%x: tensor<?x40xf32>, %rows: index)
    -> (tensor<?x20xi8>, tensor<?x2xf32>) {
  %sixth = arith.constant 0.166666672 : f32
  %t0 = tensor.empty(%rows) : tensor<?x2xf32>
  %amax = tilescale.amax %x into %t0 tile [1, 32]
      : tensor<?x40xf32>, tensor<?x2xf32> -> tensor<?x2xf32>
  %t1 = tensor.empty(%rows) : tensor<?x2xi8>
  %scales = tilescale.encode_scales %amax into %t1 as e8m0 times(%sixth)
      : tensor<?x2xf32>, tensor<?x2xi8> -> tensor<?x2xi8>
  %t2 = tensor.empty(%rows) : tensor<?x2xf32>
  %enc = tilescale.decode_scales %scales into %t2 as e8m0 reciprocal
      : tensor<?x2xi8>, tensor<?x2xf32> -> tensor<?x2xf32>
  %t3 = tensor.empty(%rows) : tensor<?x20xi8>
  %data = tilescale.quantize %x, %enc into %t3 as e2m1 tile [1, 32]
      : tensor<?x40xf32>, tensor<?x2xf32>, tensor<?x20xi8> -> tensor<?x20xi8>
  %t4 = tensor.empty(%rows) : tensor<?x2xf32>
  %dec = tilescale.decode_scales %scales into %t4 as e8m0
      : tensor<?x2xi8>, tensor<?x2xf32> -> tensor<?x2xf32>
  return %data, %dec : tensor<?x20xi8>, tensor<?x2xf32>
}

// FOLDED-LABEL: func.func @main
// FOLDED-NOT:   tilescale.
// FOLDED:       call @quantize
// FOLDED:       tilescale.matmul_transposed
// FOLDED-NOT:   tilescale.
func.func @main() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %n = arith.constant 40 : index
  %a = arith.constant
      dense<[[-4.2280, -0.8414, -277.0613, -263.0037, -286.4167, -2.2824, -0.5308,
      -168.0504, -48.9116, -9.0288, 84.6456, 290.1154, 0.6843, 3.8100, 1.3600,
      -5.0494, 26.3645, -4.5964, -257.2199, 10.0018, -3.2206, 41.7107, -190.5388,
      -5.2134, -7.4300, -3.3220, 7.0651, -30.1064, 1.8141, 16.5201, 0.8717,
      -82.4978, -24.1227, -75.1713, -0.6264, 171.4419, 20.8148, -11.5112, 61.1517,
      2.3751], [24.4777, -0.2072, -31.6318, 31.7798, -46.5274, 27.8669, -103.1264,
      -93.6593, -3.0632, -20.2890, -8.8958, -22.0541, -90.5944, -7.0816, 82.8109,
      26.2069, 14.8606, 39.4682, 10.9855, -10.0084, -6.4330, -316.1831, -22.8713,
      -107.1158, 22.4149, 1.5922, 123.4399, 3.6018, -28.0949, -23.2462, -22.8701,
      1.0743, -7.4254, -0.4750, -1.2796, -257.6580, -2.7899, 290.9188, -11.3880,
      2.7377], [9.6775, 22.0923, -81.4661, 106.5102, -1.4116, -3.3129, 17.9765,
      -0.5131, 0.3920, 292.2387, -89.5844, 268.3665, -1.6153, 14.1262, 0.4415,
      -3.4633, 21.1199, -4.0880, 2.7175, 66.1130, 5.7570, -64.8177, -1.1555,
      35.2515, -0.6662, 13.8616, -3.7996, 32.7600, -3.3557, -6.5557, -35.0487,
      80.3950, 73.5341, 29.4623, 2.3971, 2.6772, 9.8347, -0.5272, -4.7574,
      -89.2620]]> : tensor<3x40xf32>
  %b = arith.constant
      dense<[[-0.2947, 5.3952, 3.9449, -75.3514, 7.3560, 72.2995, 34.5820,
      -222.9687, -2.9521, 2.3949, 0.6379, -1.5886, 7.8277, -11.3282, -4.9688,
      18.9849, -51.9772, 2.6736, 29.5212, 257.7122, 204.1505, -51.4329, -8.8617,
      0.1881, 8.9473, 2.6053, -70.7731, 0.9528, 4.0662, 118.1507, 0.4435, 3.0658,
      -18.1084, -3.6624, 4.9987, -3.7771, -36.7750, 306.7374, 0.8756, -30.8799],
      [199.1707, 286.0927, 27.1106, 10.1468, 8.1600, -18.0064, -0.4631, 36.9696,
      -30.7353, 6.8145, 31.6443, -8.5685, 11.2211, 1.9735, -21.9765, -8.0929,
      -73.1233, 106.7197, -3.8612, -1.1471, 1.7772, -34.9964, -0.4763, -74.9447,
      80.3047, 3.6862, 11.6420, 3.7736, -29.9476, -11.0499, -5.5093, 23.0240,
      -60.9458, 271.6231, -0.3879, -3.2843, 7.1901, -0.5975, -1.8486, 9.6796]]> :
      tensor<2x40xf32>
  %sixth = arith.constant 0.166666672 : f32

  // The same steps as @quantize, here on the constants so that they fold.
  %a0 = tensor.empty() : tensor<3x2xf32>
  %aamax = tilescale.amax %a into %a0 tile [1, 32]
      : tensor<3x40xf32>, tensor<3x2xf32> -> tensor<3x2xf32>
  %a1 = tensor.empty() : tensor<3x2xi8>
  %as = tilescale.encode_scales %aamax into %a1 as e8m0 times(%sixth)
      : tensor<3x2xf32>, tensor<3x2xi8> -> tensor<3x2xi8>
  %aenc = tilescale.decode_scales %as into %a0 as e8m0 reciprocal
      : tensor<3x2xi8>, tensor<3x2xf32> -> tensor<3x2xf32>
  %a3 = tensor.empty() : tensor<3x20xi8>
  %ad = tilescale.quantize %a, %aenc into %a3 as e2m1 tile [1, 32]
      : tensor<3x40xf32>, tensor<3x2xf32>, tensor<3x20xi8> -> tensor<3x20xi8>
  %af = tilescale.decode_scales %as into %a0 as e8m0
      : tensor<3x2xi8>, tensor<3x2xf32> -> tensor<3x2xf32>

  %b0 = tensor.empty() : tensor<2x2xf32>
  %bamax = tilescale.amax %b into %b0 tile [1, 32]
      : tensor<2x40xf32>, tensor<2x2xf32> -> tensor<2x2xf32>
  %b1 = tensor.empty() : tensor<2x2xi8>
  %bs = tilescale.encode_scales %bamax into %b1 as e8m0 times(%sixth)
      : tensor<2x2xf32>, tensor<2x2xi8> -> tensor<2x2xi8>
  %benc = tilescale.decode_scales %bs into %b0 as e8m0 reciprocal
      : tensor<2x2xi8>, tensor<2x2xf32> -> tensor<2x2xf32>
  %b3 = tensor.empty() : tensor<2x20xi8>
  %bd = tilescale.quantize %b, %benc into %b3 as e2m1 tile [1, 32]
      : tensor<2x40xf32>, tensor<2x2xf32>, tensor<2x20xi8> -> tensor<2x20xi8>
  %bf = tilescale.decode_scales %bs into %b0 as e8m0
      : tensor<2x2xi8>, tensor<2x2xf32> -> tensor<2x2xf32>

  %p0 = tensor.empty() : tensor<3x2xf32>
  %p = tilescale.matmul_transposed %ad, %af, %bd, %bf into %p0 inner(%n)
      as e2m1, e2m1 tile [1, 32], [1, 32] group(32)
      : tensor<3x20xi8>, tensor<3x2xf32>, tensor<2x20xi8>, tensor<2x2xf32>,
        tensor<3x2xf32> -> tensor<3x2xf32>

  // The six entries of the product.
  // CHECK:      {{^}}1193410560{{$}}
  // CHECK-NEXT: {{^}}3337093120{{$}}
  // CHECK-NEXT: {{^}}1202192384{{$}}
  // CHECK-NEXT: {{^}}1184366592{{$}}
  // CHECK-NEXT: {{^}}1180434432{{$}}
  // CHECK-NEXT: {{^}}1172307968{{$}}
  scf.for %i = %c0 to %c3 step %c1 {
    scf.for %j = %c0 to %c2 step %c1 {
      %v = tensor.extract %p[%i, %j] : tensor<3x2xf32>
      func.call @bits(%v) : (f32) -> ()
    }
  }

  // The same through @quantize, whose operands are not constants there:
  // this part runs in both cases, and gives the same six entries.
  %adyn = tensor.cast %a : tensor<3x40xf32> to tensor<?x40xf32>
  %bdyn = tensor.cast %b : tensor<2x40xf32> to tensor<?x40xf32>
  %qa, %fa = call @quantize(%adyn, %c3)
      : (tensor<?x40xf32>, index) -> (tensor<?x20xi8>, tensor<?x2xf32>)
  %qb, %fb = call @quantize(%bdyn, %c2)
      : (tensor<?x40xf32>, index) -> (tensor<?x20xi8>, tensor<?x2xf32>)
  %r0 = tensor.empty() : tensor<3x2xf32>
  %r = tilescale.matmul_transposed %qa, %fa, %qb, %fb into %r0 inner(%n)
      as e2m1, e2m1 tile [1, 32], [1, 32] group(32)
      : tensor<?x20xi8>, tensor<?x2xf32>, tensor<?x20xi8>, tensor<?x2xf32>,
        tensor<3x2xf32> -> tensor<3x2xf32>
  // CHECK-NEXT: {{^}}1193410560{{$}}
  // CHECK-NEXT: {{^}}3337093120{{$}}
  // CHECK-NEXT: {{^}}1202192384{{$}}
  // CHECK-NEXT: {{^}}1184366592{{$}}
  // CHECK-NEXT: {{^}}1180434432{{$}}
  // CHECK-NEXT: {{^}}1172307968{{$}}
  scf.for %i = %c0 to %c3 step %c1 {
    scf.for %j = %c0 to %c2 step %c1 {
      %v = tensor.extract %r[%i, %j] : tensor<3x2xf32>
      func.call @bits(%v) : (f32) -> ()
    }
  }
  return
}
