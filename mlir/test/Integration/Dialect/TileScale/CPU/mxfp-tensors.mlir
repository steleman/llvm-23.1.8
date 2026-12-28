// A layer written with the tensor forms of the mxfp dialect: activations
// that arrive at run time and constant weights, both in NVFP4, and their
// product.  It is run twice and must give the same bits: as written, where
// the weights are quantized each time the layer runs, and after
// --canonicalize, where the compiler has quantized them.  No runtime
// library is loaded either time.

// As written.
// RUN: mlir-opt %s --mxfp-decompose-to-tilescale \
// RUN:   --one-shot-bufferize="bufferize-function-boundaries" \
// RUN:   --convert-tilescale-to-loops --test-lower-to-llvm -o %t.run.mlir
// RUN: not grep mxfp %t.run.mlir
// RUN: mlir-runner %t.run.mlir -e main -entry-point-result=void \
// RUN:   -shared-libs=%mlir_runner_utils,%mlir_c_runner_utils | FileCheck %s

// With the weights quantized by the compiler.
// RUN: mlir-opt %s --mxfp-decompose-to-tilescale --canonicalize \
// RUN:   -o %t.folded.mlir
// RUN: FileCheck %s --check-prefix=FOLDED --input-file=%t.folded.mlir
// RUN: mlir-opt %t.folded.mlir \
// RUN:   --one-shot-bufferize="bufferize-function-boundaries" \
// RUN:   --convert-tilescale-to-loops --test-lower-to-llvm -o %t.fold.mlir
// RUN: mlir-runner %t.fold.mlir -e main -entry-point-result=void \
// RUN:   -shared-libs=%mlir_runner_utils,%mlir_c_runner_utils | FileCheck %s

func.func private @printI64(i64)
func.func private @printNewline()

// Of the weights only constants are left: their element data and the
// factors of their scales.  The activations are still quantized here.
// FOLDED-LABEL: func.func @layer(
// FOLDED-DAG:   arith.constant dense<{{.*}}> : tensor<2x20xi8>
// FOLDED-DAG:   arith.constant dense<{{.*}}> : tensor<2x3xf32>
// FOLDED-NOT:   tilescale.quantize %{{.*}}, %{{.*}} into %{{.*}} : tensor<2x40xf32>
// FOLDED:       tilescale.quantize %{{.*}}, %{{.*}} into %{{.*}} as e2m1 tile [1, 16] : tensor<3x40xf32>
// FOLDED:       tilescale.matmul_transposed
func.func @layer(%x: tensor<3x40xf32>) -> tensor<3x2xf32> {
  %w = arith.constant
      dense<[[-30.8580, 77.0824, -31.2127, -200.9435, -15.7054, 2.3438, -1.2818,
      -3.2746, 20.6143, 301.1630, 97.2460, -314.2795, -3.4947, -7.4350, 21.5175,
      -112.5619, 221.8928, -19.1775, -0.0018, -3.0722, -60.4074, 3.9655, 14.9623,
      167.1776, -1.6877, 0.5051, -7.1712, -0.9079, 2.7785, -2.2920, -6.4827,
      -51.9752, 9.3208, -11.7437, -36.1615, 2.0643, -2.9232, -105.6337, 7.1285,
      4.3699], [-1.2618, 11.6468, -17.4462, -82.8343, 3.9204, -149.1729, -1.5668,
      -62.4866, 321.3015, 1.1347, -10.9894, -20.6465, -317.7952, -12.3152,
      -0.9106, -265.6041, 1.0927, 7.2924, 2.9316, 99.1731, 7.9766, 8.7966, 9.1616,
      264.6586, -6.0120, -221.3077, -65.5366, 247.6590, -3.3720, -3.1693, 0.8896,
      -56.5040, -157.4761, -5.8323, -2.5965, -80.6976, 38.4694, 8.2298, -6.9024,
      1.9919]]> : tensor<2x40xf32>
  // 40 elements a row: 20 bytes, and 3 blocks of 16.
  %wd = tensor.empty() : tensor<40xi8>
  %ws = tensor.empty() : tensor<6xi8>
  %mw = mxfp.quantize %w into %wd, %ws
      : tensor<2x40xf32>, tensor<40xi8>, tensor<6xi8>
        to !mxfp.matrix<nvfp4, 2x40>
  %xd = tensor.empty() : tensor<60xi8>
  %xs = tensor.empty() : tensor<9xi8>
  %mx = mxfp.quantize %x into %xd, %xs
      : tensor<3x40xf32>, tensor<60xi8>, tensor<9xi8>
        to !mxfp.matrix<nvfp4, 3x40>
  %c0 = tensor.empty() : tensor<3x2xf32>
  %c = mxfp.matmul_transposed %mx, %mw into %c0
      : !mxfp.matrix<nvfp4, 3x40>, !mxfp.matrix<nvfp4, 2x40>,
        tensor<3x2xf32> -> tensor<3x2xf32>
  return %c : tensor<3x2xf32>
}

func.func @main() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %x = arith.constant
      dense<[[-49.8541, -2.0075, -23.3097, 0.7441, -9.7874, 28.1477, 101.6920,
      2.0266, 0.7190, -1.8149, 1.6078, -3.8299, -1.2790, -1.4488, -275.2296,
      -1.0578, 9.6047, 21.1152, -32.0038, 86.5806, 3.5539, 235.5303, -104.8610,
      -0.9666, 0.8709, -3.2748, 106.5576, 49.2927, 281.3950, -9.1247, 2.7070,
      12.1157, -304.6962, -3.2981, -2.1582, -1.7816, 34.5884, -1.9534, -3.1692,
      4.2753], [1.3244, 34.5578, -0.0405, -12.4588, -65.1228, 7.2891, 82.1381,
      -20.1904, -6.9626, -0.0283, 15.2077, 2.5749, -3.5532, 91.9581, -76.1088,
      -0.4410, 140.1472, -0.3802, 23.6684, 2.9826, 12.8343, 5.0819, 96.7376,
      -11.5413, -2.2755, -34.2197, -6.3022, 2.3748, -34.6805, 11.1631, 11.0031,
      -64.9423, -1.9517, 165.2730, 5.1401, -19.6951, 25.7186, 0.0100, -2.5556,
      -89.1627], [-79.9395, -2.4250, -79.8318, 98.9326, 21.3672, -0.8710, -3.2083,
      -61.9279, 34.5955, 2.6609, -1.9049, -1.2119, -33.3263, 3.6217, -0.1004,
      -2.2536, -0.5685, -23.5515, 4.4780, -19.0758, 259.5676, 73.4349, 96.2814,
      0.6316, 55.6933, 1.9198, 214.5915, 89.9885, 9.2113, -52.5931, 294.7004,
      -7.0023, 303.5494, -49.0401, -193.7732, -3.0858, 0.8418, 0.3066, 3.4598,
      28.5099]]> : tensor<3x40xf32>
  %c = call @layer(%x) : (tensor<3x40xf32>) -> tensor<3x2xf32>
  // The bits of the six entries, so that the last bit counts.
  // The values are those that the libmxfp runtime library computes for
  // the same layer.
  // CHECK:      {{^}}3325697398{{$}}
  // CHECK-NEXT: {{^}}1198379483{{$}}
  // CHECK-NEXT: {{^}}1192973041{{$}}
  // CHECK-NEXT: {{^}}1174541081{{$}}
  // CHECK-NEXT: {{^}}3333176719{{$}}
  // CHECK-NEXT: {{^}}3331585466{{$}}
  scf.for %i = %c0 to %c3 step %c1 {
    scf.for %j = %c0 to %c2 step %c1 {
      %v = tensor.extract %c[%i, %j] : tensor<3x2xf32>
      %b = arith.bitcast %v : f32 to i32
      %wide = arith.extui %b : i32 to i64
      func.call @printI64(%wide) : (i64) -> ()
      func.call @printNewline() : () -> ()
    }
  }
  return
}
