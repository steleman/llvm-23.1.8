// RUN: mlir-opt %s --convert-tilescale-to-loops | FileCheck %s

// Every operation becomes loops with loads, stores and integer arithmetic.
// The values that come out are checked by running them: see
// Integration/Dialect/TileScale.

// CHECK-LABEL: func @amax(
// CHECK-NOT:   tilescale.
// CHECK:       scf.for %[[TI:.*]] = %{{.*}} to %{{.*}}
// CHECK:         scf.for %[[TJ:.*]] = %{{.*}} to %{{.*}}
// The tile, cut short at the end of the matrix.
// CHECK:           %[[R0:.*]] = arith.muli %[[TI]], %{{.*}}
// CHECK:           %[[MAX:.*]] = scf.for %{{.*}} = %[[R0]] to %{{.*}} iter_args(%{{.*}} = %{{.*}}) -> (f32)
// CHECK:             scf.for {{.*}} iter_args(%[[ACC:.*]] = %{{.*}}) -> (f32)
// CHECK:               %[[X:.*]] = memref.load %{{.*}}
// CHECK:               arith.andi %{{.*}}, %{{.*}} : i32
// CHECK:               %[[GT:.*]] = arith.cmpf ogt, %[[A:.*]], %[[ACC]]
// CHECK:               arith.select %[[GT]], %[[A]], %[[ACC]]
// CHECK:           memref.store %[[MAX]], %{{.*}}[%[[TI]], %[[TJ]]]
// CHECK-NOT:   tilescale.
func.func @amax(%x: memref<?x?xf32>, %t: memref<?x?xf32>) {
  tilescale.amax %x into %t tile [4, 32] : memref<?x?xf32>, memref<?x?xf32>
  return
}

// CHECK-LABEL: func @broadcast(
// CHECK:       scf.for %[[I:.*]] = %{{.*}} to %{{.*}}
// CHECK:         scf.for %[[J:.*]] = %{{.*}} to %{{.*}}
// CHECK:           %[[TI:.*]] = arith.divui %[[I]], %{{.*}}
// CHECK:           %[[V:.*]] = memref.load %{{.*}}[%[[TI]], %[[J]]]
// CHECK:           memref.store %[[V]], %{{.*}}[%[[I]], %[[J]]]
// CHECK-NOT:   tilescale.
func.func @broadcast(%t: memref<3x3xi8>, %r: memref<10x3xi8>) {
  tilescale.broadcast %t into %r tile [4, 1] : memref<3x3xi8>, memref<10x3xi8>
  return
}

// The scales: no floating-point operation but the multiplication.

// CHECK-LABEL: func @scales(
// CHECK:       scf.for
// CHECK:           %[[V:.*]] = arith.mulf %{{.*}}, %{{.*}} : f32
// CHECK:           arith.bitcast %[[V]] : f32 to i32
// CHECK-NOT:       arith.{{[a-z]*}}f
// CHECK:           memref.store %{{.*}} : memref<8x2xi8>
// CHECK:       scf.for
// CHECK:           arith.bitcast %{{.*}} : i32 to f32
// CHECK:           arith.divf
// CHECK:           arith.cmpf ogt
// CHECK-NOT:   tilescale.
func.func @scales(%a: memref<8x2xf32>, %s: memref<8x2xi8>, %m: f32) {
  tilescale.encode_scales %a into %s as e8m0 times(%m)
      : memref<8x2xf32>, memref<8x2xi8>
  tilescale.decode_scales %s into %a as e8m0 reciprocal
      : memref<8x2xi8>, memref<8x2xf32>
  return
}

// Four-bit elements: a loop over the bytes of a row, two elements in each.
// bfloat16 is read and written through its bits.

// CHECK-LABEL: func @elements(
// CHECK:       scf.for %[[I:.*]] = %{{.*}} to %{{.*}}
// CHECK:         scf.for %[[K:.*]] = %{{.*}} to %{{.*}}
// CHECK:           %[[J0:.*]] = arith.muli %[[K]], %{{.*}}
// CHECK:           arith.bitcast %{{.*}} : bf16 to i16
// CHECK:           arith.mulf
// CHECK:           arith.bitcast %{{.*}} : bf16 to i16
// CHECK:           arith.mulf
// CHECK:           memref.store %{{.*}}, %{{.*}}[%[[I]], %[[K]]] : memref<8x32xi8>
// CHECK:       scf.for
// CHECK:           arith.bitcast %{{.*}} : i16 to bf16
// CHECK-NOT:   tilescale.
func.func @elements(%x: memref<8x63xbf16>, %f: memref<8x2xf32>,
                    %d: memref<8x32xi8>) {
  tilescale.quantize %x, %f into %d as e2m1 tile [1, 32]
      : memref<8x63xbf16>, memref<8x2xf32>, memref<8x32xi8>
  tilescale.dequantize %d, %f into %x as e2m1 tile [1, 32]
      : memref<8x32xi8>, memref<8x2xf32>, memref<8x63xbf16>
  return
}

// Stochastic rounding: the splitmix64 constants.

// CHECK-LABEL: func @stochastic(
// CHECK-DAG:   arith.constant -7046029254386353131 : i64
// CHECK-DAG:   arith.constant -4658895280553007687 : i64
// CHECK-DAG:   arith.constant -7723592293110705685 : i64
// CHECK-NOT:   tilescale.
func.func @stochastic(%x: memref<8x64xf32>, %f: memref<1x1xf32>,
                      %d: memref<8x64xi8>, %seed: i64) {
  tilescale.quantize %x, %f into %d as e5m2 tile [0, 0] stochastic(%seed)
      : memref<8x64xf32>, memref<1x1xf32>, memref<8x64xi8>
  return
}

// A product: the groups in order with a running sum in f64, and within a
// group eight partial sums, combined in the order the dialect defines and
// multiplied by the factor of each operand.

// CHECK-LABEL: func @product(
// CHECK:       scf.for %[[I:.*]] = %{{.*}} to %{{.*}}
// CHECK:         scf.for %[[J:.*]] = %{{.*}} to %{{.*}}
// CHECK:           %[[TOTAL:.*]] = scf.for %[[P:.*]] = %{{.*}} to %{{.*}} iter_args(%[[ACC:.*]] = %{{.*}}) -> (f64)
// CHECK:             %[[S:.*]]:8 = scf.for %{{.*}} = %{{.*}} to %{{.*}} iter_args({{.*}}) -> (f64, f64, f64, f64, f64, f64, f64, f64)
// CHECK:               arith.extf %{{.*}} : f32 to f64
// CHECK:               arith.mulf %{{.*}}, %{{.*}} : f64
// CHECK:               scf.yield
// CHECK:             %[[S04:.*]] = arith.addf %[[S]]#0, %[[S]]#4 : f64
// CHECK:             %[[S26:.*]] = arith.addf %[[S]]#2, %[[S]]#6 : f64
// CHECK:             %[[EVEN:.*]] = arith.addf %[[S04]], %[[S26]] : f64
// CHECK:             %[[S15:.*]] = arith.addf %[[S]]#1, %[[S]]#5 : f64
// CHECK:             %[[S37:.*]] = arith.addf %[[S]]#3, %[[S]]#7 : f64
// CHECK:             %[[ODD:.*]] = arith.addf %[[S15]], %[[S37]] : f64
// CHECK:             %[[SUM:.*]] = arith.addf %[[EVEN]], %[[ODD]] : f64
// CHECK:             %[[FA:.*]] = arith.extf %{{.*}} : f32 to f64
// CHECK:             %[[X:.*]] = arith.mulf %[[SUM]], %[[FA]] : f64
// CHECK:             %[[FB:.*]] = arith.extf %{{.*}} : f32 to f64
// CHECK:             %[[Y:.*]] = arith.mulf %[[X]], %[[FB]] : f64
// CHECK:             %[[NEXT:.*]] = arith.addf %[[ACC]], %[[Y]] : f64
// CHECK:             scf.yield %[[NEXT]]
// CHECK:           %[[R:.*]] = arith.truncf %[[TOTAL]] : f64 to f32
// CHECK:           memref.store %[[R]], %{{.*}}[%[[I]], %[[J]]]
// CHECK-NOT:   tilescale.
func.func @product(%a: memref<8x32xi8>, %fa: memref<8x4xf32>,
                   %b: memref<4x64xi8>, %fb: memref<1x1xf32>,
                   %c: memref<8x4xf32>, %n: index) {
  tilescale.matmul_transposed %a, %fa, %b, %fb into %c inner(%n)
      as e2m1, e5m2 tile [1, 16], [0, 0] group(16)
      : memref<8x32xi8>, memref<8x4xf32>, memref<4x64xi8>, memref<1x1xf32>,
        memref<8x4xf32>
  return
}

// Plain values: the same sums, without factors.  The second operand is read
// down its columns, or along its rows if it is the transpose.

// CHECK-LABEL: func @values(
// CHECK:       scf.for %[[I:.*]] = %{{.*}} to %{{.*}}
// CHECK:         scf.for %[[J:.*]] = %{{.*}} to %{{.*}}
// CHECK:           %[[TOTAL:.*]] = scf.for {{.*}} iter_args(%[[ACC:.*]] = %{{.*}}) -> (f64)
// CHECK:             %[[S:.*]]:8 = scf.for
// CHECK:               memref.load %{{[a-z0-9_]+}}[%[[I]], %[[K:[a-z0-9_]+]]] : memref<8x64xbf16>
// CHECK:               memref.load %{{[a-z0-9_]+}}[%[[K]], %[[J]]] : memref<64x4xbf16>
// The combined sum goes to the running sum as it is: no factors.
// CHECK:             %[[S04:.*]] = arith.addf %[[S]]#0, %[[S]]#4 : f64
// CHECK:             %[[SUM:.*]] = arith.addf %{{.*}}, %{{.*}} : f64
// CHECK-NOT:         arith.mulf
// CHECK:             %[[NEXT:.*]] = arith.addf %[[ACC]], %{{.*}} : f64
// CHECK-NEXT:        scf.yield %[[NEXT]]
// CHECK:           arith.truncf %[[TOTAL]] : f64 to f32
// CHECK:       scf.for %[[I2:.*]] = %{{.*}} to %{{.*}}
// CHECK:         scf.for %[[J2:.*]] = %{{.*}} to %{{.*}}
// CHECK:               memref.load %{{[a-z0-9_]+}}[%[[J2]], %{{[a-z0-9_]+}}] : memref<4x64xbf16>
// CHECK-NOT:   tilescale.
func.func @values(%a: memref<8x64xbf16>, %b: memref<64x4xbf16>,
                  %bt: memref<4x64xbf16>, %c: memref<8x4xf32>) {
  tilescale.values_matmul %a, %b into %c group(32)
      : memref<8x64xbf16>, memref<64x4xbf16>, memref<8x4xf32>
  tilescale.values_matmul %a, %bt transposed into %c group(32)
      : memref<8x64xbf16>, memref<4x64xbf16>, memref<8x4xf32>
  return
}

// To bfloat16: rounded on the bits, with no conversion operation.

// CHECK-LABEL: func @convert(
// CHECK:       scf.for
// CHECK:         scf.for
// CHECK:           %[[V:.*]] = memref.load %{{.*}} : memref<8x4xf32>
// CHECK:           arith.bitcast %[[V]] : f32 to i32
// CHECK-NOT:       arith.truncf
// CHECK:           %[[H:.*]] = arith.bitcast %{{.*}} : i16 to bf16
// CHECK:           memref.store %[[H]], %{{.*}} : memref<8x4xbf16>
// CHECK-NOT:   tilescale.
func.func @convert(%f: memref<8x4xf32>, %h: memref<8x4xbf16>) {
  tilescale.convert %f into %h : memref<8x4xf32>, memref<8x4xbf16>
  return
}

// The transpose: rows of the matrix are columns of the source.

// CHECK-LABEL: func @transposed(
// CHECK:       scf.for %[[TI:.*]] = %{{.*}} to %{{.*}}
// CHECK:         scf.for %[[TJ:.*]] = %{{.*}} to %{{.*}}
// CHECK:           scf.for %[[I:.*]] = %{{.*}} to %{{.*}} iter_args
// CHECK:             scf.for %[[J:.*]] = %{{.*}} to %{{.*}} iter_args
// CHECK:               memref.load %{{[a-z0-9_]+}}[%[[J]], %[[I]]] : memref<64x8xf32>
// CHECK:       scf.for %[[R:.*]] = %{{.*}} to %{{.*}}
// CHECK:         scf.for %[[K:.*]] = %{{.*}} to %{{.*}}
// CHECK:           %[[C0:.*]] = arith.muli %[[K]], %{{.*}}
// CHECK:           memref.load %{{[a-z0-9_]+}}[%[[C0]], %[[R]]] : memref<64x8xf32>
// CHECK:           memref.store %{{.*}}[%[[R]], %[[K]]] : memref<8x32xi8>
// CHECK-NOT:   tilescale.
func.func @transposed(%b: memref<64x8xf32>, %t: memref<8x2xf32>,
                      %d: memref<8x32xi8>) {
  tilescale.amax %b transposed into %t tile [1, 32]
      : memref<64x8xf32>, memref<8x2xf32>
  tilescale.quantize %b transposed, %t into %d as e2m1 tile [1, 32]
      : memref<64x8xf32>, memref<8x2xf32>, memref<8x32xi8>
  return
}
