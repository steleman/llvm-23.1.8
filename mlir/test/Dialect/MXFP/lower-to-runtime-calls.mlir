// Nothing of the dialect is left: no operation and no type.
// RUN: mlir-opt %s --mxfp-lower-to-runtime-calls \
// RUN:   | FileCheck %s --implicit-check-not=mxfp. --implicit-check-not='!mxfp'

// The runtime functions are declared once each.
// CHECK-DAG: func.func private @mxfp_rt_quantize_f32(i32, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i32, i64, i64) -> f32
// CHECK-DAG: func.func private @mxfp_rt_quantize_bf16(i32, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i32, i64, i64) -> f32
// CHECK-DAG: func.func private @mxfp_rt_dequantize_f32(i32, !llvm.ptr, !llvm.ptr, f32, i64, i64, !llvm.ptr)
// CHECK-DAG: func.func private @mxfp_rt_dequantize_bf16(i32, !llvm.ptr, !llvm.ptr, f32, i64, i64, !llvm.ptr)
// CHECK-DAG: func.func private @mxfp_rt_gemm_f32(i32, !llvm.ptr, !llvm.ptr, f32, i64, i32, !llvm.ptr, !llvm.ptr, f32, i64, i64, !llvm.ptr)
// CHECK-DAG: func.func private @mxfp_rt_dot(i32, !llvm.ptr, !llvm.ptr, f32, i64, i64, i32, !llvm.ptr, !llvm.ptr, f32, i64, i64, i64) -> f32
// CHECK-DAG: func.func private @mxfp_rt_matrix_to_device(i32, !llvm.ptr, !llvm.ptr, f32, i64, i64) -> !llvm.ptr
// CHECK-DAG: func.func private @mxfp_rt_matrix_release(!llvm.ptr)
// CHECK-DAG: func.func private @mxfp_rt_device_gemm_f32(!llvm.ptr, !llvm.ptr, !llvm.ptr)

// Static sizes; nvfp4 is format 3; rounding to nearest.
// CHECK-LABEL: func.func @quantize(
// CHECK-SAME:    %[[SRC:.*]]: memref<4x48xf32>, %[[DATA:.*]]: memref<?xi8>, %[[SCALES:.*]]: memref<?xi8>, %[[DST:.*]]: memref<4x48xf32>) -> f32
// CHECK-DAG:   %[[DATAI:.*]] = memref.extract_aligned_pointer_as_index %[[DATA]]
// CHECK-DAG:   %[[DATA64:.*]] = arith.index_cast %[[DATAI]] : index to i64
// CHECK-DAG:   %[[DATAP:.*]] = llvm.inttoptr %[[DATA64]] : i64 to !llvm.ptr
// CHECK-DAG:   %[[SCALESI:.*]] = memref.extract_aligned_pointer_as_index %[[SCALES]]
// CHECK-DAG:   %[[SCALES64:.*]] = arith.index_cast %[[SCALESI]] : index to i64
// CHECK-DAG:   %[[SCALESP:.*]] = llvm.inttoptr %[[SCALES64]] : i64 to !llvm.ptr
// CHECK-DAG:   %[[SRCI:.*]] = memref.extract_aligned_pointer_as_index %[[SRC]]
// CHECK-DAG:   %[[SRC64:.*]] = arith.index_cast %[[SRCI]] : index to i64
// CHECK-DAG:   %[[SRCP:.*]] = llvm.inttoptr %[[SRC64]] : i64 to !llvm.ptr
// CHECK-DAG:   %[[ROWS:.*]] = arith.constant 4 : i64
// CHECK-DAG:   %[[COLS:.*]] = arith.constant 48 : i64
// CHECK-DAG:   %[[FMT:.*]] = arith.constant 3 : i32
// CHECK-DAG:   %[[NEAREST:.*]] = arith.constant 0 : i32
// CHECK-DAG:   %[[SEED:.*]] = arith.constant 0 : i64
// CHECK:       %[[GLOBAL:.*]] = call @mxfp_rt_quantize_f32(%[[FMT]], %[[SRCP]], %[[ROWS]], %[[COLS]], %[[DATAP]], %[[SCALESP]], %[[NEAREST]], %[[SEED]], %{{.*}})
// CHECK:       %[[DSTI:.*]] = memref.extract_aligned_pointer_as_index %[[DST]]
// CHECK:       %[[DST64:.*]] = arith.index_cast %[[DSTI]] : index to i64
// CHECK:       %[[DSTP:.*]] = llvm.inttoptr %[[DST64]] : i64 to !llvm.ptr
// CHECK:       call @mxfp_rt_dequantize_f32(%{{.*}}, %[[DATAP]], %[[SCALESP]], %[[GLOBAL]], %[[ROWS]], %[[COLS]], %[[DSTP]])
// CHECK:       return %[[GLOBAL]] : f32

func.func @quantize(%src: memref<4x48xf32>, %data: memref<?xi8>,
                    %scales: memref<?xi8>, %dst: memref<4x48xf32>) -> f32 {
  %m = mxfp.quantize %src into %data, %scales
      : memref<4x48xf32>, memref<?xi8>, memref<?xi8>
        to !mxfp.matrix<nvfp4, 4x48>
  mxfp.dequantize %m into %dst : !mxfp.matrix<nvfp4, 4x48>, memref<4x48xf32>
  %g = mxfp.global_scale %m : !mxfp.matrix<nvfp4, 4x48>
  return %g : f32
}

// Dynamic sizes come from the source; mxfp8_e5m2 is format 1; stochastic
// rounding passes 1 and the seed.
// CHECK-LABEL: func.func @quantize_dynamic(
// CHECK-SAME:    %[[SRC:.*]]: memref<?x?xbf16>, %{{.*}}: memref<?xi8>, %{{.*}}: memref<?xi8>, %[[SEED:.*]]: i64,
// CHECK-DAG:   %[[C0:.*]] = arith.constant 0 : index
// CHECK-DAG:   %[[D0:.*]] = memref.dim %[[SRC]], %[[C0]]
// CHECK-DAG:   %[[ROWS:.*]] = arith.index_cast %[[D0]] : index to i64
// CHECK-DAG:   %[[C1:.*]] = arith.constant 1 : index
// CHECK-DAG:   %[[D1:.*]] = memref.dim %[[SRC]], %[[C1]]
// CHECK-DAG:   %[[COLS:.*]] = arith.index_cast %[[D1]] : index to i64
// CHECK-DAG:   %[[ONE:.*]] = arith.constant 1 : i32
// CHECK:       %[[GLOBAL:.*]] = call @mxfp_rt_quantize_bf16(%{{.*}}, %{{.*}}, %[[ROWS]], %[[COLS]], %{{.*}}, %{{.*}}, %{{.*}}, %[[SEED]], %{{.*}})
// CHECK:       call @mxfp_rt_dequantize_bf16(%{{.*}}, %{{.*}}, %{{.*}}, %[[GLOBAL]], %[[ROWS]], %[[COLS]], %{{.*}})
func.func @quantize_dynamic(%src: memref<?x?xbf16>, %data: memref<?xi8>,
                            %scales: memref<?xi8>, %seed: i64,
                            %dst: memref<?x?xbf16>) {
  %m = mxfp.quantize %src into %data, %scales stochastic(%seed)
      : memref<?x?xbf16>, memref<?xi8>, memref<?xi8>
        to !mxfp.matrix<mxfp8_e5m2, ?x?>
  mxfp.dequantize %m into %dst
      : !mxfp.matrix<mxfp8_e5m2, ?x?>, memref<?x?xbf16>
  return
}

// A dynamic size of mxfp.pack comes from its operand; the product takes the
// columns once; mxfp4 is format 2 and mxfp8_e4m3 is format 0.
// CHECK-LABEL: func.func @products(
// CHECK-SAME:    %{{.*}}: memref<?xi8>, %{{.*}}: memref<?xi8>, %{{.*}}: memref<?xi8>, %{{.*}}: memref<?xi8>, %[[G:.*]]: f32, %[[ROWS:.*]]: index, %{{.*}}: memref<?x8xf32>, %[[I:.*]]: index, %[[J:.*]]: index)
// CHECK-DAG:   %[[AROWS:.*]] = arith.index_cast %[[ROWS]] : index to i64
// CHECK-DAG:   %[[COLS:.*]] = arith.constant 64 : i64
// CHECK-DAG:   %[[BROWS:.*]] = arith.constant 8 : i64
// CHECK-DAG:   %[[FA:.*]] = arith.constant 2 : i32
// CHECK-DAG:   %[[FB:.*]] = arith.constant 0 : i32
// CHECK:       call @mxfp_rt_gemm_f32(%[[FA]], %[[AD:.*]], %[[AS:.*]], %[[G]], %[[AROWS]], %[[FB]], %[[BD:.*]], %[[BS:.*]], %[[G]], %[[BROWS]], %[[COLS]], %{{.*}})
// CHECK-DAG:   %[[I64:.*]] = arith.index_cast %[[I]] : index to i64
// CHECK-DAG:   %[[J64:.*]] = arith.index_cast %[[J]] : index to i64
// CHECK:       %[[D:.*]] = call @mxfp_rt_dot(%{{.*}}, %[[AD]], %[[AS]], %[[G]], %[[AROWS]], %[[I64]], %{{.*}}, %[[BD]], %[[BS]], %[[G]], %[[BROWS]], %[[J64]], %[[COLS]])
// CHECK:       return %[[D]] : f32
func.func @products(%adata: memref<?xi8>, %ascales: memref<?xi8>,
                    %bdata: memref<?xi8>, %bscales: memref<?xi8>, %g: f32,
                    %rows: index, %c: memref<?x8xf32>, %i: index,
                    %j: index) -> f32 {
  %a = mxfp.pack %adata, %ascales, %g [%rows]
      : memref<?xi8>, memref<?xi8> to !mxfp.matrix<mxfp4, ?x64>
  %b = mxfp.pack %bdata, %bscales, %g
      : memref<?xi8>, memref<?xi8> to !mxfp.matrix<mxfp8_e4m3, 8x64>
  mxfp.matmul_transposed %a, %b into %c
      : !mxfp.matrix<mxfp4, ?x64>, !mxfp.matrix<mxfp8_e4m3, 8x64>,
        memref<?x8xf32>
  %d = mxfp.dot %a[%i], %b[%j]
      : !mxfp.matrix<mxfp4, ?x64>, !mxfp.matrix<mxfp8_e4m3, 8x64>
  return %d : f32
}

// Matrices across function boundaries and between blocks: five values each,
// in the order data, scales, global scale, rows, columns.

// CHECK-LABEL: func.func private @external(!llvm.ptr, !llvm.ptr, f32, i64, i64, i32) -> (!llvm.ptr, !llvm.ptr, f32, i64, i64)

func.func private @external(!mxfp.matrix<nvfp4, ?x?>, i32)
    -> !mxfp.matrix<nvfp4, ?x?>

// CHECK-LABEL: func.func @callee(
// CHECK-SAME:    %[[D:.*]]: !llvm.ptr, %[[S:.*]]: !llvm.ptr, %[[G:.*]]: f32, %[[R:.*]]: i64, %[[C:.*]]: i64, %[[I:.*]]: index) -> (f32, !llvm.ptr, !llvm.ptr, f32, i64, i64)
// CHECK:       %[[DOT:.*]] = call @mxfp_rt_dot(%{{.*}}, %[[D]], %[[S]], %[[G]], %[[R]], %{{.*}}, %{{.*}}, %[[D]], %[[S]], %[[G]], %[[R]], %{{.*}}, %[[C]])
// CHECK:       return %[[DOT]], %[[D]], %[[S]], %[[G]], %[[R]], %[[C]] : f32, !llvm.ptr, !llvm.ptr, f32, i64, i64
func.func @callee(%m: !mxfp.matrix<nvfp4, ?x?>, %i: index)
    -> (f32, !mxfp.matrix<nvfp4, ?x?>) {
  %d = mxfp.dot %m[%i], %m[%i]
      : !mxfp.matrix<nvfp4, ?x?>, !mxfp.matrix<nvfp4, ?x?>
  return %d, %m : f32, !mxfp.matrix<nvfp4, ?x?>
}

// CHECK-LABEL: func.func @caller(
// CHECK-SAME:    %{{.*}}: memref<?xi8>, %{{.*}}: memref<?xi8>, %[[G:.*]]: f32, %[[ROWS:.*]]: index, %[[COLS:.*]]: index, %[[I:.*]]: index, %[[X:.*]]: i32)
// CHECK-DAG:   %[[R:.*]] = arith.index_cast %[[ROWS]] : index to i64
// CHECK-DAG:   %[[C:.*]] = arith.index_cast %[[COLS]] : index to i64
// CHECK:       %[[CALL:.*]]:6 = call @callee(%{{.*}}, %{{.*}}, %[[G]], %[[R]], %[[C]], %[[I]]) : (!llvm.ptr, !llvm.ptr, f32, i64, i64, index) -> (f32, !llvm.ptr, !llvm.ptr, f32, i64, i64)
// CHECK:       %[[EXT:.*]]:5 = call @external(%[[CALL]]#1, %[[CALL]]#2, %[[CALL]]#3, %[[CALL]]#4, %[[CALL]]#5, %[[X]]) : (!llvm.ptr, !llvm.ptr, f32, i64, i64, i32) -> (!llvm.ptr, !llvm.ptr, f32, i64, i64)
// CHECK:       %[[SUM:.*]] = arith.addf %[[CALL]]#0, %[[EXT]]#2 : f32
// CHECK:       return %[[SUM]] : f32
func.func @caller(%data: memref<?xi8>, %scales: memref<?xi8>, %g: f32,
                  %rows: index, %cols: index, %i: index, %x: i32) -> f32 {
  %m = mxfp.pack %data, %scales, %g [%rows, %cols]
      : memref<?xi8>, memref<?xi8> to !mxfp.matrix<nvfp4, ?x?>
  %d, %n = call @callee(%m, %i)
      : (!mxfp.matrix<nvfp4, ?x?>, index) -> (f32, !mxfp.matrix<nvfp4, ?x?>)
  %e = call @external(%n, %x)
      : (!mxfp.matrix<nvfp4, ?x?>, i32) -> !mxfp.matrix<nvfp4, ?x?>
  %s = mxfp.global_scale %e : !mxfp.matrix<nvfp4, ?x?>
  %r = arith.addf %d, %s : f32
  return %r : f32
}

// CHECK-LABEL: func.func @blocks(
// CHECK-SAME:    %[[AD:.*]]: !llvm.ptr, %[[AS:.*]]: !llvm.ptr, %[[AG:.*]]: f32, %[[AR:.*]]: i64, %[[AC:.*]]: i64, %[[BD:.*]]: !llvm.ptr, %[[BS:.*]]: !llvm.ptr, %[[BG:.*]]: f32, %[[BR:.*]]: i64, %[[BC:.*]]: i64, %[[COND:.*]]: i1, %{{.*}}: index) -> f32
// CHECK:       cf.cond_br %[[COND]], ^[[USE:.*]](%[[AD]], %[[AS]], %[[AG]], %[[AR]], %[[AC]] : !llvm.ptr, !llvm.ptr, f32, i64, i64), ^[[OTHER:.*]]
// CHECK:     ^[[OTHER]]:
// CHECK:       cf.br ^[[USE]](%[[BD]], %[[BS]], %[[BG]], %[[BR]], %[[BC]] : !llvm.ptr, !llvm.ptr, f32, i64, i64)
// CHECK:     ^[[USE]](%[[MD:.*]]: !llvm.ptr, %[[MS:.*]]: !llvm.ptr, %[[MG:.*]]: f32, %[[MR:.*]]: i64, %[[MC:.*]]: i64):
// CHECK:       call @mxfp_rt_dot(%{{.*}}, %[[MD]], %[[MS]], %[[MG]], %[[MR]], %{{.*}}, %{{.*}}, %[[AD]], %[[AS]], %[[AG]], %[[AR]], %{{.*}}, %[[MC]])
func.func @blocks(%a: !mxfp.matrix<mxfp4, 8x64>, %b: !mxfp.matrix<mxfp4, 8x64>,
                  %cond: i1, %i: index) -> f32 {
  cf.cond_br %cond, ^use(%a : !mxfp.matrix<mxfp4, 8x64>), ^other
^other:
  cf.br ^use(%b : !mxfp.matrix<mxfp4, 8x64>)
^use(%m: !mxfp.matrix<mxfp4, 8x64>):
  %d = mxfp.dot %m[%i], %a[%i]
      : !mxfp.matrix<mxfp4, 8x64>, !mxfp.matrix<mxfp4, 8x64>
  return %d : f32
}

// Matrices that are kept on a device: one handle each, also across
// functions and blocks.

// CHECK-LABEL: func.func @device_product(
// CHECK-SAME:    %[[A:.*]]: !llvm.ptr, %[[B:.*]]: !llvm.ptr, %[[C:.*]]: memref<8x4xf32>) -> !llvm.ptr
// CHECK:       %[[CP:.*]] = llvm.inttoptr %{{.*}} : i64 to !llvm.ptr
// CHECK:       call @mxfp_rt_device_gemm_f32(%[[A]], %[[B]], %[[CP]])
// CHECK:       return %[[B]] : !llvm.ptr
func.func @device_product(%a: !mxfp.device_matrix<nvfp4, 8x64>,
                          %b: !mxfp.device_matrix<nvfp4, 4x64>,
                          %c: memref<8x4xf32>)
    -> !mxfp.device_matrix<nvfp4, 4x64> {
  mxfp.device_matmul_transposed %a, %b into %c
      : !mxfp.device_matrix<nvfp4, 8x64>, !mxfp.device_matrix<nvfp4, 4x64>,
        memref<8x4xf32>
  return %b : !mxfp.device_matrix<nvfp4, 4x64>
}

// CHECK-LABEL: func.func @device_caller(
// CHECK-SAME:    %{{.*}}: memref<?xi8>, %{{.*}}: memref<?xi8>, %[[G:.*]]: f32, %[[C:.*]]: memref<8x4xf32>, %[[COND:.*]]: i1)
// CHECK-DAG:   %[[R8:.*]] = arith.constant 8 : i64
// CHECK-DAG:   %[[R4:.*]] = arith.constant 4 : i64
// CHECK-DAG:   %[[K:.*]] = arith.constant 64 : i64
// CHECK-DAG:   %[[F:.*]] = arith.constant 3 : i32
// CHECK:       %[[HA:.*]] = call @mxfp_rt_matrix_to_device(%{{.*}}, %{{.*}}, %{{.*}}, %[[G]], %[[R8]], %{{.*}})
// CHECK:       %[[HB:.*]] = call @mxfp_rt_matrix_to_device(%{{.*}}, %{{.*}}, %{{.*}}, %[[G]], %[[R4]], %{{.*}})
// CHECK:       %[[HR:.*]] = call @device_product(%[[HA]], %[[HB]], %[[C]]) : (!llvm.ptr, !llvm.ptr, memref<8x4xf32>) -> !llvm.ptr
// CHECK:       %[[HC:.*]] = call @mxfp_rt_matrix_to_device(%{{.*}}, %{{.*}}, %{{.*}}, %[[G]], %[[R4]], %{{.*}})
// CHECK:       cf.cond_br %[[COND]], ^[[FREE:.*]](%[[HC]] : !llvm.ptr), ^[[FREE]](%[[HR]] : !llvm.ptr)
// CHECK:     ^[[FREE]](%[[H:.*]]: !llvm.ptr):
// CHECK:       call @mxfp_rt_matrix_release(%[[H]])
func.func @device_caller(%data: memref<?xi8>, %scales: memref<?xi8>, %g: f32,
                         %c: memref<8x4xf32>, %cond: i1) {
  %ma = mxfp.pack %data, %scales, %g
      : memref<?xi8>, memref<?xi8> to !mxfp.matrix<nvfp4, 8x64>
  %mb = mxfp.pack %data, %scales, %g
      : memref<?xi8>, memref<?xi8> to !mxfp.matrix<nvfp4, 4x64>
  %a = mxfp.to_device %ma
      : !mxfp.matrix<nvfp4, 8x64> to !mxfp.device_matrix<nvfp4, 8x64>
  %b = mxfp.to_device %mb
      : !mxfp.matrix<nvfp4, 4x64> to !mxfp.device_matrix<nvfp4, 4x64>
  %r = call @device_product(%a, %b, %c)
      : (!mxfp.device_matrix<nvfp4, 8x64>, !mxfp.device_matrix<nvfp4, 4x64>,
         memref<8x4xf32>) -> !mxfp.device_matrix<nvfp4, 4x64>
  %a4 = mxfp.to_device %mb
      : !mxfp.matrix<nvfp4, 4x64> to !mxfp.device_matrix<nvfp4, 4x64>
  cf.cond_br %cond, ^free(%a4 : !mxfp.device_matrix<nvfp4, 4x64>),
                    ^free(%r : !mxfp.device_matrix<nvfp4, 4x64>)
^free(%x: !mxfp.device_matrix<nvfp4, 4x64>):
  mxfp.release %x : !mxfp.device_matrix<nvfp4, 4x64>
  return
}

// Results that are kept on a device: a handle as well, with its own release.

// CHECK-LABEL: func.func @chain(
// CHECK-SAME:    %[[X:.*]]: !llvm.ptr, %[[W:.*]]: !llvm.ptr, %[[C:.*]]: memref<8x64xf32>) -> !llvm.ptr
// CHECK:       %[[R:.*]] = call @mxfp_rt_device_gemm(%[[X]], %[[W]]) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
// CHECK:       %[[H:.*]] = call @mxfp_rt_values_quantize(%[[R]], %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (!llvm.ptr, i32, i32, i64, i64) -> !llvm.ptr
// CHECK:       call @mxfp_rt_values_release(%[[R]])
// CHECK:       %[[R2:.*]] = call @mxfp_rt_device_gemm(%[[H]], %[[W]])
// CHECK:       call @mxfp_rt_matrix_release(%[[H]])
// CHECK:       call @mxfp_rt_values_to_host(%[[R2]], %{{.*}}) : (!llvm.ptr, !llvm.ptr) -> ()
// CHECK:       return %[[R2]] : !llvm.ptr
func.func @chain(%x: !mxfp.device_matrix<nvfp4, 8x64>,
                 %w: !mxfp.device_matrix<nvfp4, 64x64>, %c: memref<8x64xf32>)
    -> !mxfp.device_values<8x64> {
  %r = mxfp.device_matmul_transposed_keep %x, %w
      : !mxfp.device_matrix<nvfp4, 8x64>, !mxfp.device_matrix<nvfp4, 64x64>
        to !mxfp.device_values<8x64>
  %h = mxfp.device_quantize %r
      : !mxfp.device_values<8x64> to !mxfp.device_matrix<nvfp4, 8x64>
  mxfp.release %r : !mxfp.device_values<8x64>
  %r2 = mxfp.device_matmul_transposed_keep %h, %w
      : !mxfp.device_matrix<nvfp4, 8x64>, !mxfp.device_matrix<nvfp4, 64x64>
        to !mxfp.device_values<8x64>
  mxfp.release %h : !mxfp.device_matrix<nvfp4, 8x64>
  mxfp.from_device %r2 into %c : !mxfp.device_values<8x64>, memref<8x64xf32>
  return %r2 : !mxfp.device_values<8x64>
}

// The options of quantization: 1 and the seed for stochastic rounding, and
// the number of rows that share a scale.

// CHECK-LABEL: func.func @options(
// CHECK-SAME:    %{{.*}}: memref<32x64xf32>, %{{.*}}: memref<?xi8>, %{{.*}}: memref<?xi8>, %[[SEED:.*]]: i64, %[[V:.*]]: !llvm.ptr) -> !llvm.ptr
// CHECK-DAG:   %[[ONE:.*]] = arith.constant 1 : i32
// CHECK-DAG:   %[[TILE:.*]] = arith.constant 16 : i64
// CHECK:       call @mxfp_rt_quantize_f32(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[ONE]], %[[SEED]], %[[TILE]])
// CHECK-DAG:   %[[ONE2:.*]] = arith.constant 1 : i32
// CHECK-DAG:   %[[TILE2:.*]] = arith.constant 8 : i64
// CHECK:       %[[Q:.*]] = call @mxfp_rt_values_quantize(%[[V]], %{{.*}}, %[[ONE2]], %[[SEED]], %[[TILE2]])
// CHECK:       return %[[Q]] : !llvm.ptr
func.func @options(%src: memref<32x64xf32>, %data: memref<?xi8>,
                   %scales: memref<?xi8>, %seed: i64,
                   %v: !mxfp.device_values<32x64>)
    -> !mxfp.device_matrix<nvfp4, 32x64> {
  %m = mxfp.quantize %src into %data, %scales stochastic(%seed) tile_rows(16)
      : memref<32x64xf32>, memref<?xi8>, memref<?xi8>
        to !mxfp.matrix<nvfp4, 32x64>
  %q = mxfp.device_quantize %v stochastic(%seed) tile_rows(8)
      : !mxfp.device_values<32x64> to !mxfp.device_matrix<nvfp4, 32x64>
  return %q : !mxfp.device_matrix<nvfp4, 32x64>
}

// bfloat16 products: plain pointers and sizes.  The ordinary product gives
// the rows of a, the inner size, and the columns of b.

// CHECK-LABEL: func.func @bf16(
// CHECK-SAME:    %[[A:.*]]: memref<8x64xbf16>, %[[BT:.*]]: memref<?x64xbf16>, %[[B:.*]]: memref<64x4xbf16>, %{{.*}}: memref<8x?xf32>, %{{.*}}: memref<8x4xf32>)
// CHECK-DAG:   %[[C8:.*]] = arith.constant 8 : i64
// CHECK-DAG:   %[[C64:.*]] = arith.constant 64 : i64
// CHECK-DAG:   %[[DIM:.*]] = memref.dim %[[BT]], %{{.*}}
// CHECK-DAG:   %[[N:.*]] = arith.index_cast %[[DIM]] : index to i64
// CHECK:       call @mxfp_rt_bf16_gemm_f32(%{{.*}}, %[[C8]], %{{.*}}, %[[N]], %[[C64]], %{{.*}}) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr) -> ()
// CHECK-DAG:   %[[R:.*]] = arith.constant 8 : i64
// CHECK-DAG:   %[[K:.*]] = arith.constant 64 : i64
// CHECK-DAG:   %[[C4:.*]] = arith.constant 4 : i64
// CHECK:       call @mxfp_rt_bf16_matmul_f32(%{{.*}}, %[[R]], %[[K]], %{{.*}}, %[[C4]], %{{.*}}) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> ()
func.func @bf16(%a: memref<8x64xbf16>, %bt: memref<?x64xbf16>,
                %b: memref<64x4xbf16>, %c: memref<8x?xf32>,
                %d: memref<8x4xf32>) {
  mxfp.bf16_matmul_transposed %a, %bt into %c
      : memref<8x64xbf16>, memref<?x64xbf16>, memref<8x?xf32>
  mxfp.bf16_matmul %a, %b into %d
      : memref<8x64xbf16>, memref<64x4xbf16>, memref<8x4xf32>
  return
}

// The transpose: the runtime gets the rows and columns of the source, the
// matrix has them the other way round.

// CHECK-LABEL: func.func @transposed(
// CHECK-SAME:    %[[SRC:.*]]: memref<64x?xf32>,
// CHECK-DAG:   %[[SROWS:.*]] = arith.constant 64 : i64
// CHECK-DAG:   %[[DIM:.*]] = memref.dim %[[SRC]], %{{.*}}
// CHECK-DAG:   %[[SCOLS:.*]] = arith.index_cast %[[DIM]] : index to i64
// CHECK:       %[[G:.*]] = call @mxfp_rt_quantize_transposed_f32(%{{.*}}, %{{.*}}, %[[SROWS]], %[[SCOLS]], %[[D:.*]], %[[S:.*]], %{{.*}}, %{{.*}}, %{{.*}})
// CHECK:       call @mxfp_rt_dequantize_f32(%{{.*}}, %[[D]], %[[S]], %[[G]], %[[SCOLS]], %[[SROWS]], %{{.*}})
func.func @transposed(%src: memref<64x?xf32>, %data: memref<?xi8>,
                      %scales: memref<?xi8>, %dst: memref<?x64xf32>) {
  %m = mxfp.quantize %src into %data, %scales transposed
      : memref<64x?xf32>, memref<?xi8>, memref<?xi8>
        to !mxfp.matrix<nvfp4, ?x64>
  mxfp.dequantize %m into %dst : !mxfp.matrix<nvfp4, ?x64>, memref<?x64xf32>
  return
}

// bfloat16 matrices kept on a device: one pointer each, also across calls.

// CHECK-LABEL: func.func @device_bf16(
// CHECK-SAME:    %[[A:.*]]: memref<8x64xbf16>, %[[W:.*]]: !llvm.ptr) -> !llvm.ptr
// CHECK-DAG:   %[[R8:.*]] = arith.constant 8 : i64
// CHECK-DAG:   %[[C64:.*]] = arith.constant 64 : i64
// CHECK:       %[[HA:.*]] = call @mxfp_rt_bf16_to_device(%{{.*}}, %[[R8]], %[[C64]]) : (!llvm.ptr, i64, i64) -> !llvm.ptr
// CHECK:       %[[V:.*]] = call @mxfp_rt_device_bf16_gemm(%[[HA]], %[[W]]) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
// CHECK:       %[[H:.*]] = call @mxfp_rt_values_to_bf16(%[[V]]) : (!llvm.ptr) -> !llvm.ptr
// CHECK:       call @mxfp_rt_values_release(%[[V]])
// CHECK:       call @mxfp_rt_bf16_release(%[[HA]])
// CHECK:       return %[[H]] : !llvm.ptr
func.func @device_bf16(%a: memref<8x64xbf16>, %w: !mxfp.device_bf16<?x64>)
    -> !mxfp.device_bf16<8x?> {
  %da = mxfp.bf16_to_device %a : memref<8x64xbf16> to !mxfp.device_bf16<8x64>
  %r = mxfp.device_bf16_matmul_transposed_keep %da, %w
      : !mxfp.device_bf16<8x64>, !mxfp.device_bf16<?x64>
        to !mxfp.device_values<8x?>
  %h = mxfp.device_to_bf16 %r
      : !mxfp.device_values<8x?> to !mxfp.device_bf16<8x?>
  mxfp.release %r : !mxfp.device_values<8x?>
  mxfp.release %da : !mxfp.device_bf16<8x64>
  return %h : !mxfp.device_bf16<8x?>
}
