// Nothing of the dialect is left: no operation and no type.
// RUN: mlir-opt %s --mxfp-lower-to-runtime-calls \
// RUN:   | FileCheck %s --implicit-check-not=mxfp. --implicit-check-not='!mxfp'

// The runtime functions are declared once each.
// CHECK-DAG: func.func private @mxfp_rt_quantize_f32(i32, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i32, i64) -> f32
// CHECK-DAG: func.func private @mxfp_rt_quantize_bf16(i32, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i32, i64) -> f32
// CHECK-DAG: func.func private @mxfp_rt_dequantize_f32(i32, !llvm.ptr, !llvm.ptr, f32, i64, i64, !llvm.ptr)
// CHECK-DAG: func.func private @mxfp_rt_dequantize_bf16(i32, !llvm.ptr, !llvm.ptr, f32, i64, i64, !llvm.ptr)
// CHECK-DAG: func.func private @mxfp_rt_gemm_f32(i32, !llvm.ptr, !llvm.ptr, f32, i64, i32, !llvm.ptr, !llvm.ptr, f32, i64, i64, !llvm.ptr)
// CHECK-DAG: func.func private @mxfp_rt_dot(i32, !llvm.ptr, !llvm.ptr, f32, i64, i64, i32, !llvm.ptr, !llvm.ptr, f32, i64, i64, i64) -> f32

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
// CHECK:       %[[GLOBAL:.*]] = call @mxfp_rt_quantize_f32(%[[FMT]], %[[SRCP]], %[[ROWS]], %[[COLS]], %[[DATAP]], %[[SCALESP]], %[[NEAREST]], %[[SEED]])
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
// CHECK:       %[[GLOBAL:.*]] = call @mxfp_rt_quantize_bf16(%{{.*}}, %{{.*}}, %[[ROWS]], %[[COLS]], %{{.*}}, %{{.*}}, %{{.*}}, %[[SEED]])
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
