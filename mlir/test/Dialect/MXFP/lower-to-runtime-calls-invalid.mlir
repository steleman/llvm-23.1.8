// RUN: mlir-opt %s --mxfp-lower-to-runtime-calls --split-input-file --verify-diagnostics

func.func @region_result(%data: memref<?xi8>, %scales: memref<?xi8>, %g: f32,
                         %cond: i1) {
  %m = mxfp.pack %data, %scales, %g
      : memref<?xi8>, memref<?xi8> to !mxfp.matrix<nvfp4, 4x48>
  // expected-error @+1 {{!mxfp.matrix used or defined by 'scf.if' is not supported by this lowering}}
  %r = scf.if %cond -> (!mxfp.matrix<nvfp4, 4x48>) {
    // expected-error @+1 {{!mxfp.matrix used or defined by 'scf.yield' is not supported by this lowering}}
    scf.yield %m : !mxfp.matrix<nvfp4, 4x48>
  } else {
    // expected-error @+1 {{!mxfp.matrix used or defined by 'scf.yield' is not supported by this lowering}}
    scf.yield %m : !mxfp.matrix<nvfp4, 4x48>
  }
  return
}
