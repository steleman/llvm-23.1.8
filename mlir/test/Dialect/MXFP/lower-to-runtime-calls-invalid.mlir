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

// -----

// The runtime library takes buffers.

func.func @tensors(%x: tensor<8x64xf32>) {
  %d = tensor.empty() : tensor<256xi8>
  %s = tensor.empty() : tensor<16xi8>
  // expected-error @+1 {{is in its tensor form, which the runtime library does not take: run mxfp-decompose-to-tilescale first}}
  %m = mxfp.quantize %x into %d, %s
      : tensor<8x64xf32>, tensor<256xi8>, tensor<16xi8>
        to !mxfp.matrix<mxfp4, 8x64>
  return
}
