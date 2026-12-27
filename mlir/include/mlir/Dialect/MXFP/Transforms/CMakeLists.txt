set(LLVM_TARGET_DEFINITIONS Passes.td)
mlir_tablegen(Passes.h.inc -gen-pass-decls -name MXFP)
add_mlir_dialect_tablegen_target(MLIRMXFPTransformsIncGen)

add_mlir_doc(Passes MXFPPasses ./ -gen-pass-doc)
