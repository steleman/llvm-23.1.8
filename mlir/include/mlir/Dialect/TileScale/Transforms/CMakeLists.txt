set(LLVM_TARGET_DEFINITIONS Passes.td)
mlir_tablegen(Passes.h.inc -gen-pass-decls -name TileScale)
add_mlir_dialect_tablegen_target(MLIRTileScaleTransformsIncGen)

add_mlir_doc(Passes TileScalePasses ./ -gen-pass-doc)
