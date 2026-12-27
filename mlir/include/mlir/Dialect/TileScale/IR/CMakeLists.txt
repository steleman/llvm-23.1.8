add_mlir_dialect(TileScaleOps tilescale)
add_mlir_doc(TileScaleOps TileScale Dialects/ -gen-dialect-doc)

set(LLVM_TARGET_DEFINITIONS TileScaleOps.td)
mlir_tablegen(TileScaleEnums.h.inc -gen-enum-decls)
mlir_tablegen(TileScaleEnums.cpp.inc -gen-enum-defs)
mlir_tablegen(TileScaleAttributes.h.inc -gen-attrdef-decls)
mlir_tablegen(TileScaleAttributes.cpp.inc -gen-attrdef-defs)
add_mlir_dialect_tablegen_target(MLIRTileScaleAttributesIncGen)
