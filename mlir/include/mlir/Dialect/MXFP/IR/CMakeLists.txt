add_mlir_dialect(MXFPOps mxfp)
add_mlir_doc(MXFPOps MXFP Dialects/ -gen-dialect-doc)

set(LLVM_TARGET_DEFINITIONS MXFPOps.td)
mlir_tablegen(MXFPEnums.h.inc -gen-enum-decls)
mlir_tablegen(MXFPEnums.cpp.inc -gen-enum-defs)
add_mlir_dialect_tablegen_target(MLIRMXFPEnumsIncGen)
