add_mlir_dialect_library(MLIRMXFPDialect
  MXFP.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Dialect/MXFP

  DEPENDS
  MLIRMXFPOpsIncGen
  MLIRMXFPEnumsIncGen

  LINK_LIBS PUBLIC
  MLIRDialect
  MLIRIR
  MLIRMemRefDialect
  MLIRSideEffectInterfaces
  )
