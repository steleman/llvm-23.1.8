add_mlir_dialect_library(MLIRMXFPTransforms
  DecomposeToTileScale.cpp
  LowerToRuntimeCalls.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Dialect/MXFP/Transforms

  DEPENDS
  MLIRMXFPTransformsIncGen

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRControlFlowDialect
  MLIRFuncDialect
  MLIRIR
  MLIRLLVMDialect
  MLIRMemRefDialect
  MLIRMXFPDialect
  MLIRPass
  MLIRTensorDialect
  MLIRTileScaleDialect
  )
