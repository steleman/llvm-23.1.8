add_mlir_dialect_library(MLIRTileScaleTransforms
  BufferizableOpInterfaceImpl.cpp
  ConvertToLoops.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Dialect/TileScale/Transforms

  DEPENDS
  MLIRTileScaleTransformsIncGen

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRBufferizationDialect
  MLIRIR
  MLIRMemRefDialect
  MLIRPass
  MLIRSCFDialect
  MLIRTileScaleDialect
  )
