add_mlir_dialect_library(MLIRTileScaleDialect
  TileScale.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Dialect/TileScale

  DEPENDS
  MLIRTileScaleOpsIncGen
  MLIRTileScaleAttributesIncGen

  LINK_LIBS PUBLIC
  MLIRDestinationStyleOpInterface
  MLIRDialect
  MLIRIR
  MLIRMemRefDialect
  MLIRSideEffectInterfaces
  )
