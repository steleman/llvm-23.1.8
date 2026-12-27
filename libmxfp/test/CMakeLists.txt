# The tests are one self-checking program.  When cross-compiling it runs
# under CMAKE_CROSSCOMPILING_EMULATOR, if that is set.

list(GET LIBMXFP_TARGETS -1 LIBMXFP_TEST_LIBRARY)

add_executable(mxfp-test EXCLUDE_FROM_ALL mxfp_test.c)
target_link_libraries(mxfp-test PRIVATE ${LIBMXFP_TEST_LIBRARY} m)
target_compile_options(mxfp-test PRIVATE -Wall -Wextra -ffp-contract=off)

# The kernel test calls functions that the library does not export, so it
# is built from the library's sources.
list(TRANSFORM LIBMXFP_SOURCES PREPEND ${PROJECT_SOURCE_DIR}/
  OUTPUT_VARIABLE LIBMXFP_TEST_SOURCES)
add_executable(mxfp-kernel-test EXCLUDE_FROM_ALL mxfp_kernel_test.c
  ${LIBMXFP_TEST_SOURCES})
target_include_directories(mxfp-kernel-test PRIVATE
  ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src)
target_compile_options(mxfp-kernel-test PRIVATE ${LIBMXFP_COMPILE_OPTIONS})

# <mxfp/mxfp_vec.h>, with the vector registers of the default flags.
add_executable(mxfp-vec-test EXCLUDE_FROM_ALL mxfp_vec_test.c)
target_link_libraries(mxfp-vec-test PRIVATE ${LIBMXFP_TEST_LIBRARY})
target_compile_options(mxfp-vec-test PRIVATE -Wall -Wextra)

add_custom_target(check-mxfp
  COMMAND ${CMAKE_CROSSCOMPILING_EMULATOR} $<TARGET_FILE:mxfp-test>
  COMMAND ${CMAKE_CROSSCOMPILING_EMULATOR} $<TARGET_FILE:mxfp-kernel-test>
  COMMAND ${CMAKE_CROSSCOMPILING_EMULATOR} $<TARGET_FILE:mxfp-vec-test>
  DEPENDS mxfp-test mxfp-kernel-test mxfp-vec-test
  COMMENT "Running the libmxfp tests"
  USES_TERMINAL)
