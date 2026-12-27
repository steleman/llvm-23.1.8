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

add_custom_target(check-mxfp
  COMMAND ${CMAKE_CROSSCOMPILING_EMULATOR} $<TARGET_FILE:mxfp-test>
  COMMAND ${CMAKE_CROSSCOMPILING_EMULATOR} $<TARGET_FILE:mxfp-kernel-test>
  DEPENDS mxfp-test mxfp-kernel-test
  COMMENT "Running the libmxfp tests"
  USES_TERMINAL)
