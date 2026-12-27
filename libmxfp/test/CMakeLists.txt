# The tests are one self-checking program.  When cross-compiling it runs
# under CMAKE_CROSSCOMPILING_EMULATOR, if that is set.

list(GET LIBMXFP_TARGETS -1 LIBMXFP_TEST_LIBRARY)

add_executable(mxfp-test EXCLUDE_FROM_ALL mxfp_test.c)
target_link_libraries(mxfp-test PRIVATE ${LIBMXFP_TEST_LIBRARY} m)
target_compile_options(mxfp-test PRIVATE -Wall -Wextra -ffp-contract=off)

add_custom_target(check-mxfp
  COMMAND ${CMAKE_CROSSCOMPILING_EMULATOR} $<TARGET_FILE:mxfp-test>
  DEPENDS mxfp-test
  COMMENT "Running the libmxfp tests"
  USES_TERMINAL)
