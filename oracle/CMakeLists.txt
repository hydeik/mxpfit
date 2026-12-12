# Generator of the oracle fixtures for the Rust port.
#
#   cmake -S . -B build -DBUILD_ORACLE=ON -DCMAKE_BUILD_TYPE=Release
#   cmake --build build --target oracle_fixtures
#
# The fixtures are frozen once committed: run the `oracle_fixtures` target only
# when they are regenerated on purpose.

# The single precision FFTW library is needed in addition to the double
# precision one found by the top-level CMakeLists.txt.
find_package(FFTW3 REQUIRED COMPONENTS single)

add_executable(oracle_generate_fixtures generate_fixtures.cpp)
target_include_directories(oracle_generate_fixtures PRIVATE ${FFTW3_INCLUDE_DIR})
target_link_libraries(oracle_generate_fixtures Eigen3::Eigen ${FFTW3_LIBRARIES})

string(TOUPPER "${CMAKE_BUILD_TYPE}" _build_type)
target_compile_definitions(oracle_generate_fixtures PRIVATE
  MXPFIT_ORACLE_SYSTEM="${CMAKE_SYSTEM_NAME} ${CMAKE_SYSTEM_PROCESSOR}"
  MXPFIT_ORACLE_BUILD="${CMAKE_BUILD_TYPE}: ${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_build_type}}"
  )

add_custom_target(oracle_fixtures
  COMMAND ${CMAKE_COMMAND}
    -DGENERATOR=$<TARGET_FILE:oracle_generate_fixtures>
    -DSOURCE_DIR=${PROJECT_SOURCE_DIR}
    -P ${CMAKE_CURRENT_SOURCE_DIR}/run_generator.cmake
  DEPENDS oracle_generate_fixtures
  COMMENT "Generating the oracle fixtures in tests/fixtures" VERBATIM
  )
