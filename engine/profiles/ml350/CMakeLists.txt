cmake_minimum_required(VERSION 3.24)
project(ml350 LANGUAGES CXX)
enable_testing()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
option(ML350_CUDA "Check both SM80 devices visible to the guest" OFF)
add_executable(architecture ../../tests/dsv41/ds4_mv_arch_test.cpp)
target_include_directories(architecture PRIVATE ../../include ../../src/dsv41)
add_test(NAME architecture COMMAND architecture)
if(ML350_CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_executable(dual_check dual_check.cpp)
  target_link_libraries(dual_check PRIVATE CUDA::cudart)
  add_test(NAME dual_check COMMAND dual_check)
  set_tests_properties(dual_check PROPERTIES TIMEOUT 60)
endif()

# Keep the standalone engine's compiler flags, tests and runtime dispatch.
if(ML350_CUDA)
  add_custom_target(ml350-engine
    COMMAND "${CMAKE_COMMAND}" -S "${CMAKE_CURRENT_SOURCE_DIR}/../../src/dsv41"
            -B "${CMAKE_BINARY_DIR}/dsv41" -DCMAKE_BUILD_TYPE=Release
            -DSTRATA_ENABLE_CUDA=ON -DSTRATA_ENABLE_HIP=OFF
            -DCMAKE_CUDA_ARCHITECTURES=80 -DSTRATA_BUILD_TESTS=ON
    COMMAND "${CMAKE_COMMAND}" --build "${CMAKE_BINARY_DIR}/dsv41" --parallel 4
            --target strata-dsv41 ds4_mv_arch_test ds4_q10_test ds4_q10_cuda_test
    COMMAND "${CMAKE_CTEST_COMMAND}" --test-dir "${CMAKE_BINARY_DIR}/dsv41"
            -R "^ds4_(mv_arch|q10|q10_cuda)_test$" --output-on-failure --no-tests=error
    USES_TERMINAL VERBATIM)
endif()
