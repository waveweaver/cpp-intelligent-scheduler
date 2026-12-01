cmake_minimum_required(VERSION 3.20)
project(cpp_intelligent_scheduler LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(SCHED_BUILD_TESTS "Build unit tests (GoogleTest)" ON)
option(SCHED_BUILD_BENCH "Build micro-benchmarks (Google Benchmark)" ON)

if(MSVC)
  add_compile_options(/W4 /permissive- /utf-8)
else()
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

add_library(sched
  src/phy.cpp src/traffic.cpp src/scheduler.cpp src/mlp.cpp src/learned.cpp
  src/simulator.cpp src/scenario.cpp)
target_include_directories(sched PUBLIC include)
find_package(Threads REQUIRED)
target_link_libraries(sched PUBLIC Threads::Threads)

add_executable(sched_train apps/sched_train.cpp)
target_link_libraries(sched_train PRIVATE sched)
add_executable(sched_eval apps/sched_eval.cpp)
target_link_libraries(sched_eval PRIVATE sched)

include(FetchContent)
if(SCHED_BUILD_TESTS)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
  enable_testing()
  add_executable(sched_tests
    tests/test_phy_traffic.cpp tests/test_schedulers.cpp tests/test_mlp.cpp
    tests/test_simulator.cpp)
  target_link_libraries(sched_tests PRIVATE sched GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(sched_tests)
endif()

if(SCHED_BUILD_BENCH)
  FetchContent_Declare(benchmark
    URL https://github.com/google/benchmark/archive/refs/tags/v1.9.1.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
  set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(benchmark)
  add_executable(sched_bench bench/bench_schedulers.cpp)
  target_link_libraries(sched_bench PRIVATE sched benchmark::benchmark)
endif()
