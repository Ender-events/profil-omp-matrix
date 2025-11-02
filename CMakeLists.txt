cmake_minimum_required(VERSION 3.20)
project(omp_benchmark_project VERSION 1.0.0 LANGUAGES CXX)

# Set C++20 standard
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Export compile commands for tools like clangd
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Build type default
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Compiler flags
set(CMAKE_CXX_FLAGS_RELEASE "-O2 -DNDEBUG")
# set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -DNDEBUG")
set(CMAKE_CXX_FLAGS_DEBUG "-g -O0 -Wall -Wextra -Wpedantic")

# Find OpenMP
find_package(OpenMP REQUIRED)
if(NOT OpenMP_CXX_FOUND)
    message(FATAL_ERROR "OpenMP not found!")
endif()

# Find or fetch Google Benchmark
include(FetchContent)
set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "Disable benchmark tests" FORCE)
set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "Disable gtest" FORCE)
FetchContent_Declare(
    googlebenchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG v1.9.4
)
FetchContent_MakeAvailable(googlebenchmark)

# Include directories
include_directories(${PROJECT_SOURCE_DIR}/include)

# Library with OpenMP implementations
add_library(matrix_operations STATIC
    src/matrix_operations.cpp
)

target_include_directories(matrix_operations PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)

target_link_libraries(matrix_operations PUBLIC
    OpenMP::OpenMP_CXX
)

add_executable(dump
    src/main.cpp
)

target_link_libraries(dump PRIVATE
    matrix_operations
)

add_executable(bench
    benchmarks/main.cpp
)

target_link_libraries(bench PRIVATE
    matrix_operations
    benchmark::benchmark
)


# Enable position independent code for better profiling
set_target_properties(bench PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)

# Add debug symbols even in release mode for perf profiling
target_compile_options(bench PRIVATE
    -g
    -fno-omit-frame-pointer
)

# Print configuration summary
message(STATUS "===========================================")
message(STATUS "OpenMP Benchmark Project Configuration")
message(STATUS "===========================================")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "OpenMP found: ${OpenMP_CXX_FOUND}")
message(STATUS "OpenMP version: ${OpenMP_CXX_VERSION}")
message(STATUS "OpenMP flags: ${OpenMP_CXX_FLAGS}")
message(STATUS "===========================================")
