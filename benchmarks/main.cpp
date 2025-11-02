#include <benchmark/benchmark.h>

#include "profil-omp-matrix/matrix_operations.hpp"

static void BM_Serial(benchmark::State& state) {
    std::vector<double> arr(256*256);
    std::vector<double> arr2(256*256);
    std::vector<double> arr3(256*256);
    init_random(arr);
    init_random(arr2);
    for (auto _ : state) {
        multiply_serial(arr, arr2, arr3, 256, 256, 256);
    }
}
BENCHMARK(BM_Serial);

static void BM_Simd(benchmark::State& state) {
    std::vector<double> arr(256*256);
    std::vector<double> arr2(256*256);
    std::vector<double> arr3(256*256);
    init_random(arr);
    init_random(arr2);
    for (auto _ : state) {
        multiply_simd(arr, arr2, arr3, 256, 256, 256);
    }
}
BENCHMARK(BM_Simd);

static void BM_Simd_Transposed(benchmark::State& state) {
    std::vector<double> arr(256*256);
    std::vector<double> arr2(256*256);
    std::vector<double> arr3(256*256);
    init_random(arr);
    init_random(arr2);
    for (auto _ : state) {
        multiply_simd_transposed(arr, arr2, arr3, 256, 256, 256);
    }
}
BENCHMARK(BM_Simd_Transposed);

static void BM_Simd_Optimized(benchmark::State& state) {
    std::vector<double> arr(256*256);
    std::vector<double> arr2(256*256);
    std::vector<double> arr3(256*256);
    init_random(arr);
    init_random(arr2);
    for (auto _ : state) {
        multiply_simd_optimized(arr, arr2, arr3, 256, 256, 256);
    }
}
BENCHMARK(BM_Simd_Optimized);

BENCHMARK_MAIN();
