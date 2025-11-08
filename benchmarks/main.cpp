#include <benchmark/benchmark.h>

#include "profil-omp-matrix/matrix_operations.hpp"

constexpr size_t M = 256;
constexpr size_t K = 256;
constexpr size_t N = 256;

static void BM_Generic(benchmark::State& state) {
    std::vector<double> arr(M*K);
    std::vector<double> arr2(K*N);
    std::vector<double> arr3(M*N);
    init_random(arr);
    init_random(arr2);
    for (auto _ : state) {
        multiply_generic(arr, arr2, arr3, M, K, N);
    }
}
BENCHMARK(BM_Generic);

static void BM_Generic_Transposed(benchmark::State& state) {
    std::vector<double> arr(M*K);
    std::vector<double> arr2(K*N);
    std::vector<double> arr3(M*N);
    init_random(arr);
    init_random(arr2);
    for (auto _ : state) {
        multiply_generic_transposed(arr, arr2, arr3, M, K, N);
    }
}
BENCHMARK(BM_Generic_Transposed);

static void BM_Naive(benchmark::State& state) {
    std::vector<double> arr(M*K);
    std::vector<double> arr2(K*N);
    std::vector<double> arr3(M*N);
    init_random(arr);
    init_random(arr2);
    for (auto _ : state) {
        multiply_naive(arr, arr2, arr3, M, K, N);
    }
}
BENCHMARK(BM_Naive);

static void BM_Transposed(benchmark::State& state) {
    std::vector<double> arr(M*K);
    std::vector<double> arr2(K*N);
    std::vector<double> arr3(M*N);
    init_random(arr);
    init_random(arr2);
    for (auto _ : state) {
        multiply_transposed(arr, arr2, arr3, M, K, N);
    }
}
BENCHMARK(BM_Transposed);

static void BM_Simd(benchmark::State& state) {
    std::vector<double> arr(M*K);
    std::vector<double> arr2(K*N);
    std::vector<double> arr3(M*N);
    init_random(arr);
    init_random(arr2);
    for (auto _ : state) {
        multiply_simd(arr, arr2, arr3, M, K, N);
    }
}
BENCHMARK(BM_Simd);

static void BM_Simd_Transposed(benchmark::State& state) {
    std::vector<double> arr(M*K);
    std::vector<double> arr2(K*N);
    std::vector<double> arr3(M*N);
    init_random(arr);
    init_random(arr2);
    for (auto _ : state) {
        multiply_simd_transposed(arr, arr2, arr3, M, K, N);
    }
}
BENCHMARK(BM_Simd_Transposed);

static void BM_Simd_Optimized(benchmark::State& state) {
    std::vector<double> arr(M*K);
    std::vector<double> arr2(K*N);
    std::vector<double> arr3(M*N);
    init_random(arr);
    init_random(arr2);
    for (auto _ : state) {
        multiply_simd_optimized(arr, arr2, arr3, M, K, N);
    }
}
BENCHMARK(BM_Simd_Optimized);

BENCHMARK_MAIN();
