#include "profil-omp-matrix/matrix_operations.hpp"

#include <iostream>
#include <random>

__attribute__((target("tune=generic")))
void multiply_generic(
    std::span<const double> A,
    std::span<const double> B,
    std::span<double> C,
    size_t M,
    size_t K,
    size_t N) {
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            double sum = 0.0;
            for (size_t k = 0; k < K; ++k) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

__attribute__((target("tune=generic")))
void multiply_generic_transposed(
    std::span<const double> A,
    std::span<const double> B,
    std::span<double> C,
    size_t M,
    size_t K,
    size_t N)
{
    // Transpose B for contiguous memory access
    std::vector<double> B_T(N * K);
    for (size_t k = 0; k < K; ++k) {
        for (size_t j = 0; j < N; ++j) {
            B_T[j * K + k] = B[k * N + j];
        }
    }
    std::span<const double> B_T_S{B_T};

    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            double sum = 0.0;
            auto a_row = A.subspan(i * K, K);
            auto b_row = B_T_S.subspan(j * K, K);
            for (size_t k = 0; k < K; ++k) {
                sum += a_row[k] * b_row[k];
            }
            C[i * N + j] = sum;
        }
    }
}

void multiply_naive(
    std::span<const double> A,
    std::span<const double> B,
    std::span<double> C,
    size_t M,
    size_t K,
    size_t N) {
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            double sum = 0.0;
            for (size_t k = 0; k < K; ++k) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

void multiply_transposed(
    std::span<const double> A,
    std::span<const double> B,
    std::span<double> C,
    size_t M,
    size_t K,
    size_t N)
{
    // Transpose B for contiguous memory access
    std::vector<double> B_T(N * K);
    for (size_t k = 0; k < K; ++k) {
        for (size_t j = 0; j < N; ++j) {
            B_T[j * K + k] = B[k * N + j];
        }
    }
    std::span<const double> B_T_S{B_T};

    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            double sum = 0.0;
            auto a_row = A.subspan(i * K, K);
            auto b_row = B_T_S.subspan(j * K, K);
            for (size_t k = 0; k < K; ++k) {
                sum += a_row[k] * b_row[k];
            }
            C[i * N + j] = sum;
        }
    }
}

void multiply_simd(
    std::span<const double> A,
    std::span<const double> B,
    std::span<double> C,
    size_t M,
    size_t K,
    size_t N) {
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            double sum = 0.0;
            #pragma omp simd reduction(+:sum)
            for (size_t k = 0; k < K; ++k) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}


void multiply_simd_transposed(
    std::span<const double> A,
    std::span<const double> B,
    std::span<double> C,
    size_t M,
    size_t K,
    size_t N)
{
    // Transpose B for contiguous memory access
    std::vector<double> B_T(N * K);
    for (size_t k = 0; k < K; ++k) {
        for (size_t j = 0; j < N; ++j) {
            B_T[j * K + k] = B[k * N + j];
        }
    }
    std::span<const double> B_T_S{B_T};

    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            double sum = 0.0;
            auto a_row = A.subspan(i * K, K);
            auto b_row = B_T_S.subspan(j * K, K);
            #pragma omp simd reduction(+:sum)
            for (size_t k = 0; k < K; ++k) {
                sum += a_row[k] * b_row[k];
            }
            C[i * N + j] = sum;
        }
    }
}

constexpr size_t BLOCK_SIZE = 64;
void multiply_simd_optimized(
    std::span<const double> A,
    std::span<const double> B,
    std::span<double> C,
    size_t M,
    size_t K,
    size_t N)
{
    // Transpose B for contiguous memory access
    std::vector<double> B_T(N * K);
    for (size_t k = 0; k < K; ++k) {
        for (size_t j = 0; j < N; ++j) {
            B_T[j * K + k] = B[k * N + j];
        }
    }
    std::span<const double> B_T_S{B_T};

    for (size_t ii = 0; ii < M; ii += BLOCK_SIZE) {
        for (size_t jj = 0; jj < N; jj += BLOCK_SIZE) {
            for (size_t i = ii; i < std::min(ii + BLOCK_SIZE, M); ++i) {
                for (size_t j = jj; j < std::min(jj + BLOCK_SIZE, N); ++j) {
                    double sum = 0.0;
                    auto a_row = A.subspan(i * K, K);
                    auto b_row = B_T_S.subspan(j * K, K);

                    #pragma omp simd reduction(+:sum)
                    for (size_t k = 0; k < K; ++k) {
                        sum += a_row[k] * b_row[k];
                    }
                    C[i * N + j] = sum;
                }
            }
        }
    }
}

void print_matrix(
    std::span<const double> matrix,
    size_t rows,
    size_t cols) {
    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            std::cout << matrix[i * cols + j] << " ";
        }
        std::cout << std::endl;
    }
}

void init_random(std::span<double> matrix) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<> dis(0.0, 1.0);

    for (size_t i = 0; i < matrix.size(); ++i) {
        matrix[i] = dis(gen);
    }
}
