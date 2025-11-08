#pragma once

#include <cstdio>
#include <span>
#include <cstddef>

void multiply_generic(
    std::span<const double> A,
    std::span<const double> B,
    std::span<double> C,
    size_t M,
    size_t K,
    size_t N);

void multiply_generic_transposed(
    std::span<const double> A,
    std::span<const double> B,
    std::span<double> C,
    size_t M,
    size_t K,
    size_t N);

void multiply_naive(
    std::span<const double> A,
    std::span<const double> B,
    std::span<double> C,
    size_t M,
    size_t K,
    size_t N);

void multiply_transposed(
    std::span<const double> A,
    std::span<const double> B,
    std::span<double> C,
    size_t M,
    size_t K,
    size_t N);

void multiply_simd(
    std::span<const double> A,
    std::span<const double> B,
    std::span<double> C,
    size_t M,
    size_t K,
    size_t N);

void multiply_simd_transposed(
    std::span<const double> A,
    std::span<const double> B,
    std::span<double> C,
    size_t M,
    size_t K,
    size_t N);

void multiply_simd_optimized(
    std::span<const double> A,
    std::span<const double> B,
    std::span<double> C,
    size_t M,
    size_t K,
    size_t N);

void print_matrix(
    std::span<const double> matrix,
    size_t rows,
    size_t cols);

void init_random(std::span<double> matrix);
