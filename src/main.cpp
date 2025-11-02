#include "profil-omp-matrix/matrix_operations.hpp"
#include <iostream>
#include <cassert>
#include <vector>

int main() {
    std::array<double, 6> arr{1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    std::array<double, 6> arr2{1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    std::array<double, 4> arr3{};
    std::array<double, 9> arr4{};
    print_matrix(arr, 2, 3);
    std::cout << "x" << std::endl;
    print_matrix(arr, 3, 2);
    std::cout << "=" << std::endl;
    multiply_simd(arr, arr2, arr3, 2, 3, 2);
    print_matrix(arr3, 2, 2);
    if (arr3[0] != 22 || arr3[1] != 28 || arr3[2] != 49 || arr3[3] != 64) {
        std::cerr << "Test failed!" << std::endl;
        return 1;
    }
    std::cout << "======================" << std::endl;
    print_matrix(arr, 3, 2);
    std::cout << "x" << std::endl;
    print_matrix(arr, 2, 3);
    std::cout << "=" << std::endl;
    multiply_simd(arr, arr2, arr4, 3, 2, 3);
    print_matrix(arr4, 3, 3);
    if (arr4[0] != 9 || arr4[1] != 12 || arr4[2] != 15
        || arr4[3] != 19 || arr4[4] != 26 || arr4[5] != 33
        || arr4[6] != 29 || arr4[7] != 40 || arr4[8] != 51) {
        std::cerr << "Test failed!" << std::endl;
        return 1;
    }
}
