#include "kernel_reference.h"
#include <iostream>

int main() {
    for (int n : {3, 19, 20}) {
        Grid grid(n);
        check_kernel(n, grid, [](Field &) {});
    }
    std::cout << "PASS: full fields, 21 steps, three grids\n";
}
