#include <algorithm>
#include <cstddef>
#include <omp.h>

// Row-major posterior values and one contiguous transition row per source
// mean. Bounds exclude exact floating-point zeros only; both tails remain.
extern "C" void observe_rows(
    const double* values, const double* probabilities,
    const int* first, const int* last, double* result,
    const std::size_t rows, const int grid, const int threads) {
    #pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1)
    for (std::size_t row = 0; row < rows; ++row) {
        const double* source = values + row * grid;
        double* target = result + row * grid;
        for (int i = 0; i < grid; ++i) {
            const double* prob = probabilities + static_cast<std::size_t>(i) * grid;
            double sum = 0.0;
            #pragma omp simd reduction(+:sum)
            for (int j = first[i]; j <= last[i]; ++j)
                sum += source[j] * prob[j];
            target[i] = sum;
        }
    }
}
