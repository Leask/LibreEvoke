// Offline exact-cost control. Inputs are validated by l2_tile_audit.py.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <immintrin.h>

namespace {
constexpr int count = 100;

void select_top(const float* scores, int rows, int* order) {
    const auto higher = [scores](int a, int b) {
        return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
    };
    for (int i = 0; i < count; ++i) {
        order[i] = i;
    }
    std::make_heap(order, order + count, higher);
    for (int i = count; i < rows; ++i) {
        // All incumbents have lower IDs, so a tie never enters the heap.
        if (scores[i] > scores[order[0]]) {
            std::pop_heap(order, order + count, higher);
            order[count - 1] = i;
            std::push_heap(order, order + count, higher);
        }
    }
    std::sort_heap(order, order + count, higher);
}

template<class Id, bool local>
std::int64_t score(
    int rows, int width, int keys, const int* terms, const float* weights,
    const int* directory, const Id* ids, const std::uint16_t* values,
    float* scores, int* order) {
    const auto start = std::chrono::steady_clock::now();
    const int tiles = 1 + (rows - 1) / width;
    for (int t = 0; t < tiles; ++t) {
        const int base = t * width;
        std::fill_n(scores + base, std::min(width, rows - base), 0.0f);
        float* const dst = scores + (local ? base : 0);
        for (int k = 0; k < keys; ++k) {
            const int i = tiles == 1 ? terms[k] : terms[k] * (tiles + 1) + t;
            for (int j = directory[i]; j < directory[i + 1]; ++j) {
                dst[ids[j]] += weights[k] * _cvtsh_ss(values[j]);
            }
        }
    }
    select_top(scores, rows, order);
    const auto delta = std::chrono::steady_clock::now() - start;
    return std::chrono::duration_cast<std::chrono::nanoseconds>(delta).count();
}
}  // namespace

extern "C" std::int64_t absolute_tile(
    int rows, int width, int keys, const int* terms, const float* weights,
    const int* directory, const int* ids, const std::uint16_t* values,
    float* scores, int* order) {
    return score<int, false>(rows, width, keys, terms, weights, directory,
                             ids, values, scores, order);
}

extern "C" std::int64_t local_tile(
    int rows, int width, int keys, const int* terms, const float* weights,
    const int* directory, const std::uint16_t* ids,
    const std::uint16_t* values, float* scores, int* order) {
    return score<std::uint16_t, true>(rows, width, keys, terms, weights,
                                       directory, ids, values, scores, order);
}
