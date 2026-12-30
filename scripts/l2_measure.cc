// One-query, single-thread retrieval microbenchmark. Not extension code.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <immintrin.h>
#include <numeric>

namespace {
float dot(const float* query, const std::uint16_t* doc) {
    __m256 sum[4] = {};
    for (int offset = 0; offset < 1024; offset += 32) {
        for (int lane = 0; lane < 4; ++lane) {
            const int i = offset + lane * 8;
            const auto packed = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(doc + i));
            sum[lane] = _mm256_fmadd_ps(_mm256_cvtph_ps(packed),
                                        _mm256_loadu_ps(query + i),
                                        sum[lane]);
        }
    }
    const __m256 result = _mm256_add_ps(_mm256_add_ps(sum[0], sum[1]),
                                       _mm256_add_ps(sum[2], sum[3]));
    float lanes[8];
    _mm256_storeu_ps(lanes, result);
    return std::accumulate(lanes, lanes + 8, 0.0f);
}
}  // namespace

// All buffers are contiguous and bounds-checked by the calling harness.
extern "C" std::int64_t measure(
    int rows, const float* query, const std::uint16_t* dense,
    int keys, const int* terms, const float* weights, const int* starts,
    const int* ids, const std::uint16_t* values, float* scores, int* order) {
    const auto start = std::chrono::steady_clock::now();
    if (keys < 0) {
        for (int i = 0; i < rows; ++i) {
            scores[i] = dot(query, dense + i * 1024);
        }
    } else {
        std::fill(scores, scores + rows, 0.0f);
        for (int k = 0; k < keys; ++k) {
            const int term = terms[k];
            for (int j = starts[term]; j < starts[term + 1]; ++j) {
                scores[ids[j]] += weights[k] * _cvtsh_ss(values[j]);
            }
        }
    }
    std::iota(order, order + rows, 0);
    const auto higher = [scores](int a, int b) {
        return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
    };
    std::nth_element(order, order + 100, order + rows, higher);
    std::sort(order, order + 100, higher);
    const auto delta = std::chrono::steady_clock::now() - start;
    return std::chrono::duration_cast<std::chrono::nanoseconds>(delta).count();
}
