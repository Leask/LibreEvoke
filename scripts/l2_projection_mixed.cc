// Compile one translation unit to share the exact L2.67 selection routine.
#include "l2_tile.cc"

extern "C" std::int64_t mixed_tile(
    int rows, int width, int keys, const int* terms, const float* weights,
    const int* original, const int* slot, const int* directory,
    const std::uint16_t* local_ids, const std::uint16_t* local_values,
    const int* absolute_ids, const std::uint16_t* absolute_values,
    int* cursor, float* scores, int* order) {
    const auto start = std::chrono::steady_clock::now();
    const int tiles = 1 + (rows - 1) / width;
    for (int k = 0; k < keys; ++k) {
        const int s = slot[terms[k]];
        cursor[k] = s < 0 ? -(s + 1) : 0;
    }
    for (int t = 0; t < tiles; ++t) {
        const int base = t * width;
        const int end = base + std::min(width, rows - base);
        float* const dst = scores + base;
        std::fill_n(dst, end - base, 0.0f);
        for (int k = 0; k < keys; ++k) {
            const int term = terms[k];
            const int s = slot[term];
            if (s >= 0) {
                const int i = s * (tiles + 1) + t;
                for (int j = directory[i]; j < directory[i + 1]; ++j) {
                    dst[local_ids[j]] += weights[k] * _cvtsh_ss(local_values[j]);
                }
            } else {
                // Short runs are sorted. An entry at the boundary belongs to the next tile.
                const int limit = -(s + 1) + (original[term + 1] - original[term]);
                int j = cursor[k];
                while (j < limit && absolute_ids[j] < end) {
                    scores[absolute_ids[j]] += weights[k] * _cvtsh_ss(absolute_values[j]);
                    ++j;
                }
                cursor[k] = j;
            }
        }
    }
    select_top(scores, rows, order);
    const auto delta = std::chrono::steady_clock::now() - start;
    return std::chrono::duration_cast<std::chrono::nanoseconds>(delta).count();
}
