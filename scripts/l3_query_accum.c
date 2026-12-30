/* Offline T2 TRAIN comparison only. Compile without FP contraction. */
#include <fenv.h>
#include <float.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __FAST_MATH__
#error "Fast math changes the frozen readout"
#endif

_Static_assert(FLT_RADIX == 2 && DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024
               && FLT_EVAL_METHOD == 0, "Need binary64 operations");

int64_t
accumulate(int rows, int heads, int keys, int atoms, int postings,
           const int32_t *ptr, const uint16_t *local, const uint16_t *bits,
           const double *half, const int32_t *ids, const double *weights,
           double *restrict scores)
{
    if (fegetround() != FE_TONEAREST || rows < 1 || rows > 16384
        || heads < 1 || heads > 43 || keys < 1 || keys > 64
        || atoms != 32768 || postings < 0 || postings > rows * 192)
        return -1;

    int64_t visited = 0;
    for (int j = 0; j < keys; ++j) {
        const int k = ids[j];
        if (k < 0 || k >= atoms || (j && ids[j - 1] >= k))
            return -1;
        const int first = ptr[k], last = ptr[k + 1];
        if (first < 0 || last < first || last > postings || last - first > rows)
            return -1;

        const double *q = weights + j * heads;
        for (int pos = first; pos < last; ++pos) {
            const int row = local[pos];
            const uint16_t v = bits[pos];
            if (row >= rows || (pos != first && local[pos - 1] >= row)
                || !v || v >= 0x7c00)
                return -1;
            /* The last two columns are reserved for the unmixed controls. */
            double *out = scores + row * (heads + 2);
            const double value = half[v];
            for (int h = 0; h < heads; ++h)
                out[h] += value * q[h];
        }
        visited += last - first;
    }
    return visited;
}
