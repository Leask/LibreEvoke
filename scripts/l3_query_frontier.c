/* Experimental sparse TRAIN readout only. No score arithmetic or pruning. */
#include <math.h>
#include <stdint.h>
#include <stddef.h>

int
compact(int rows, int width, const double *scores, const double *bound,
        double *out, int32_t *kept, int32_t *ties, int32_t *positive)
{
    if (rows < 1 || rows > 65536 || width < 3 || width > 45)
        return 0;

    for (int j = 0; j < width; ++j) {
        if (!isfinite(bound[j]) || bound[j] < 0.0)
            return 0;
        kept[j] = ties[j] = positive[j] = 0;
    }

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < width; ++j) {
            const double x = scores[(size_t)i * width + j];
            if (!isfinite(x) || x < 0.0)
                return 0;
            if (x == 0.0)
                continue;
            ++positive[j];
            if (x > bound[j])
                out[(size_t)j * rows + kept[j]++] = x;
            else if (x == bound[j])
                ++ties[j];
        }
    }
    return 1;
}
