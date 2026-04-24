#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define BM25V_HAS_NEON 1
#else
#define BM25V_HAS_NEON 0
#endif

typedef float (*distance_fn)(
    const uint8_t *code,
    const float *mins,
    const float *steps,
    const float *query,
    size_t dim
);

typedef struct bench_result
{
    double mean_ms;
    double scan_gib_s;
    double mean_candidates;
    double checksum;
    uint64_t scan_bytes_per_query;
    uint64_t full_vector_bytes_per_query;
} bench_result;

static bool
parse_size_arg(const char *text, size_t *value_out)
{
    char *endptr = NULL;
    unsigned long long parsed = 0;

    if (text == NULL || text[0] == '\0' || value_out == NULL)
    {
        return false;
    }

    errno = 0;
    parsed = strtoull(text, &endptr, 10);
    if (errno != 0 || endptr == NULL || *endptr != '\0')
    {
        return false;
    }
    if ((unsigned long long) ((size_t) parsed) != parsed)
    {
        return false;
    }

    *value_out = (size_t) parsed;
    return true;
}

static bool
mono_now_ns(uint64_t *ns_out)
{
    struct timespec ts;

    if (ns_out == NULL)
    {
        return false;
    }
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
    {
        return false;
    }
    *ns_out = ((uint64_t) ts.tv_sec * 1000000000ULL) + (uint64_t) ts.tv_nsec;
    return true;
}

static uint32_t
lcg_next_u32(uint64_t *state)
{
    *state = (*state * 6364136223846793005ULL) + 1ULL;
    return (uint32_t) (*state >> 32);
}

static float
lcg_next_unit(uint64_t *state)
{
    return (float) lcg_next_u32(state) / (float) UINT32_MAX;
}

static bool
checked_mul_size(size_t lhs, size_t rhs, size_t *result_out)
{
    if (result_out == NULL)
    {
        return false;
    }
    if (lhs == 0 || rhs == 0)
    {
        *result_out = 0;
        return true;
    }
    if (lhs > SIZE_MAX / rhs)
    {
        return false;
    }
    *result_out = lhs * rhs;
    return true;
}

static void *
checked_malloc(size_t bytes)
{
    void *ptr = malloc(bytes);

    if (ptr == NULL)
    {
        fprintf(stderr, "allocation failed for %zu bytes\n", bytes);
        exit(2);
    }
    return ptr;
}

static float
l2_code_scalar(
    const uint8_t *code,
    const float *mins,
    const float *steps,
    const float *query,
    size_t dim
)
{
    size_t i;
    float sum = 0.0f;

    for (i = 0; i < dim; i++)
    {
        float rebuilt = mins[i] + ((float) code[i] * steps[i]);
        float diff = rebuilt - query[i];

        sum += diff * diff;
    }
    return sqrtf(sum);
}

#if BM25V_HAS_NEON
static float
horizontal_sum_f32x4(float32x4_t values)
{
    float32x2_t pair = vadd_f32(
        vget_low_f32(values),
        vget_high_f32(values)
    );
    pair = vpadd_f32(pair, pair);
    return vget_lane_f32(pair, 0);
}

static float
l2_code_neon(
    const uint8_t *code,
    const float *mins,
    const float *steps,
    const float *query,
    size_t dim
)
{
    size_t i = 0;
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float sum = 0.0f;

    for (; i + 8 <= dim; i += 8)
    {
        uint8x8_t packed = vld1_u8(code + i);
        uint16x8_t widened16 = vmovl_u8(packed);
        uint32x4_t low32 = vmovl_u16(vget_low_u16(widened16));
        uint32x4_t high32 = vmovl_u16(vget_high_u16(widened16));
        float32x4_t low_codes = vcvtq_f32_u32(low32);
        float32x4_t high_codes = vcvtq_f32_u32(high32);
        float32x4_t low_rebuilt = vmlaq_f32(
            vld1q_f32(mins + i),
            low_codes,
            vld1q_f32(steps + i)
        );
        float32x4_t high_rebuilt = vmlaq_f32(
            vld1q_f32(mins + i + 4),
            high_codes,
            vld1q_f32(steps + i + 4)
        );
        float32x4_t low_diff = vsubq_f32(
            low_rebuilt,
            vld1q_f32(query + i)
        );
        float32x4_t high_diff = vsubq_f32(
            high_rebuilt,
            vld1q_f32(query + i + 4)
        );

        acc0 = vmlaq_f32(acc0, low_diff, low_diff);
        acc1 = vmlaq_f32(acc1, high_diff, high_diff);
    }

    sum = horizontal_sum_f32x4(vaddq_f32(acc0, acc1));
    for (; i < dim; i++)
    {
        float rebuilt = mins[i] + ((float) code[i] * steps[i]);
        float diff = rebuilt - query[i];

        sum += diff * diff;
    }
    return sqrtf(sum);
}
#endif

static void
topk_upper_push(float *values, size_t *count, size_t k, float value)
{
    size_t i;
    size_t worst = 0;

    if (*count < k)
    {
        values[*count] = value;
        *count += 1;
        return;
    }

    for (i = 1; i < k; i++)
    {
        if (values[i] > values[worst])
        {
            worst = i;
        }
    }
    if (value < values[worst])
    {
        values[worst] = value;
    }
}

static float
topk_upper_gate(const float *values, size_t count)
{
    size_t i;
    float worst = values[0];

    for (i = 1; i < count; i++)
    {
        if (values[i] > worst)
        {
            worst = values[i];
        }
    }
    return worst;
}

static size_t
scan_upper_gate_once(
    const uint8_t *codes,
    const float *errors,
    const float *mins,
    const float *steps,
    const float *query,
    size_t docs,
    size_t dim,
    size_t k,
    distance_fn distance,
    float *gate_out,
    double *checksum_out
)
{
    float *topk = checked_malloc(k * sizeof(*topk));
    size_t topk_count = 0;
    size_t doc;
    size_t candidates = 0;
    float gate;
    double checksum = 0.0;

    for (doc = 0; doc < docs; doc++)
    {
        const uint8_t *code = codes + (doc * dim);
        float approx = distance(code, mins, steps, query, dim);
        float upper = approx + errors[doc];

        topk_upper_push(topk, &topk_count, k, upper);
    }
    gate = topk_upper_gate(topk, topk_count);

    for (doc = 0; doc < docs; doc++)
    {
        const uint8_t *code = codes + (doc * dim);
        float approx = distance(code, mins, steps, query, dim);
        float lower = approx - errors[doc];

        if (lower < 0.0f)
        {
            lower = 0.0f;
        }
        if (lower <= gate)
        {
            candidates += 1;
            checksum += (double) lower + ((double) doc * 0.0000001);
        }
    }

    free(topk);
    *gate_out = gate;
    *checksum_out = checksum;
    return candidates;
}

static bool
run_scan_benchmark(
    const uint8_t *codes,
    const float *errors,
    const float *mins,
    const float *steps,
    const float *query,
    size_t docs,
    size_t dim,
    size_t k,
    size_t warmup,
    size_t repeats,
    distance_fn distance,
    bench_result *result_out
)
{
    size_t iter;
    uint64_t total_ns = 0;
    uint64_t started_ns = 0;
    uint64_t finished_ns = 0;
    uint64_t scan_bytes = (uint64_t) docs * (uint64_t) dim * 2ULL;
    double total_candidates = 0.0;
    double checksum = 0.0;
    size_t last_candidates = 0;

    for (iter = 0; iter < warmup + repeats; iter++)
    {
        float gate = 0.0f;
        double iter_checksum = 0.0;
        size_t candidates;

        if (!mono_now_ns(&started_ns))
        {
            return false;
        }
        candidates = scan_upper_gate_once(
            codes,
            errors,
            mins,
            steps,
            query,
            docs,
            dim,
            k,
            distance,
            &gate,
            &iter_checksum
        );
        if (!mono_now_ns(&finished_ns) || finished_ns < started_ns)
        {
            return false;
        }

        checksum += iter_checksum + (double) gate;
        if (iter >= warmup)
        {
            total_ns += finished_ns - started_ns;
            total_candidates += (double) candidates;
            last_candidates = candidates;
        }
    }

    result_out->mean_ms = (
        ((double) total_ns / (double) repeats) / 1000000.0
    );
    result_out->scan_bytes_per_query = scan_bytes;
    result_out->mean_candidates = total_candidates / (double) repeats;
    result_out->full_vector_bytes_per_query = (
        (uint64_t) last_candidates * (uint64_t) dim * 4ULL
    );
    if (result_out->mean_ms > 0.0)
    {
        double seconds = result_out->mean_ms / 1000.0;
        result_out->scan_gib_s = (
            (double) scan_bytes / (1024.0 * 1024.0 * 1024.0) / seconds
        );
    }
    else
    {
        result_out->scan_gib_s = 0.0;
    }
    result_out->checksum = checksum;
    return true;
}

static void
fill_fixture(
    uint8_t *codes,
    float *errors,
    float *mins,
    float *steps,
    float *query,
    size_t docs,
    size_t dim,
    size_t levels,
    uint64_t seed
)
{
    uint64_t rng = seed;
    size_t i;
    size_t doc;
    float error_sq = 0.0f;

    for (i = 0; i < dim; i++)
    {
        float span = 1.0f + 2.0f * lcg_next_unit(&rng);

        mins[i] = -0.5f * span;
        steps[i] = span / (float) (levels - 1);
        query[i] = mins[i] + span * lcg_next_unit(&rng);
        error_sq += 0.25f * steps[i] * steps[i];
    }

    for (doc = 0; doc < docs; doc++)
    {
        uint8_t *code = codes + (doc * dim);
        size_t dim_index;

        for (dim_index = 0; dim_index < dim; dim_index++)
        {
            code[dim_index] = (uint8_t) (lcg_next_u32(&rng) % levels);
        }
        errors[doc] = sqrtf(error_sq) * (0.95f + 0.1f * lcg_next_unit(&rng));
    }
}

static void
print_result_json(const char *name, const bench_result *result)
{
    printf(
        "\"%s\":{\"mean_ms\":%.6f,\"scan_gib_s\":%.6f,"
        "\"mean_candidates\":%.3f,\"scan_bytes_per_query\":%llu,"
        "\"full_vector_bytes_per_query\":%llu,\"checksum\":%.8f}",
        name,
        result->mean_ms,
        result->scan_gib_s,
        result->mean_candidates,
        (unsigned long long) result->scan_bytes_per_query,
        (unsigned long long) result->full_vector_bytes_per_query,
        result->checksum
    );
}

int
main(int argc, char **argv)
{
    uint8_t *codes = NULL;
    float *errors = NULL;
    float *mins = NULL;
    float *steps = NULL;
    float *query = NULL;
    size_t docs = 20000;
    size_t dim = 960;
    size_t levels = 256;
    size_t k = 10;
    size_t warmup = 3;
    size_t repeats = 10;
    size_t code_count = 0;
    bench_result scalar_result;
    bench_result simd_result;
    bool simd_ok = false;

    if (argc > 1 && !parse_size_arg(argv[1], &docs))
    {
        fprintf(stderr, "invalid docs argument\n");
        return 2;
    }
    if (argc > 2 && !parse_size_arg(argv[2], &dim))
    {
        fprintf(stderr, "invalid dim argument\n");
        return 2;
    }
    if (argc > 3 && !parse_size_arg(argv[3], &levels))
    {
        fprintf(stderr, "invalid levels argument\n");
        return 2;
    }
    if (argc > 4 && !parse_size_arg(argv[4], &k))
    {
        fprintf(stderr, "invalid k argument\n");
        return 2;
    }
    if (argc > 5 && !parse_size_arg(argv[5], &warmup))
    {
        fprintf(stderr, "invalid warmup argument\n");
        return 2;
    }
    if (argc > 6 && !parse_size_arg(argv[6], &repeats))
    {
        fprintf(stderr, "invalid repeats argument\n");
        return 2;
    }
    if (docs == 0 || dim == 0 || levels < 2 || levels > 256 || k == 0 ||
        warmup == 0 || repeats == 0)
    {
        fprintf(stderr, "invalid benchmark shape\n");
        return 2;
    }
    if (!checked_mul_size(docs, dim, &code_count))
    {
        fprintf(stderr, "benchmark shape is too large\n");
        return 2;
    }

    codes = checked_malloc(code_count * sizeof(*codes));
    errors = checked_malloc(docs * sizeof(*errors));
    mins = checked_malloc(dim * sizeof(*mins));
    steps = checked_malloc(dim * sizeof(*steps));
    query = checked_malloc(dim * sizeof(*query));

    fill_fixture(codes, errors, mins, steps, query, docs, dim, levels, 42ULL);
    if (!run_scan_benchmark(
            codes,
            errors,
            mins,
            steps,
            query,
            docs,
            dim,
            k,
            warmup,
            repeats,
            l2_code_scalar,
            &scalar_result
        ))
    {
        fprintf(stderr, "scalar benchmark failed\n");
        return 1;
    }

#if BM25V_HAS_NEON
    simd_ok = run_scan_benchmark(
        codes,
        errors,
        mins,
        steps,
        query,
        docs,
        dim,
        k,
        warmup,
        repeats,
        l2_code_neon,
        &simd_result
    );
#endif

    printf("{\"bench\":\"bm25v_packed_scan_c\",");
    printf(
        "\"docs\":%llu,\"dim\":%llu,\"levels\":%llu,\"k\":%llu,"
        "\"warmup\":%llu,\"repeats\":%llu,",
        (unsigned long long) docs,
        (unsigned long long) dim,
        (unsigned long long) levels,
        (unsigned long long) k,
        (unsigned long long) warmup,
        (unsigned long long) repeats
    );
    print_result_json("scalar", &scalar_result);
    printf(",\"simd\":{\"available\":%s", simd_ok ? "true" : "false");
#if BM25V_HAS_NEON
    printf(",\"name\":\"neon\"");
    if (simd_ok)
    {
        printf(",");
        print_result_json("result", &simd_result);
    }
#else
    printf(",\"name\":\"none\"");
#endif
    printf("}}\n");

    free(codes);
    free(errors);
    free(mins);
    free(steps);
    free(query);
    return simd_ok || !BM25V_HAS_NEON ? 0 : 1;
}
