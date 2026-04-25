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

#define BM25V_SEGMENT_MAGIC "BM25VSG1"
#define BM25V_SEGMENT_HEADER_BYTES 128U

typedef struct bm25v_segment_header
{
    char magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint32_t flags;
    uint32_t levels;
    uint32_t dimensions;
    uint32_t code_bytes_per_record;
    uint32_t full_vector_bytes_per_record;
    uint32_t reserved32;
    uint64_t generation_id;
    uint64_t base_records;
    uint64_t mins_offset;
    uint64_t steps_offset;
    uint64_t errors_offset;
    uint64_t doc_ids_offset;
    uint64_t codes_offset;
    uint64_t total_bytes;
    unsigned char reserved[24];
} bm25v_segment_header;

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

typedef struct segment_view
{
    bm25v_segment_header header;
    const float *mins;
    const float *steps;
    const float *errors;
    const uint64_t *doc_ids;
    const uint8_t *codes;
} segment_view;

_Static_assert(
    sizeof(bm25v_segment_header) == BM25V_SEGMENT_HEADER_BYTES,
    "BM25v segment header must stay 128 bytes"
);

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

static bool
range_is_valid(size_t file_size, uint64_t offset, uint64_t length)
{
    if (offset > (uint64_t) file_size)
    {
        return false;
    }
    if (length > (uint64_t) file_size - offset)
    {
        return false;
    }
    return true;
}

static uint8_t *
read_entire_file(const char *path, size_t *size_out)
{
    FILE *file = NULL;
    uint8_t *data = NULL;
    long size = 0;

    file = fopen(path, "rb");
    if (file == NULL)
    {
        fprintf(stderr, "failed to open %s\n", path);
        exit(2);
    }
    if (fseek(file, 0, SEEK_END) != 0)
    {
        fprintf(stderr, "failed to seek %s\n", path);
        exit(2);
    }
    size = ftell(file);
    if (size < 0)
    {
        fprintf(stderr, "failed to size %s\n", path);
        exit(2);
    }
    rewind(file);

    data = checked_malloc((size_t) size);
    if (fread(data, 1, (size_t) size, file) != (size_t) size)
    {
        fprintf(stderr, "failed to read %s\n", path);
        exit(2);
    }
    fclose(file);
    *size_out = (size_t) size;
    return data;
}

static const uint32_t *
parse_subset(
    const uint8_t *data,
    size_t byte_size,
    uint64_t base_records,
    size_t *count_out
)
{
    const uint32_t *subset = (const uint32_t *) data;
    size_t count;
    size_t i;

    if (data == NULL || count_out == NULL)
    {
        return NULL;
    }
    if (byte_size == 0 || (byte_size % sizeof(uint32_t)) != 0)
    {
        fprintf(stderr, "subset file must contain uint32 row indexes\n");
        exit(2);
    }
    count = byte_size / sizeof(uint32_t);
    for (i = 0; i < count; i++)
    {
        if ((uint64_t) subset[i] >= base_records)
        {
            fprintf(stderr, "subset row index is outside segment records\n");
            exit(2);
        }
    }
    *count_out = count;
    return subset;
}

static segment_view
parse_segment(const uint8_t *data, size_t file_size)
{
    segment_view view;
    const bm25v_segment_header *header = NULL;
    uint64_t dim = 0;
    uint64_t records = 0;
    uint64_t code_bytes = 0;

    memset(&view, 0, sizeof(view));
    if (file_size < sizeof(*header))
    {
        fprintf(stderr, "segment file is too small\n");
        exit(2);
    }

    header = (const bm25v_segment_header *) data;
    if (memcmp(header->magic, BM25V_SEGMENT_MAGIC, 8) != 0)
    {
        fprintf(stderr, "invalid BM25v segment magic\n");
        exit(2);
    }
    if (header->version != 1 ||
        header->header_bytes != BM25V_SEGMENT_HEADER_BYTES)
    {
        fprintf(stderr, "unsupported BM25v segment version/header\n");
        exit(2);
    }
    if (header->levels < 2 || header->levels > 256)
    {
        fprintf(stderr, "unsupported scalar quantization level count\n");
        exit(2);
    }
    if (header->dimensions == 0 || header->base_records == 0)
    {
        fprintf(stderr, "empty segment is not benchmarkable\n");
        exit(2);
    }
    if (header->code_bytes_per_record != header->dimensions)
    {
        fprintf(stderr, "V1 segment scanner expects one byte per dimension\n");
        exit(2);
    }
    if (header->total_bytes != (uint64_t) file_size)
    {
        fprintf(stderr, "segment total size mismatch\n");
        exit(2);
    }

    dim = header->dimensions;
    records = header->base_records;
    code_bytes = records * header->code_bytes_per_record;
    if (!range_is_valid(file_size, header->mins_offset, dim * sizeof(float)) ||
        !range_is_valid(file_size, header->steps_offset, dim * sizeof(float)) ||
        !range_is_valid(
            file_size,
            header->errors_offset,
            records * sizeof(float)
        ) ||
        !range_is_valid(
            file_size,
            header->doc_ids_offset,
            records * sizeof(uint64_t)
        ) ||
        !range_is_valid(file_size, header->codes_offset, code_bytes))
    {
        fprintf(stderr, "segment contains invalid offsets\n");
        exit(2);
    }

    view.header = *header;
    view.mins = (const float *) (data + header->mins_offset);
    view.steps = (const float *) (data + header->steps_offset);
    view.errors = (const float *) (data + header->errors_offset);
    view.doc_ids = (const uint64_t *) (data + header->doc_ids_offset);
    view.codes = data + header->codes_offset;
    return view;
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
    const segment_view *segment,
    const float *query,
    const uint32_t *subset,
    size_t scan_records,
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
    size_t dim = segment->header.dimensions;
    size_t stride = segment->header.code_bytes_per_record;
    float gate;
    double checksum = 0.0;

    for (doc = 0; doc < scan_records; doc++)
    {
        size_t row = subset == NULL ? doc : (size_t) subset[doc];
        const uint8_t *code = segment->codes + (row * stride);
        float approx = distance(
            code,
            segment->mins,
            segment->steps,
            query,
            dim
        );
        float upper = approx + segment->errors[row];

        topk_upper_push(topk, &topk_count, k, upper);
    }
    gate = topk_upper_gate(topk, topk_count);

    for (doc = 0; doc < scan_records; doc++)
    {
        size_t row = subset == NULL ? doc : (size_t) subset[doc];
        const uint8_t *code = segment->codes + (row * stride);
        float approx = distance(
            code,
            segment->mins,
            segment->steps,
            query,
            dim
        );
        float lower = approx - segment->errors[row];

        if (lower < 0.0f)
        {
            lower = 0.0f;
        }
        if (lower <= gate)
        {
            candidates += 1;
            checksum += (
                (double) lower +
                ((double) segment->doc_ids[row] * 0.0000001)
            );
        }
    }

    free(topk);
    *gate_out = gate;
    *checksum_out = checksum;
    return candidates;
}

static bool
run_scan_benchmark(
    const segment_view *segment,
    const float *query,
    const uint32_t *subset,
    size_t scan_records,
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
    uint64_t scan_bytes = (
        scan_records *
        segment->header.code_bytes_per_record *
        2ULL
    );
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
            segment,
            query,
            subset,
            scan_records,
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
        (uint64_t) last_candidates *
        segment->header.full_vector_bytes_per_record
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
    uint8_t *segment_data = NULL;
    uint8_t *query_data = NULL;
    uint8_t *subset_data = NULL;
    const uint32_t *subset = NULL;
    size_t segment_size = 0;
    size_t query_size = 0;
    size_t subset_size = 0;
    size_t scan_records = 0;
    size_t k = 10;
    size_t warmup = 3;
    size_t repeats = 10;
    segment_view segment;
    bench_result scalar_result;
    bench_result simd_result;
    bool simd_ok = false;

    if (argc < 3)
    {
        fprintf(
            stderr,
            "usage: %s SEGMENT.bin QUERY.f32 [k] [warmup] [repeats] "
            "[subset.u32]\n",
            argv[0]
        );
        return 2;
    }
    if (argc > 3 && !parse_size_arg(argv[3], &k))
    {
        fprintf(stderr, "invalid k argument\n");
        return 2;
    }
    if (argc > 4 && !parse_size_arg(argv[4], &warmup))
    {
        fprintf(stderr, "invalid warmup argument\n");
        return 2;
    }
    if (argc > 5 && !parse_size_arg(argv[5], &repeats))
    {
        fprintf(stderr, "invalid repeats argument\n");
        return 2;
    }
    if (k == 0 || warmup == 0 || repeats == 0)
    {
        fprintf(stderr, "invalid benchmark arguments\n");
        return 2;
    }

    segment_data = read_entire_file(argv[1], &segment_size);
    segment = parse_segment(segment_data, segment_size);
    scan_records = (size_t) segment.header.base_records;
    if (argc > 6)
    {
        subset_data = read_entire_file(argv[6], &subset_size);
        subset = parse_subset(
            subset_data,
            subset_size,
            segment.header.base_records,
            &scan_records
        );
    }
    query_data = read_entire_file(argv[2], &query_size);
    if (query_size != (size_t) segment.header.dimensions * sizeof(float))
    {
        fprintf(stderr, "query vector size does not match segment dims\n");
        return 2;
    }

    if (!run_scan_benchmark(
            &segment,
            (const float *) query_data,
            subset,
            scan_records,
            k,
            warmup,
            repeats,
            l2_code_scalar,
            &scalar_result
        ))
    {
        fprintf(stderr, "scalar segment benchmark failed\n");
        return 1;
    }

#if BM25V_HAS_NEON
    simd_ok = run_scan_benchmark(
        &segment,
        (const float *) query_data,
        subset,
        scan_records,
        k,
        warmup,
        repeats,
        l2_code_neon,
        &simd_result
    );
#endif

    printf("{\"bench\":\"bm25v_segment_scan_c\",");
    printf(
        "\"generation_id\":%llu,\"base_records\":%llu,\"dim\":%u,"
        "\"levels\":%u,\"code_bytes_per_record\":%u,"
        "\"scan_records\":%llu,\"subset\":%s,\"k\":%llu,"
        "\"warmup\":%llu,\"repeats\":%llu,",
        (unsigned long long) segment.header.generation_id,
        (unsigned long long) segment.header.base_records,
        segment.header.dimensions,
        segment.header.levels,
        segment.header.code_bytes_per_record,
        (unsigned long long) scan_records,
        subset == NULL ? "false" : "true",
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

    free(segment_data);
    free(query_data);
    free(subset_data);
    return simd_ok || !BM25V_HAS_NEON ? 0 : 1;
}
