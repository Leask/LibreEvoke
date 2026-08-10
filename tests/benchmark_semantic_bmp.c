#include "ii42_semantic_bmp.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define DEFAULT_DOCUMENT_COUNT UINT32_C(1000000)
#define DEFAULT_TERM_COUNT UINT32_C(64)
#define DEFAULT_POSTING_STRIDE UINT32_C(20)
#define DEFAULT_TOP_K 100U
#define BENCHMARK_REPETITIONS 5U

static double
elapsed_ms(const struct timespec *start, const struct timespec *end)
{
    return (double) (end->tv_sec - start->tv_sec) * 1000.0 +
        (double) (end->tv_nsec - start->tv_nsec) / 1000000.0;
}

static uint32_t
parse_u32(const char *value, const char *name)
{
    char *end = NULL;
    unsigned long parsed = strtoul(value, &end, 10);

    if (value[0] == '\0' || end == NULL || *end != '\0' ||
        parsed == 0 || parsed > UINT32_MAX)
    {
        fprintf(stderr, "invalid %s: %s\n", name, value);
        exit(EXIT_FAILURE);
    }
    return (uint32_t) parsed;
}

static float
posting_impact(uint32_t term_id, uint32_t posting_index)
{
    uint32_t value = posting_index ^
        (term_id + UINT32_C(1)) * UINT32_C(0x9e3779b9);

    value ^= value >> 16;
    value *= UINT32_C(0x7feb352d);
    value ^= value >> 15;
    return 0.01f + (float) (value % UINT32_C(9901)) / 10000.0f;
}

static int
compare_double(const void *left, const void *right)
{
    double lhs = *(const double *) left;
    double rhs = *(const double *) right;

    return lhs < rhs ? -1 : lhs > rhs ? 1 : 0;
}

static uint64_t
packed_block_hybrid_size(const ii42_semantic_bmp_packed_index *index)
{
    uint64_t bytes;

    bytes = II42_SEMANTIC_BMP_HEADER_SIZE;
    bytes += (uint64_t) index->term_count *
        II42_SEMANTIC_BMP_PACKED_TERM_SIZE;
    bytes += (uint64_t) index->super_ref_count *
        II42_SEMANTIC_BMP_PACKED_SUPER_REF_SIZE;
    bytes += (uint64_t) index->ref_count *
        II42_SEMANTIC_BMP_PACKED_REF_SIZE;
    bytes += index->doc_delta_bytes;
    bytes += index->posting_count * sizeof(uint32_t);
    return bytes;
}

static bool
same_topk(const ii42_topk_result *left, const ii42_topk_result *right)
{
    if (left->len != right->len)
    {
        return false;
    }
    for (size_t index = 0; index < left->len; index++)
    {
        if (left->doc_ids[index] != right->doc_ids[index] ||
            memcmp(
                &left->scores[index],
                &right->scores[index],
                sizeof(left->scores[index])
            ) != 0)
        {
            return false;
        }
    }
    return true;
}

int
main(int argc, char **argv)
{
    uint32_t document_count = DEFAULT_DOCUMENT_COUNT;
    uint32_t term_count = DEFAULT_TERM_COUNT;
    uint32_t query_term_count = 0;
    uint32_t posting_stride = DEFAULT_POSTING_STRIDE;
    size_t top_k = DEFAULT_TOP_K;
    const char *distribution = "uniform";
    uint64_t postings_per_term;
    uint64_t posting_count;
    uint64_t query_posting_count = 0;
    uint32_t *document_ids = NULL;
    ii42_posting_value *values = NULL;
    ii42_semantic_bmp_run *runs = NULL;
    uint32_t *query_ids = NULL;
    float *query_weights = NULL;
    float *scores = NULL;
    uint64_t *tie_breaks = NULL;
    ii42_semantic_bmp_index index;
    ii42_semantic_bmp_packed_index packed_index;
    ii42_topk_result expected;
    ii42_topk_result actual;
    ii42_topk_result packed_actual;
    ii42_topk_result packed_taat_actual;
    ii42_semantic_bmp_stats stats;
    ii42_semantic_bmp_stats packed_stats;
    ii42_semantic_bmp_stats packed_taat_stats;
    struct timespec started;
    struct timespec finished;
    double build_ms;
    double taat_ms[BENCHMARK_REPETITIONS];
    double bmp_ms[BENCHMARK_REPETITIONS];
    double packed_ms[BENCHMARK_REPETITIONS];
    double packed_taat_ms[BENCHMARK_REPETITIONS];
    double packed_build_ms;
    uint64_t bound_directory_bytes;
    uint64_t term_major_exact_bytes;
    uint64_t hybrid_authoritative_bytes;
    uint64_t packed_hybrid_bytes;
    uint8_t *packed_serialized = NULL;
    size_t serialized_size = 0;
    size_t packed_serialized_size = 0;
    ii42_status status = II42_OK;
    bool exact = false;

    if (argc > 1)
    {
        document_count = parse_u32(argv[1], "document count");
    }
    if (argc > 2)
    {
        term_count = parse_u32(argv[2], "term count");
    }
    if (argc > 3)
    {
        posting_stride = parse_u32(argv[3], "posting stride");
    }
    if (argc > 4)
    {
        top_k = parse_u32(argv[4], "top k");
    }
    if (argc > 5)
    {
        distribution = argv[5];
        if (strcmp(distribution, "uniform") != 0 &&
            strcmp(distribution, "clustered") != 0)
        {
            fprintf(stderr, "distribution must be uniform or clustered\n");
            return EXIT_FAILURE;
        }
    }
    if (argc > 6)
    {
        query_term_count = parse_u32(argv[6], "query term count");
    }
    else
    {
        query_term_count = term_count;
    }
    if (query_term_count > term_count)
    {
        fprintf(stderr, "query term count exceeds indexed term count\n");
        return EXIT_FAILURE;
    }
    if (top_k > document_count)
    {
        fprintf(stderr, "top k exceeds document count\n");
        return EXIT_FAILURE;
    }
    postings_per_term =
        (document_count + posting_stride - UINT32_C(1)) /
        posting_stride;
    if (postings_per_term > SIZE_MAX / term_count)
    {
        fprintf(stderr, "posting count exceeds address space\n");
        return EXIT_FAILURE;
    }
    posting_count = postings_per_term * term_count;

    document_ids = malloc((size_t) posting_count * sizeof(*document_ids));
    values = malloc((size_t) posting_count * sizeof(*values));
    runs = calloc(term_count, sizeof(*runs));
    query_ids = malloc(query_term_count * sizeof(*query_ids));
    query_weights = malloc(query_term_count * sizeof(*query_weights));
    scores = malloc(document_count * sizeof(*scores));
    tie_breaks = malloc(document_count * sizeof(*tie_breaks));
    if (document_ids == NULL || values == NULL || runs == NULL ||
        query_ids == NULL || query_weights == NULL || scores == NULL ||
        tie_breaks == NULL)
    {
        fprintf(stderr, "benchmark allocation failed\n");
        status = II42_ERR_NOMEM;
        goto cleanup;
    }

    for (uint32_t document_id = 0;
         document_id < document_count;
         document_id++)
    {
        tie_breaks[document_id] = document_id;
    }
    for (uint32_t term_id = 0; term_id < term_count; term_id++)
    {
        uint64_t first_posting = postings_per_term * term_id;
        uint32_t residue = term_id % posting_stride;
        uint64_t local_count = 0;

        for (uint32_t document_id = residue;
             document_id < document_count;
             document_id += posting_stride)
        {
            uint64_t posting_index = first_posting + local_count;

            document_ids[posting_index] = document_id;
            values[posting_index].impact = posting_impact(
                term_id,
                (uint32_t) local_count
            );
            if (strcmp(distribution, "clustered") == 0)
            {
                values[posting_index].impact = document_id <
                    (document_count / UINT32_C(100) > 0
                        ? document_count / UINT32_C(100)
                        : UINT32_C(1))
                    ? values[posting_index].impact + 1.0f
                    : values[posting_index].impact * 0.001f;
            }
            local_count++;
        }
        runs[term_id].term_id = term_id;
        runs[term_id].posting_count = local_count;
        runs[term_id].local_document_ids = &document_ids[first_posting];
        runs[term_id].values = &values[first_posting];
        runs[term_id].local_document_count = document_count;
        if (term_id < query_term_count)
        {
            query_ids[term_id] = term_id;
            query_weights[term_id] =
                0.25f +
                (float) ((term_id * UINT32_C(37)) % 101) / 100.0f;
            query_posting_count += local_count;
        }
        if (local_count < postings_per_term)
        {
            posting_count -= postings_per_term - local_count;
        }
    }

    ii42_semantic_bmp_index_init(&index);
    ii42_semantic_bmp_packed_index_init(&packed_index);
    memset(&expected, 0, sizeof(expected));
    memset(&actual, 0, sizeof(actual));
    memset(&packed_actual, 0, sizeof(packed_actual));
    memset(&packed_taat_actual, 0, sizeof(packed_taat_actual));
    memset(&stats, 0, sizeof(stats));
    memset(&packed_stats, 0, sizeof(packed_stats));
    memset(&packed_taat_stats, 0, sizeof(packed_taat_stats));
    clock_gettime(CLOCK_MONOTONIC, &started);
    status = ii42_semantic_bmp_index_build_runs(
        document_count,
        runs,
        term_count,
        &index
    );
    clock_gettime(CLOCK_MONOTONIC, &finished);
    build_ms = elapsed_ms(&started, &finished);
    if (status != II42_OK)
    {
        fprintf(stderr, "BMP build failed: %s\n", ii42_strerror(status));
        goto cleanup_index;
    }
    status = ii42_semantic_bmp_serialized_size(&index, &serialized_size);
    if (status != II42_OK)
    {
        goto cleanup_index;
    }
    clock_gettime(CLOCK_MONOTONIC, &started);
    status = ii42_semantic_bmp_packed_index_build_runs(
        document_count,
        runs,
        term_count,
        &packed_index
    );
    clock_gettime(CLOCK_MONOTONIC, &finished);
    packed_build_ms = elapsed_ms(&started, &finished);
    if (status != II42_OK)
    {
        fprintf(
            stderr,
            "packed BMP build failed: %s\n",
            ii42_strerror(status)
        );
        goto cleanup_index;
    }
    status = ii42_semantic_bmp_packed_serialized_size(
        &packed_index,
        &packed_serialized_size
    );
    if (status != II42_OK)
    {
        goto cleanup_index;
    }
    {
        size_t estimated_size = packed_serialized_size;

        status = ii42_semantic_bmp_packed_serialize(
            &packed_index,
            &packed_serialized,
            &packed_serialized_size
        );
        if (status != II42_OK || packed_serialized_size != estimated_size)
        {
            fprintf(
                stderr,
                "packed serialization failed: status=%s "
                "estimated=%zu actual=%zu\n",
                ii42_strerror(status),
                estimated_size,
                packed_serialized_size
            );
            if (status == II42_OK)
            {
                status = II42_ERR_FORMAT;
            }
            goto cleanup_index;
        }
    }

    for (size_t repetition = 0;
         repetition < BENCHMARK_REPETITIONS;
         repetition++)
    {
        memset(scores, 0, document_count * sizeof(*scores));
        clock_gettime(CLOCK_MONOTONIC, &started);
        for (uint32_t term_id = 0;
             term_id < query_term_count;
             term_id++)
        {
            const ii42_semantic_bmp_run *run = &runs[term_id];

            for (uint64_t posting_index = 0;
                 posting_index < run->posting_count;
                 posting_index++)
            {
                scores[run->local_document_ids[posting_index]] +=
                    query_weights[term_id] *
                    run->values[posting_index].impact;
            }
        }
        ii42_topk_result_free(&expected);
        status = ii42_topk_with_tie_breaks(
            scores,
            document_count,
            top_k,
            true,
            tie_breaks,
            &expected
        );
        clock_gettime(CLOCK_MONOTONIC, &finished);
        taat_ms[repetition] = elapsed_ms(&started, &finished);
        if (status != II42_OK)
        {
            goto cleanup_index;
        }

        ii42_topk_result_free(&actual);
        memset(&stats, 0, sizeof(stats));
        clock_gettime(CLOCK_MONOTONIC, &started);
        status = ii42_semantic_bmp_topk(
            &index,
            query_ids,
            query_weights,
            query_term_count,
            top_k,
            &actual,
            &stats
        );
        clock_gettime(CLOCK_MONOTONIC, &finished);
        bmp_ms[repetition] = elapsed_ms(&started, &finished);
        if (status != II42_OK)
        {
            goto cleanup_index;
        }
        exact = same_topk(&expected, &actual);
        if (!exact)
        {
            fprintf(stderr, "BMP result differs from exact TAAT\n");
            status = II42_ERR_FORMAT;
            goto cleanup_index;
        }

        ii42_topk_result_free(&packed_actual);
        memset(&packed_stats, 0, sizeof(packed_stats));
        clock_gettime(CLOCK_MONOTONIC, &started);
        status = ii42_semantic_bmp_packed_topk(
            &packed_index,
            query_ids,
            query_weights,
            query_term_count,
            top_k,
            &packed_actual,
            &packed_stats
        );
        clock_gettime(CLOCK_MONOTONIC, &finished);
        packed_ms[repetition] = elapsed_ms(&started, &finished);
        if (status != II42_OK)
        {
            goto cleanup_index;
        }
        if (!same_topk(&expected, &packed_actual))
        {
            fprintf(stderr, "packed BMP result differs from exact TAAT\n");
            status = II42_ERR_FORMAT;
            goto cleanup_index;
        }

        ii42_topk_result_free(&packed_taat_actual);
        memset(&packed_taat_stats, 0, sizeof(packed_taat_stats));
        clock_gettime(CLOCK_MONOTONIC, &started);
        status = ii42_semantic_bmp_packed_taat_topk(
            &packed_index,
            query_ids,
            query_weights,
            query_term_count,
            top_k,
            &packed_taat_actual,
            &packed_taat_stats
        );
        clock_gettime(CLOCK_MONOTONIC, &finished);
        packed_taat_ms[repetition] = elapsed_ms(&started, &finished);
        if (status != II42_OK ||
            !same_topk(&expected, &packed_taat_actual))
        {
            fprintf(stderr, "packed TAAT result differs from exact TAAT\n");
            if (status == II42_OK)
            {
                status = II42_ERR_FORMAT;
            }
            goto cleanup_index;
        }
    }

    qsort(
        taat_ms,
        BENCHMARK_REPETITIONS,
        sizeof(*taat_ms),
        compare_double
    );
    qsort(
        bmp_ms,
        BENCHMARK_REPETITIONS,
        sizeof(*bmp_ms),
        compare_double
    );
    qsort(
        packed_ms,
        BENCHMARK_REPETITIONS,
        sizeof(*packed_ms),
        compare_double
    );
    qsort(
        packed_taat_ms,
        BENCHMARK_REPETITIONS,
        sizeof(*packed_taat_ms),
        compare_double
    );
    bound_directory_bytes =
        (uint64_t) index.term_count * II42_SEMANTIC_BMP_TERM_SIZE +
        (uint64_t) index.super_ref_count *
            II42_SEMANTIC_BMP_SUPER_REF_SIZE +
        (uint64_t) index.ref_count * II42_SEMANTIC_BMP_REF_SIZE;
    term_major_exact_bytes = index.posting_count *
        (sizeof(uint32_t) + sizeof(uint32_t));
    hybrid_authoritative_bytes = bound_directory_bytes +
        term_major_exact_bytes;
    packed_hybrid_bytes = packed_block_hybrid_size(&packed_index);
    if (packed_hybrid_bytes != packed_serialized_size)
    {
        fprintf(
            stderr,
            "packed size mismatch: estimate=%" PRIu64 " actual=%zu\n",
            packed_hybrid_bytes,
            packed_serialized_size
        );
        status = II42_ERR_FORMAT;
        goto cleanup_index;
    }
    printf(
        "{\n"
        "  \"documents\": %u,\n"
        "  \"indexed_terms\": %u,\n"
        "  \"query_terms\": %u,\n"
        "  \"distribution\": \"%s\",\n"
        "  \"postings\": %" PRIu64 ",\n"
        "  \"query_postings\": %" PRIu64 ",\n"
        "  \"term_entries\": %u,\n"
        "  \"super_bound_entries\": %u,\n"
        "  \"fine_bound_entries\": %u,\n"
        "  \"active_blocks\": %u,\n"
        "  \"forward_records\": %u,\n"
        "  \"term_bytes\": %" PRIu64 ",\n"
        "  \"super_bound_bytes\": %" PRIu64 ",\n"
        "  \"fine_bound_bytes\": %" PRIu64 ",\n"
        "  \"block_directory_bytes\": %" PRIu64 ",\n"
        "  \"forward_record_bytes\": %" PRIu64 ",\n"
        "  \"impact_bytes\": %" PRIu64 ",\n"
        "  \"bound_directory_bytes\": %" PRIu64 ",\n"
        "  \"term_major_exact_bytes\": %" PRIu64 ",\n"
        "  \"hybrid_authoritative_bytes\": %" PRIu64 ",\n"
        "  \"hybrid_authoritative_bytes_per_posting\": %.3f,\n"
        "  \"packed_block_hybrid_bytes\": %" PRIu64 ",\n"
        "  \"packed_block_hybrid_bytes_per_posting\": %.3f,\n"
        "  \"packed_serialized_bytes\": %zu,\n"
        "  \"packed_super_ref_bytes\": %u,\n"
        "  \"packed_ref_bytes\": %u,\n"
        "  \"serialized_bytes\": %zu,\n"
        "  \"serialized_bytes_per_posting\": %.3f,\n"
        "  \"build_ms\": %.3f,\n"
        "  \"packed_build_ms\": %.3f,\n"
        "  \"taat_median_ms\": %.3f,\n"
        "  \"bmp_median_ms\": %.3f,\n"
        "  \"speedup\": %.3f,\n"
        "  \"packed_median_ms\": %.3f,\n"
        "  \"packed_speedup\": %.3f,\n"
        "  \"packed_taat_median_ms\": %.3f,\n"
        "  \"packed_taat_postings_examined\": %" PRIu64 ",\n"
        "  \"super_bound_entries_visited\": %" PRIu64 ",\n"
        "  \"superblocks_scored\": %" PRIu64 ",\n"
        "  \"superblocks_skipped\": %" PRIu64 ",\n"
        "  \"bound_entries_visited\": %" PRIu64 ",\n"
        "  \"blocks_scored\": %" PRIu64 ",\n"
        "  \"blocks_skipped\": %" PRIu64 ",\n"
        "  \"forward_records_examined\": %" PRIu64 ",\n"
        "  \"forward_records_per_query_posting\": %.6f,\n"
        "  \"postings_examined\": %" PRIu64 ",\n"
        "  \"query_posting_fraction\": %.9f,\n"
        "  \"packed_bound_entries_visited\": %" PRIu64 ",\n"
        "  \"packed_blocks_scored\": %" PRIu64 ",\n"
        "  \"packed_blocks_skipped\": %" PRIu64 ",\n"
        "  \"packed_forward_records_examined\": %" PRIu64 ",\n"
        "  \"packed_postings_examined\": %" PRIu64 ",\n"
        "  \"packed_adaptive_fallbacks\": %" PRIu64 ",\n"
        "  \"adaptive_record_guard_would_fallback\": %s,\n"
        "  \"exact\": %s\n"
        "}\n",
        document_count,
        term_count,
        query_term_count,
        distribution,
        index.posting_count,
        query_posting_count,
        index.term_count,
        index.super_ref_count,
        index.ref_count,
        index.active_block_count,
        index.record_count,
        (uint64_t) index.term_count * II42_SEMANTIC_BMP_TERM_SIZE,
        (uint64_t) index.super_ref_count *
            II42_SEMANTIC_BMP_SUPER_REF_SIZE,
        (uint64_t) index.ref_count * II42_SEMANTIC_BMP_REF_SIZE,
        (uint64_t) index.active_block_count *
            II42_SEMANTIC_BMP_BLOCK_SIZE,
        (uint64_t) index.record_count * II42_SEMANTIC_BMP_RECORD_SIZE,
        index.posting_count * sizeof(uint32_t),
        bound_directory_bytes,
        term_major_exact_bytes,
        hybrid_authoritative_bytes,
        index.posting_count == 0
            ? 0.0
            : (double) hybrid_authoritative_bytes /
                (double) index.posting_count,
        packed_hybrid_bytes,
        index.posting_count == 0
            ? 0.0
            : (double) packed_hybrid_bytes /
                (double) index.posting_count,
        packed_serialized_size,
        packed_index.super_ref_bytes,
        packed_index.ref_bytes,
        serialized_size,
        index.posting_count == 0
            ? 0.0
            : (double) serialized_size / (double) index.posting_count,
        build_ms,
        packed_build_ms,
        taat_ms[BENCHMARK_REPETITIONS / 2],
        bmp_ms[BENCHMARK_REPETITIONS / 2],
        taat_ms[BENCHMARK_REPETITIONS / 2] /
            bmp_ms[BENCHMARK_REPETITIONS / 2],
        packed_ms[BENCHMARK_REPETITIONS / 2],
        taat_ms[BENCHMARK_REPETITIONS / 2] /
            packed_ms[BENCHMARK_REPETITIONS / 2],
        packed_taat_ms[BENCHMARK_REPETITIONS / 2],
        packed_taat_stats.postings_examined,
        stats.super_bound_entries_visited,
        stats.superblocks_scored,
        stats.superblocks_skipped,
        stats.bound_entries_visited,
        stats.blocks_scored,
        stats.blocks_skipped,
        stats.forward_records_examined,
        query_posting_count == 0
            ? 0.0
            : (double) stats.forward_records_examined /
                (double) query_posting_count,
        stats.postings_examined,
        query_posting_count == 0
            ? 0.0
            : (double) stats.postings_examined /
                (double) query_posting_count,
        packed_stats.bound_entries_visited,
        packed_stats.blocks_scored,
        packed_stats.blocks_skipped,
        packed_stats.forward_records_examined,
        packed_stats.postings_examined,
        packed_stats.adaptive_fallbacks,
        stats.forward_records_examined >
            query_posting_count + UINT32_C(4096)
            ? "true"
            : "false",
        exact ? "true" : "false"
    );

cleanup_index:
    free(packed_serialized);
    ii42_topk_result_free(&packed_taat_actual);
    ii42_topk_result_free(&packed_actual);
    ii42_topk_result_free(&actual);
    ii42_topk_result_free(&expected);
    ii42_semantic_bmp_index_free(&index);
    ii42_semantic_bmp_packed_index_free(&packed_index);
cleanup:
    free(tie_breaks);
    free(scores);
    free(query_weights);
    free(query_ids);
    free(runs);
    free(values);
    free(document_ids);
    return status == II42_OK ? EXIT_SUCCESS : EXIT_FAILURE;
}
