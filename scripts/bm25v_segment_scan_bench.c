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
#define BM25V_SEGMENT_FLAG_HIVF_METADATA 2U
#define BM25V_SEGMENT_FLAG_SHARD_FOREST_METADATA 4U
#define BM25V_HIVF_MAGIC "BM25VH1"
#define BM25V_HIVF_HEADER_BYTES 104U
#define BM25V_HIVF_NODE_BYTES 32U
#define BM25V_SHARD_FOREST_MAGIC "BM25VF1"
#define BM25V_SHARD_FOREST_HEADER_BYTES 96U
#define BM25V_SHARD_FOREST_RECORD_BYTES 56U
#define BM25V_QUERY_PLAN_MAGIC "BM25VQP1"
#define BM25V_QUERY_PLAN_HEADER_BYTES 96U
#define BM25V_SCORE_TABLE_MAGIC "BM25VQS1"
#define BM25V_SCORE_TABLE_HEADER_BYTES 64U
#define BM25V_HIVF_METADATA_FLAG_LEAF_CONTIGUOUS 1U
#define BM25V_HIVF_METADATA_FLAG_QUANTIZED_BOXES 2U
#define BM25V_HIVF_METADATA_FLAG_PIVOT_RANGES 4U
#define BM25V_HIVF_METADATA_FLAG_VECTOR_COVER_BALLS 8U
#define BM25V_HIVF_METADATA_FLAG_VECTOR_SUBSPACE_COVER_BALLS 16U
#define BM25V_HIVF_NODE_FLAG_LEAF 1U
#define BM25V_HIVF_NODE_FLAG_LEAF_RANGE 2U
#define BM25V_CANDIDATE_SAMPLE_MAX 16U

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

typedef struct bm25v_hivf_header
{
    char magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint32_t node_bytes;
    uint32_t node_count;
    uint32_t child_count;
    uint32_t leaf_row_count;
    uint32_t dimensions;
    uint32_t root_node_id;
    uint64_t nodes_offset;
    uint64_t child_ids_offset;
    uint64_t leaf_rows_offset;
    uint64_t centroids_offset;
    uint64_t total_bytes;
    unsigned char reserved[24];
} bm25v_hivf_header;

typedef struct bm25v_hivf_node
{
    uint32_t node_id;
    uint32_t depth;
    uint32_t child_offset;
    uint32_t child_count;
    uint32_t leaf_row_offset;
    uint32_t leaf_row_count;
    float radius;
    uint32_t flags;
} bm25v_hivf_node;

typedef struct bm25v_shard_forest_header
{
    char magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint32_t shard_record_bytes;
    uint32_t shard_count;
    uint64_t base_records;
    uint64_t shard_records_offset;
    uint64_t labels_offset;
    uint64_t labels_bytes;
    uint64_t hivf_blobs_offset;
    uint64_t total_bytes;
    unsigned char reserved[24];
} bm25v_shard_forest_header;

typedef struct bm25v_shard_forest_record
{
    uint64_t label_offset;
    uint64_t label_bytes;
    uint64_t row_start;
    uint64_t row_count;
    uint64_t hivf_offset;
    uint64_t hivf_bytes;
    uint32_t node_count;
    uint32_t leaf_count;
} bm25v_shard_forest_record;

typedef struct bm25v_query_plan_header
{
    char magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint32_t flags;
    uint32_t reserved32;
    uint64_t base_records;
    uint64_t shard_count;
    uint64_t node_count;
    uint64_t node_bm25_upper_offset;
    uint64_t total_bytes;
    float vector_weight;
    float reserved_float;
    unsigned char reserved[24];
} bm25v_query_plan_header;

typedef struct query_plan_view
{
    bm25v_query_plan_header header;
    const float *node_bm25_upper;
} query_plan_view;

typedef struct bm25v_score_table_header
{
    char magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint32_t flags;
    uint32_t reserved32;
    uint64_t base_records;
    uint64_t row_scores_offset;
    uint64_t total_bytes;
    unsigned char reserved[16];
} bm25v_score_table_header;

typedef struct score_table_view
{
    bm25v_score_table_header header;
    const float *row_scores;
} score_table_view;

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
    double mean_scan_records;
    double mean_hivf_ms;
    double mean_upper_ms;
    double mean_lower_ms;
    double checksum;
    uint64_t scan_bytes_per_query;
    uint64_t full_vector_bytes_per_query;
    uint64_t candidate_row_id_sum;
    uint64_t candidate_row_id_xor;
    uint64_t candidate_doc_id_sum;
    uint64_t candidate_doc_id_xor;
    double mean_nodes_popped;
    double mean_leaves_opened;
    double mean_score_lookups;
    double mean_score_lookup_ratio;
    double mean_frontier_upper;
    double mean_topk_threshold;
    uint64_t certified_count;
    size_t topk_sample_count;
    uint64_t topk_sample_doc_ids[BM25V_CANDIDATE_SAMPLE_MAX];
    float topk_sample_scores[BM25V_CANDIDATE_SAMPLE_MAX];
    size_t candidate_sample_count;
    uint32_t candidate_sample_rows[BM25V_CANDIDATE_SAMPLE_MAX];
    uint64_t candidate_sample_doc_ids[BM25V_CANDIDATE_SAMPLE_MAX];
} bench_result;

typedef struct node_frontier_item
{
    float lower;
    uint32_t node_id;
} node_frontier_item;

typedef struct shard_frontier_item
{
    float upper;
    uint32_t shard_index;
    uint32_t node_id;
    uint64_t node_upper_offset;
    uint64_t serial;
} shard_frontier_item;

typedef struct score_heap_item
{
    float score;
    uint32_t row;
    uint64_t doc_id;
} score_heap_item;

typedef struct segment_view
{
    bm25v_segment_header header;
    const uint8_t *data;
    size_t file_size;
    const float *mins;
    const float *steps;
    const float *errors;
    const uint64_t *doc_ids;
    const uint8_t *codes;
    bool has_hivf;
    bool has_shard_forest;
    bool hivf_leaf_contiguous;
    bool hivf_has_quantized_boxes;
    bool hivf_has_pivot_ranges;
    bool hivf_has_vector_cover_balls;
    bool hivf_has_vector_subspace_cover_balls;
    uint32_t hivf_flags;
    uint32_t hivf_pivot_count;
    uint32_t hivf_vector_cover_ball_count;
    uint32_t hivf_vector_cover_ball_bits;
    uint32_t hivf_vector_subspace_cover_ball_count;
    uint32_t hivf_vector_subspace_cover_count;
    uint32_t hivf_cover_max_depth;
    bm25v_hivf_header hivf_header;
    const bm25v_hivf_node *hivf_nodes;
    const uint32_t *hivf_child_ids;
    const uint32_t *hivf_leaf_rows;
    const float *hivf_centroids;
    const uint8_t *hivf_qbox_min_codes;
    const uint8_t *hivf_qbox_max_codes;
    const float *hivf_qbox_max_errors;
    const float *hivf_pivots;
    const float *hivf_pivot_min_distances;
    const float *hivf_pivot_max_distances;
    const float *hivf_cover_mins;
    const float *hivf_cover_steps;
    const uint8_t *hivf_cover_codes;
    const float *hivf_cover_radii;
    bm25v_shard_forest_header shard_forest_header;
    const bm25v_shard_forest_record *shard_forest_records;
    uint64_t shard_forest_offset;
    uint64_t shard_forest_bytes;
    uint64_t shard_forest_layout_metadata_offset;
    uint64_t shard_forest_layout_metadata_bytes;
} segment_view;

typedef struct row_range
{
    uint32_t start;
    uint32_t count;
    size_t lower_offset;
} row_range;

typedef struct candidate_stats
{
    uint64_t row_id_sum;
    uint64_t row_id_xor;
    uint64_t doc_id_sum;
    uint64_t doc_id_xor;
    size_t sample_count;
    uint32_t sample_rows[BM25V_CANDIDATE_SAMPLE_MAX];
    uint64_t sample_doc_ids[BM25V_CANDIDATE_SAMPLE_MAX];
} candidate_stats;

typedef struct hivf_candidate_source
{
    const uint32_t *rows;
    const row_range *ranges;
    const float *lowers;
    size_t count;
    size_t range_count;
    bool range_mode;
} hivf_candidate_source;

typedef struct scan_workspace
{
    node_frontier_item *frontier;
    uint32_t *rows;
    row_range *ranges;
    float *lowers;
    float *pivot_distances;
    float *topk;
    shard_frontier_item *shard_frontier;
    score_heap_item *score_topk;
    size_t frontier_capacity;
    size_t row_capacity;
    size_t range_capacity;
    size_t lower_capacity;
    size_t pivot_capacity;
    size_t topk_capacity;
    size_t shard_frontier_capacity;
    size_t score_topk_capacity;
} scan_workspace;

_Static_assert(
    sizeof(bm25v_segment_header) == BM25V_SEGMENT_HEADER_BYTES,
    "BM25v segment header must stay 128 bytes"
);

_Static_assert(
    sizeof(bm25v_hivf_header) == BM25V_HIVF_HEADER_BYTES,
    "BM25v hIVF metadata header must stay 104 bytes"
);

_Static_assert(
    sizeof(bm25v_hivf_node) == BM25V_HIVF_NODE_BYTES,
    "BM25v hIVF node must stay 32 bytes"
);

_Static_assert(
    sizeof(bm25v_shard_forest_header) == BM25V_SHARD_FOREST_HEADER_BYTES,
    "BM25v shard forest header must stay 96 bytes"
);

_Static_assert(
    sizeof(bm25v_shard_forest_record) == BM25V_SHARD_FOREST_RECORD_BYTES,
    "BM25v shard forest record must stay 56 bytes"
);

_Static_assert(
    sizeof(bm25v_query_plan_header) == BM25V_QUERY_PLAN_HEADER_BYTES,
    "BM25v query plan header must stay 96 bytes"
);

_Static_assert(
    sizeof(bm25v_score_table_header) == BM25V_SCORE_TABLE_HEADER_BYTES,
    "BM25v score table header must stay 64 bytes"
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
    void *ptr = NULL;

    if (bytes == 0)
    {
        bytes = 1;
    }
    ptr = malloc(bytes);
    if (ptr == NULL)
    {
        fprintf(stderr, "allocation failed for %zu bytes\n", bytes);
        exit(2);
    }
    return ptr;
}

static void
candidate_stats_reset(candidate_stats *stats)
{
    memset(stats, 0, sizeof(*stats));
}

static void
candidate_stats_add(
    candidate_stats *stats,
    uint32_t row,
    uint64_t doc_id
)
{
    stats->row_id_sum += (uint64_t) row;
    stats->row_id_xor ^= (uint64_t) row;
    stats->doc_id_sum += doc_id;
    stats->doc_id_xor ^= doc_id;
    if (stats->sample_count < BM25V_CANDIDATE_SAMPLE_MAX)
    {
        size_t index = stats->sample_count;

        stats->sample_rows[index] = row;
        stats->sample_doc_ids[index] = doc_id;
        stats->sample_count += 1;
    }
}

static void
bench_result_set_candidate_stats(
    bench_result *result,
    const candidate_stats *stats
)
{
    result->candidate_row_id_sum = stats->row_id_sum;
    result->candidate_row_id_xor = stats->row_id_xor;
    result->candidate_doc_id_sum = stats->doc_id_sum;
    result->candidate_doc_id_xor = stats->doc_id_xor;
    result->candidate_sample_count = stats->sample_count;
    memcpy(
        result->candidate_sample_rows,
        stats->sample_rows,
        sizeof(result->candidate_sample_rows)
    );
    memcpy(
        result->candidate_sample_doc_ids,
        stats->sample_doc_ids,
        sizeof(result->candidate_sample_doc_ids)
    );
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

static uint64_t
read_reserved_u64(const unsigned char *reserved, size_t index)
{
    uint64_t value = 0;

    memcpy(&value, reserved + (index * sizeof(uint64_t)), sizeof(value));
    return value;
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

static uint64_t
shard_forest_node_count(const segment_view *segment)
{
    uint64_t total = 0;
    uint32_t shard;

    if (!segment->has_shard_forest)
    {
        return 0;
    }
    for (shard = 0; shard < segment->shard_forest_header.shard_count; shard++)
    {
        total += segment->shard_forest_records[shard].node_count;
    }
    return total;
}

static query_plan_view
parse_query_plan(
    const uint8_t *data,
    size_t byte_size,
    const segment_view *segment
)
{
    query_plan_view plan;
    const bm25v_query_plan_header *header = NULL;
    uint64_t expected_node_count;

    memset(&plan, 0, sizeof(plan));
    if (byte_size < BM25V_QUERY_PLAN_HEADER_BYTES)
    {
        fprintf(stderr, "query plan file is too small\n");
        exit(2);
    }
    header = (const bm25v_query_plan_header *) data;
    if (memcmp(header->magic, BM25V_QUERY_PLAN_MAGIC, 8) != 0 ||
        header->version != 1 ||
        header->header_bytes != BM25V_QUERY_PLAN_HEADER_BYTES)
    {
        fprintf(stderr, "unsupported BM25v query plan header\n");
        exit(2);
    }
    if (!segment->has_shard_forest)
    {
        fprintf(stderr, "query plan requires a shard forest segment\n");
        exit(2);
    }
    expected_node_count = shard_forest_node_count(segment);
    if (header->base_records != segment->header.base_records ||
        header->shard_count != segment->shard_forest_header.shard_count ||
        header->node_count != expected_node_count ||
        header->total_bytes != byte_size)
    {
        fprintf(stderr, "query plan shape does not match segment\n");
        exit(2);
    }
    if (header->node_bm25_upper_offset != BM25V_QUERY_PLAN_HEADER_BYTES ||
        header->total_bytes != (
            header->node_bm25_upper_offset +
            header->node_count * sizeof(float)
        ))
    {
        fprintf(stderr, "query plan layout is not canonical\n");
        exit(2);
    }
    if (!range_is_valid(
            byte_size,
            header->node_bm25_upper_offset,
            header->node_count * sizeof(float)
        ))
    {
        fprintf(stderr, "query plan contains invalid offsets\n");
        exit(2);
    }
    plan.header = *header;
    plan.node_bm25_upper = (
        const float *) (data + header->node_bm25_upper_offset
    );
    return plan;
}

static score_table_view
parse_score_table(
    const uint8_t *data,
    size_t byte_size,
    const segment_view *segment
)
{
    score_table_view table;
    const bm25v_score_table_header *header = NULL;

    memset(&table, 0, sizeof(table));
    if (byte_size < BM25V_SCORE_TABLE_HEADER_BYTES)
    {
        fprintf(stderr, "score table file is too small\n");
        exit(2);
    }
    header = (const bm25v_score_table_header *) data;
    if (memcmp(header->magic, BM25V_SCORE_TABLE_MAGIC, 8) != 0 ||
        header->version != 1 ||
        header->header_bytes != BM25V_SCORE_TABLE_HEADER_BYTES)
    {
        fprintf(stderr, "unsupported BM25v score table header\n");
        exit(2);
    }
    if (header->base_records != segment->header.base_records ||
        header->total_bytes != byte_size)
    {
        fprintf(stderr, "score table shape does not match segment\n");
        exit(2);
    }
    if (header->row_scores_offset != BM25V_SCORE_TABLE_HEADER_BYTES ||
        header->total_bytes != (
            header->row_scores_offset +
            header->base_records * sizeof(float)
        ))
    {
        fprintf(stderr, "score table layout is not canonical\n");
        exit(2);
    }
    if (!range_is_valid(
            byte_size,
            header->row_scores_offset,
            header->base_records * sizeof(float)
        ))
    {
        fprintf(stderr, "score table contains invalid offsets\n");
        exit(2);
    }
    table.header = *header;
    table.row_scores = (const float *) (data + header->row_scores_offset);
    return table;
}

static uint64_t
segment_codes_end(const bm25v_segment_header *header)
{
    return (
        header->codes_offset +
        (header->base_records * header->code_bytes_per_record)
    );
}

static bool
segment_hivf_range(
    const bm25v_segment_header *header,
    uint64_t *offset_out,
    uint64_t *bytes_out
)
{
    uint64_t block_offset = read_reserved_u64(header->reserved, 0);
    uint64_t block_bytes = read_reserved_u64(header->reserved, 2);
    uint64_t offset = 0;

    if ((header->flags & BM25V_SEGMENT_FLAG_HIVF_METADATA) == 0)
    {
        *offset_out = 0;
        *bytes_out = 0;
        return false;
    }
    offset = block_bytes > 0 ? block_offset + block_bytes : segment_codes_end(
        header
    );
    if (header->total_bytes < offset)
    {
        fprintf(stderr, "hIVF metadata offset is outside segment\n");
        exit(2);
    }
    *offset_out = offset;
    *bytes_out = header->total_bytes - offset;
    return true;
}

static bool
segment_shard_forest_range(
    const bm25v_segment_header *header,
    uint64_t *offset_out,
    uint64_t *bytes_out
)
{
    uint64_t block_offset = read_reserved_u64(header->reserved, 0);
    uint64_t block_bytes = read_reserved_u64(header->reserved, 2);
    uint64_t offset = 0;

    if ((header->flags & BM25V_SEGMENT_FLAG_SHARD_FOREST_METADATA) == 0)
    {
        *offset_out = 0;
        *bytes_out = 0;
        return false;
    }
    offset = block_bytes > 0 ? block_offset + block_bytes : segment_codes_end(
        header
    );
    if (header->total_bytes < offset)
    {
        fprintf(stderr, "shard forest metadata offset is outside segment\n");
        exit(2);
    }
    *offset_out = offset;
    *bytes_out = header->total_bytes - offset;
    return true;
}

static void
parse_hivf_metadata(
    segment_view *view,
    const uint8_t *data,
    size_t file_size
)
{
    uint64_t offset = 0;
    uint64_t bytes = 0;
    const bm25v_hivf_header *header = NULL;
    uint64_t expected_nodes_offset = 0;
    uint64_t expected_child_ids_offset = 0;
    uint64_t expected_leaf_rows_offset = 0;
    uint64_t expected_centroids_offset = 0;
    uint64_t expected_qbox_min_offset = 0;
    uint64_t expected_qbox_max_offset = 0;
    uint64_t expected_qbox_errors_offset = 0;
    uint64_t expected_qbox_bytes = 0;
    uint64_t expected_pivots_offset = 0;
    uint64_t expected_pivot_mins_offset = 0;
    uint64_t expected_pivot_maxes_offset = 0;
    uint64_t expected_pivot_bytes = 0;
    uint64_t expected_pivot_range_bytes = 0;
    uint64_t expected_cover_codebook_offset = 0;
    uint64_t expected_cover_codebook_bytes = 0;
    uint64_t expected_cover_codes_offset = 0;
    uint64_t expected_cover_codes_bytes = 0;
    uint64_t expected_cover_radii_offset = 0;
    uint64_t expected_cover_radii_bytes = 0;
    uint64_t expected_total = 0;
    uint32_t hivf_flags = 0;
    uint32_t pivot_count = 0;
    uint32_t cover_ball_count = 0;
    uint32_t cover_ball_bits = 0;
    uint32_t subspace_cover_ball_count = 0;
    uint32_t subspace_cover_count = 0;
    bool leaf_contiguous = false;
    bool has_quantized_boxes = false;
    bool has_pivot_ranges = false;
    bool has_vector_cover_balls = false;
    bool has_vector_subspace_cover_balls = false;
    uint32_t i;

    if (!segment_hivf_range(&view->header, &offset, &bytes))
    {
        return;
    }
    if (!range_is_valid(file_size, offset, bytes) ||
        bytes < BM25V_HIVF_HEADER_BYTES)
    {
        fprintf(stderr, "hIVF metadata range is invalid\n");
        exit(2);
    }
    header = (const bm25v_hivf_header *) (data + offset);
    if (memcmp(header->magic, BM25V_HIVF_MAGIC, 7) != 0 ||
        header->version != 1 ||
        header->header_bytes != BM25V_HIVF_HEADER_BYTES ||
        header->node_bytes != BM25V_HIVF_NODE_BYTES)
    {
        fprintf(stderr, "unsupported hIVF metadata header\n");
        exit(2);
    }
    if (header->dimensions != view->header.dimensions ||
        header->node_count == 0 ||
        header->root_node_id >= header->node_count ||
        header->total_bytes != bytes)
    {
        fprintf(stderr, "hIVF metadata shape is invalid\n");
        exit(2);
    }
    memcpy(&hivf_flags, header->reserved, sizeof(hivf_flags));
    memcpy(&pivot_count, header->reserved + 4, sizeof(pivot_count));
    memcpy(&cover_ball_count, header->reserved + 8, sizeof(cover_ball_count));
    memcpy(&cover_ball_bits, header->reserved + 12, sizeof(cover_ball_bits));
    memcpy(
        &subspace_cover_ball_count,
        header->reserved + 16,
        sizeof(subspace_cover_ball_count)
    );
    memcpy(
        &subspace_cover_count,
        header->reserved + 20,
        sizeof(subspace_cover_count)
    );
    leaf_contiguous = (
        (hivf_flags & BM25V_HIVF_METADATA_FLAG_LEAF_CONTIGUOUS) != 0
    );
    has_quantized_boxes = (
        (hivf_flags & BM25V_HIVF_METADATA_FLAG_QUANTIZED_BOXES) != 0
    );
    has_pivot_ranges = (
        (hivf_flags & BM25V_HIVF_METADATA_FLAG_PIVOT_RANGES) != 0
    );
    has_vector_cover_balls = (
        (hivf_flags & BM25V_HIVF_METADATA_FLAG_VECTOR_COVER_BALLS) != 0
    );
    has_vector_subspace_cover_balls = (
        (
            hivf_flags &
            BM25V_HIVF_METADATA_FLAG_VECTOR_SUBSPACE_COVER_BALLS
        ) != 0
    );
    if (leaf_contiguous && header->leaf_row_count != 0)
    {
        fprintf(stderr, "leaf-contiguous hIVF must not store leaf rows\n");
        exit(2);
    }
    if ((has_pivot_ranges && pivot_count == 0) ||
        (!has_pivot_ranges && pivot_count != 0))
    {
        fprintf(stderr, "hIVF pivot-range metadata shape is invalid\n");
        exit(2);
    }
    if (
        (has_vector_cover_balls && (
            cover_ball_count == 0 ||
            (cover_ball_bits != 8 && cover_ball_bits != 16) ||
            subspace_cover_ball_count != 0 ||
            subspace_cover_count != 0
        )) ||
        (has_vector_subspace_cover_balls && (
            cover_ball_count != 0 ||
            subspace_cover_ball_count == 0 ||
            subspace_cover_count == 0 ||
            subspace_cover_count > header->dimensions ||
            (cover_ball_bits != 8 && cover_ball_bits != 16)
        )) ||
        (has_vector_cover_balls && has_vector_subspace_cover_balls) ||
        (!has_vector_cover_balls &&
            !has_vector_subspace_cover_balls && (
            cover_ball_count != 0 ||
            cover_ball_bits != 0 ||
            subspace_cover_ball_count != 0 ||
            subspace_cover_count != 0
        ))
    )
    {
        fprintf(stderr, "hIVF vector cover-ball metadata shape is invalid\n");
        exit(2);
    }

    expected_nodes_offset = BM25V_HIVF_HEADER_BYTES;
    expected_child_ids_offset = (
        expected_nodes_offset + header->node_count * BM25V_HIVF_NODE_BYTES
    );
    expected_leaf_rows_offset = (
        expected_child_ids_offset + header->child_count * sizeof(uint32_t)
    );
    expected_centroids_offset = (
        expected_leaf_rows_offset + header->leaf_row_count * sizeof(uint32_t)
    );
    expected_qbox_min_offset = (
        expected_centroids_offset +
        header->node_count * header->dimensions * sizeof(float)
    );
    if (has_quantized_boxes)
    {
        expected_qbox_bytes = (
            header->node_count * header->dimensions * 2ULL +
            header->node_count * sizeof(float)
        );
    }
    expected_qbox_max_offset = (
        expected_qbox_min_offset + header->node_count * header->dimensions
    );
    expected_qbox_errors_offset = (
        expected_qbox_max_offset + header->node_count * header->dimensions
    );
    expected_pivots_offset = expected_qbox_min_offset + expected_qbox_bytes;
    expected_pivot_bytes = pivot_count * header->dimensions * sizeof(float);
    expected_pivot_mins_offset = expected_pivots_offset + expected_pivot_bytes;
    if (has_pivot_ranges)
    {
        expected_pivot_range_bytes = (
            header->node_count * pivot_count * 2ULL * sizeof(float)
        );
    }
    expected_pivot_maxes_offset = (
        expected_pivot_mins_offset +
        header->node_count * pivot_count * sizeof(float)
    );
    expected_cover_codebook_offset = (
        expected_pivot_mins_offset + expected_pivot_range_bytes
    );
    if (has_vector_cover_balls || has_vector_subspace_cover_balls)
    {
        expected_cover_codebook_bytes = header->dimensions * 2ULL *
            sizeof(float);
    }
    if (has_vector_cover_balls)
    {
        expected_cover_codes_bytes = (
            header->node_count *
            (uint64_t) cover_ball_count *
            header->dimensions *
            (cover_ball_bits / 8U)
        );
        expected_cover_radii_bytes = (
            header->node_count *
            (uint64_t) cover_ball_count *
            sizeof(float)
        );
    }
    if (has_vector_subspace_cover_balls)
    {
        expected_cover_codes_bytes = (
            header->node_count *
            (uint64_t) subspace_cover_ball_count *
            header->dimensions *
            (cover_ball_bits / 8U)
        );
        expected_cover_radii_bytes = (
            header->node_count *
            (uint64_t) subspace_cover_count *
            subspace_cover_ball_count *
            sizeof(float)
        );
    }
    expected_cover_codes_offset = (
        expected_cover_codebook_offset + expected_cover_codebook_bytes
    );
    expected_cover_radii_offset = (
        expected_cover_codes_offset + expected_cover_codes_bytes
    );
    expected_total = expected_cover_radii_offset + expected_cover_radii_bytes;
    if (header->nodes_offset != expected_nodes_offset ||
        header->child_ids_offset != expected_child_ids_offset ||
        header->leaf_rows_offset != expected_leaf_rows_offset ||
        header->centroids_offset != expected_centroids_offset ||
        header->total_bytes != expected_total)
    {
        fprintf(stderr, "hIVF metadata layout is not canonical\n");
        exit(2);
    }
    if (!range_is_valid(bytes, header->nodes_offset,
            header->node_count * BM25V_HIVF_NODE_BYTES) ||
        !range_is_valid(bytes, header->child_ids_offset,
            header->child_count * sizeof(uint32_t)) ||
        !range_is_valid(bytes, header->leaf_rows_offset,
            header->leaf_row_count * sizeof(uint32_t)) ||
        !range_is_valid(bytes, header->centroids_offset,
            header->node_count * header->dimensions * sizeof(float)) ||
        !range_is_valid(bytes, expected_qbox_min_offset, expected_qbox_bytes) ||
        !range_is_valid(bytes, expected_pivots_offset, expected_pivot_bytes) ||
        !range_is_valid(bytes, expected_pivot_mins_offset,
            expected_pivot_range_bytes) ||
        !range_is_valid(bytes, expected_cover_codebook_offset,
            expected_cover_codebook_bytes) ||
        !range_is_valid(bytes, expected_cover_codes_offset,
            expected_cover_codes_bytes) ||
        !range_is_valid(bytes, expected_cover_radii_offset,
            expected_cover_radii_bytes))
    {
        fprintf(stderr, "hIVF metadata contains invalid offsets\n");
        exit(2);
    }

    view->has_hivf = true;
    view->hivf_flags = hivf_flags;
    view->hivf_leaf_contiguous = leaf_contiguous;
    view->hivf_has_quantized_boxes = has_quantized_boxes;
    view->hivf_has_pivot_ranges = has_pivot_ranges;
    view->hivf_has_vector_cover_balls = has_vector_cover_balls;
    view->hivf_has_vector_subspace_cover_balls = (
        has_vector_subspace_cover_balls
    );
    view->hivf_pivot_count = pivot_count;
    view->hivf_vector_cover_ball_count = cover_ball_count;
    view->hivf_vector_cover_ball_bits = cover_ball_bits;
    view->hivf_vector_subspace_cover_ball_count = subspace_cover_ball_count;
    view->hivf_vector_subspace_cover_count = subspace_cover_count;
    view->hivf_header = *header;
    view->hivf_nodes = (const bm25v_hivf_node *) (
        data + offset + header->nodes_offset
    );
    view->hivf_child_ids = (const uint32_t *) (
        data + offset + header->child_ids_offset
    );
    view->hivf_leaf_rows = (const uint32_t *) (
        data + offset + header->leaf_rows_offset
    );
    view->hivf_centroids = (const float *) (
        data + offset + header->centroids_offset
    );
    if (has_quantized_boxes)
    {
        view->hivf_qbox_min_codes = data + offset + expected_qbox_min_offset;
        view->hivf_qbox_max_codes = data + offset + expected_qbox_max_offset;
        view->hivf_qbox_max_errors = (const float *) (
            data + offset + expected_qbox_errors_offset
        );
    }
    if (has_pivot_ranges)
    {
        view->hivf_pivots = (const float *) (
            data + offset + expected_pivots_offset
        );
        view->hivf_pivot_min_distances = (const float *) (
            data + offset + expected_pivot_mins_offset
        );
        view->hivf_pivot_max_distances = (const float *) (
            data + offset + expected_pivot_maxes_offset
        );
    }
    if (has_vector_cover_balls || has_vector_subspace_cover_balls)
    {
        view->hivf_cover_mins = (const float *) (
            data + offset + expected_cover_codebook_offset
        );
        view->hivf_cover_steps = (const float *) (
            data + offset + expected_cover_codebook_offset +
            (header->dimensions * sizeof(float))
        );
        view->hivf_cover_codes = (
            data + offset + expected_cover_codes_offset
        );
        view->hivf_cover_radii = (const float *) (
            data + offset + expected_cover_radii_offset
        );
    }

    for (i = 0; i < header->node_count; i++)
    {
        const bm25v_hivf_node *node = view->hivf_nodes + i;
        uint32_t j;

        if (node->node_id != i ||
            node->child_offset + node->child_count > header->child_count)
        {
            fprintf(stderr, "hIVF node table is invalid\n");
            exit(2);
        }
        if (leaf_contiguous)
        {
            if (node->leaf_row_offset + node->leaf_row_count >
                view->header.base_records)
            {
                fprintf(stderr, "hIVF node leaf range is invalid\n");
                exit(2);
            }
        }
        else if (node->leaf_row_offset + node->leaf_row_count >
            header->leaf_row_count)
        {
            fprintf(stderr, "hIVF node leaf row table range is invalid\n");
            exit(2);
        }
        for (j = 0; j < node->child_count; j++)
        {
            uint32_t child_id = view->hivf_child_ids[node->child_offset + j];

            if (child_id >= header->node_count)
            {
                fprintf(stderr, "hIVF child id is invalid\n");
                exit(2);
            }
        }
        if (leaf_contiguous)
        {
            continue;
        }
        for (j = 0; j < node->leaf_row_count; j++)
        {
            uint32_t row = view->hivf_leaf_rows[node->leaf_row_offset + j];

            if ((uint64_t) row >= view->header.base_records)
            {
                fprintf(stderr, "hIVF leaf row is invalid\n");
                exit(2);
            }
        }
    }
}

static void
parse_shard_forest_metadata(
    segment_view *view,
    const uint8_t *data,
    size_t file_size
)
{
    uint64_t offset = 0;
    uint64_t bytes = 0;
    const bm25v_shard_forest_header *header = NULL;
    uint64_t expected_records_offset = BM25V_SHARD_FOREST_HEADER_BYTES;
    uint64_t expected_labels_offset = 0;
    uint64_t expected_layout_metadata_offset = 0;
    uint64_t expected_hivf_blobs_offset = 0;
    uint64_t layout_metadata_offset = 0;
    uint64_t layout_metadata_bytes = 0;
    uint64_t expected_row_start = 0;
    uint32_t i;

    if (!segment_shard_forest_range(&view->header, &offset, &bytes))
    {
        return;
    }
    if (!range_is_valid(file_size, offset, bytes) ||
        bytes < BM25V_SHARD_FOREST_HEADER_BYTES)
    {
        fprintf(stderr, "shard forest metadata range is invalid\n");
        exit(2);
    }
    header = (const bm25v_shard_forest_header *) (data + offset);
    if (memcmp(header->magic, BM25V_SHARD_FOREST_MAGIC, 7) != 0 ||
        header->version != 1 ||
        header->header_bytes != BM25V_SHARD_FOREST_HEADER_BYTES ||
        header->shard_record_bytes != BM25V_SHARD_FOREST_RECORD_BYTES)
    {
        fprintf(stderr, "unsupported shard forest metadata header\n");
        exit(2);
    }
    if (header->shard_count == 0 ||
        header->base_records != view->header.base_records ||
        header->total_bytes != bytes)
    {
        fprintf(stderr, "shard forest metadata shape is invalid\n");
        exit(2);
    }

    expected_labels_offset = (
        expected_records_offset +
        header->shard_count * BM25V_SHARD_FOREST_RECORD_BYTES
    );
    expected_layout_metadata_offset = expected_labels_offset +
        header->labels_bytes;
    layout_metadata_offset = read_reserved_u64(header->reserved, 0);
    layout_metadata_bytes = read_reserved_u64(header->reserved, 1);
    expected_hivf_blobs_offset = expected_layout_metadata_offset +
        layout_metadata_bytes;
    if (header->shard_records_offset != expected_records_offset ||
        header->labels_offset != expected_labels_offset ||
        header->hivf_blobs_offset != expected_hivf_blobs_offset)
    {
        fprintf(stderr, "shard forest metadata layout is not canonical\n");
        exit(2);
    }
    if (layout_metadata_bytes > 0)
    {
        if (layout_metadata_offset != expected_layout_metadata_offset)
        {
            fprintf(
                stderr,
                "shard forest layout metadata offset is not canonical\n"
            );
            exit(2);
        }
    }
    else if (layout_metadata_offset != 0)
    {
        fprintf(stderr, "empty shard forest layout metadata has an offset\n");
        exit(2);
    }
    if (!range_is_valid(bytes, header->shard_records_offset,
            header->shard_count * BM25V_SHARD_FOREST_RECORD_BYTES) ||
        !range_is_valid(bytes, header->labels_offset, header->labels_bytes) ||
        !range_is_valid(bytes, layout_metadata_offset,
            layout_metadata_bytes) ||
        !range_is_valid(bytes, header->hivf_blobs_offset,
            header->total_bytes - header->hivf_blobs_offset))
    {
        fprintf(stderr, "shard forest metadata contains invalid offsets\n");
        exit(2);
    }

    view->has_shard_forest = true;
    view->shard_forest_header = *header;
    view->shard_forest_offset = offset;
    view->shard_forest_bytes = bytes;
    view->shard_forest_layout_metadata_offset = layout_metadata_offset;
    view->shard_forest_layout_metadata_bytes = layout_metadata_bytes;
    view->shard_forest_records = (const bm25v_shard_forest_record *) (
        data + offset + header->shard_records_offset
    );

    for (i = 0; i < header->shard_count; i++)
    {
        const bm25v_shard_forest_record *record = (
            view->shard_forest_records + i
        );
        const bm25v_hivf_header *hivf_header = NULL;

        if (record->row_start != expected_row_start ||
            record->row_count == 0)
        {
            fprintf(stderr, "shard forest row coverage is invalid\n");
            exit(2);
        }
        expected_row_start += record->row_count;
        if (expected_row_start > view->header.base_records)
        {
            fprintf(stderr, "shard forest row range exceeds segment records\n");
            exit(2);
        }
        if (!range_is_valid(header->labels_bytes, record->label_offset,
                record->label_bytes) ||
            !range_is_valid(bytes, record->hivf_offset, record->hivf_bytes) ||
            record->hivf_offset < header->hivf_blobs_offset ||
            record->hivf_bytes < BM25V_HIVF_HEADER_BYTES)
        {
            fprintf(stderr, "shard forest record range is invalid\n");
            exit(2);
        }
        hivf_header = (const bm25v_hivf_header *) (
            data + offset + record->hivf_offset
        );
        if (memcmp(hivf_header->magic, BM25V_HIVF_MAGIC, 7) != 0 ||
            hivf_header->version != 1 ||
            hivf_header->header_bytes != BM25V_HIVF_HEADER_BYTES ||
            hivf_header->node_bytes != BM25V_HIVF_NODE_BYTES ||
            hivf_header->node_count != record->node_count)
        {
            fprintf(stderr, "shard forest hIVF header is invalid\n");
            exit(2);
        }
        {
            uint32_t hivf_flags = 0;
            uint32_t node_index;
            const bm25v_hivf_node *nodes = NULL;
            uint64_t row_end = record->row_start + record->row_count;

            memcpy(&hivf_flags, hivf_header->reserved, sizeof(hivf_flags));
            if ((hivf_flags & BM25V_HIVF_METADATA_FLAG_LEAF_CONTIGUOUS) == 0)
            {
                fprintf(
                    stderr,
                    "shard forest hIVF must use contiguous leaves\n"
                );
                exit(2);
            }
            if (!range_is_valid(record->hivf_bytes, hivf_header->nodes_offset,
                    hivf_header->node_count * BM25V_HIVF_NODE_BYTES))
            {
                fprintf(stderr, "shard forest hIVF node range is invalid\n");
                exit(2);
            }
            nodes = (const bm25v_hivf_node *) (
                data + offset + record->hivf_offset + hivf_header->nodes_offset
            );
            for (node_index = 0; node_index < hivf_header->node_count;
                node_index++)
            {
                const bm25v_hivf_node *node = nodes + node_index;
                uint64_t node_row_end = (
                    node->leaf_row_offset + node->leaf_row_count
                );

                if ((node->flags & BM25V_HIVF_NODE_FLAG_LEAF) == 0)
                {
                    continue;
                }
                if (node->leaf_row_offset < record->row_start ||
                    node_row_end > row_end)
                {
                    fprintf(
                        stderr,
                        "shard forest hIVF leaf range escapes shard\n"
                    );
                    exit(2);
                }
            }
        }
    }
    if (expected_row_start != view->header.base_records)
    {
        fprintf(stderr, "shard forest does not cover all segment records\n");
        exit(2);
    }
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
    view.hivf_cover_max_depth = (uint32_t) -1;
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
    if ((header->flags & BM25V_SEGMENT_FLAG_HIVF_METADATA) != 0 &&
        (header->flags & BM25V_SEGMENT_FLAG_SHARD_FOREST_METADATA) != 0)
    {
        fprintf(stderr, "segment cannot contain both hIVF and shard forest\n");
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
    view.data = data;
    view.file_size = file_size;
    view.mins = (const float *) (data + header->mins_offset);
    view.steps = (const float *) (data + header->steps_offset);
    view.errors = (const float *) (data + header->errors_offset);
    view.doc_ids = (const uint64_t *) (data + header->doc_ids_offset);
    view.codes = data + header->codes_offset;
    parse_hivf_metadata(&view, data, file_size);
    parse_shard_forest_metadata(&view, data, file_size);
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

static void
scan_workspace_init(
    scan_workspace *workspace,
    const segment_view *segment,
    size_t k
)
{
    uint64_t forest_nodes = shard_forest_node_count(segment);
    uint64_t single_nodes = (
        segment->has_hivf ? segment->hivf_header.node_count : 1
    );
    uint64_t node_capacity = (
        forest_nodes > single_nodes ? forest_nodes : single_nodes
    );

    memset(workspace, 0, sizeof(*workspace));
    workspace->frontier_capacity = (size_t) node_capacity;
    workspace->row_capacity = (
        segment->has_hivf && segment->hivf_leaf_contiguous ?
        1 : (size_t) segment->header.base_records
    );
    workspace->range_capacity = (size_t) node_capacity;
    workspace->lower_capacity = (size_t) segment->header.base_records;
    workspace->pivot_capacity = (
        segment->has_hivf ? segment->hivf_pivot_count : 0
    );
    workspace->topk_capacity = k;
    workspace->shard_frontier_capacity = (size_t) node_capacity;
    workspace->score_topk_capacity = k;
    workspace->frontier = checked_malloc(
        workspace->frontier_capacity * sizeof(*workspace->frontier)
    );
    workspace->rows = checked_malloc(
        workspace->row_capacity * sizeof(*workspace->rows)
    );
    workspace->ranges = checked_malloc(
        workspace->range_capacity * sizeof(*workspace->ranges)
    );
    workspace->lowers = checked_malloc(
        workspace->lower_capacity * sizeof(*workspace->lowers)
    );
    workspace->pivot_distances = checked_malloc(
        workspace->pivot_capacity * sizeof(*workspace->pivot_distances)
    );
    workspace->topk = checked_malloc(
        workspace->topk_capacity * sizeof(*workspace->topk)
    );
    workspace->shard_frontier = checked_malloc(
        workspace->shard_frontier_capacity * sizeof(*workspace->shard_frontier)
    );
    workspace->score_topk = checked_malloc(
        workspace->score_topk_capacity * sizeof(*workspace->score_topk)
    );
}

static void
scan_workspace_free(scan_workspace *workspace)
{
    free(workspace->frontier);
    free(workspace->rows);
    free(workspace->ranges);
    free(workspace->lowers);
    free(workspace->pivot_distances);
    free(workspace->topk);
    free(workspace->shard_frontier);
    free(workspace->score_topk);
    memset(workspace, 0, sizeof(*workspace));
}

static float
hivf_node_lower_bound(
    const segment_view *segment,
    const bm25v_hivf_node *node,
    const float *query,
    const float *pivot_distances
)
{
    const float *centroid = (
        segment->hivf_centroids +
        ((size_t) node->node_id * segment->header.dimensions)
    );
    size_t i;
    float sum = 0.0f;
    float distance;
    float lower_bound;

    for (i = 0; i < segment->header.dimensions; i++)
    {
        float diff = centroid[i] - query[i];

        sum += diff * diff;
    }
    distance = sqrtf(sum) - node->radius;
    lower_bound = distance > 0.0f ? distance : 0.0f;
    if (segment->hivf_has_quantized_boxes)
    {
        const uint8_t *min_codes = (
            segment->hivf_qbox_min_codes +
            ((size_t) node->node_id * segment->header.dimensions)
        );
        const uint8_t *max_codes = (
            segment->hivf_qbox_max_codes +
            ((size_t) node->node_id * segment->header.dimensions)
        );
        float box_sum = 0.0f;
        float box_distance;

        for (i = 0; i < segment->header.dimensions; i++)
        {
            float lower = segment->mins[i] + ((float) min_codes[i] *
                segment->steps[i]);
            float upper = segment->mins[i] + ((float) max_codes[i] *
                segment->steps[i]);
            float diff = 0.0f;

            if (query[i] < lower)
            {
                diff = lower - query[i];
            }
            else if (query[i] > upper)
            {
                diff = query[i] - upper;
            }
            box_sum += diff * diff;
        }
        box_distance = (
            sqrtf(box_sum) - segment->hivf_qbox_max_errors[node->node_id]
        );
        if (box_distance > lower_bound)
        {
            lower_bound = box_distance;
        }
    }
    if (segment->hivf_has_pivot_ranges && pivot_distances != NULL)
    {
        const float *min_distances = (
            segment->hivf_pivot_min_distances +
            ((size_t) node->node_id * segment->hivf_pivot_count)
        );
        const float *max_distances = (
            segment->hivf_pivot_max_distances +
            ((size_t) node->node_id * segment->hivf_pivot_count)
        );
        uint32_t pivot;

        for (pivot = 0; pivot < segment->hivf_pivot_count; pivot++)
        {
            float query_distance = pivot_distances[pivot];
            float candidate = 0.0f;

            if (query_distance < min_distances[pivot])
            {
                candidate = min_distances[pivot] - query_distance;
            }
            else if (query_distance > max_distances[pivot])
            {
                candidate = query_distance - max_distances[pivot];
            }
            if (candidate > lower_bound)
            {
                lower_bound = candidate;
            }
        }
    }
    if (
        segment->hivf_has_vector_cover_balls &&
        node->depth <= segment->hivf_cover_max_depth
    )
    {
        size_t ball_count = segment->hivf_vector_cover_ball_count;
        size_t code_width = segment->hivf_vector_cover_ball_bits / 8U;
        size_t node_offset = (
            (size_t) node->node_id *
            ball_count *
            segment->header.dimensions
        );
        size_t radius_offset = (size_t) node->node_id * ball_count;
        float best = INFINITY;
        size_t ball;

        for (ball = 0; ball < ball_count; ball++)
        {
            const uint8_t *codes = (
                segment->hivf_cover_codes +
                ((node_offset + ball * segment->header.dimensions) *
                    code_width)
            );
            float radius = segment->hivf_cover_radii[radius_offset + ball];
            float cover_sum = 0.0f;
            float cover_lower;

            if (!isfinite(radius) || radius < 0.0f)
            {
                fprintf(stderr, "hIVF cover-ball radius is invalid\n");
                exit(2);
            }
            for (i = 0; i < segment->header.dimensions; i++)
            {
                uint32_t code;
                float center;
                float diff;

                if (code_width == 1)
                {
                    code = codes[i];
                }
                else
                {
                    const uint8_t *raw = codes + i * 2U;

                    code = (uint32_t) raw[0] | ((uint32_t) raw[1] << 8);
                }
                center = (
                    segment->hivf_cover_mins[i] +
                    ((float) code * segment->hivf_cover_steps[i])
                );
                diff = center - query[i];
                cover_sum += diff * diff;
            }
            cover_lower = sqrtf(cover_sum) - radius;
            if (cover_lower < 0.0f)
            {
                cover_lower = 0.0f;
            }
            if (cover_lower < best)
            {
                best = cover_lower;
            }
            if (best <= lower_bound)
            {
                break;
            }
        }
        if (best > lower_bound)
        {
            lower_bound = best;
        }
    }
    if (
        segment->hivf_has_vector_subspace_cover_balls &&
        node->depth <= segment->hivf_cover_max_depth
    )
    {
        size_t ball_count = segment->hivf_vector_subspace_cover_ball_count;
        size_t subspace_count = segment->hivf_vector_subspace_cover_count;
        size_t code_width = segment->hivf_vector_cover_ball_bits / 8U;
        size_t dimensions = segment->header.dimensions;
        size_t base_width = dimensions / subspace_count;
        size_t extra_width = dimensions % subspace_count;
        size_t node_offset = (
            (size_t) node->node_id * ball_count * dimensions
        );
        size_t radius_offset = (
            (size_t) node->node_id * subspace_count * ball_count
        );
        float subspace_sum = 0.0f;
        size_t subspace;
        size_t start = 0;

        for (subspace = 0; subspace < subspace_count; subspace++)
        {
            size_t width = base_width + (subspace < extra_width ? 1U : 0U);
            float best = INFINITY;
            size_t ball;

            for (ball = 0; ball < ball_count; ball++)
            {
                const uint8_t *codes = (
                    segment->hivf_cover_codes +
                    ((node_offset + ball_count * start + ball * width) *
                        code_width)
                );
                float radius = segment->hivf_cover_radii[
                    radius_offset + subspace * ball_count + ball
                ];
                float cover_sum = 0.0f;
                float cover_lower;
                size_t dim;

                if (!isfinite(radius) || radius < 0.0f)
                {
                    fprintf(stderr, "hIVF cover-ball radius is invalid\n");
                    exit(2);
                }
                for (dim = 0; dim < width; dim++)
                {
                    size_t full_dim = start + dim;
                    uint32_t code;
                    float center;
                    float diff;

                    if (code_width == 1)
                    {
                        code = codes[dim];
                    }
                    else
                    {
                        const uint8_t *raw = codes + dim * 2U;

                        code = (
                            (uint32_t) raw[0] |
                            ((uint32_t) raw[1] << 8)
                        );
                    }
                    center = (
                        segment->hivf_cover_mins[full_dim] +
                        ((float) code * segment->hivf_cover_steps[full_dim])
                    );
                    diff = center - query[full_dim];
                    cover_sum += diff * diff;
                }
                cover_lower = sqrtf(cover_sum) - radius;
                if (cover_lower < 0.0f)
                {
                    cover_lower = 0.0f;
                }
                if (cover_lower < best)
                {
                    best = cover_lower;
                }
                if (best <= 0.0f)
                {
                    break;
                }
            }
            subspace_sum += best * best;
            start += width;
        }
        distance = sqrtf(subspace_sum);
        if (distance > lower_bound)
        {
            lower_bound = distance;
        }
    }
    return lower_bound > 0.0f ? lower_bound : 0.0f;
}

static void
compute_hivf_pivot_distances(
    const segment_view *segment,
    const float *query,
    float *pivot_distances
)
{
    uint32_t pivot;

    if (!segment->hivf_has_pivot_ranges || pivot_distances == NULL)
    {
        return;
    }
    for (pivot = 0; pivot < segment->hivf_pivot_count; pivot++)
    {
        const float *pivot_values = (
            segment->hivf_pivots +
            ((size_t) pivot * segment->header.dimensions)
        );
        float sum = 0.0f;
        size_t dim;

        for (dim = 0; dim < segment->header.dimensions; dim++)
        {
            float diff = pivot_values[dim] - query[dim];

            sum += diff * diff;
        }
        pivot_distances[pivot] = sqrtf(sum);
    }
}

static void
frontier_swap(node_frontier_item *left, node_frontier_item *right)
{
    node_frontier_item temp = *left;

    *left = *right;
    *right = temp;
}

static void
frontier_push(
    node_frontier_item *items,
    size_t *count,
    size_t capacity,
    node_frontier_item item
)
{
    size_t index;

    if (*count >= capacity)
    {
        fprintf(stderr, "hIVF frontier overflow\n");
        exit(2);
    }
    index = *count;
    items[index] = item;
    *count += 1;
    while (index > 0)
    {
        size_t parent = (index - 1) / 2;

        if (items[parent].lower <= items[index].lower)
        {
            break;
        }
        frontier_swap(items + parent, items + index);
        index = parent;
    }
}

static node_frontier_item
frontier_pop(node_frontier_item *items, size_t *count)
{
    node_frontier_item result = items[0];
    size_t index = 0;

    *count -= 1;
    if (*count == 0)
    {
        return result;
    }
    items[0] = items[*count];
    for (;;)
    {
        size_t left = (index * 2) + 1;
        size_t right = left + 1;
        size_t smallest = index;

        if (left < *count && items[left].lower < items[smallest].lower)
        {
            smallest = left;
        }
        if (right < *count && items[right].lower < items[smallest].lower)
        {
            smallest = right;
        }
        if (smallest == index)
        {
            break;
        }
        frontier_swap(items + index, items + smallest);
        index = smallest;
    }
    return result;
}

static bool
shard_frontier_less(
    const shard_frontier_item *left,
    const shard_frontier_item *right
)
{
    if (left->upper != right->upper)
    {
        return left->upper < right->upper;
    }
    return left->serial > right->serial;
}

static void
shard_frontier_swap(shard_frontier_item *left, shard_frontier_item *right)
{
    shard_frontier_item temp = *left;

    *left = *right;
    *right = temp;
}

static void
shard_frontier_push(
    shard_frontier_item *items,
    size_t *count,
    size_t capacity,
    shard_frontier_item item
)
{
    size_t index;

    if (*count >= capacity)
    {
        fprintf(stderr, "shard forest frontier overflow\n");
        exit(2);
    }
    index = *count;
    items[index] = item;
    *count += 1;
    while (index > 0)
    {
        size_t parent = (index - 1) / 2;

        if (!shard_frontier_less(items + parent, items + index))
        {
            break;
        }
        shard_frontier_swap(items + parent, items + index);
        index = parent;
    }
}

static shard_frontier_item
shard_frontier_pop(shard_frontier_item *items, size_t *count)
{
    shard_frontier_item result = items[0];
    size_t index = 0;

    *count -= 1;
    if (*count == 0)
    {
        return result;
    }
    items[0] = items[*count];
    for (;;)
    {
        size_t left = (index * 2) + 1;
        size_t right = left + 1;
        size_t largest = index;

        if (left < *count &&
            shard_frontier_less(items + largest, items + left))
        {
            largest = left;
        }
        if (right < *count &&
            shard_frontier_less(items + largest, items + right))
        {
            largest = right;
        }
        if (largest == index)
        {
            break;
        }
        shard_frontier_swap(items + index, items + largest);
        index = largest;
    }
    return result;
}

static bool
score_heap_better(const score_heap_item *left, const score_heap_item *right)
{
    if (left->score != right->score)
    {
        return left->score > right->score;
    }
    return left->doc_id < right->doc_id;
}

static float
score_topk_threshold(const score_heap_item *items, size_t count)
{
    size_t index;
    size_t worst = 0;

    if (count == 0)
    {
        return -INFINITY;
    }
    for (index = 1; index < count; index++)
    {
        if (score_heap_better(items + worst, items + index))
        {
            worst = index;
        }
    }
    return items[worst].score;
}

static void
score_topk_push(
    score_heap_item *items,
    size_t *count,
    size_t k,
    score_heap_item item
)
{
    size_t index;
    size_t worst = 0;

    if (*count < k)
    {
        items[*count] = item;
        *count += 1;
        return;
    }
    for (index = 1; index < k; index++)
    {
        if (score_heap_better(items + worst, items + index))
        {
            worst = index;
        }
    }
    if (score_heap_better(&item, items + worst))
    {
        items[worst] = item;
    }
}

static void
score_topk_sort(score_heap_item *items, size_t count)
{
    size_t i;

    for (i = 0; i < count; i++)
    {
        size_t best = i;
        size_t j;

        for (j = i + 1; j < count; j++)
        {
            if (score_heap_better(items + j, items + best))
            {
                best = j;
            }
        }
        if (best != i)
        {
            score_heap_item temp = items[i];

            items[i] = items[best];
            items[best] = temp;
        }
    }
}

static float
fixed_vector_norm_l2(float distance)
{
    if (!isfinite(distance))
    {
        return 0.0f;
    }
    if (distance < 0.0f)
    {
        distance = 0.0f;
    }
    return 1.0f / (1.0f + distance);
}

static const bm25v_hivf_header *
shard_hivf_header(
    const segment_view *segment,
    const bm25v_shard_forest_record *record
)
{
    return (const bm25v_hivf_header *) (
        segment->data + segment->shard_forest_offset + record->hivf_offset
    );
}

static const bm25v_hivf_node *
shard_hivf_nodes(
    const segment_view *segment,
    const bm25v_shard_forest_record *record,
    const bm25v_hivf_header *header
)
{
    return (const bm25v_hivf_node *) (
        segment->data +
        segment->shard_forest_offset +
        record->hivf_offset +
        header->nodes_offset
    );
}

static const uint32_t *
shard_hivf_child_ids(
    const segment_view *segment,
    const bm25v_shard_forest_record *record,
    const bm25v_hivf_header *header
)
{
    return (const uint32_t *) (
        segment->data +
        segment->shard_forest_offset +
        record->hivf_offset +
        header->child_ids_offset
    );
}

static const float *
shard_hivf_centroids(
    const segment_view *segment,
    const bm25v_shard_forest_record *record,
    const bm25v_hivf_header *header
)
{
    return (const float *) (
        segment->data +
        segment->shard_forest_offset +
        record->hivf_offset +
        header->centroids_offset
    );
}

static float
shard_hivf_node_lower_bound(
    const segment_view *segment,
    const bm25v_shard_forest_record *record,
    const bm25v_hivf_header *header,
    const bm25v_hivf_node *node,
    const float *query
)
{
    const float *centroids = shard_hivf_centroids(segment, record, header);
    const float *centroid = (
        centroids + ((size_t) node->node_id * segment->header.dimensions)
    );
    float sum = 0.0f;
    float distance;
    size_t dim;

    for (dim = 0; dim < segment->header.dimensions; dim++)
    {
        float diff = centroid[dim] - query[dim];

        sum += diff * diff;
    }
    distance = sqrtf(sum) - node->radius;
    return distance > 0.0f ? distance : 0.0f;
}

static float
shard_hivf_node_fused_upper(
    const segment_view *segment,
    const query_plan_view *plan,
    const bm25v_shard_forest_record *record,
    const bm25v_hivf_header *header,
    const bm25v_hivf_node *node,
    uint64_t node_upper_offset,
    const float *query
)
{
    float lower = shard_hivf_node_lower_bound(
        segment,
        record,
        header,
        node,
        query
    );
    float vector_upper = (
        plan->header.vector_weight * fixed_vector_norm_l2(lower)
    );
    return plan->node_bm25_upper[node_upper_offset + node->node_id] +
        vector_upper;
}

static bool
score_table_lookup(
    const score_table_view *score_table,
    uint32_t row,
    float *score_out
)
{
    if ((uint64_t) row >= score_table->header.base_records)
    {
        return false;
    }
    *score_out = score_table->row_scores[row];
    return true;
}

static bool
build_hivf_candidate_source(
    const segment_view *segment,
    const float *query,
    size_t k,
    distance_fn distance,
    scan_workspace *workspace,
    hivf_candidate_source *source_out,
    float *gate_out
)
{
    node_frontier_item *frontier = workspace->frontier;
    uint32_t *rows = workspace->rows;
    row_range *ranges = workspace->ranges;
    float *lowers = workspace->lowers;
    float *topk = workspace->topk;
    float *pivot_distances = workspace->pivot_distances;
    size_t frontier_count = 0;
    size_t row_count = 0;
    size_t range_count = 0;
    size_t topk_count = 0;
    size_t dim = segment->header.dimensions;
    size_t stride = segment->header.code_bytes_per_record;

    compute_hivf_pivot_distances(segment, query, pivot_distances);

    frontier_push(
        frontier,
        &frontier_count,
        workspace->frontier_capacity,
        (node_frontier_item) {
            .lower = hivf_node_lower_bound(
                segment,
                segment->hivf_nodes + segment->hivf_header.root_node_id,
                query,
                pivot_distances
            ),
            .node_id = segment->hivf_header.root_node_id,
        }
    );

    while (frontier_count > 0)
    {
        node_frontier_item item = frontier_pop(frontier, &frontier_count);
        const bm25v_hivf_node *node = segment->hivf_nodes + item.node_id;
        uint32_t i;

        if (topk_count >= k && item.lower > topk_upper_gate(topk, topk_count))
        {
            break;
        }
        if (node->child_count > 0)
        {
            for (i = 0; i < node->child_count; i++)
            {
                uint32_t child_id = (
                    segment->hivf_child_ids[node->child_offset + i]
                );
                const bm25v_hivf_node *child = (
                    segment->hivf_nodes + child_id
                );

                frontier_push(
                    frontier,
                    &frontier_count,
                    workspace->frontier_capacity,
                    (node_frontier_item) {
                        .lower = hivf_node_lower_bound(
                            segment,
                            child,
                            query,
                            pivot_distances
                        ),
                        .node_id = child_id,
                    }
                );
            }
            continue;
        }

        for (i = 0; i < node->leaf_row_count; i++)
        {
            uint32_t row = (
                segment->hivf_leaf_contiguous ?
                node->leaf_row_offset + i :
                segment->hivf_leaf_rows[node->leaf_row_offset + i]
            );
            const uint8_t *code = segment->codes + ((size_t) row * stride);
            float approx = distance(
                code,
                segment->mins,
                segment->steps,
                query,
                dim
            );
            float upper = approx + segment->errors[row];
            float lower = approx - segment->errors[row];

            if (lower < 0.0f)
            {
                lower = 0.0f;
            }
            if (row_count >= workspace->lower_capacity)
            {
                fprintf(stderr, "hIVF lower-bound buffer overflow\n");
                exit(2);
            }
            if (!segment->hivf_leaf_contiguous)
            {
                if (row_count >= workspace->row_capacity)
                {
                    fprintf(stderr, "hIVF row subset overflow\n");
                    exit(2);
                }
                rows[row_count] = row;
            }
            if (segment->hivf_leaf_contiguous && i == 0)
            {
                if (range_count >= workspace->range_capacity)
                {
                    fprintf(stderr, "hIVF range subset overflow\n");
                    exit(2);
                }
                ranges[range_count] = (row_range) {
                    .start = node->leaf_row_offset,
                    .count = node->leaf_row_count,
                    .lower_offset = row_count,
                };
                range_count += 1;
            }
            lowers[row_count] = lower;
            row_count += 1;
            topk_upper_push(topk, &topk_count, k, upper);
        }
    }

    if (row_count == 0)
    {
        fprintf(stderr, "hIVF traversal produced no rows\n");
        exit(2);
    }
    *source_out = (hivf_candidate_source) {
        .rows = rows,
        .ranges = ranges,
        .lowers = lowers,
        .count = row_count,
        .range_count = range_count,
        .range_mode = segment->hivf_leaf_contiguous,
    };
    *gate_out = topk_upper_gate(topk, topk_count);
    return true;
}

static size_t
scan_upper_gate_once(
    const segment_view *segment,
    const float *query,
    const uint32_t *subset,
    size_t scan_records,
    size_t k,
    distance_fn distance,
    scan_workspace *workspace,
    bool has_preset_gate,
    float preset_gate,
    float *gate_out,
    double *checksum_out,
    uint64_t *upper_ns_out,
    uint64_t *lower_ns_out,
    candidate_stats *stats_out
)
{
    float *topk = workspace->topk;
    size_t topk_count = 0;
    size_t doc;
    size_t candidates = 0;
    size_t dim = segment->header.dimensions;
    size_t stride = segment->header.code_bytes_per_record;
    float gate;
    double checksum = 0.0;
    uint64_t started_ns = 0;
    uint64_t finished_ns = 0;

    *upper_ns_out = 0;
    *lower_ns_out = 0;
    candidate_stats_reset(stats_out);
    if (has_preset_gate)
    {
        gate = preset_gate;
    }
    else
    {
        if (!mono_now_ns(&started_ns))
        {
            return 0;
        }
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
        if (!mono_now_ns(&finished_ns) || finished_ns < started_ns)
        {
            return 0;
        }
        *upper_ns_out = finished_ns - started_ns;
        gate = topk_upper_gate(topk, topk_count);
    }

    if (!mono_now_ns(&started_ns))
    {
        return 0;
    }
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
            uint64_t doc_id = segment->doc_ids[row];

            candidates += 1;
            checksum += (
                (double) lower +
                ((double) doc_id * 0.0000001)
            );
            candidate_stats_add(stats_out, (uint32_t) row, doc_id);
        }
    }
    if (!mono_now_ns(&finished_ns) || finished_ns < started_ns)
    {
        return 0;
    }
    *lower_ns_out = finished_ns - started_ns;

    *gate_out = gate;
    *checksum_out = checksum;
    return candidates;
}

static size_t
scan_hivf_lower_gate_once(
    const segment_view *segment,
    const hivf_candidate_source *source,
    float gate,
    double *checksum_out,
    uint64_t *lower_ns_out,
    candidate_stats *stats_out
)
{
    size_t candidates = 0;
    double checksum = 0.0;
    uint64_t started_ns = 0;
    uint64_t finished_ns = 0;
    size_t index = 0;

    *lower_ns_out = 0;
    candidate_stats_reset(stats_out);
    if (!mono_now_ns(&started_ns))
    {
        return 0;
    }
    if (source->range_mode)
    {
        size_t range_index;

        for (range_index = 0; range_index < source->range_count; range_index++)
        {
            const row_range *range = source->ranges + range_index;
            uint32_t offset;

            for (offset = 0; offset < range->count; offset++)
            {
                size_t lower_index = range->lower_offset + offset;
                uint32_t row = range->start + offset;
                float lower = source->lowers[lower_index];

                if (lower <= gate)
                {
                    uint64_t doc_id = segment->doc_ids[row];

                    candidates += 1;
                    checksum += (
                        (double) lower + ((double) doc_id * 0.0000001)
                    );
                    candidate_stats_add(stats_out, row, doc_id);
                }
            }
        }
    }
    else
    {
        for (index = 0; index < source->count; index++)
        {
            uint32_t row = source->rows[index];
            float lower = source->lowers[index];

            if (lower <= gate)
            {
                uint64_t doc_id = segment->doc_ids[row];

                candidates += 1;
                checksum += (
                    (double) lower + ((double) doc_id * 0.0000001)
                );
                candidate_stats_add(stats_out, row, doc_id);
            }
        }
    }
    if (!mono_now_ns(&finished_ns) || finished_ns < started_ns)
    {
        return 0;
    }
    *lower_ns_out = finished_ns - started_ns;
    *checksum_out = checksum;
    return candidates;
}

static bool
run_shard_forest_query_once(
    const segment_view *segment,
    const query_plan_view *plan,
    const score_table_view *score_table,
    const float *query,
    size_t k,
    scan_workspace *workspace,
    size_t *scored_out,
    size_t *score_lookups_out,
    size_t *nodes_popped_out,
    size_t *leaves_opened_out,
    float *frontier_upper_out,
    float *topk_threshold_out,
    double *checksum_out,
    candidate_stats *stats_out,
    size_t *topk_count_out
)
{
    shard_frontier_item *frontier = workspace->shard_frontier;
    score_heap_item *topk = workspace->score_topk;
    size_t frontier_count = 0;
    size_t topk_count = 0;
    size_t scored = 0;
    size_t score_lookups = 0;
    size_t nodes_popped = 0;
    size_t leaves_opened = 0;
    double checksum = 0.0;
    uint64_t node_upper_offset = 0;
    uint64_t serial = 0;
    uint32_t shard;

    candidate_stats_reset(stats_out);
    for (shard = 0; shard < segment->shard_forest_header.shard_count; shard++)
    {
        const bm25v_shard_forest_record *record = (
            segment->shard_forest_records + shard
        );
        const bm25v_hivf_header *header = shard_hivf_header(segment, record);
        const bm25v_hivf_node *nodes = shard_hivf_nodes(
            segment,
            record,
            header
        );
        uint32_t root_id = header->root_node_id;

        shard_frontier_push(
            frontier,
            &frontier_count,
            workspace->shard_frontier_capacity,
            (shard_frontier_item) {
                .upper = shard_hivf_node_fused_upper(
                    segment,
                    plan,
                    record,
                    header,
                    nodes + root_id,
                    node_upper_offset,
                    query
                ),
                .shard_index = shard,
                .node_id = root_id,
                .node_upper_offset = node_upper_offset,
                .serial = serial++,
            }
        );
        node_upper_offset += record->node_count;
    }

    while (frontier_count > 0)
    {
        float threshold = score_topk_threshold(topk, topk_count);
        shard_frontier_item item = frontier[0];
        const bm25v_shard_forest_record *record;
        const bm25v_hivf_header *header;
        const bm25v_hivf_node *nodes;
        const bm25v_hivf_node *node;
        const uint32_t *child_ids;
        uint32_t i;

        if (topk_count >= k && item.upper < threshold)
        {
            *frontier_upper_out = item.upper;
            *topk_threshold_out = threshold;
            break;
        }

        item = shard_frontier_pop(frontier, &frontier_count);
        record = segment->shard_forest_records + item.shard_index;
        header = shard_hivf_header(segment, record);
        nodes = shard_hivf_nodes(segment, record, header);
        node = nodes + item.node_id;
        nodes_popped += 1;

        if (node->child_count > 0)
        {
            child_ids = shard_hivf_child_ids(segment, record, header);
            for (i = 0; i < node->child_count; i++)
            {
                uint32_t child_id = child_ids[node->child_offset + i];

                shard_frontier_push(
                    frontier,
                    &frontier_count,
                    workspace->shard_frontier_capacity,
                    (shard_frontier_item) {
                        .upper = shard_hivf_node_fused_upper(
                            segment,
                            plan,
                            record,
                            header,
                            nodes + child_id,
                            item.node_upper_offset,
                            query
                        ),
                        .shard_index = item.shard_index,
                        .node_id = child_id,
                        .node_upper_offset = item.node_upper_offset,
                        .serial = serial++,
                    }
                );
            }
            continue;
        }

        leaves_opened += 1;
        for (i = 0; i < node->leaf_row_count; i++)
        {
            uint32_t row = node->leaf_row_offset + i;
            float score = 0.0f;
            uint64_t doc_id;

            if (!score_table_lookup(score_table, row, &score))
            {
                return false;
            }
            score_lookups += 1;
            if (!isfinite(score))
            {
                continue;
            }
            doc_id = segment->doc_ids[row];
            score_topk_push(
                topk,
                &topk_count,
                k,
                (score_heap_item) {
                    .score = score,
                    .row = row,
                    .doc_id = doc_id,
                }
            );
            scored += 1;
            checksum += (double) score + ((double) doc_id * 0.0000001);
            candidate_stats_add(stats_out, row, doc_id);
        }
    }
    if (topk_count == 0)
    {
        return false;
    }
    if (frontier_count == 0)
    {
        *frontier_upper_out = -INFINITY;
        *topk_threshold_out = score_topk_threshold(topk, topk_count);
    }
    score_topk_sort(topk, topk_count);
    *scored_out = scored;
    *score_lookups_out = score_lookups;
    *nodes_popped_out = nodes_popped;
    *leaves_opened_out = leaves_opened;
    *checksum_out = checksum;
    *topk_count_out = topk_count;
    return true;
}

static bool
run_shard_forest_query_benchmark(
    const segment_view *segment,
    const query_plan_view *plan,
    const score_table_view *score_table,
    const float *query,
    size_t k,
    size_t warmup,
    size_t repeats,
    bench_result *result_out
)
{
    size_t iter;
    uint64_t started_ns = 0;
    uint64_t finished_ns = 0;
    uint64_t total_ns = 0;
    double total_scored = 0.0;
    double total_score_lookups = 0.0;
    double total_nodes = 0.0;
    double total_leaves = 0.0;
    double total_frontier_upper = 0.0;
    double total_topk_threshold = 0.0;
    double checksum = 0.0;
    uint64_t certified_count = 0;
    candidate_stats last_stats;
    size_t last_topk_count = 0;
    scan_workspace workspace;

    memset(result_out, 0, sizeof(*result_out));
    candidate_stats_reset(&last_stats);
    scan_workspace_init(&workspace, segment, k);

    for (iter = 0; iter < warmup + repeats; iter++)
    {
        size_t scored = 0;
        size_t score_lookups = 0;
        size_t nodes_popped = 0;
        size_t leaves_opened = 0;
        size_t topk_count = 0;
        float frontier_upper = -INFINITY;
        float topk_threshold = -INFINITY;
        double iter_checksum = 0.0;
        candidate_stats iter_stats;
        bool ok;

        if (!mono_now_ns(&started_ns))
        {
            scan_workspace_free(&workspace);
            return false;
        }
        ok = run_shard_forest_query_once(
            segment,
            plan,
            score_table,
            query,
            k,
            &workspace,
            &scored,
            &score_lookups,
            &nodes_popped,
            &leaves_opened,
            &frontier_upper,
            &topk_threshold,
            &iter_checksum,
            &iter_stats,
            &topk_count
        );
        if (!ok ||
            !mono_now_ns(&finished_ns) ||
            finished_ns < started_ns)
        {
            scan_workspace_free(&workspace);
            return false;
        }
        checksum += iter_checksum;
        if (iter >= warmup)
        {
            total_ns += finished_ns - started_ns;
            total_scored += (double) scored;
            total_score_lookups += (double) score_lookups;
            total_nodes += (double) nodes_popped;
            total_leaves += (double) leaves_opened;
            total_frontier_upper += (double) frontier_upper;
            total_topk_threshold += (double) topk_threshold;
            if (frontier_upper < topk_threshold)
            {
                certified_count += 1;
            }
            last_stats = iter_stats;
            last_topk_count = topk_count;
        }
    }
    result_out->mean_ms = (
        ((double) total_ns / (double) repeats) / 1000000.0
    );
    result_out->mean_candidates = total_scored / (double) repeats;
    result_out->mean_scan_records = result_out->mean_candidates;
    result_out->mean_score_lookups = total_score_lookups / (double) repeats;
    result_out->mean_score_lookup_ratio = (
        result_out->mean_score_lookups /
        (double) segment->header.base_records
    );
    result_out->mean_nodes_popped = total_nodes / (double) repeats;
    result_out->mean_leaves_opened = total_leaves / (double) repeats;
    result_out->mean_frontier_upper = (
        total_frontier_upper / (double) repeats
    );
    result_out->mean_topk_threshold = (
        total_topk_threshold / (double) repeats
    );
    result_out->certified_count = certified_count;
    result_out->full_vector_bytes_per_query = (
        (uint64_t) result_out->mean_candidates *
        segment->header.full_vector_bytes_per_record
    );
    result_out->scan_bytes_per_query = (
        (uint64_t) result_out->mean_nodes_popped *
        sizeof(bm25v_hivf_node)
    );
    result_out->checksum = checksum;
    bench_result_set_candidate_stats(result_out, &last_stats);
    result_out->topk_sample_count = (
        last_topk_count < BM25V_CANDIDATE_SAMPLE_MAX ?
        last_topk_count : BM25V_CANDIDATE_SAMPLE_MAX
    );
    for (iter = 0; iter < result_out->topk_sample_count; iter++)
    {
        result_out->topk_sample_doc_ids[iter] =
            workspace.score_topk[iter].doc_id;
        result_out->topk_sample_scores[iter] = workspace.score_topk[iter].score;
    }
    scan_workspace_free(&workspace);
    return true;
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
    uint64_t total_scan_bytes = 0;
    uint64_t total_hivf_ns = 0;
    uint64_t total_upper_ns = 0;
    uint64_t total_lower_ns = 0;
    double total_candidates = 0.0;
    double total_scan_records = 0.0;
    double checksum = 0.0;
    size_t last_candidates = 0;
    candidate_stats last_stats;
    scan_workspace workspace;

    memset(result_out, 0, sizeof(*result_out));
    candidate_stats_reset(&last_stats);
    scan_workspace_init(&workspace, segment, k);

    for (iter = 0; iter < warmup + repeats; iter++)
    {
        float gate = 0.0f;
        double iter_checksum = 0.0;
        size_t candidates;
        size_t iter_scan_records = scan_records;
        const uint32_t *iter_subset = subset;
        float preset_gate = 0.0f;
        hivf_candidate_source hivf_source;
        bool use_hivf_source = false;
        uint64_t hivf_started_ns = 0;
        uint64_t hivf_finished_ns = 0;
        uint64_t iter_hivf_ns = 0;
        uint64_t iter_upper_ns = 0;
        uint64_t iter_lower_ns = 0;
        candidate_stats iter_stats;

        if (!mono_now_ns(&started_ns))
        {
            scan_workspace_free(&workspace);
            return false;
        }
        if (iter_subset == NULL && segment->has_hivf)
        {
            if (!mono_now_ns(&hivf_started_ns))
            {
                scan_workspace_free(&workspace);
                return false;
            }
            if (!build_hivf_candidate_source(
                segment,
                query,
                k,
                distance,
                &workspace,
                &hivf_source,
                &preset_gate
            ))
            {
                scan_workspace_free(&workspace);
                return false;
            }
            iter_scan_records = hivf_source.count;
            if (!mono_now_ns(&hivf_finished_ns) ||
                hivf_finished_ns < hivf_started_ns)
            {
                scan_workspace_free(&workspace);
                return false;
            }
            iter_hivf_ns = hivf_finished_ns - hivf_started_ns;
            use_hivf_source = true;
        }
        if (use_hivf_source)
        {
            gate = preset_gate;
            iter_upper_ns = 0;
            candidates = scan_hivf_lower_gate_once(
                segment,
                &hivf_source,
                gate,
                &iter_checksum,
                &iter_lower_ns,
                &iter_stats
            );
        }
        else
        {
            candidates = scan_upper_gate_once(
                segment,
                query,
                iter_subset,
                iter_scan_records,
                k,
                distance,
                &workspace,
                false,
                0.0f,
                &gate,
                &iter_checksum,
                &iter_upper_ns,
                &iter_lower_ns,
                &iter_stats
            );
        }
        if (candidates == 0)
        {
            /* An empty candidate set is impossible for valid k and rows. */
            scan_workspace_free(&workspace);
            return false;
        }
        if (!mono_now_ns(&finished_ns) || finished_ns < started_ns)
        {
            scan_workspace_free(&workspace);
            return false;
        }

        checksum += iter_checksum + (double) gate;
        if (iter >= warmup)
        {
            total_ns += finished_ns - started_ns;
            total_candidates += (double) candidates;
            total_scan_records += (double) iter_scan_records;
            total_hivf_ns += iter_hivf_ns;
            total_upper_ns += iter_upper_ns;
            total_lower_ns += iter_lower_ns;
            total_scan_bytes += (
                iter_scan_records *
                segment->header.code_bytes_per_record *
                (use_hivf_source ? 1ULL : 2ULL)
            );
            last_candidates = candidates;
            last_stats = iter_stats;
        }
    }
    scan_workspace_free(&workspace);

    result_out->mean_ms = (
        ((double) total_ns / (double) repeats) / 1000000.0
    );
    result_out->mean_hivf_ms = (
        ((double) total_hivf_ns / (double) repeats) / 1000000.0
    );
    result_out->mean_upper_ms = (
        ((double) total_upper_ns / (double) repeats) / 1000000.0
    );
    result_out->mean_lower_ms = (
        ((double) total_lower_ns / (double) repeats) / 1000000.0
    );
    result_out->scan_bytes_per_query = total_scan_bytes / repeats;
    result_out->mean_scan_records = total_scan_records / (double) repeats;
    result_out->mean_candidates = total_candidates / (double) repeats;
    result_out->full_vector_bytes_per_query = (
        (uint64_t) last_candidates *
        segment->header.full_vector_bytes_per_record
    );
    bench_result_set_candidate_stats(result_out, &last_stats);
    if (result_out->mean_ms > 0.0)
    {
        double seconds = result_out->mean_ms / 1000.0;
        result_out->scan_gib_s = (
            (double) result_out->scan_bytes_per_query /
            (1024.0 * 1024.0 * 1024.0) / seconds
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
    size_t i;

    printf(
        "\"%s\":{\"mean_ms\":%.6f,\"scan_gib_s\":%.6f,"
        "\"mean_candidates\":%.3f,\"mean_scan_records\":%.3f,"
        "\"mean_hivf_ms\":%.6f,\"mean_upper_ms\":%.6f,"
        "\"mean_lower_ms\":%.6f,\"scan_bytes_per_query\":%llu,"
        "\"full_vector_bytes_per_query\":%llu,\"checksum\":%.8f,"
        "\"candidate_row_id_sum\":%llu,\"candidate_row_id_xor\":%llu,"
        "\"candidate_doc_id_sum\":%llu,\"candidate_doc_id_xor\":%llu,"
        "\"mean_nodes_popped\":%.3f,\"mean_leaves_opened\":%.3f,"
        "\"mean_score_lookups\":%.3f,\"mean_score_lookup_ratio\":%.8f,"
        "\"mean_frontier_upper\":%.8f,\"mean_topk_threshold\":%.8f,"
        "\"certified_count\":%llu,\"topk_sample_count\":%llu,"
        "\"candidate_sample_count\":%llu,",
        name,
        result->mean_ms,
        result->scan_gib_s,
        result->mean_candidates,
        result->mean_scan_records,
        result->mean_hivf_ms,
        result->mean_upper_ms,
        result->mean_lower_ms,
        (unsigned long long) result->scan_bytes_per_query,
        (unsigned long long) result->full_vector_bytes_per_query,
        result->checksum,
        (unsigned long long) result->candidate_row_id_sum,
        (unsigned long long) result->candidate_row_id_xor,
        (unsigned long long) result->candidate_doc_id_sum,
        (unsigned long long) result->candidate_doc_id_xor,
        result->mean_nodes_popped,
        result->mean_leaves_opened,
        result->mean_score_lookups,
        result->mean_score_lookup_ratio,
        result->mean_frontier_upper,
        result->mean_topk_threshold,
        (unsigned long long) result->certified_count,
        (unsigned long long) result->topk_sample_count,
        (unsigned long long) result->candidate_sample_count
    );
    printf("\"topk_sample_doc_ids\":[");
    for (i = 0; i < result->topk_sample_count; i++)
    {
        printf(
            "%s%llu",
            i == 0 ? "" : ",",
            (unsigned long long) result->topk_sample_doc_ids[i]
        );
    }
    printf("],\"topk_sample_scores\":[");
    for (i = 0; i < result->topk_sample_count; i++)
    {
        printf(
            "%s%.8f",
            i == 0 ? "" : ",",
            result->topk_sample_scores[i]
        );
    }
    printf("],");
    printf("\"candidate_sample_rows\":[");
    for (i = 0; i < result->candidate_sample_count; i++)
    {
        printf(
            "%s%u",
            i == 0 ? "" : ",",
            result->candidate_sample_rows[i]
        );
    }
    printf("],\"candidate_sample_doc_ids\":[");
    for (i = 0; i < result->candidate_sample_count; i++)
    {
        printf(
            "%s%llu",
            i == 0 ? "" : ",",
            (unsigned long long) result->candidate_sample_doc_ids[i]
        );
    }
    printf("]}");
}

int
main(int argc, char **argv)
{
    uint8_t *segment_data = NULL;
    uint8_t *query_data = NULL;
    uint8_t *subset_data = NULL;
    uint8_t *query_plan_data = NULL;
    uint8_t *score_table_data = NULL;
    const uint32_t *subset = NULL;
    size_t segment_size = 0;
    size_t query_size = 0;
    size_t subset_size = 0;
    size_t query_plan_size = 0;
    size_t score_table_size = 0;
    size_t scan_records = 0;
    size_t k = 10;
    size_t warmup = 3;
    size_t repeats = 10;
    segment_view segment;
    bench_result scalar_result;
    bench_result simd_result;
    bench_result shard_forest_native_result;
    bool simd_ok = false;
    bool has_query_plan = false;
    bool shard_forest_native_ok = false;
    query_plan_view query_plan;
    score_table_view score_table;
    const char *scan_mode = "full";
    const char *cover_max_depth_text = NULL;
    size_t cover_max_depth = 0;

    if (argc < 3)
    {
        fprintf(
            stderr,
            "usage: %s SEGMENT.bin QUERY.f32 [k] [warmup] [repeats] "
            "[subset.u32|-] [query-plan.bm25vqp score-table.bm25vqs]\n",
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
    cover_max_depth_text = getenv("BM25V_HIVF_COVER_MAX_DEPTH");
    if (
        cover_max_depth_text != NULL &&
        cover_max_depth_text[0] != '\0' &&
        strcmp(cover_max_depth_text, "-") != 0
    )
    {
        if (
            !parse_size_arg(cover_max_depth_text, &cover_max_depth) ||
            cover_max_depth > (size_t) UINT32_MAX
        )
        {
            fprintf(stderr, "invalid BM25V_HIVF_COVER_MAX_DEPTH\n");
            return 2;
        }
        segment.hivf_cover_max_depth = (uint32_t) cover_max_depth;
    }
    scan_records = (size_t) segment.header.base_records;
    if (argc > 6 && strcmp(argv[6], "-") != 0)
    {
        subset_data = read_entire_file(argv[6], &subset_size);
        subset = parse_subset(
            subset_data,
            subset_size,
            segment.header.base_records,
            &scan_records
        );
        scan_mode = "subset";
    }
    if (argc == 8)
    {
        fprintf(stderr, "native shard forest mode requires a score table\n");
        return 2;
    }
    if (argc > 7)
    {
        query_plan_data = read_entire_file(argv[7], &query_plan_size);
        query_plan = parse_query_plan(
            query_plan_data,
            query_plan_size,
            &segment
        );
        score_table_data = read_entire_file(argv[8], &score_table_size);
        score_table = parse_score_table(
            score_table_data,
            score_table_size,
            &segment
        );
        has_query_plan = true;
        scan_mode = "shard_forest_native";
    }
    else if (segment.has_hivf)
    {
        scan_mode = "hivf";
    }
    else if (segment.has_shard_forest)
    {
        scan_mode = "shard_forest_full";
    }
    query_data = read_entire_file(argv[2], &query_size);
    if (query_size != (size_t) segment.header.dimensions * sizeof(float))
    {
        fprintf(stderr, "query vector size does not match segment dims\n");
        return 2;
    }

    if (has_query_plan)
    {
        shard_forest_native_ok = run_shard_forest_query_benchmark(
            &segment,
            &query_plan,
            &score_table,
            (const float *) query_data,
            k,
            warmup,
            repeats,
            &shard_forest_native_result
        );
        if (!shard_forest_native_ok)
        {
            fprintf(stderr, "shard forest native benchmark failed\n");
            return 1;
        }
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
        "\"scan_records\":%llu,\"mean_scan_records\":%.3f,"
        "\"scan_mode\":\"%s\",\"subset\":%s,\"hivf\":%s,"
        "\"shard_forest\":%s,\"shard_count\":%u,"
        "\"shard_forest_layout_metadata_bytes\":%llu,"
        "\"hivf_leaf_contiguous\":%s,\"hivf_quantized_boxes\":%s,"
        "\"hivf_pivot_ranges\":%s,\"hivf_pivot_count\":%u,"
        "\"hivf_vector_cover_balls\":%s,"
        "\"hivf_vector_cover_ball_count\":%u,"
        "\"hivf_vector_cover_ball_bits\":%u,"
        "\"hivf_vector_subspace_cover_balls\":%s,"
        "\"hivf_vector_subspace_cover_ball_count\":%u,"
        "\"hivf_vector_subspace_cover_count\":%u,"
        "\"hivf_cover_max_depth\":%u,\"k\":%llu,"
        "\"warmup\":%llu,\"repeats\":%llu,",
        (unsigned long long) segment.header.generation_id,
        (unsigned long long) segment.header.base_records,
        segment.header.dimensions,
        segment.header.levels,
        segment.header.code_bytes_per_record,
        (unsigned long long) scan_records,
        scalar_result.mean_scan_records,
        scan_mode,
        subset == NULL ? "false" : "true",
        segment.has_hivf ? "true" : "false",
        segment.has_shard_forest ? "true" : "false",
        segment.has_shard_forest ?
            segment.shard_forest_header.shard_count : 0,
        (unsigned long long) (
            segment.has_shard_forest ?
            segment.shard_forest_layout_metadata_bytes : 0
        ),
        segment.hivf_leaf_contiguous ? "true" : "false",
        segment.hivf_has_quantized_boxes ? "true" : "false",
        segment.hivf_has_pivot_ranges ? "true" : "false",
        segment.hivf_pivot_count,
        segment.hivf_has_vector_cover_balls ? "true" : "false",
        segment.hivf_vector_cover_ball_count,
        segment.hivf_vector_cover_ball_bits,
        segment.hivf_has_vector_subspace_cover_balls ? "true" : "false",
        segment.hivf_vector_subspace_cover_ball_count,
        segment.hivf_vector_subspace_cover_count,
        segment.hivf_cover_max_depth,
        (unsigned long long) k,
        (unsigned long long) warmup,
        (unsigned long long) repeats
    );
    print_result_json("scalar", &scalar_result);
    if (has_query_plan)
    {
        printf(",");
        print_result_json("shard_forest_native", &shard_forest_native_result);
    }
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
    free(query_plan_data);
    free(score_table_data);
    return simd_ok || !BM25V_HAS_NEON ? 0 : 1;
}
