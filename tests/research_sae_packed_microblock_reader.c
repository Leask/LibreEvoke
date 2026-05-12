#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SBMXM_MAGIC "SBMXM001"
#define SBMXM_VERSION 1u
#define SBMXM_DOC_VECTOR_VERSION 3u
#define SBMXM_IMPACT_HEAD_VERSION 4u
#define PLAN_REF_NONE UINT32_MAX

typedef struct DocRow
{
    uint32_t doc_ord;
    uint32_t block_id;
    uint32_t tie_ord;
} DocRow;

typedef struct DimensionRow
{
    uint32_t global_dim_id;
    uint32_t entry_start;
    uint32_t entry_count;
    uint32_t posting_start;
} DimensionRow;

typedef struct EntryRow
{
    uint32_t global_dim_id;
    uint32_t block_id;
    uint32_t posting_start;
    uint8_t doc_mask;
    uint8_t posting_count;
    float max_impact;
} EntryRow;

typedef struct DocVectorPair
{
    uint32_t global_dim_id;
    float impact;
} DocVectorPair;

typedef struct ImpactHeadPair
{
    uint32_t doc_ord;
    float impact;
} ImpactHeadPair;

typedef struct QueryDim
{
    uint32_t global_dim_id;
    float query_weight;
} QueryDim;

typedef struct ExpectedRow
{
    uint32_t doc_ord;
    float score;
} ExpectedRow;

typedef struct QueryRow
{
    char *query_id;
    uint32_t dim_count;
    uint32_t expected_count;
    QueryDim *dims;
    ExpectedRow *expected;
} QueryRow;

typedef struct Range
{
    uint32_t start;
    uint32_t count;
} Range;

typedef struct Payload
{
    uint32_t version;
    uint32_t top_k;
    uint32_t micro_block_size;
    uint32_t doc_count;
    uint32_t block_count;
    uint32_t dimension_count;
    uint32_t entry_count;
    uint32_t posting_count;
    uint32_t query_dim_count;
    uint32_t query_count;
    uint32_t expected_count;
    uint32_t max_global_dim_id;
    uint32_t doc_vector_pair_count;
    uint32_t impact_head_pair_count;
    uint32_t impact_head_size;
    uint64_t payload_bytes;
    DocRow *docs;
    DimensionRow *dimensions;
    EntryRow *entries;
    float *impacts;
    uint32_t *doc_vector_starts;
    DocVectorPair *doc_vectors;
    uint32_t *impact_head_starts;
    ImpactHeadPair *impact_heads;
    QueryRow *queries;
    Range *entry_ranges;
} Payload;

typedef struct BlockBound
{
    uint32_t block_id;
    double upper_bound;
} BlockBound;

typedef struct ScoreRow
{
    uint32_t doc_ord;
    double score;
} ScoreRow;

typedef struct PostingCandidate
{
    uint32_t doc_ord;
    float impact;
} PostingCandidate;

typedef struct QueryTrace
{
    uint32_t query_terms;
    uint32_t positive_blocks;
    uint32_t opened_blocks;
    uint32_t opened_docs;
    uint32_t scored_docs;
    uint64_t block_entry_visits;
    uint64_t block_entry_binary_steps;
    uint64_t posting_slice_hits;
    uint64_t decoded_postings;
} QueryTrace;

typedef struct ApproxTrace
{
    uint32_t query_terms;
    uint32_t selected_terms;
    uint32_t candidate_docs;
    uint32_t scored_docs;
    uint32_t exact_match;
    double exact_overlap;
    uint64_t generator_entry_visits;
    uint64_t generator_decoded_postings;
    uint64_t candidate_postings;
    uint64_t rerank_binary_steps;
    uint64_t rerank_slice_hits;
    uint64_t rerank_score_terms;
    uint64_t rerank_doc_terms;
} ApproxTrace;

typedef struct BlockPlanRef
{
    uint32_t entry_index;
    uint32_t next;
    double weight;
} BlockPlanRef;

typedef struct ReaderOptions
{
    const char *payload_path;
    int approximate;
    uint32_t approx_active_dims;
    uint32_t approx_postings_per_dim;
} ReaderOptions;

static void die(const char *message)
{
    fprintf(stderr, "%s\n", message);
    exit(1);
}

static void *xcalloc(size_t count, size_t size)
{
    void *ptr = calloc(count, size);
    if (ptr == NULL)
    {
        die("out of memory");
    }
    return ptr;
}

static uint64_t file_size(FILE *file)
{
    long current;
    long end;

    current = ftell(file);
    if (current < 0)
    {
        die("ftell failed");
    }
    if (fseek(file, 0, SEEK_END) != 0)
    {
        die("fseek failed");
    }
    end = ftell(file);
    if (end < 0)
    {
        die("ftell failed");
    }
    if (fseek(file, current, SEEK_SET) != 0)
    {
        die("fseek failed");
    }
    return (uint64_t)end;
}

static void read_exact(FILE *file, void *ptr, size_t size)
{
    if (fread(ptr, 1, size, file) != size)
    {
        die("unexpected end of payload");
    }
}

static uint8_t read_u8(FILE *file)
{
    uint8_t value;
    read_exact(file, &value, sizeof(value));
    return value;
}

static uint16_t read_u16(FILE *file)
{
    uint8_t bytes[2];
    read_exact(file, bytes, sizeof(bytes));
    return (uint16_t)(((uint16_t)bytes[0]) | ((uint16_t)bytes[1] << 8));
}

static uint32_t read_u32(FILE *file)
{
    uint8_t bytes[4];
    read_exact(file, bytes, sizeof(bytes));
    return ((uint32_t)bytes[0])
        | ((uint32_t)bytes[1] << 8)
        | ((uint32_t)bytes[2] << 16)
        | ((uint32_t)bytes[3] << 24);
}

static float read_f32(FILE *file)
{
    uint32_t bits = read_u32(file);
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static char *read_string(FILE *file)
{
    uint32_t length = read_u32(file);
    char *value = xcalloc((size_t)length + 1u, 1u);

    if (length > 0u)
    {
        read_exact(file, value, length);
    }
    value[length] = '\0';
    return value;
}

static uint32_t count_bits(uint32_t value)
{
    uint32_t count = 0;

    while (value != 0u)
    {
        count += value & 1u;
        value >>= 1u;
    }
    return count;
}

static uint32_t block_doc_count(const Payload *payload, uint32_t block_id)
{
    uint32_t first_doc_ord = block_id * payload->micro_block_size;
    uint32_t remaining;

    if (first_doc_ord >= payload->doc_count)
    {
        return 0;
    }
    remaining = payload->doc_count - first_doc_ord;
    return remaining < payload->micro_block_size
        ? remaining
        : payload->micro_block_size;
}

static void build_lookup_ranges(Payload *payload)
{
    payload->entry_ranges = xcalloc(
        (size_t)payload->max_global_dim_id + 1u,
        sizeof(*payload->entry_ranges));
    for (uint32_t i = 0; i < payload->dimension_count; i++)
    {
        DimensionRow *row = &payload->dimensions[i];
        Range *range;

        if (row->global_dim_id > payload->max_global_dim_id)
        {
            die("dimension id out of range");
        }
        if (row->entry_start + row->entry_count > payload->entry_count)
        {
            die("dimension entry range out of bounds");
        }
        range = &payload->entry_ranges[row->global_dim_id];
        if (range->count != 0u)
        {
            die("duplicate dimension directory row");
        }
        range->start = row->entry_start;
        range->count = row->entry_count;
    }
}

static uint64_t payload_memory_bytes(const Payload *payload)
{
    uint64_t total = 0;

    total += (uint64_t)payload->doc_count * sizeof(*payload->docs);
    total += (uint64_t)payload->dimension_count * sizeof(*payload->dimensions);
    total += (uint64_t)payload->entry_count * sizeof(*payload->entries);
    total += (uint64_t)payload->posting_count * sizeof(*payload->impacts);
    if (payload->doc_vector_starts != NULL)
    {
        total += ((uint64_t)payload->doc_count + 1u)
            * sizeof(*payload->doc_vector_starts);
        total += (uint64_t)payload->doc_vector_pair_count
            * sizeof(*payload->doc_vectors);
    }
    if (payload->impact_head_starts != NULL)
    {
        total += ((uint64_t)payload->max_global_dim_id + 2u)
            * sizeof(*payload->impact_head_starts);
        total += (uint64_t)payload->impact_head_pair_count
            * sizeof(*payload->impact_heads);
    }
    total += (uint64_t)payload->query_count * sizeof(*payload->queries);
    total += ((uint64_t)payload->max_global_dim_id + 1u)
        * sizeof(*payload->entry_ranges);
    for (uint32_t i = 0; i < payload->query_count; i++)
    {
        const QueryRow *query = &payload->queries[i];
        total += strlen(query->query_id) + 1u;
        total += (uint64_t)query->dim_count * sizeof(*query->dims);
        total += (uint64_t)query->expected_count * sizeof(*query->expected);
    }
    return total;
}

static int compare_block_bound(const void *left_ptr, const void *right_ptr)
{
    const BlockBound *left = (const BlockBound *)left_ptr;
    const BlockBound *right = (const BlockBound *)right_ptr;

    if (left->upper_bound > right->upper_bound)
    {
        return -1;
    }
    if (left->upper_bound < right->upper_bound)
    {
        return 1;
    }
    if (left->block_id < right->block_id)
    {
        return -1;
    }
    if (left->block_id > right->block_id)
    {
        return 1;
    }
    return 0;
}

static int compare_score_row_with_docs(
    const ScoreRow *left,
    const ScoreRow *right,
    const Payload *payload)
{
    uint32_t left_tie = payload->docs[left->doc_ord].tie_ord;
    uint32_t right_tie = payload->docs[right->doc_ord].tie_ord;

    if (left->score > right->score)
    {
        return -1;
    }
    if (left->score < right->score)
    {
        return 1;
    }
    if (left_tie < right_tie)
    {
        return -1;
    }
    if (left_tie > right_tie)
    {
        return 1;
    }
    return 0;
}

static const Payload *g_sort_payload = NULL;

static int compare_score_row(const void *left_ptr, const void *right_ptr)
{
    const ScoreRow *left = (const ScoreRow *)left_ptr;
    const ScoreRow *right = (const ScoreRow *)right_ptr;

    return compare_score_row_with_docs(left, right, g_sort_payload);
}

static int compare_query_dim_weight(const void *left_ptr, const void *right_ptr)
{
    const QueryDim *left = (const QueryDim *)left_ptr;
    const QueryDim *right = (const QueryDim *)right_ptr;
    float left_weight = fabsf(left->query_weight);
    float right_weight = fabsf(right->query_weight);

    if (left_weight > right_weight)
    {
        return -1;
    }
    if (left_weight < right_weight)
    {
        return 1;
    }
    if (left->global_dim_id < right->global_dim_id)
    {
        return -1;
    }
    if (left->global_dim_id > right->global_dim_id)
    {
        return 1;
    }
    return 0;
}

static void load_payload(const char *path, Payload *payload)
{
    FILE *file = fopen(path, "rb");
    char magic[8];
    uint32_t version;
    uint32_t impact_cursor = 0;

    if (file == NULL)
    {
        fprintf(stderr, "failed to open %s: %s\n", path, strerror(errno));
        exit(1);
    }
    memset(payload, 0, sizeof(*payload));
    payload->payload_bytes = file_size(file);
    read_exact(file, magic, sizeof(magic));
    if (memcmp(magic, SBMXM_MAGIC, sizeof(magic)) != 0)
    {
        die("invalid packed payload magic");
    }
    version = read_u32(file);
    if (
        version != SBMXM_VERSION
        && version != SBMXM_DOC_VECTOR_VERSION
        && version != SBMXM_IMPACT_HEAD_VERSION)
    {
        die("unsupported packed payload version");
    }
    payload->version = version;
    payload->top_k = read_u32(file);
    payload->micro_block_size = read_u32(file);
    payload->doc_count = read_u32(file);
    payload->block_count = read_u32(file);
    payload->dimension_count = read_u32(file);
    payload->entry_count = read_u32(file);
    payload->posting_count = read_u32(file);
    payload->query_dim_count = read_u32(file);
    payload->query_count = read_u32(file);
    payload->expected_count = read_u32(file);
    payload->max_global_dim_id = read_u32(file);
    if (
        version == SBMXM_DOC_VECTOR_VERSION
        || version == SBMXM_IMPACT_HEAD_VERSION)
    {
        payload->doc_vector_pair_count = read_u32(file);
    }
    if (version == SBMXM_IMPACT_HEAD_VERSION)
    {
        payload->impact_head_pair_count = read_u32(file);
        payload->impact_head_size = read_u32(file);
    }
    if (payload->micro_block_size == 0u || payload->micro_block_size > 8u)
    {
        die("unsupported micro-block size");
    }

    payload->docs = xcalloc(payload->doc_count, sizeof(*payload->docs));
    for (uint32_t i = 0; i < payload->doc_count; i++)
    {
        uint32_t doc_ord = read_u32(file);
        DocRow *row;

        if (doc_ord >= payload->doc_count)
        {
            die("doc_ord out of range");
        }
        row = &payload->docs[doc_ord];
        row->doc_ord = doc_ord;
        row->block_id = read_u32(file);
        row->tie_ord = read_u32(file);
        if (row->block_id >= payload->block_count)
        {
            die("doc block_id out of range");
        }
    }

    payload->dimensions = xcalloc(
        payload->dimension_count,
        sizeof(*payload->dimensions));
    for (uint32_t i = 0; i < payload->dimension_count; i++)
    {
        DimensionRow *row = &payload->dimensions[i];
        row->global_dim_id = read_u32(file);
        row->entry_start = read_u32(file);
        row->entry_count = read_u32(file);
        row->posting_start = read_u32(file);
    }

    payload->entries = xcalloc(payload->entry_count, sizeof(*payload->entries));
    for (uint32_t d = 0; d < payload->dimension_count; d++)
    {
        DimensionRow *dimension = &payload->dimensions[d];
        uint32_t previous_block = 0;

        if (dimension->posting_start != impact_cursor)
        {
            die("dimension posting_start does not match impact stream");
        }
        for (uint32_t i = 0; i < dimension->entry_count; i++)
        {
            uint32_t entry_index = dimension->entry_start + i;
            uint16_t block_delta = read_u16(file);
            EntryRow *entry;

            if (entry_index >= payload->entry_count)
            {
                die("entry index out of range");
            }
            entry = &payload->entries[entry_index];
            entry->global_dim_id = dimension->global_dim_id;
            entry->block_id = i == 0u
                ? (uint32_t)block_delta
                : previous_block + (uint32_t)block_delta;
            entry->doc_mask = read_u8(file);
            entry->posting_count = read_u8(file);
            entry->posting_start = impact_cursor;
            if (entry->block_id >= payload->block_count)
            {
                die("entry block_id out of range");
            }
            if (
                count_bits(entry->doc_mask)
                != (uint32_t)entry->posting_count)
            {
                die("entry doc mask does not match posting count");
            }
            if (
                entry->posting_start + entry->posting_count
                > payload->posting_count)
            {
                die("entry impact slice out of bounds");
            }
            impact_cursor += entry->posting_count;
            previous_block = entry->block_id;
        }
    }
    if (impact_cursor != payload->posting_count)
    {
        die("entry stream does not account for all impacts");
    }

    payload->impacts = xcalloc(payload->posting_count, sizeof(*payload->impacts));
    for (uint32_t i = 0; i < payload->posting_count; i++)
    {
        payload->impacts[i] = read_f32(file);
    }
    for (uint32_t i = 0; i < payload->entry_count; i++)
    {
        EntryRow *entry = &payload->entries[i];
        float max_impact = 0.0f;

        for (uint32_t j = 0; j < entry->posting_count; j++)
        {
            float impact = payload->impacts[entry->posting_start + j];
            if (impact > max_impact)
            {
                max_impact = impact;
            }
        }
        entry->max_impact = max_impact;
    }

    if (
        version == SBMXM_DOC_VECTOR_VERSION
        || version == SBMXM_IMPACT_HEAD_VERSION)
    {
        uint32_t previous_start = 0;

        payload->doc_vector_starts = xcalloc(
            (size_t)payload->doc_count + 1u,
            sizeof(*payload->doc_vector_starts));
        if (payload->doc_vector_pair_count > 0u)
        {
            payload->doc_vectors = xcalloc(
                payload->doc_vector_pair_count,
                sizeof(*payload->doc_vectors));
        }
        for (uint32_t i = 0; i <= payload->doc_count; i++)
        {
            uint32_t start = read_u32(file);

            if (start < previous_start || start > payload->doc_vector_pair_count)
            {
                die("doc vector start offset out of bounds");
            }
            payload->doc_vector_starts[i] = start;
            previous_start = start;
        }
        if (payload->doc_vector_starts[payload->doc_count]
            != payload->doc_vector_pair_count)
        {
            die("doc vector starts do not account for all pairs");
        }
        for (uint32_t i = 0; i < payload->doc_vector_pair_count; i++)
        {
            payload->doc_vectors[i].global_dim_id = read_u32(file);
            payload->doc_vectors[i].impact = read_f32(file);
            if (payload->doc_vectors[i].global_dim_id
                > payload->max_global_dim_id)
            {
                die("doc vector dimension id out of range");
            }
        }
    }

    if (version == SBMXM_IMPACT_HEAD_VERSION)
    {
        uint32_t previous_start = 0;

        payload->impact_head_starts = xcalloc(
            (size_t)payload->max_global_dim_id + 2u,
            sizeof(*payload->impact_head_starts));
        if (payload->impact_head_pair_count > 0u)
        {
            payload->impact_heads = xcalloc(
                payload->impact_head_pair_count,
                sizeof(*payload->impact_heads));
        }
        for (uint32_t i = 0; i <= payload->max_global_dim_id + 1u; i++)
        {
            uint32_t start = read_u32(file);

            if (start < previous_start || start > payload->impact_head_pair_count)
            {
                die("impact head start offset out of bounds");
            }
            payload->impact_head_starts[i] = start;
            previous_start = start;
        }
        if (payload->impact_head_starts[payload->max_global_dim_id + 1u]
            != payload->impact_head_pair_count)
        {
            die("impact head starts do not account for all pairs");
        }
        for (uint32_t i = 0; i < payload->impact_head_pair_count; i++)
        {
            payload->impact_heads[i].doc_ord = read_u32(file);
            payload->impact_heads[i].impact = read_f32(file);
            if (payload->impact_heads[i].doc_ord >= payload->doc_count)
            {
                die("impact head doc_ord out of range");
            }
        }
    }

    payload->queries = xcalloc(payload->query_count, sizeof(*payload->queries));
    for (uint32_t i = 0; i < payload->query_count; i++)
    {
        QueryRow *query = &payload->queries[i];
        query->query_id = read_string(file);
        query->dim_count = read_u32(file);
        query->expected_count = read_u32(file);
        query->dims = xcalloc(query->dim_count, sizeof(*query->dims));
        query->expected = xcalloc(
            query->expected_count,
            sizeof(*query->expected));
        for (uint32_t j = 0; j < query->dim_count; j++)
        {
            query->dims[j].global_dim_id = read_u32(file);
            query->dims[j].query_weight = read_f32(file);
        }
        for (uint32_t j = 0; j < query->expected_count; j++)
        {
            query->expected[j].doc_ord = read_u32(file);
            query->expected[j].score = read_f32(file);
        }
    }
    if (fgetc(file) != EOF)
    {
        die("payload has trailing bytes");
    }
    fclose(file);
    build_lookup_ranges(payload);
}

static uint32_t count_query_plan_refs(
    const Payload *payload,
    const QueryRow *query)
{
    uint32_t count = 0;

    for (uint32_t q = 0; q < query->dim_count; q++)
    {
        uint32_t dim = query->dims[q].global_dim_id;

        if (dim <= payload->max_global_dim_id)
        {
            count += payload->entry_ranges[dim].count;
        }
    }
    return count;
}

static uint32_t build_block_bounds(
    const Payload *payload,
    const QueryRow *query,
    BlockBound *bounds,
    BlockPlanRef *plan_refs,
    uint32_t *block_ref_heads,
    uint32_t *plan_ref_count,
    QueryTrace *trace)
{
    double *upper_by_block = xcalloc(
        payload->block_count,
        sizeof(*upper_by_block));
    uint8_t *seen_block = xcalloc(payload->block_count, sizeof(*seen_block));
    uint32_t bound_count = 0;

    for (uint32_t q = 0; q < query->dim_count; q++)
    {
        uint32_t dim = query->dims[q].global_dim_id;
        double weight = (double)query->dims[q].query_weight;
        const Range *range;

        if (dim > payload->max_global_dim_id)
        {
            continue;
        }
        range = &payload->entry_ranges[dim];
        trace->block_entry_visits += range->count;
        for (uint32_t i = 0; i < range->count; i++)
        {
            uint32_t entry_index = range->start + i;
            const EntryRow *entry = &payload->entries[entry_index];
            uint32_t block_id = entry->block_id;
            BlockPlanRef *ref;

            if (!seen_block[block_id])
            {
                seen_block[block_id] = 1u;
                bounds[bound_count].block_id = block_id;
                bounds[bound_count].upper_bound = 0.0;
                bound_count++;
            }
            ref = &plan_refs[*plan_ref_count];
            ref->entry_index = entry_index;
            ref->weight = weight;
            ref->next = block_ref_heads[block_id];
            block_ref_heads[block_id] = *plan_ref_count;
            (*plan_ref_count)++;
            upper_by_block[block_id] += weight * (double)entry->max_impact;
        }
    }

    for (uint32_t i = 0; i < bound_count; i++)
    {
        bounds[i].upper_bound = upper_by_block[bounds[i].block_id];
    }
    free(seen_block);
    free(upper_by_block);
    return bound_count;
}

static void score_entry_postings(
    const Payload *payload,
    const EntryRow *entry,
    double weight,
    double *scores,
    uint8_t *seen,
    uint32_t *seen_count,
    QueryTrace *trace)
{
    uint32_t impact_offset = 0;

    for (uint32_t local = 0; local < payload->micro_block_size; local++)
    {
        uint32_t bit = 1u << local;
        uint32_t doc_ord;
        float impact;

        if ((entry->doc_mask & bit) == 0u)
        {
            continue;
        }
        if (impact_offset >= entry->posting_count)
        {
            die("entry posting mask overran impact slice");
        }
        doc_ord = (entry->block_id * payload->micro_block_size) + local;
        if (doc_ord >= payload->doc_count)
        {
            die("entry doc_ord out of range");
        }
        impact = payload->impacts[entry->posting_start + impact_offset];
        trace->decoded_postings++;
        scores[doc_ord] += weight * (double)impact;
        if (!seen[doc_ord] && scores[doc_ord] > 0.0)
        {
            seen[doc_ord] = 1u;
            (*seen_count)++;
        }
        impact_offset++;
    }
    if (impact_offset != entry->posting_count)
    {
        die("entry posting mask underrran impact slice");
    }
}

static void score_block_plan(
    const Payload *payload,
    uint32_t block_id,
    const BlockPlanRef *plan_refs,
    const uint32_t *block_ref_heads,
    double *scores,
    uint8_t *seen,
    uint32_t *seen_count,
    QueryTrace *trace)
{
    for (
        uint32_t ref_index = block_ref_heads[block_id];
        ref_index != PLAN_REF_NONE;
        ref_index = plan_refs[ref_index].next)
    {
        const BlockPlanRef *ref = &plan_refs[ref_index];
        const EntryRow *entry = &payload->entries[ref->entry_index];

        trace->posting_slice_hits++;
        score_entry_postings(
            payload,
            entry,
            ref->weight,
            scores,
            seen,
            seen_count,
            trace);
    }
}

static uint32_t find_worst_topk_index(
    const Payload *payload,
    const ScoreRow *top_rows,
    uint32_t top_count)
{
    uint32_t worst = 0;

    for (uint32_t i = 1; i < top_count; i++)
    {
        if (compare_score_row_with_docs(&top_rows[i], &top_rows[worst], payload) > 0)
        {
            worst = i;
        }
    }
    return worst;
}

static double current_threshold(
    const Payload *payload,
    const ScoreRow *top_rows,
    uint32_t top_count,
    uint32_t top_k)
{
    if (top_k == 0u || top_count < top_k)
    {
        return -INFINITY;
    }
    return top_rows[
        find_worst_topk_index(payload, top_rows, top_count)
    ].score;
}

static void consider_topk_row(
    const Payload *payload,
    ScoreRow *top_rows,
    uint32_t *top_count,
    uint32_t top_k,
    uint32_t doc_ord,
    double score)
{
    ScoreRow candidate;
    uint32_t worst;

    if (top_k == 0u || score <= 0.0)
    {
        return;
    }
    candidate.doc_ord = doc_ord;
    candidate.score = score;
    if (*top_count < top_k)
    {
        top_rows[*top_count] = candidate;
        (*top_count)++;
        return;
    }
    worst = find_worst_topk_index(payload, top_rows, *top_count);
    if (compare_score_row_with_docs(&candidate, &top_rows[worst], payload) < 0)
    {
        top_rows[worst] = candidate;
    }
}

static void update_topk_from_block(
    const Payload *payload,
    uint32_t block_id,
    const double *scores,
    const uint8_t *seen,
    ScoreRow *top_rows,
    uint32_t *top_count,
    uint32_t top_k)
{
    uint32_t first_doc_ord = block_id * payload->micro_block_size;
    uint32_t doc_count = block_doc_count(payload, block_id);

    for (uint32_t i = 0; i < doc_count; i++)
    {
        uint32_t doc_ord = first_doc_ord + i;
        if (seen[doc_ord])
        {
            consider_topk_row(
                payload,
                top_rows,
                top_count,
                top_k,
                doc_ord,
                scores[doc_ord]);
        }
    }
}

static int posting_better(
    const Payload *payload,
    const PostingCandidate *left,
    const PostingCandidate *right)
{
    uint32_t left_tie = payload->docs[left->doc_ord].tie_ord;
    uint32_t right_tie = payload->docs[right->doc_ord].tie_ord;

    if (left->impact > right->impact)
    {
        return 1;
    }
    if (left->impact < right->impact)
    {
        return 0;
    }
    return left_tie < right_tie;
}

static uint32_t find_worst_posting_index(
    const Payload *payload,
    const PostingCandidate *rows,
    uint32_t count)
{
    uint32_t worst = 0;

    for (uint32_t i = 1; i < count; i++)
    {
        if (posting_better(payload, &rows[worst], &rows[i]))
        {
            worst = i;
        }
    }
    return worst;
}

static void consider_top_posting(
    const Payload *payload,
    PostingCandidate *rows,
    uint32_t *count,
    uint32_t cap,
    uint32_t doc_ord,
    float impact)
{
    PostingCandidate candidate;
    uint32_t worst;

    if (cap == 0u || impact <= 0.0f)
    {
        return;
    }
    candidate.doc_ord = doc_ord;
    candidate.impact = impact;
    if (*count < cap)
    {
        rows[*count] = candidate;
        (*count)++;
        return;
    }
    worst = find_worst_posting_index(payload, rows, *count);
    if (posting_better(payload, &candidate, &rows[worst]))
    {
        rows[worst] = candidate;
    }
}

static void add_candidate_doc(
    uint32_t doc_ord,
    uint8_t *candidate_seen,
    uint32_t *candidate_docs,
    uint32_t *candidate_count)
{
    if (!candidate_seen[doc_ord])
    {
        candidate_seen[doc_ord] = 1u;
        candidate_docs[*candidate_count] = doc_ord;
        (*candidate_count)++;
    }
}

static void collect_candidates_for_dim(
    const Payload *payload,
    uint32_t dim,
    uint32_t postings_per_dim,
    uint8_t *candidate_seen,
    uint32_t *candidate_docs,
    uint32_t *candidate_count,
    ApproxTrace *trace)
{
    PostingCandidate *top_postings = NULL;
    uint32_t top_count = 0;
    const Range *range;

    if (dim > payload->max_global_dim_id)
    {
        return;
    }
    if (payload->impact_head_starts != NULL && postings_per_dim > 0u)
    {
        uint32_t start = payload->impact_head_starts[dim];
        uint32_t end = payload->impact_head_starts[dim + 1u];
        uint32_t count = end - start;

        if (count > postings_per_dim)
        {
            count = postings_per_dim;
        }
        trace->generator_entry_visits++;
        for (uint32_t i = 0; i < count; i++)
        {
            const ImpactHeadPair *pair = &payload->impact_heads[start + i];

            trace->generator_decoded_postings++;
            trace->candidate_postings++;
            add_candidate_doc(
                pair->doc_ord,
                candidate_seen,
                candidate_docs,
                candidate_count);
        }
        return;
    }
    range = &payload->entry_ranges[dim];
    if (postings_per_dim > 0u)
    {
        top_postings = xcalloc(postings_per_dim, sizeof(*top_postings));
    }

    trace->generator_entry_visits += range->count;
    for (uint32_t i = 0; i < range->count; i++)
    {
        const EntryRow *entry = &payload->entries[range->start + i];
        uint32_t impact_offset = 0;

        for (uint32_t local = 0; local < payload->micro_block_size; local++)
        {
            uint32_t bit = 1u << local;
            uint32_t doc_ord;
            float impact;

            if ((entry->doc_mask & bit) == 0u)
            {
                continue;
            }
            if (impact_offset >= entry->posting_count)
            {
                die("candidate generation overran impact slice");
            }
            doc_ord = (entry->block_id * payload->micro_block_size) + local;
            if (doc_ord >= payload->doc_count)
            {
                die("candidate generation doc_ord out of range");
            }
            impact = payload->impacts[entry->posting_start + impact_offset];
            trace->generator_decoded_postings++;
            if (postings_per_dim == 0u)
            {
                trace->candidate_postings++;
                add_candidate_doc(
                    doc_ord,
                    candidate_seen,
                    candidate_docs,
                    candidate_count);
            }
            else
            {
                consider_top_posting(
                    payload,
                    top_postings,
                    &top_count,
                    postings_per_dim,
                    doc_ord,
                    impact);
            }
            impact_offset++;
        }
        if (impact_offset != entry->posting_count)
        {
            die("candidate generation underrran impact slice");
        }
    }

    for (uint32_t i = 0; i < top_count; i++)
    {
        trace->candidate_postings++;
        add_candidate_doc(
            top_postings[i].doc_ord,
            candidate_seen,
            candidate_docs,
            candidate_count);
    }
    free(top_postings);
}

static float lookup_doc_impact(
    const Payload *payload,
    uint32_t dim,
    uint32_t doc_ord,
    ApproxTrace *trace)
{
    uint32_t block_id;
    uint32_t local_ord;
    const Range *range;
    uint32_t left;
    uint32_t right;

    if (dim > payload->max_global_dim_id || doc_ord >= payload->doc_count)
    {
        return 0.0f;
    }
    block_id = payload->docs[doc_ord].block_id;
    local_ord = doc_ord - (block_id * payload->micro_block_size);
    if (local_ord >= payload->micro_block_size)
    {
        die("doc_ord is outside its micro-block");
    }
    range = &payload->entry_ranges[dim];
    left = range->start;
    right = range->start + range->count;
    while (left < right)
    {
        uint32_t middle = left + ((right - left) / 2u);
        const EntryRow *entry = &payload->entries[middle];

        trace->rerank_binary_steps++;
        if (entry->block_id < block_id)
        {
            left = middle + 1u;
        }
        else
        {
            right = middle;
        }
    }
    if (left >= range->start + range->count)
    {
        return 0.0f;
    }
    if (payload->entries[left].block_id != block_id)
    {
        return 0.0f;
    }

    {
        const EntryRow *entry = &payload->entries[left];
        uint32_t impact_offset = 0;

        trace->rerank_slice_hits++;
        for (uint32_t local = 0; local < payload->micro_block_size; local++)
        {
            uint32_t bit = 1u << local;

            if ((entry->doc_mask & bit) == 0u)
            {
                continue;
            }
            if (impact_offset >= entry->posting_count)
            {
                die("rerank lookup overran impact slice");
            }
            if (local == local_ord)
            {
                trace->rerank_score_terms++;
                return payload->impacts[entry->posting_start + impact_offset];
            }
            impact_offset++;
        }
    }
    return 0.0f;
}

static double score_doc_vector(
    const Payload *payload,
    const QueryRow *query,
    uint32_t doc_ord,
    ApproxTrace *trace)
{
    uint32_t doc_index;
    uint32_t query_index = 0;
    uint32_t start;
    uint32_t end;
    double score = 0.0;

    if (payload->doc_vector_starts == NULL)
    {
        return -1.0;
    }
    if (doc_ord >= payload->doc_count)
    {
        die("doc vector scoring doc_ord out of range");
    }
    start = payload->doc_vector_starts[doc_ord];
    end = payload->doc_vector_starts[doc_ord + 1u];
    doc_index = start;
    while (doc_index < end && query_index < query->dim_count)
    {
        const DocVectorPair *pair = &payload->doc_vectors[doc_index];
        const QueryDim *dim = &query->dims[query_index];

        trace->rerank_doc_terms++;
        if (pair->global_dim_id < dim->global_dim_id)
        {
            doc_index++;
        }
        else if (pair->global_dim_id > dim->global_dim_id)
        {
            query_index++;
        }
        else
        {
            score += (double)dim->query_weight * (double)pair->impact;
            trace->rerank_score_terms++;
            doc_index++;
            query_index++;
        }
    }
    return score;
}

static ScoreRow *collect_ranked_rows(
    const Payload *payload,
    const double *scores,
    const uint8_t *seen,
    uint32_t seen_count)
{
    ScoreRow *rows = xcalloc(seen_count, sizeof(*rows));
    uint32_t out = 0;

    for (uint32_t doc_ord = 0; doc_ord < payload->doc_count; doc_ord++)
    {
        if (seen[doc_ord] && scores[doc_ord] > 0.0)
        {
            rows[out].doc_ord = doc_ord;
            rows[out].score = scores[doc_ord];
            out++;
        }
    }
    g_sort_payload = payload;
    qsort(rows, out, sizeof(*rows), compare_score_row);
    return rows;
}

static int run_query(
    const Payload *payload,
    const QueryRow *query,
    QueryTrace *trace)
{
    BlockBound *bounds = xcalloc(payload->block_count, sizeof(*bounds));
    ScoreRow *top_rows = xcalloc(payload->top_k, sizeof(*top_rows));
    double *scores = xcalloc(payload->doc_count, sizeof(*scores));
    uint8_t *seen = xcalloc(payload->doc_count, sizeof(*seen));
    uint32_t plan_ref_capacity = count_query_plan_refs(payload, query);
    BlockPlanRef *plan_refs = xcalloc(plan_ref_capacity, sizeof(*plan_refs));
    uint32_t *block_ref_heads = xcalloc(
        payload->block_count,
        sizeof(*block_ref_heads));
    uint32_t bound_count;
    uint32_t plan_ref_count = 0;
    uint32_t seen_count = 0;
    uint32_t top_count = 0;
    uint32_t top_k = payload->top_k;
    int ok = 1;

    for (uint32_t i = 0; i < payload->block_count; i++)
    {
        block_ref_heads[i] = PLAN_REF_NONE;
    }
    memset(trace, 0, sizeof(*trace));
    trace->query_terms = query->dim_count;
    bound_count = build_block_bounds(
        payload,
        query,
        bounds,
        plan_refs,
        block_ref_heads,
        &plan_ref_count,
        trace);
    qsort(bounds, bound_count, sizeof(*bounds), compare_block_bound);
    trace->positive_blocks = bound_count;
    if (plan_ref_count != plan_ref_capacity)
    {
        die("query plan ref count changed during build");
    }

    for (uint32_t i = 0; i < bound_count; i++)
    {
        double threshold = current_threshold(
            payload,
            top_rows,
            top_count,
            top_k);
        if (seen_count >= top_k && bounds[i].upper_bound <= threshold)
        {
            break;
        }
        trace->opened_blocks++;
        trace->opened_docs += block_doc_count(payload, bounds[i].block_id);
        score_block_plan(
            payload,
            bounds[i].block_id,
            plan_refs,
            block_ref_heads,
            scores,
            seen,
            &seen_count,
            trace);
        update_topk_from_block(
            payload,
            bounds[i].block_id,
            scores,
            seen,
            top_rows,
            &top_count,
            top_k);
    }
    trace->scored_docs = seen_count;

    ScoreRow *rows = collect_ranked_rows(payload, scores, seen, seen_count);
    uint32_t result_count = seen_count < top_k ? seen_count : top_k;
    if (result_count != query->expected_count)
    {
        ok = 0;
    }
    else
    {
        for (uint32_t i = 0; i < result_count; i++)
        {
            if (rows[i].doc_ord != query->expected[i].doc_ord)
            {
                ok = 0;
                break;
            }
        }
    }
    if (!ok)
    {
        fprintf(stderr, "mismatch for query %s\n", query->query_id);
        fprintf(stderr, "expected:");
        for (uint32_t i = 0; i < query->expected_count; i++)
        {
            fprintf(stderr, " %u", query->expected[i].doc_ord);
        }
        fprintf(stderr, "\nactual:");
        for (uint32_t i = 0; i < result_count; i++)
        {
            fprintf(stderr, " %u", rows[i].doc_ord);
        }
        fprintf(stderr, "\n");
    }
    free(rows);
    free(block_ref_heads);
    free(plan_refs);
    free(seen);
    free(scores);
    free(top_rows);
    free(bounds);
    return ok;
}

static uint32_t topk_overlap_count(
    const ScoreRow *rows,
    uint32_t result_count,
    const QueryRow *query)
{
    uint32_t overlap = 0;

    for (uint32_t i = 0; i < result_count; i++)
    {
        for (uint32_t j = 0; j < query->expected_count; j++)
        {
            if (rows[i].doc_ord == query->expected[j].doc_ord)
            {
                overlap++;
                break;
            }
        }
    }
    return overlap;
}

static int rows_match_expected(
    const ScoreRow *rows,
    uint32_t result_count,
    const QueryRow *query)
{
    if (result_count != query->expected_count)
    {
        return 0;
    }
    for (uint32_t i = 0; i < result_count; i++)
    {
        if (rows[i].doc_ord != query->expected[i].doc_ord)
        {
            return 0;
        }
    }
    return 1;
}

static int run_approx_query(
    const Payload *payload,
    const QueryRow *query,
    const ReaderOptions *options,
    ApproxTrace *trace)
{
    QueryDim *selected = xcalloc(query->dim_count, sizeof(*selected));
    uint8_t *candidate_seen = xcalloc(payload->doc_count, sizeof(*candidate_seen));
    uint32_t *candidate_docs = xcalloc(
        payload->doc_count,
        sizeof(*candidate_docs));
    double *scores = xcalloc(payload->doc_count, sizeof(*scores));
    uint8_t *scored_seen = xcalloc(payload->doc_count, sizeof(*scored_seen));
    uint32_t selected_count;
    uint32_t candidate_count = 0;
    uint32_t scored_count = 0;
    uint32_t result_count;
    uint32_t denom;
    ScoreRow *rows;
    int ok;

    memset(trace, 0, sizeof(*trace));
    memcpy(selected, query->dims, query->dim_count * sizeof(*selected));
    qsort(selected, query->dim_count, sizeof(*selected), compare_query_dim_weight);
    selected_count = query->dim_count;
    if (
        options->approx_active_dims > 0u
        && options->approx_active_dims < selected_count)
    {
        selected_count = options->approx_active_dims;
    }
    trace->query_terms = query->dim_count;
    trace->selected_terms = selected_count;

    for (uint32_t i = 0; i < selected_count; i++)
    {
        collect_candidates_for_dim(
            payload,
            selected[i].global_dim_id,
            options->approx_postings_per_dim,
            candidate_seen,
            candidate_docs,
            &candidate_count,
            trace);
    }
    trace->candidate_docs = candidate_count;

    for (uint32_t i = 0; i < candidate_count; i++)
    {
        uint32_t doc_ord = candidate_docs[i];
        double score = score_doc_vector(payload, query, doc_ord, trace);

        if (score < 0.0)
        {
            score = 0.0;
            for (uint32_t q = 0; q < query->dim_count; q++)
            {
                float impact = lookup_doc_impact(
                    payload,
                    query->dims[q].global_dim_id,
                    doc_ord,
                    trace);
                if (impact > 0.0f)
                {
                    score += (double)query->dims[q].query_weight
                        * (double)impact;
                }
            }
        }
        if (score > 0.0)
        {
            scores[doc_ord] = score;
            scored_seen[doc_ord] = 1u;
            scored_count++;
        }
    }
    trace->scored_docs = scored_count;
    rows = collect_ranked_rows(payload, scores, scored_seen, scored_count);
    result_count = scored_count < payload->top_k ? scored_count : payload->top_k;
    ok = rows_match_expected(rows, result_count, query);
    trace->exact_match = ok ? 1u : 0u;
    denom = query->expected_count < payload->top_k
        ? query->expected_count
        : payload->top_k;
    if (denom > 0u)
    {
        trace->exact_overlap = (double)topk_overlap_count(
            rows,
            result_count,
            query) / (double)denom;
    }

    free(rows);
    free(scored_seen);
    free(scores);
    free(candidate_docs);
    free(candidate_seen);
    free(selected);
    return ok;
}

static void free_payload(Payload *payload)
{
    for (uint32_t i = 0; i < payload->query_count; i++)
    {
        free(payload->queries[i].query_id);
        free(payload->queries[i].dims);
        free(payload->queries[i].expected);
    }
    free(payload->docs);
    free(payload->dimensions);
    free(payload->entries);
    free(payload->impacts);
    free(payload->doc_vector_starts);
    free(payload->doc_vectors);
    free(payload->impact_head_starts);
    free(payload->impact_heads);
    free(payload->queries);
    free(payload->entry_ranges);
}

static uint32_t parse_u32_arg(const char *value, const char *name)
{
    char *end = NULL;
    unsigned long parsed;

    errno = 0;
    parsed = strtoul(value, &end, 10);
    if (errno != 0 || end == value || *end != '\0' || parsed > UINT32_MAX)
    {
        fprintf(stderr, "invalid %s: %s\n", name, value);
        exit(2);
    }
    return (uint32_t)parsed;
}

static ReaderOptions parse_options(int argc, char **argv)
{
    ReaderOptions options;

    memset(&options, 0, sizeof(options));
    if (argc < 2)
    {
        fprintf(
            stderr,
            "usage: %s payload.bin "
            "[--approx-active-dims N --approx-postings-per-dim N]\n",
            argv[0]);
        exit(2);
    }
    options.payload_path = argv[1];
    for (int i = 2; i < argc; i++)
    {
        if (strcmp(argv[i], "--approx-active-dims") == 0)
        {
            if (++i >= argc)
            {
                die("--approx-active-dims requires a value");
            }
            options.approximate = 1;
            options.approx_active_dims = parse_u32_arg(
                argv[i],
                "--approx-active-dims");
        }
        else if (strcmp(argv[i], "--approx-postings-per-dim") == 0)
        {
            if (++i >= argc)
            {
                die("--approx-postings-per-dim requires a value");
            }
            options.approximate = 1;
            options.approx_postings_per_dim = parse_u32_arg(
                argv[i],
                "--approx-postings-per-dim");
        }
        else
        {
            fprintf(stderr, "unknown option: %s\n", argv[i]);
            exit(2);
        }
    }
    return options;
}

int main(int argc, char **argv)
{
    ReaderOptions options = parse_options(argc, argv);
    Payload payload;
    uint32_t exact_matches = 0;
    uint32_t query_count;
    uint64_t opened_blocks = 0;
    uint64_t opened_docs = 0;
    uint64_t scored_docs = 0;
    uint64_t block_entry_visits = 0;
    uint64_t block_entry_binary_steps = 0;
    uint64_t posting_slice_hits = 0;
    uint64_t decoded_postings = 0;
    uint64_t selected_terms = 0;
    uint64_t candidate_docs = 0;
    uint64_t generator_entry_visits = 0;
    uint64_t generator_decoded_postings = 0;
    uint64_t candidate_postings = 0;
    uint64_t rerank_binary_steps = 0;
    uint64_t rerank_slice_hits = 0;
    uint64_t rerank_score_terms = 0;
    uint64_t rerank_doc_terms = 0;
    double exact_overlap = 0.0;

    load_payload(options.payload_path, &payload);
    query_count = payload.query_count;
    for (uint32_t i = 0; i < payload.query_count; i++)
    {
        if (options.approximate)
        {
            ApproxTrace trace;
            int ok = run_approx_query(
                &payload,
                &payload.queries[i],
                &options,
                &trace);
            if (ok)
            {
                exact_matches++;
            }
            selected_terms += trace.selected_terms;
            candidate_docs += trace.candidate_docs;
            scored_docs += trace.scored_docs;
            generator_entry_visits += trace.generator_entry_visits;
            generator_decoded_postings += trace.generator_decoded_postings;
            candidate_postings += trace.candidate_postings;
            rerank_binary_steps += trace.rerank_binary_steps;
            rerank_slice_hits += trace.rerank_slice_hits;
            rerank_score_terms += trace.rerank_score_terms;
            rerank_doc_terms += trace.rerank_doc_terms;
            exact_overlap += trace.exact_overlap;
        }
        else
        {
            QueryTrace trace;
            int ok = run_query(&payload, &payload.queries[i], &trace);
            if (ok)
            {
                exact_matches++;
            }
            opened_blocks += trace.opened_blocks;
            opened_docs += trace.opened_docs;
            scored_docs += trace.scored_docs;
            block_entry_visits += trace.block_entry_visits;
            block_entry_binary_steps += trace.block_entry_binary_steps;
            posting_slice_hits += trace.posting_slice_hits;
            decoded_postings += trace.decoded_postings;
        }
    }

    printf("queries=%u exact_matches=%u\n", payload.query_count, exact_matches);
    printf("approx_mode=%u\n", options.approximate ? 1u : 0u);
    printf("payload_version=%u\n", payload.version);
    printf("payload_bytes=%llu\n", (unsigned long long)payload.payload_bytes);
    printf("memory_bytes=%llu\n",
        (unsigned long long)payload_memory_bytes(&payload));
    printf("block_entries=%u postings=%u max_global_dim_id=%u\n",
        payload.entry_count,
        payload.posting_count,
        payload.max_global_dim_id);
    printf("doc_vector_pairs=%u\n", payload.doc_vector_pair_count);
    printf("impact_head_pairs=%u\n", payload.impact_head_pair_count);
    printf("impact_head_size=%u\n", payload.impact_head_size);
    if (payload.query_count > 0u)
    {
        double denom = (double)payload.query_count;
        if (options.approximate)
        {
            printf("mean_selected_terms=%.2f\n", (double)selected_terms / denom);
            printf("mean_candidate_docs=%.2f\n", (double)candidate_docs / denom);
            printf("mean_scored_docs=%.2f\n", (double)scored_docs / denom);
            printf("mean_exact_overlap=%.4f\n", exact_overlap / denom);
            printf("mean_generator_entry_visits=%.2f\n",
                (double)generator_entry_visits / denom);
            printf("mean_generator_decoded_postings=%.2f\n",
                (double)generator_decoded_postings / denom);
            printf("mean_candidate_postings=%.2f\n",
                (double)candidate_postings / denom);
            printf("mean_rerank_binary_steps=%.2f\n",
                (double)rerank_binary_steps / denom);
            printf("mean_rerank_slice_hits=%.2f\n",
                (double)rerank_slice_hits / denom);
            printf("mean_rerank_score_terms=%.2f\n",
                (double)rerank_score_terms / denom);
            printf("mean_rerank_doc_terms=%.2f\n",
                (double)rerank_doc_terms / denom);
        }
        else
        {
            printf("mean_opened_blocks=%.2f\n", (double)opened_blocks / denom);
            printf("mean_opened_docs=%.2f\n", (double)opened_docs / denom);
            printf("mean_scored_docs=%.2f\n", (double)scored_docs / denom);
            printf("mean_block_entry_visits=%.2f\n",
                (double)block_entry_visits / denom);
            printf("mean_block_entry_binary_steps=%.2f\n",
                (double)block_entry_binary_steps / denom);
            printf("mean_posting_slice_hits=%.2f\n",
                (double)posting_slice_hits / denom);
            printf("mean_decoded_postings=%.2f\n",
                (double)decoded_postings / denom);
        }
    }
    free_payload(&payload);
    return options.approximate || exact_matches == query_count ? 0 : 1;
}
