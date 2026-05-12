#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SBMX_MAGIC "SBMXP001"
#define SBMX_VERSION 1u

typedef struct DocRow
{
    uint32_t doc_ord;
    uint32_t block_id;
    char *document_id;
} DocRow;

typedef struct BlockRow
{
    uint32_t block_id;
    uint32_t first_doc_ord;
    uint32_t doc_count;
} BlockRow;

typedef struct DimensionRow
{
    uint32_t global_dim_id;
    uint32_t source_dim_id;
    uint32_t doc_freq;
    uint32_t posting_count;
    uint32_t block_entry_count;
} DimensionRow;

typedef struct BlockEntry
{
    uint32_t global_dim_id;
    uint32_t block_id;
    float max_impact;
    uint64_t posting_start;
    uint32_t posting_count;
} BlockEntry;

typedef struct PostingRow
{
    uint32_t global_dim_id;
    uint32_t block_id;
    uint32_t doc_ord;
    float impact;
    uint64_t posting_ord;
} PostingRow;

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
    uint32_t top_k;
    uint32_t doc_count;
    uint32_t block_count;
    uint32_t dimension_count;
    uint32_t block_entry_count;
    uint32_t posting_count;
    uint32_t query_dim_count;
    uint32_t query_count;
    uint32_t expected_count;
    DocRow *docs;
    BlockRow *blocks;
    DimensionRow *dimensions;
    BlockEntry *block_entries;
    PostingRow *postings;
    QueryRow *queries;
    uint32_t max_global_dim_id;
    Range *block_entry_ranges;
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

static void read_exact(FILE *file, void *ptr, size_t size)
{
    if (fread(ptr, 1, size, file) != size)
    {
        die("unexpected end of payload");
    }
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

static uint64_t read_u64(FILE *file)
{
    uint8_t bytes[8];
    read_exact(file, bytes, sizeof(bytes));
    return ((uint64_t)bytes[0])
        | ((uint64_t)bytes[1] << 8)
        | ((uint64_t)bytes[2] << 16)
        | ((uint64_t)bytes[3] << 24)
        | ((uint64_t)bytes[4] << 32)
        | ((uint64_t)bytes[5] << 40)
        | ((uint64_t)bytes[6] << 48)
        | ((uint64_t)bytes[7] << 56);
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

static void build_lookup_ranges(Payload *payload)
{
    uint32_t last_dim = 0;
    uint32_t last_block = 0;
    uint8_t have_last = 0;

    for (uint32_t i = 0; i < payload->dimension_count; i++)
    {
        if (payload->dimensions[i].global_dim_id > payload->max_global_dim_id)
        {
            payload->max_global_dim_id = payload->dimensions[i].global_dim_id;
        }
    }
    for (uint32_t i = 0; i < payload->block_entry_count; i++)
    {
        if (payload->block_entries[i].global_dim_id > payload->max_global_dim_id)
        {
            payload->max_global_dim_id = payload->block_entries[i].global_dim_id;
        }
    }
    for (uint32_t i = 0; i < payload->posting_count; i++)
    {
        if (payload->postings[i].global_dim_id > payload->max_global_dim_id)
        {
            payload->max_global_dim_id = payload->postings[i].global_dim_id;
        }
    }
    for (uint32_t i = 0; i < payload->query_count; i++)
    {
        QueryRow *query = &payload->queries[i];
        for (uint32_t j = 0; j < query->dim_count; j++)
        {
            if (query->dims[j].global_dim_id > payload->max_global_dim_id)
            {
                payload->max_global_dim_id = query->dims[j].global_dim_id;
            }
        }
    }

    payload->block_entry_ranges = xcalloc(
        (size_t)payload->max_global_dim_id + 1u,
        sizeof(*payload->block_entry_ranges));
    for (uint32_t i = 0; i < payload->block_entry_count; i++)
    {
        BlockEntry *entry = &payload->block_entries[i];
        Range *range;

        if (entry->block_id >= payload->block_count)
        {
            die("block entry block_id out of range");
        }
        if (
            have_last
            && (
                entry->global_dim_id < last_dim
                || (
                    entry->global_dim_id == last_dim
                    && entry->block_id < last_block)))
        {
            die("block entries must be sorted by dimension and block");
        }
        range = &payload->block_entry_ranges[entry->global_dim_id];
        if (range->count == 0u)
        {
            range->start = i;
        }
        range->count++;
        last_dim = entry->global_dim_id;
        last_block = entry->block_id;
        have_last = 1u;
        if (entry->posting_start + entry->posting_count > payload->posting_count)
        {
            die("block entry posting slice out of range");
        }
    }
}

static uint64_t payload_memory_bytes(const Payload *payload)
{
    uint64_t total = 0;

    total += (uint64_t)payload->doc_count * sizeof(*payload->docs);
    total += (uint64_t)payload->block_count * sizeof(*payload->blocks);
    total += (uint64_t)payload->dimension_count * sizeof(*payload->dimensions);
    total += (uint64_t)payload->block_entry_count
        * sizeof(*payload->block_entries);
    total += (uint64_t)payload->posting_count * sizeof(*payload->postings);
    total += (uint64_t)payload->query_count * sizeof(*payload->queries);
    total += ((uint64_t)payload->max_global_dim_id + 1u)
        * sizeof(*payload->block_entry_ranges);
    for (uint32_t i = 0; i < payload->doc_count; i++)
    {
        total += strlen(payload->docs[i].document_id) + 1u;
    }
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
    const char *left_id = payload->docs[left->doc_ord].document_id;
    const char *right_id = payload->docs[right->doc_ord].document_id;
    if (left->score > right->score)
    {
        return -1;
    }
    if (left->score < right->score)
    {
        return 1;
    }
    return strcmp(left_id, right_id);
}

static const Payload *g_sort_payload = NULL;

static int compare_score_row(const void *left_ptr, const void *right_ptr)
{
    const ScoreRow *left = (const ScoreRow *)left_ptr;
    const ScoreRow *right = (const ScoreRow *)right_ptr;
    return compare_score_row_with_docs(left, right, g_sort_payload);
}

static void load_payload(const char *path, Payload *payload)
{
    FILE *file = fopen(path, "rb");
    char magic[8];
    uint32_t version;

    if (file == NULL)
    {
        fprintf(stderr, "failed to open %s: %s\n", path, strerror(errno));
        exit(1);
    }
    memset(payload, 0, sizeof(*payload));
    read_exact(file, magic, sizeof(magic));
    if (memcmp(magic, SBMX_MAGIC, sizeof(magic)) != 0)
    {
        die("invalid payload magic");
    }
    version = read_u32(file);
    if (version != SBMX_VERSION)
    {
        die("unsupported payload version");
    }
    payload->top_k = read_u32(file);
    payload->doc_count = read_u32(file);
    payload->block_count = read_u32(file);
    payload->dimension_count = read_u32(file);
    payload->block_entry_count = read_u32(file);
    payload->posting_count = read_u32(file);
    payload->query_dim_count = read_u32(file);
    payload->query_count = read_u32(file);
    payload->expected_count = read_u32(file);

    payload->docs = xcalloc(payload->doc_count, sizeof(*payload->docs));
    for (uint32_t i = 0; i < payload->doc_count; i++)
    {
        uint32_t doc_ord = read_u32(file);
        if (doc_ord >= payload->doc_count)
        {
            die("doc_ord out of range");
        }
        payload->docs[doc_ord].doc_ord = doc_ord;
        payload->docs[doc_ord].block_id = read_u32(file);
        payload->docs[doc_ord].document_id = read_string(file);
    }

    payload->blocks = xcalloc(payload->block_count, sizeof(*payload->blocks));
    for (uint32_t i = 0; i < payload->block_count; i++)
    {
        uint32_t block_id = read_u32(file);
        if (block_id >= payload->block_count)
        {
            die("block_id out of range");
        }
        payload->blocks[block_id].block_id = block_id;
        payload->blocks[block_id].first_doc_ord = read_u32(file);
        payload->blocks[block_id].doc_count = read_u32(file);
    }

    payload->dimensions = xcalloc(
        payload->dimension_count,
        sizeof(*payload->dimensions));
    for (uint32_t i = 0; i < payload->dimension_count; i++)
    {
        DimensionRow *row = &payload->dimensions[i];
        row->global_dim_id = read_u32(file);
        row->source_dim_id = read_u32(file);
        row->doc_freq = read_u32(file);
        row->posting_count = read_u32(file);
        row->block_entry_count = read_u32(file);
    }

    payload->block_entries = xcalloc(
        payload->block_entry_count,
        sizeof(*payload->block_entries));
    for (uint32_t i = 0; i < payload->block_entry_count; i++)
    {
        BlockEntry *row = &payload->block_entries[i];
        row->global_dim_id = read_u32(file);
        row->block_id = read_u32(file);
        row->max_impact = read_f32(file);
        row->posting_start = read_u64(file);
        row->posting_count = read_u32(file);
    }

    payload->postings = xcalloc(
        payload->posting_count,
        sizeof(*payload->postings));
    for (uint32_t i = 0; i < payload->posting_count; i++)
    {
        PostingRow *row = &payload->postings[i];
        row->global_dim_id = read_u32(file);
        row->block_id = read_u32(file);
        row->doc_ord = read_u32(file);
        row->impact = read_f32(file);
        row->posting_ord = read_u64(file);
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

static const BlockEntry *find_block_entry(
    const Payload *payload,
    uint32_t global_dim_id,
    uint32_t block_id,
    uint64_t *binary_steps)
{
    const Range *range;
    uint32_t left;
    uint32_t right;

    if (global_dim_id > payload->max_global_dim_id)
    {
        return NULL;
    }
    range = &payload->block_entry_ranges[global_dim_id];
    left = range->start;
    right = range->start + range->count;
    while (left < right)
    {
        uint32_t mid = left + ((right - left) / 2u);
        const BlockEntry *entry = &payload->block_entries[mid];
        (*binary_steps)++;
        if (entry->block_id < block_id)
        {
            left = mid + 1u;
        }
        else
        {
            right = mid;
        }
    }
    if (left < range->start + range->count)
    {
        const BlockEntry *entry = &payload->block_entries[left];
        if (entry->block_id == block_id)
        {
            return entry;
        }
    }
    return NULL;
}

static uint32_t build_block_bounds(
    const Payload *payload,
    const QueryRow *query,
    BlockBound *bounds,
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
        range = &payload->block_entry_ranges[dim];
        trace->block_entry_visits += range->count;
        for (uint32_t i = 0; i < range->count; i++)
        {
            const BlockEntry *entry = &payload->block_entries[range->start + i];
            uint32_t block_id = entry->block_id;
            if (!seen_block[block_id])
            {
                seen_block[block_id] = 1u;
                bounds[bound_count].block_id = block_id;
                bounds[bound_count].upper_bound = 0.0;
                bound_count++;
            }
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

static void score_block(
    const Payload *payload,
    const QueryRow *query,
    uint32_t block_id,
    double *scores,
    uint8_t *seen,
    uint32_t *seen_count,
    QueryTrace *trace)
{
    for (uint32_t q = 0; q < query->dim_count; q++)
    {
        uint32_t dim = query->dims[q].global_dim_id;
        double weight = (double)query->dims[q].query_weight;
        const BlockEntry *entry = find_block_entry(
            payload,
            dim,
            block_id,
            &trace->block_entry_binary_steps);

        if (entry == NULL)
        {
            continue;
        }
        trace->posting_slice_hits++;
        for (uint32_t i = 0; i < entry->posting_count; i++)
        {
            uint64_t posting_index = entry->posting_start + i;
            const PostingRow *posting = &payload->postings[posting_index];

            if (
                posting->global_dim_id != dim
                || posting->block_id != block_id)
            {
                die("posting slice does not match block entry");
            }
            if (posting->doc_ord >= payload->doc_count)
            {
                die("posting doc_ord out of range");
            }
            trace->decoded_postings++;
            scores[posting->doc_ord] += weight * (double)posting->impact;
            if (!seen[posting->doc_ord] && scores[posting->doc_ord] > 0.0)
            {
                seen[posting->doc_ord] = 1u;
                (*seen_count)++;
            }
        }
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
    const BlockRow *block = &payload->blocks[block_id];
    uint32_t end = block->first_doc_ord + block->doc_count;

    if (end > payload->doc_count)
    {
        die("block document range out of bounds");
    }
    for (uint32_t doc_ord = block->first_doc_ord; doc_ord < end; doc_ord++)
    {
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
    uint32_t bound_count = 0;
    uint32_t seen_count = 0;
    uint32_t top_count = 0;
    uint32_t top_k = payload->top_k;
    int ok = 1;

    memset(trace, 0, sizeof(*trace));
    trace->query_terms = query->dim_count;
    bound_count = build_block_bounds(payload, query, bounds, trace);
    qsort(bounds, bound_count, sizeof(*bounds), compare_block_bound);
    trace->positive_blocks = bound_count;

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
        if (bounds[i].block_id >= payload->block_count)
        {
            die("bound block_id out of range");
        }
        trace->opened_docs += payload->blocks[bounds[i].block_id].doc_count;
        score_block(
            payload,
            query,
            bounds[i].block_id,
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
            fprintf(
                stderr,
                " %s",
                payload->docs[query->expected[i].doc_ord].document_id);
        }
        fprintf(stderr, "\nactual:");
        for (uint32_t i = 0; i < result_count; i++)
        {
            fprintf(stderr, " %s", payload->docs[rows[i].doc_ord].document_id);
        }
        fprintf(stderr, "\n");
    }
    free(rows);
    free(seen);
    free(scores);
    free(top_rows);
    free(bounds);
    return ok;
}

static void free_payload(Payload *payload)
{
    for (uint32_t i = 0; i < payload->doc_count; i++)
    {
        free(payload->docs[i].document_id);
    }
    for (uint32_t i = 0; i < payload->query_count; i++)
    {
        free(payload->queries[i].query_id);
        free(payload->queries[i].dims);
        free(payload->queries[i].expected);
    }
    free(payload->docs);
    free(payload->blocks);
    free(payload->dimensions);
    free(payload->block_entries);
    free(payload->postings);
    free(payload->queries);
    free(payload->block_entry_ranges);
}

int main(int argc, char **argv)
{
    Payload payload;
    uint32_t exact_matches = 0;
    uint32_t query_count = 0;
    uint64_t opened_blocks = 0;
    uint64_t opened_docs = 0;
    uint64_t scored_docs = 0;
    uint64_t block_entry_visits = 0;
    uint64_t block_entry_binary_steps = 0;
    uint64_t posting_slice_hits = 0;
    uint64_t decoded_postings = 0;

    if (argc != 2)
    {
        fprintf(stderr, "usage: %s payload.bin\n", argv[0]);
        return 2;
    }
    load_payload(argv[1], &payload);
    query_count = payload.query_count;
    for (uint32_t i = 0; i < payload.query_count; i++)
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

    printf("queries=%u exact_matches=%u\n", payload.query_count, exact_matches);
    printf("memory_bytes=%llu\n",
        (unsigned long long)payload_memory_bytes(&payload));
    printf("block_entries=%u postings=%u max_global_dim_id=%u\n",
        payload.block_entry_count,
        payload.posting_count,
        payload.max_global_dim_id);
    if (payload.query_count > 0u)
    {
        double denom = (double)payload.query_count;
        printf("mean_opened_blocks=%.2f\n", (double)opened_blocks / denom);
        printf("mean_opened_docs=%.2f\n", (double)opened_docs / denom);
        printf("mean_scored_docs=%.2f\n", (double)scored_docs / denom);
        printf("mean_block_entry_visits=%.2f\n",
            (double)block_entry_visits / denom);
        printf("mean_block_entry_binary_steps=%.2f\n",
            (double)block_entry_binary_steps / denom);
        printf("mean_posting_slice_hits=%.2f\n",
            (double)posting_slice_hits / denom);
        printf("mean_decoded_postings=%.2f\n", (double)decoded_postings / denom);
    }
    free_payload(&payload);
    return exact_matches == query_count ? 0 : 1;
}
