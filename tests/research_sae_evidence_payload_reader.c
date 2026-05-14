#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define EATMH_MAGIC "EATMH001"
#define EATMH_COMPACT_MAGIC "EATMH002"
#define EATMQ_MAGIC "EATMQ001"
#define EAT_VERSION 1u

typedef struct DocPair
{
    uint32_t atom_id;
    float impact;
} DocPair;

typedef struct HeadPair
{
    uint32_t doc_ord;
    float impact;
} HeadPair;

typedef struct QueryTerm
{
    uint32_t atom_id;
    float weight;
} QueryTerm;

typedef struct ExpectedRow
{
    uint32_t doc_ord;
    float score;
} ExpectedRow;

typedef struct QueryRow
{
    char *query_id;
    uint32_t term_count;
    uint32_t expected_count;
    QueryTerm *terms;
    ExpectedRow *expected;
} QueryRow;

typedef struct ScoreRow
{
    uint32_t doc_ord;
    double score;
} ScoreRow;

typedef struct Payload
{
    uint32_t head_size;
    uint32_t doc_count;
    uint32_t atom_count;
    uint32_t doc_pair_count;
    uint32_t head_pair_count;
    char **doc_ids;
    char **atoms;
    uint8_t *sources;
    uint32_t *doc_starts;
    DocPair *doc_pairs;
    uint32_t *head_starts;
    HeadPair *head_pairs;
} Payload;

typedef struct QuerySet
{
    uint32_t top_k;
    uint32_t query_count;
    QueryRow *queries;
} QuerySet;

typedef struct QueryStats
{
    uint32_t query_atom_hits;
    uint32_t head_visits;
    uint32_t candidate_docs;
    uint64_t postings_touched;
    uint64_t rerank_doc_terms;
    double elapsed_ms;
} QueryStats;

typedef enum RerankStrategy
{
    RERANK_SCAN,
    RERANK_MERGE,
    RERANK_SEEK
} RerankStrategy;

static const Payload *g_sort_payload = NULL;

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

static void *xmalloc(size_t size)
{
    void *ptr = malloc(size);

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
        die("unexpected end of file");
    }
}

static uint8_t read_u8(FILE *file)
{
    uint8_t value;

    read_exact(file, &value, sizeof(value));
    return value;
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

static double now_ms(void)
{
    struct timespec ts;

    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
    {
        die("clock_gettime failed");
    }
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0;
}

static int compare_score_row(const void *left_ptr, const void *right_ptr)
{
    const ScoreRow *left = (const ScoreRow *)left_ptr;
    const ScoreRow *right = (const ScoreRow *)right_ptr;
    const char *left_id = g_sort_payload->doc_ids[left->doc_ord];
    const char *right_id = g_sort_payload->doc_ids[right->doc_ord];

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

static void load_payload(const char *path, Payload *payload)
{
    FILE *file = fopen(path, "rb");
    char magic[8];
    uint32_t version;
    uint32_t previous_start;

    if (file == NULL)
    {
        fprintf(stderr, "failed to open %s: %s\n", path, strerror(errno));
        exit(1);
    }
    memset(payload, 0, sizeof(*payload));
    read_exact(file, magic, sizeof(magic));
    if (memcmp(magic, EATMH_MAGIC, sizeof(magic)) != 0
        && memcmp(magic, EATMH_COMPACT_MAGIC, sizeof(magic)) != 0)
    {
        die("invalid evidence payload magic");
    }
    version = read_u32(file);
    if (version != EAT_VERSION)
    {
        die("unsupported evidence payload version");
    }
    payload->head_size = read_u32(file);
    payload->doc_count = read_u32(file);
    payload->atom_count = read_u32(file);
    payload->doc_pair_count = read_u32(file);
    payload->head_pair_count = read_u32(file);
    payload->doc_ids = xcalloc(payload->doc_count, sizeof(*payload->doc_ids));
    for (uint32_t i = 0; i < payload->doc_count; i++)
    {
        payload->doc_ids[i] = read_string(file);
    }
    payload->atoms = xcalloc(payload->atom_count, sizeof(*payload->atoms));
    payload->sources = xcalloc(payload->atom_count, sizeof(*payload->sources));
    for (uint32_t i = 0; i < payload->atom_count; i++)
    {
        payload->sources[i] = read_u8(file);
        payload->atoms[i] = read_string(file);
    }
    payload->doc_starts = xcalloc(
        (size_t)payload->doc_count + 1u,
        sizeof(*payload->doc_starts));
    previous_start = 0;
    for (uint32_t i = 0; i <= payload->doc_count; i++)
    {
        uint32_t start = read_u32(file);

        if (start < previous_start || start > payload->doc_pair_count)
        {
            die("doc start out of bounds");
        }
        payload->doc_starts[i] = start;
        previous_start = start;
    }
    if (payload->doc_starts[payload->doc_count] != payload->doc_pair_count)
    {
        die("doc starts do not cover doc pairs");
    }
    payload->doc_pairs = xcalloc(
        payload->doc_pair_count,
        sizeof(*payload->doc_pairs));
    for (uint32_t i = 0; i < payload->doc_pair_count; i++)
    {
        payload->doc_pairs[i].atom_id = read_u32(file);
        payload->doc_pairs[i].impact = read_f32(file);
        if (payload->doc_pairs[i].atom_id >= payload->atom_count)
        {
            die("doc atom id out of bounds");
        }
    }
    payload->head_starts = xcalloc(
        (size_t)payload->atom_count + 1u,
        sizeof(*payload->head_starts));
    previous_start = 0;
    for (uint32_t i = 0; i <= payload->atom_count; i++)
    {
        uint32_t start = read_u32(file);

        if (start < previous_start || start > payload->head_pair_count)
        {
            die("head start out of bounds");
        }
        payload->head_starts[i] = start;
        previous_start = start;
    }
    if (payload->head_starts[payload->atom_count] != payload->head_pair_count)
    {
        die("head starts do not cover head pairs");
    }
    payload->head_pairs = xcalloc(
        payload->head_pair_count,
        sizeof(*payload->head_pairs));
    for (uint32_t i = 0; i < payload->head_pair_count; i++)
    {
        payload->head_pairs[i].doc_ord = read_u32(file);
        payload->head_pairs[i].impact = read_f32(file);
        if (payload->head_pairs[i].doc_ord >= payload->doc_count)
        {
            die("head doc_ord out of bounds");
        }
    }
    if (fgetc(file) != EOF)
    {
        die("payload has trailing bytes");
    }
    fclose(file);
}

static void load_queries(const char *path, const Payload *payload, QuerySet *queries)
{
    FILE *file = fopen(path, "rb");
    char magic[8];
    uint32_t version;

    if (file == NULL)
    {
        fprintf(stderr, "failed to open %s: %s\n", path, strerror(errno));
        exit(1);
    }
    memset(queries, 0, sizeof(*queries));
    read_exact(file, magic, sizeof(magic));
    if (memcmp(magic, EATMQ_MAGIC, sizeof(magic)) != 0)
    {
        die("invalid evidence query magic");
    }
    version = read_u32(file);
    if (version != EAT_VERSION)
    {
        die("unsupported evidence query version");
    }
    queries->top_k = read_u32(file);
    queries->query_count = read_u32(file);
    queries->queries = xcalloc(
        queries->query_count,
        sizeof(*queries->queries));
    for (uint32_t i = 0; i < queries->query_count; i++)
    {
        QueryRow *query = &queries->queries[i];

        query->query_id = read_string(file);
        query->term_count = read_u32(file);
        query->expected_count = read_u32(file);
        query->terms = xcalloc(query->term_count, sizeof(*query->terms));
        query->expected = xcalloc(
            query->expected_count,
            sizeof(*query->expected));
        for (uint32_t j = 0; j < query->term_count; j++)
        {
            query->terms[j].atom_id = read_u32(file);
            query->terms[j].weight = read_f32(file);
            if (query->terms[j].atom_id >= payload->atom_count)
            {
                die("query atom id out of bounds");
            }
        }
        for (uint32_t j = 0; j < query->expected_count; j++)
        {
            query->expected[j].doc_ord = read_u32(file);
            query->expected[j].score = read_f32(file);
            if (query->expected[j].doc_ord >= payload->doc_count)
            {
                die("expected doc_ord out of bounds");
            }
        }
    }
    if (fgetc(file) != EOF)
    {
        die("query file has trailing bytes");
    }
    fclose(file);
}

static double score_doc_scan(
    const Payload *payload,
    const QueryRow *query,
    uint32_t doc_ord,
    float *query_weights,
    QueryStats *stats)
{
    uint32_t start = payload->doc_starts[doc_ord];
    uint32_t end = payload->doc_starts[doc_ord + 1u];
    double score = 0.0;

    stats->rerank_doc_terms += (uint64_t)(end - start);
    for (uint32_t i = start; i < end; i++)
    {
        DocPair *pair = &payload->doc_pairs[i];
        float weight = query_weights[pair->atom_id];

        if (weight != 0.0f)
        {
            score += (double)weight * (double)pair->impact;
        }
    }
    (void)query;
    return score;
}

static double score_doc_seek(
    const Payload *payload,
    const QueryRow *query,
    uint32_t doc_ord,
    QueryStats *stats)
{
    uint32_t start = payload->doc_starts[doc_ord];
    uint32_t end = payload->doc_starts[doc_ord + 1u];
    double score = 0.0;

    for (uint32_t q = 0; q < query->term_count; q++)
    {
        uint32_t atom_id = query->terms[q].atom_id;
        uint32_t lo = start;
        uint32_t hi = end;

        while (lo < hi)
        {
            uint32_t mid = lo + (hi - lo) / 2u;
            uint32_t mid_atom = payload->doc_pairs[mid].atom_id;

            stats->rerank_doc_terms++;
            if (mid_atom < atom_id)
            {
                lo = mid + 1u;
            }
            else
            {
                hi = mid;
            }
        }
        if (lo < end && payload->doc_pairs[lo].atom_id == atom_id)
        {
            score += (double)query->terms[q].weight
                * (double)payload->doc_pairs[lo].impact;
        }
    }
    return score;
}

static double score_doc_merge(
    const Payload *payload,
    const QueryRow *query,
    uint32_t doc_ord,
    QueryStats *stats)
{
    uint32_t doc_index = payload->doc_starts[doc_ord];
    uint32_t doc_end = payload->doc_starts[doc_ord + 1u];
    uint32_t query_index = 0;
    double score = 0.0;

    while (doc_index < doc_end && query_index < query->term_count)
    {
        const DocPair *pair = &payload->doc_pairs[doc_index];
        const QueryTerm *term = &query->terms[query_index];

        stats->rerank_doc_terms++;
        if (pair->atom_id < term->atom_id)
        {
            doc_index++;
        }
        else if (pair->atom_id > term->atom_id)
        {
            query_index++;
        }
        else
        {
            score += (double)term->weight * (double)pair->impact;
            doc_index++;
            query_index++;
        }
    }
    return score;
}

static uint32_t execute_query(
    const Payload *payload,
    const QueryRow *query,
    RerankStrategy strategy,
    ScoreRow *rows,
    QueryStats *stats)
{
    uint8_t *seen = xcalloc(payload->doc_count, sizeof(*seen));
    uint32_t *candidates = xcalloc(payload->doc_count, sizeof(*candidates));
    float *query_weights = NULL;
    uint32_t candidate_count = 0;
    uint32_t out_count = 0;
    double started = now_ms();

    memset(stats, 0, sizeof(*stats));
    if (strategy == RERANK_SCAN)
    {
        query_weights = xcalloc(payload->atom_count, sizeof(*query_weights));
    }
    for (uint32_t q = 0; q < query->term_count; q++)
    {
        uint32_t atom_id = query->terms[q].atom_id;
        uint32_t start = payload->head_starts[atom_id];
        uint32_t end = payload->head_starts[atom_id + 1u];

        stats->query_atom_hits++;
        stats->head_visits++;
        stats->postings_touched += (uint64_t)(end - start);
        if (query_weights != NULL)
        {
            query_weights[atom_id] = query->terms[q].weight;
        }
        for (uint32_t i = start; i < end; i++)
        {
            uint32_t doc_ord = payload->head_pairs[i].doc_ord;

            if (!seen[doc_ord])
            {
                seen[doc_ord] = 1u;
                candidates[candidate_count++] = doc_ord;
            }
        }
    }
    for (uint32_t i = 0; i < candidate_count; i++)
    {
        uint32_t doc_ord = candidates[i];
        double score;

        if (strategy == RERANK_SCAN)
        {
            score = score_doc_scan(
                payload,
                query,
                doc_ord,
                query_weights,
                stats);
        }
        else if (strategy == RERANK_MERGE)
        {
            score = score_doc_merge(payload, query, doc_ord, stats);
        }
        else
        {
            score = score_doc_seek(payload, query, doc_ord, stats);
        }

        if (score > 0.0)
        {
            rows[out_count].doc_ord = doc_ord;
            rows[out_count].score = score;
            out_count++;
        }
    }
    g_sort_payload = payload;
    qsort(rows, out_count, sizeof(*rows), compare_score_row);
    stats->candidate_docs = candidate_count;
    stats->elapsed_ms = now_ms() - started;
    free(seen);
    free(candidates);
    free(query_weights);
    return out_count;
}

static RerankStrategy parse_strategy(const char *value)
{
    if (strcmp(value, "scan") == 0)
    {
        return RERANK_SCAN;
    }
    if (strcmp(value, "merge") == 0)
    {
        return RERANK_MERGE;
    }
    if (strcmp(value, "seek") == 0)
    {
        return RERANK_SEEK;
    }
    die("strategy must be scan, merge, or seek");
    return RERANK_SCAN;
}

static const char *strategy_name(RerankStrategy strategy)
{
    if (strategy == RERANK_SCAN)
    {
        return "scan";
    }
    if (strategy == RERANK_MERGE)
    {
        return "merge";
    }
    return "seek";
}

int main(int argc, char **argv)
{
    Payload payload;
    QuerySet queries;
    RerankStrategy strategy;
    ScoreRow *rows;
    uint32_t exact_queries = 0;
    double max_score_delta = 0.0;
    double total_ms = 0.0;
    uint64_t total_touched = 0;
    uint64_t total_candidates = 0;
    uint64_t total_rerank_terms = 0;
    uint64_t total_query_hits = 0;
    uint32_t top_k;

    if (argc != 4)
    {
        fprintf(
            stderr,
            "usage: %s PAYLOAD.bin QUERIES.bin scan|merge|seek\n",
            argv[0]);
        return 2;
    }
    load_payload(argv[1], &payload);
    load_queries(argv[2], &payload, &queries);
    strategy = parse_strategy(argv[3]);
    rows = xmalloc((size_t)payload.doc_count * sizeof(*rows));
    top_k = queries.top_k;
    for (uint32_t i = 0; i < queries.query_count; i++)
    {
        QueryRow *query = &queries.queries[i];
        QueryStats stats;
        uint32_t row_count = execute_query(&payload, query, strategy, rows, &stats);
        uint32_t limit = query->expected_count;
        int exact = 1;

        if (limit > top_k)
        {
            limit = top_k;
        }
        if (limit > row_count)
        {
            exact = 0;
        }
        for (uint32_t j = 0; j < limit && j < row_count; j++)
        {
            double delta = fabs(rows[j].score - (double)query->expected[j].score);

            if (rows[j].doc_ord != query->expected[j].doc_ord)
            {
                exact = 0;
            }
            if (delta > max_score_delta)
            {
                max_score_delta = delta;
            }
        }
        if (exact)
        {
            exact_queries++;
        }
        total_ms += stats.elapsed_ms;
        total_touched += stats.postings_touched;
        total_candidates += stats.candidate_docs;
        total_rerank_terms += stats.rerank_doc_terms;
        total_query_hits += stats.query_atom_hits;
    }
    printf(
        "queries=%u exact=%u exact_ratio=%.6f strategy=%s "
        "mean_ms=%.6f mean_query_hits=%.6f "
        "mean_postings_touched=%.6f mean_candidate_docs=%.6f "
        "mean_rerank_doc_terms=%.6f max_score_delta=%.9f\n",
        queries.query_count,
        exact_queries,
        queries.query_count == 0u
            ? 0.0
            : (double)exact_queries / (double)queries.query_count,
        strategy_name(strategy),
        queries.query_count == 0u ? 0.0 : total_ms / queries.query_count,
        queries.query_count == 0u
            ? 0.0
            : (double)total_query_hits / (double)queries.query_count,
        queries.query_count == 0u
            ? 0.0
            : (double)total_touched / (double)queries.query_count,
        queries.query_count == 0u
            ? 0.0
            : (double)total_candidates / (double)queries.query_count,
        queries.query_count == 0u
            ? 0.0
            : (double)total_rerank_terms / (double)queries.query_count,
        max_score_delta);
    free(rows);
    return exact_queries == queries.query_count ? 0 : 1;
}
