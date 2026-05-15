#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define UBMX_MAGIC "UBMXM001"
#define UBMX_VERSION 1u
#define SOURCE_BM25 1u
#define SOURCE_SAE 2u

typedef struct DocRow
{
    uint32_t doc_ord;
    uint32_t tie_ord;
} DocRow;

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

typedef struct ScorePart
{
    uint32_t doc_ord;
    double bm25_score;
    double sae_score;
    double final_score;
} ScorePart;

typedef struct CandidateScore
{
    uint32_t doc_ord;
    double score;
} CandidateScore;

typedef struct Payload
{
    uint32_t top_k;
    uint32_t doc_count;
    uint32_t query_count;
    uint32_t max_global_dim_id;
    uint32_t doc_vector_pair_count;
    uint32_t impact_head_pair_count;
    uint32_t query_dim_count;
    uint32_t expected_count;
    uint32_t sae_active_dims;
    uint32_t sae_postings_per_dim;
    uint32_t bm25_active_terms;
    uint32_t bm25_postings_per_term;
    uint32_t bm25_candidate_k;
    float bm25_weight;
    float sae_weight;
    uint64_t payload_bytes;
    DocRow *docs;
    uint8_t *dim_sources;
    uint32_t *doc_vector_starts;
    DocVectorPair *doc_vectors;
    uint32_t *impact_head_starts;
    ImpactHeadPair *impact_heads;
    QueryRow *queries;
} Payload;

typedef struct QueryTrace
{
    uint32_t query_terms;
    uint32_t selected_sae_terms;
    uint32_t bm25_terms;
    uint32_t sae_candidate_docs;
    uint32_t bm25_candidate_docs;
    uint32_t candidate_overlap_docs;
    uint32_t candidate_docs;
    uint32_t scored_docs;
    uint32_t exact_match;
    double exact_overlap;
    uint64_t sae_postings;
    uint64_t bm25_postings;
    uint64_t bm25_docs_touched;
    uint64_t rerank_doc_terms;
    uint64_t rerank_score_terms;
} QueryTrace;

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
    payload->payload_bytes = file_size(file);
    read_exact(file, magic, sizeof(magic));
    if (memcmp(magic, UBMX_MAGIC, sizeof(magic)) != 0)
    {
        die("invalid unified payload magic");
    }
    version = read_u32(file);
    if (version != UBMX_VERSION)
    {
        die("unsupported unified payload version");
    }
    payload->top_k = read_u32(file);
    payload->doc_count = read_u32(file);
    payload->query_count = read_u32(file);
    payload->max_global_dim_id = read_u32(file);
    payload->doc_vector_pair_count = read_u32(file);
    payload->impact_head_pair_count = read_u32(file);
    payload->query_dim_count = read_u32(file);
    payload->expected_count = read_u32(file);
    payload->sae_active_dims = read_u32(file);
    payload->sae_postings_per_dim = read_u32(file);
    payload->bm25_active_terms = read_u32(file);
    payload->bm25_postings_per_term = read_u32(file);
    payload->bm25_candidate_k = read_u32(file);
    payload->bm25_weight = read_f32(file);
    payload->sae_weight = read_f32(file);

    payload->docs = xcalloc(payload->doc_count, sizeof(*payload->docs));
    for (uint32_t i = 0; i < payload->doc_count; i++)
    {
        uint32_t doc_ord = read_u32(file);

        if (doc_ord >= payload->doc_count)
        {
            die("doc_ord out of range");
        }
        payload->docs[doc_ord].doc_ord = doc_ord;
        payload->docs[doc_ord].tie_ord = read_u32(file);
    }

    payload->dim_sources = xcalloc(
        (size_t)payload->max_global_dim_id + 1u,
        sizeof(*payload->dim_sources));
    for (uint32_t i = 0; i <= payload->max_global_dim_id; i++)
    {
        payload->dim_sources[i] = read_u8(file);
    }

    payload->doc_vector_starts = xcalloc(
        (size_t)payload->doc_count + 1u,
        sizeof(*payload->doc_vector_starts));
    payload->doc_vectors = xcalloc(
        payload->doc_vector_pair_count,
        sizeof(*payload->doc_vectors));
    previous_start = 0;
    for (uint32_t i = 0; i <= payload->doc_count; i++)
    {
        uint32_t start = read_u32(file);

        if (start < previous_start || start > payload->doc_vector_pair_count)
        {
            die("doc vector start out of bounds");
        }
        payload->doc_vector_starts[i] = start;
        previous_start = start;
    }
    for (uint32_t i = 0; i < payload->doc_vector_pair_count; i++)
    {
        payload->doc_vectors[i].global_dim_id = read_u32(file);
        payload->doc_vectors[i].impact = read_f32(file);
        if (payload->doc_vectors[i].global_dim_id
            > payload->max_global_dim_id)
        {
            die("doc vector dimension out of range");
        }
    }

    payload->impact_head_starts = xcalloc(
        (size_t)payload->max_global_dim_id + 2u,
        sizeof(*payload->impact_head_starts));
    payload->impact_heads = xcalloc(
        payload->impact_head_pair_count,
        sizeof(*payload->impact_heads));
    previous_start = 0;
    for (uint32_t i = 0; i <= payload->max_global_dim_id + 1u; i++)
    {
        uint32_t start = read_u32(file);

        if (start < previous_start || start > payload->impact_head_pair_count)
        {
            die("impact head start out of bounds");
        }
        payload->impact_head_starts[i] = start;
        previous_start = start;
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
            if (query->dims[j].global_dim_id > payload->max_global_dim_id)
            {
                die("query dimension out of range");
            }
        }
        for (uint32_t j = 0; j < query->expected_count; j++)
        {
            query->expected[j].doc_ord = read_u32(file);
            query->expected[j].score = read_f32(file);
            if (query->expected[j].doc_ord >= payload->doc_count)
            {
                die("expected doc_ord out of range");
            }
        }
    }
    if (fgetc(file) != EOF)
    {
        die("payload has trailing bytes");
    }
    fclose(file);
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

static float dimension_head_impact(const Payload *payload, uint32_t dim)
{
    uint32_t start;
    uint32_t end;

    if (dim > payload->max_global_dim_id)
    {
        return 0.0f;
    }
    start = payload->impact_head_starts[dim];
    end = payload->impact_head_starts[dim + 1u];
    if (start >= end)
    {
        return 0.0f;
    }
    return payload->impact_heads[start].impact;
}

static int compare_bm25_query_dim_head(
    const void *left_ptr,
    const void *right_ptr)
{
    const QueryDim *left = (const QueryDim *)left_ptr;
    const QueryDim *right = (const QueryDim *)right_ptr;
    float left_impact = dimension_head_impact(
        g_sort_payload,
        left->global_dim_id);
    float right_impact = dimension_head_impact(
        g_sort_payload,
        right->global_dim_id);

    if (left_impact > right_impact)
    {
        return -1;
    }
    if (left_impact < right_impact)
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

static int compare_candidate_score(
    const void *left_ptr,
    const void *right_ptr)
{
    const CandidateScore *left = (const CandidateScore *)left_ptr;
    const CandidateScore *right = (const CandidateScore *)right_ptr;
    uint32_t left_tie = g_sort_payload->docs[left->doc_ord].tie_ord;
    uint32_t right_tie = g_sort_payload->docs[right->doc_ord].tie_ord;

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

static int compare_score_part(const void *left_ptr, const void *right_ptr)
{
    const ScorePart *left = (const ScorePart *)left_ptr;
    const ScorePart *right = (const ScorePart *)right_ptr;
    uint32_t left_tie = g_sort_payload->docs[left->doc_ord].tie_ord;
    uint32_t right_tie = g_sort_payload->docs[right->doc_ord].tie_ord;

    if (left->final_score > right->final_score)
    {
        return -1;
    }
    if (left->final_score < right->final_score)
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

static void add_candidate_doc(
    uint32_t doc_ord,
    uint8_t *seen,
    uint32_t *docs,
    uint32_t *count)
{
    if (!seen[doc_ord])
    {
        seen[doc_ord] = 1u;
        docs[*count] = doc_ord;
        (*count)++;
    }
}

static uint32_t collect_sae_dims(
    const Payload *payload,
    const QueryRow *query,
    QueryDim *selected)
{
    uint32_t count = 0;

    for (uint32_t i = 0; i < query->dim_count; i++)
    {
        uint32_t dim = query->dims[i].global_dim_id;

        if (payload->dim_sources[dim] == SOURCE_SAE)
        {
            selected[count++] = query->dims[i];
        }
    }
    qsort(selected, count, sizeof(*selected), compare_query_dim_weight);
    if (payload->sae_active_dims > 0u && payload->sae_active_dims < count)
    {
        count = payload->sae_active_dims;
    }
    return count;
}

static uint32_t collect_bm25_dims(
    const Payload *payload,
    const QueryRow *query,
    QueryDim *selected)
{
    uint32_t count = 0;

    for (uint32_t i = 0; i < query->dim_count; i++)
    {
        uint32_t dim = query->dims[i].global_dim_id;

        if (payload->dim_sources[dim] == SOURCE_BM25)
        {
            selected[count++] = query->dims[i];
        }
    }
    g_sort_payload = payload;
    qsort(selected, count, sizeof(*selected), compare_bm25_query_dim_head);
    if (
        payload->bm25_active_terms > 0u
        && payload->bm25_active_terms < count)
    {
        count = payload->bm25_active_terms;
    }
    return count;
}

static void collect_sae_candidates(
    const Payload *payload,
    const QueryRow *query,
    uint8_t *sae_seen,
    uint32_t *sae_docs,
    uint32_t *sae_count,
    QueryTrace *trace)
{
    QueryDim *selected = xcalloc(query->dim_count, sizeof(*selected));
    uint32_t selected_count = collect_sae_dims(payload, query, selected);

    trace->selected_sae_terms = selected_count;
    for (uint32_t i = 0; i < selected_count; i++)
    {
        uint32_t dim = selected[i].global_dim_id;
        uint32_t start = payload->impact_head_starts[dim];
        uint32_t end = payload->impact_head_starts[dim + 1u];
        uint32_t count = end - start;

        if (count > payload->sae_postings_per_dim)
        {
            count = payload->sae_postings_per_dim;
        }
        for (uint32_t j = 0; j < count; j++)
        {
            const ImpactHeadPair *pair = &payload->impact_heads[start + j];

            trace->sae_postings++;
            add_candidate_doc(pair->doc_ord, sae_seen, sae_docs, sae_count);
        }
    }
    free(selected);
}

static void collect_bm25_candidates(
    const Payload *payload,
    const QueryRow *query,
    uint8_t *bm25_seen,
    uint32_t *bm25_docs,
    uint32_t *bm25_count,
    QueryTrace *trace)
{
    double *scores = xcalloc(payload->doc_count, sizeof(*scores));
    uint8_t *touched = xcalloc(payload->doc_count, sizeof(*touched));
    uint32_t *touched_docs = xcalloc(
        payload->doc_count,
        sizeof(*touched_docs));
    QueryDim *selected = xcalloc(query->dim_count, sizeof(*selected));
    CandidateScore *ranked;
    uint32_t touched_count = 0;
    uint32_t ranked_count = 0;
    uint32_t selected_count = collect_bm25_dims(payload, query, selected);

    trace->bm25_terms = selected_count;
    for (uint32_t i = 0; i < selected_count; i++)
    {
        uint32_t dim = selected[i].global_dim_id;
        uint32_t start;
        uint32_t end;
        uint32_t count;

        start = payload->impact_head_starts[dim];
        end = payload->impact_head_starts[dim + 1u];
        count = end - start;
        if (count > payload->bm25_postings_per_term)
        {
            count = payload->bm25_postings_per_term;
        }
        for (uint32_t j = 0; j < count; j++)
        {
            const ImpactHeadPair *pair = &payload->impact_heads[start + j];

            trace->bm25_postings++;
            if (!touched[pair->doc_ord])
            {
                touched[pair->doc_ord] = 1u;
                touched_docs[touched_count++] = pair->doc_ord;
            }
            scores[pair->doc_ord] += (double)selected[i].query_weight
                * (double)pair->impact;
        }
    }
    trace->bm25_docs_touched = touched_count;
    ranked = xcalloc(touched_count, sizeof(*ranked));
    for (uint32_t i = 0; i < touched_count; i++)
    {
        uint32_t doc_ord = touched_docs[i];

        if (scores[doc_ord] > 0.0)
        {
            ranked[ranked_count].doc_ord = doc_ord;
            ranked[ranked_count].score = scores[doc_ord];
            ranked_count++;
        }
    }
    g_sort_payload = payload;
    qsort(ranked, ranked_count, sizeof(*ranked), compare_candidate_score);
    if (ranked_count > payload->bm25_candidate_k)
    {
        ranked_count = payload->bm25_candidate_k;
    }
    for (uint32_t i = 0; i < ranked_count; i++)
    {
        add_candidate_doc(
            ranked[i].doc_ord,
            bm25_seen,
            bm25_docs,
            bm25_count);
    }
    free(ranked);
    free(selected);
    free(touched_docs);
    free(touched);
    free(scores);
}

static void score_doc_sources(
    const Payload *payload,
    const QueryRow *query,
    uint32_t doc_ord,
    double *bm25_score,
    double *sae_score,
    QueryTrace *trace)
{
    uint32_t doc_index = payload->doc_vector_starts[doc_ord];
    uint32_t doc_end = payload->doc_vector_starts[doc_ord + 1u];
    uint32_t query_index = 0;

    *bm25_score = 0.0;
    *sae_score = 0.0;
    while (doc_index < doc_end && query_index < query->dim_count)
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
            double contribution = (double)dim->query_weight
                * (double)pair->impact;

            if (payload->dim_sources[pair->global_dim_id] == SOURCE_BM25)
            {
                *bm25_score += contribution;
            }
            else if (payload->dim_sources[pair->global_dim_id] == SOURCE_SAE)
            {
                *sae_score += contribution;
            }
            trace->rerank_score_terms++;
            doc_index++;
            query_index++;
        }
    }
}

static uint32_t topk_overlap_count(
    const ScorePart *rows,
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
    const ScorePart *rows,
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

static int run_query(
    const Payload *payload,
    const QueryRow *query,
    QueryTrace *trace)
{
    uint8_t *sae_seen = xcalloc(payload->doc_count, sizeof(*sae_seen));
    uint8_t *bm25_seen = xcalloc(payload->doc_count, sizeof(*bm25_seen));
    uint8_t *candidate_seen = xcalloc(
        payload->doc_count,
        sizeof(*candidate_seen));
    uint32_t *sae_docs = xcalloc(payload->doc_count, sizeof(*sae_docs));
    uint32_t *bm25_docs = xcalloc(payload->doc_count, sizeof(*bm25_docs));
    uint32_t *candidate_docs = xcalloc(
        payload->doc_count,
        sizeof(*candidate_docs));
    ScorePart *scores = xcalloc(payload->doc_count, sizeof(*scores));
    uint32_t sae_count = 0;
    uint32_t bm25_count = 0;
    uint32_t candidate_count = 0;
    double max_bm25 = 0.0;
    double max_sae = 0.0;
    uint32_t result_count;
    int ok;

    memset(trace, 0, sizeof(*trace));
    trace->query_terms = query->dim_count;
    collect_sae_candidates(
        payload,
        query,
        sae_seen,
        sae_docs,
        &sae_count,
        trace);
    collect_bm25_candidates(
        payload,
        query,
        bm25_seen,
        bm25_docs,
        &bm25_count,
        trace);
    for (uint32_t i = 0; i < sae_count; i++)
    {
        add_candidate_doc(
            sae_docs[i],
            candidate_seen,
            candidate_docs,
            &candidate_count);
    }
    for (uint32_t i = 0; i < bm25_count; i++)
    {
        if (sae_seen[bm25_docs[i]])
        {
            trace->candidate_overlap_docs++;
        }
        add_candidate_doc(
            bm25_docs[i],
            candidate_seen,
            candidate_docs,
            &candidate_count);
    }
    trace->sae_candidate_docs = sae_count;
    trace->bm25_candidate_docs = bm25_count;
    trace->candidate_docs = candidate_count;

    for (uint32_t i = 0; i < candidate_count; i++)
    {
        uint32_t doc_ord = candidate_docs[i];

        scores[i].doc_ord = doc_ord;
        score_doc_sources(
            payload,
            query,
            doc_ord,
            &scores[i].bm25_score,
            &scores[i].sae_score,
            trace);
        if (scores[i].bm25_score > max_bm25)
        {
            max_bm25 = scores[i].bm25_score;
        }
        if (scores[i].sae_score > max_sae)
        {
            max_sae = scores[i].sae_score;
        }
    }
    for (uint32_t i = 0; i < candidate_count; i++)
    {
        if (max_bm25 > 0.0)
        {
            scores[i].final_score += payload->bm25_weight
                * scores[i].bm25_score / max_bm25;
        }
        if (max_sae > 0.0)
        {
            scores[i].final_score += payload->sae_weight
                * scores[i].sae_score / max_sae;
        }
    }
    g_sort_payload = payload;
    qsort(scores, candidate_count, sizeof(*scores), compare_score_part);
    result_count = candidate_count < payload->top_k
        ? candidate_count
        : payload->top_k;
    trace->scored_docs = candidate_count;
    ok = rows_match_expected(scores, result_count, query);
    trace->exact_match = ok ? 1u : 0u;
    if (query->expected_count > 0u)
    {
        uint32_t denom = query->expected_count < payload->top_k
            ? query->expected_count
            : payload->top_k;

        trace->exact_overlap = (double)topk_overlap_count(
            scores,
            result_count,
            query) / (double)denom;
    }

    free(scores);
    free(candidate_docs);
    free(bm25_docs);
    free(sae_docs);
    free(candidate_seen);
    free(bm25_seen);
    free(sae_seen);
    return ok;
}

static uint64_t payload_memory_bytes(const Payload *payload)
{
    uint64_t total = 0;

    total += (uint64_t)payload->doc_count * sizeof(*payload->docs);
    total += ((uint64_t)payload->max_global_dim_id + 1u)
        * sizeof(*payload->dim_sources);
    total += ((uint64_t)payload->doc_count + 1u)
        * sizeof(*payload->doc_vector_starts);
    total += (uint64_t)payload->doc_vector_pair_count
        * sizeof(*payload->doc_vectors);
    total += ((uint64_t)payload->max_global_dim_id + 2u)
        * sizeof(*payload->impact_head_starts);
    total += (uint64_t)payload->impact_head_pair_count
        * sizeof(*payload->impact_heads);
    total += (uint64_t)payload->query_count * sizeof(*payload->queries);
    for (uint32_t i = 0; i < payload->query_count; i++)
    {
        total += strlen(payload->queries[i].query_id) + 1u;
        total += (uint64_t)payload->queries[i].dim_count
            * sizeof(*payload->queries[i].dims);
        total += (uint64_t)payload->queries[i].expected_count
            * sizeof(*payload->queries[i].expected);
    }
    return total;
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
    free(payload->dim_sources);
    free(payload->doc_vector_starts);
    free(payload->doc_vectors);
    free(payload->impact_head_starts);
    free(payload->impact_heads);
    free(payload->queries);
}

int main(int argc, char **argv)
{
    Payload payload;
    uint32_t exact_matches = 0;
    uint64_t sae_candidate_docs = 0;
    uint64_t bm25_candidate_docs = 0;
    uint64_t candidate_overlap_docs = 0;
    uint64_t candidate_docs = 0;
    uint64_t scored_docs = 0;
    uint64_t selected_sae_terms = 0;
    uint64_t bm25_terms = 0;
    uint64_t sae_postings = 0;
    uint64_t bm25_postings = 0;
    uint64_t bm25_docs_touched = 0;
    uint64_t rerank_doc_terms = 0;
    uint64_t rerank_score_terms = 0;
    double exact_overlap = 0.0;

    if (argc != 2)
    {
        fprintf(stderr, "usage: %s payload.ubmx\n", argv[0]);
        return 2;
    }

    load_payload(argv[1], &payload);
    for (uint32_t i = 0; i < payload.query_count; i++)
    {
        QueryTrace trace;
        int ok = run_query(&payload, &payload.queries[i], &trace);

        if (ok)
        {
            exact_matches++;
        }
        selected_sae_terms += trace.selected_sae_terms;
        bm25_terms += trace.bm25_terms;
        sae_candidate_docs += trace.sae_candidate_docs;
        bm25_candidate_docs += trace.bm25_candidate_docs;
        candidate_overlap_docs += trace.candidate_overlap_docs;
        candidate_docs += trace.candidate_docs;
        scored_docs += trace.scored_docs;
        sae_postings += trace.sae_postings;
        bm25_postings += trace.bm25_postings;
        bm25_docs_touched += trace.bm25_docs_touched;
        rerank_doc_terms += trace.rerank_doc_terms;
        rerank_score_terms += trace.rerank_score_terms;
        exact_overlap += trace.exact_overlap;
    }

    printf("queries=%u exact_matches=%u\n",
        payload.query_count,
        exact_matches);
    printf("payload_bytes=%llu\n",
        (unsigned long long)payload.payload_bytes);
    printf("memory_bytes=%llu\n",
        (unsigned long long)payload_memory_bytes(&payload));
    printf("max_global_dim_id=%u\n", payload.max_global_dim_id);
    printf("doc_vector_pairs=%u\n", payload.doc_vector_pair_count);
    printf("impact_head_pairs=%u\n", payload.impact_head_pair_count);
    if (payload.query_count > 0u)
    {
        double denom = (double)payload.query_count;

        printf("mean_selected_sae_terms=%.2f\n",
            (double)selected_sae_terms / denom);
        printf("mean_bm25_terms=%.2f\n", (double)bm25_terms / denom);
        printf("mean_sae_candidate_docs=%.2f\n",
            (double)sae_candidate_docs / denom);
        printf("mean_bm25_candidate_docs=%.2f\n",
            (double)bm25_candidate_docs / denom);
        printf("mean_candidate_overlap_docs=%.2f\n",
            (double)candidate_overlap_docs / denom);
        printf("mean_candidate_docs=%.2f\n",
            (double)candidate_docs / denom);
        printf("mean_scored_docs=%.2f\n", (double)scored_docs / denom);
        printf("mean_sae_postings=%.2f\n", (double)sae_postings / denom);
        printf("mean_bm25_postings=%.2f\n", (double)bm25_postings / denom);
        printf("mean_bm25_docs_touched=%.2f\n",
            (double)bm25_docs_touched / denom);
        printf("mean_rerank_doc_terms=%.2f\n",
            (double)rerank_doc_terms / denom);
        printf("mean_rerank_score_terms=%.2f\n",
            (double)rerank_score_terms / denom);
        printf("mean_exact_overlap=%.4f\n", exact_overlap / denom);
    }
    free_payload(&payload);
    return exact_matches == payload.query_count ? 0 : 1;
}
