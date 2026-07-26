#ifndef II42_SEMANTIC_H
#define II42_SEMANTIC_H

#include "postgres.h"

#define II42_MODEL_SIGNATURE_HEX_LEN 64

void ii42_model_checkout_signature(
    const char *model_path,
    char signature_out[II42_MODEL_SIGNATURE_HEX_LEN + 1]
);

void ii42_model_checkout_unified_contract(
    const char *model_path,
    uint32 *lexical_dims_out,
    uint32 *total_dims_out,
    float4 *semantic_budget_ratio_out
);

bytea *ii42_semantic_build_empty_unified_payload(
    uint32 impact_head_size,
    uint32 atom_count,
    uint32 lexical_dims,
    uint32 method,
    uint32 idf_method,
    float4 k1,
    float4 b,
    float4 delta,
    float4 semantic_budget_ratio
);

typedef bool (*Ii42SemanticPairReadFn)(
    void *context,
    uint32 *id_out,
    float4 *impact_out
);

typedef bool (*Ii42SemanticU32ReadFn)(
    void *context,
    uint32 *value_out
);

typedef bool (*Ii42SemanticLexicalPairReadFn)(
    void *context,
    uint32 *atom_id_out,
    uint32 *term_frequency_out
);

typedef bool (*Ii42SemanticOrdinalPairReadFn)(
    void *context,
    uint32 *first_out,
    uint32 *second_out
);

typedef void (*Ii42SemanticPayloadWriteFn)(
    void *context,
    const uint8 *bytes,
    size_t length
);

typedef struct Ii42SemanticUnifiedPayloadInput
{
    uint32 impact_head_size;
    uint32 doc_count;
    uint32 atom_count;
    uint32 lexical_dims;
    uint32 method;
    uint32 idf_method;
    float4 k1;
    float4 b;
    float4 delta;
    float4 semantic_budget_ratio;
    const uint32 *doc_lengths;
    const uint32 *doc_starts;
    Ii42SemanticPairReadFn doc_pair_read;
    void *doc_pair_context;
    uint32 doc_pair_count;
    const uint32 *lexical_starts;
    Ii42SemanticLexicalPairReadFn lexical_pair_read;
    void *lexical_pair_context;
    uint32 lexical_pair_count;
    const uint32 *semantic_frontier_starts;
    Ii42SemanticPairReadFn semantic_frontier_pair_read;
    void *semantic_frontier_pair_context;
    uint32 semantic_frontier_pair_count;
    Ii42SemanticU32ReadFn head_start_read;
    void *head_start_context;
    Ii42SemanticPairReadFn head_pair_read;
    void *head_pair_context;
    uint32 head_pair_count;
    uint64 total_doc_length;
    const uint32 *lexical_atom_starts;
    Ii42SemanticOrdinalPairReadFn lexical_atom_posting_read;
    void *lexical_atom_posting_context;
    uint32 lexical_atom_posting_count;
    const uint32 *semantic_atom_starts;
    Ii42SemanticOrdinalPairReadFn semantic_atom_posting_read;
    void *semantic_atom_posting_context;
    uint32 semantic_atom_posting_count;
    const uint32 *semantic_rank_starts;
    Ii42SemanticU32ReadFn semantic_rank_candidate_read;
    void *semantic_rank_candidate_context;
    uint32 semantic_rank_level_count;
    uint32 semantic_rank_candidate_count;
} Ii42SemanticUnifiedPayloadInput;

void ii42_semantic_write_unified_payload(
    const Ii42SemanticUnifiedPayloadInput *input,
    Ii42SemanticPayloadWriteFn write_payload,
    void *write_context
);

typedef struct Ii42SemanticReader Ii42SemanticReader;

typedef struct Ii42UnifiedDeltaDocument
{
    ItemPointerData heap_tid;
    uint32 doc_ord;
    uint32 doc_length;
    uint32 lexical_atom_count;
    uint32 *lexical_atom_ids;
    uint32 *lexical_term_frequencies;
    uint32 semantic_atom_count;
    uint32 *semantic_atom_ids;
    float4 *semantic_atom_weights;
} Ii42UnifiedDeltaDocument;

typedef struct Ii42UnifiedDelta
{
    Ii42UnifiedDeltaDocument *documents;
    uint32 document_count;
    uint32 *tombstone_doc_ords;
    uint32 tombstone_count;
    uint32 record_count;
    uint64 payload_bytes;
} Ii42UnifiedDelta;

Ii42SemanticReader *ii42_semantic_reader_open_expected(
    Oid index_oid,
    const char *expected_signature,
    uint32 expected_record_count
);
Ii42SemanticReader *ii42_semantic_reader_open(Oid index_oid);
Size ii42_semantic_reader_length(const Ii42SemanticReader *reader);
uint32 ii42_semantic_reader_doc_count(
    const Ii42SemanticReader *reader
);
bool ii42_semantic_reader_read_tid(
    Ii42SemanticReader *reader,
    uint32 doc_ord,
    ItemPointerData *destination
);
void ii42_semantic_reader_copy_tids(
    Ii42SemanticReader *reader,
    ItemPointerData *destination,
    uint32 destination_count
);
void ii42_semantic_reader_copy(
    void *reader_context,
    Size offset,
    void *destination,
    Size length
);
void ii42_semantic_reader_close(Ii42SemanticReader *reader);

void ii42_unified_delta_load(Oid index_oid, Ii42UnifiedDelta *delta_out);
void ii42_unified_delta_free(Ii42UnifiedDelta *delta);

#endif
