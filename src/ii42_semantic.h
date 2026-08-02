#ifndef II42_SEMANTIC_H
#define II42_SEMANTIC_H

#include "postgres.h"

#define II42_CHECKOUT_SIGNATURE_HEX_LEN 64
#define II42_AM_SEMANTIC_SIGNATURE_LEN 32
#define II42_UNIFIED_DELTA_FINGERPRINT_BYTES 16
/*
 * The persisted checkout manifest still uses the ii42_model_v1 format label.
 * That label is data-format identity, not an internal or public SQL API.
 */

void ii42_checkout_signature(
    const char *model_path,
    char signature_out[II42_CHECKOUT_SIGNATURE_HEX_LEN + 1]
);

void ii42_checkout_unified_contract(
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

bool ii42_unified_delta_record_maybe_committed(TransactionId record_xid);
void ii42_unified_delta_records_maybe_committed(
    const TransactionId *record_xids,
    bool *committed_out,
    uint32 record_count
);
void ii42_unified_require_shared_runtime(void);
void ii42_unified_delta_append_lock(Oid index_oid);
void ii42_unified_delta_append_unlock(Oid index_oid);
bool ii42_unified_delta_current_xact_modified(Oid index_oid);
bool ii42_shared_preload_available(void);

#endif
