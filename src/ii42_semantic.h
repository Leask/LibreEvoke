#ifndef II42_SEMANTIC_H
#define II42_SEMANTIC_H

#include "postgres.h"

#define II42_CHECKOUT_SIGNATURE_HEX_LEN 64
#define II42_AM_SEMANTIC_SIGNATURE_LEN 32
#define II42_UNIFIED_DELTA_FINGERPRINT_BYTES 16
#define II42_UNIFIED_DELTA_FLAG_SEMANTIC_PENDING UINT16_C(0x0001)
#define II42_UNIFIED_DELTA_FLAG_SEMANTIC_QUARANTINED UINT16_C(0x0002)
#define II42_UNIFIED_DELTA_FLAG_KNOWN_MASK                         \
    (II42_UNIFIED_DELTA_FLAG_SEMANTIC_PENDING |                    \
     II42_UNIFIED_DELTA_FLAG_SEMANTIC_QUARANTINED)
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

typedef struct Ii42SemanticReader Ii42SemanticReader;
typedef struct Ii42SemanticDocumentCursor Ii42SemanticDocumentCursor;

typedef struct Ii42SemanticGenerationInfo
{
    uint32 doc_count;
    uint32 lexical_dims;
    uint32 semantic_dims;
    uint32 method;
    uint32 idf_method;
    float4 k1;
    float4 b;
    float4 delta;
    float4 semantic_budget_ratio;
} Ii42SemanticGenerationInfo;

typedef struct Ii42UnifiedDeltaDocument
{
    ItemPointerData heap_tid;
    TransactionId record_xid;
    uint16 flags;
    uint32 serialized_bytes;
    TimestampTz pending_since;
    TimestampTz semantic_retry_after;
    uint64 semantic_error_hash;
    uint32 semantic_error_code;
    uint16 semantic_failure_count;
    uint8 semantic_input_fingerprint[
        II42_UNIFIED_DELTA_FINGERPRINT_BYTES
    ];
    uint32 doc_ord;
    uint32 doc_length;
    uint32 lexical_atom_count;
    uint32 *lexical_atom_ids;
    uint32 *lexical_term_frequencies;
    uint32 semantic_atom_count;
    uint32 *semantic_atom_ids;
    float4 *semantic_atom_weights;
} Ii42UnifiedDeltaDocument;

Ii42SemanticReader *ii42_semantic_reader_open_expected(
    Oid index_oid,
    const char *expected_signature,
    uint32 expected_record_count
);
Ii42SemanticReader *ii42_semantic_reader_open(Oid index_oid);
Ii42SemanticReader *ii42_semantic_reader_open_delta_snapshot(Oid index_oid);
Ii42SemanticReader *ii42_semantic_reader_open_delta_snapshot_expected(
    Oid index_oid,
    const char *expected_signature
);
bool ii42_semantic_reader_refresh_delta_snapshot(
    Ii42SemanticReader *reader
);
void ii42_semantic_reader_release_delta_snapshot(
    Ii42SemanticReader *reader
);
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
Ii42SemanticDocumentCursor *ii42_semantic_document_cursor_open(
    Ii42SemanticReader *reader
);
void ii42_semantic_document_cursor_info(
    const Ii42SemanticDocumentCursor *cursor,
    Ii42SemanticGenerationInfo *info_out
);
uint32 ii42_semantic_document_cursor_doc_length(
    const Ii42SemanticDocumentCursor *cursor,
    uint32 doc_ord
);
uint32 ii42_semantic_document_cursor_lexical_count(
    const Ii42SemanticDocumentCursor *cursor,
    uint32 doc_ord
);
void ii42_semantic_document_cursor_lexical_pair(
    const Ii42SemanticDocumentCursor *cursor,
    uint32 doc_ord,
    uint32 pair_offset,
    uint32 *atom_id_out,
    uint32 *term_frequency_out
);
uint32 ii42_semantic_document_cursor_semantic_count(
    const Ii42SemanticDocumentCursor *cursor,
    uint32 doc_ord
);
void ii42_semantic_document_cursor_semantic_pair(
    const Ii42SemanticDocumentCursor *cursor,
    uint32 doc_ord,
    uint32 pair_offset,
    uint32 *atom_id_out,
    float4 *impact_out
);
void ii42_semantic_document_cursor_close(
    Ii42SemanticDocumentCursor *cursor
);

bool ii42_unified_delta_record_maybe_committed(TransactionId record_xid);
void ii42_unified_delta_records_maybe_committed(
    const TransactionId *record_xids,
    bool *committed_out,
    uint32 record_count
);
void ii42_unified_require_shared_runtime(void);
void ii42_unified_delta_snapshot_lock(Oid index_oid);
void ii42_unified_delta_snapshot_unlock(Oid index_oid);
void ii42_unified_delta_append_lock(Oid index_oid);
void ii42_unified_delta_append_unlock(Oid index_oid);
bool ii42_unified_delta_current_xact_modified(Oid index_oid);
bool ii42_shared_preload_available(void);

#endif
