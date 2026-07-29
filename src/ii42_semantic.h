#ifndef II42_SEMANTIC_H
#define II42_SEMANTIC_H

#include "postgres.h"

#define II42_CHECKOUT_SIGNATURE_HEX_LEN 64
#define II42_AM_SEMANTIC_SIGNATURE_LEN 32
#define II42_UNIFIED_DELTA_FINGERPRINT_BYTES 16
#define II42_UNIFIED_DELTA_FLAG_SEMANTIC_PENDING UINT16_C(0x0001)
#define II42_UNIFIED_DELTA_FLAG_KNOWN_MASK \
    II42_UNIFIED_DELTA_FLAG_SEMANTIC_PENDING
#define II42_UNIFIED_DELTA_CACHE_MAX_SEGMENTS 8u
#define II42_UNIFIED_DELTA_CACHE_MAX_SEGMENT_BYTES \
    (16u * 1024u * 1024u)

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

typedef struct Ii42UnifiedDeltaIdentity
{
    RelFileLocator locator;
    uint32 meta_magic;
    uint16 meta_version;
    uint16 page_kind;
    uint16 cache_epoch;
    uint16 flags;
    Oid source_type;
    uint32 storage_version;
    uint32 active_generation;
    BlockNumber active_start_blkno;
    uint32 active_data_pages;
    uint32 base_doc_count;
    uint64 tid_bytes_len;
    uint64 index_bytes_len;
    BlockNumber semantic_start_blkno;
    uint32 semantic_data_pages;
    uint32 semantic_record_count;
    uint64 semantic_bytes_len;
    char semantic_signature[II42_AM_SEMANTIC_SIGNATURE_LEN + 1];
    BlockNumber delta_start_blkno;
    uint32 delta_data_pages;
    uint32 delta_record_count;
    uint64 delta_bytes_len;
    uint32 pending_write_tuples;
    uint32 pending_delete_tuples;
} Ii42UnifiedDeltaIdentity;

typedef struct Ii42UnifiedDelta
{
    Ii42UnifiedDeltaIdentity identity;
    uint32 record_base_count;
    uint32 document_base_count;
    uint64 payload_base_bytes;
    BlockNumber scan_end_blkno;
    uint32 scan_end_offset;
    Ii42UnifiedDeltaDocument *documents;
    uint32 document_count;
    uint32 *tombstone_doc_ords;
    TransactionId *tombstone_xids;
    uint32 tombstone_count;
    uint32 record_count;
    uint64 payload_bytes;
} Ii42UnifiedDelta;

typedef struct Ii42UnifiedPendingBatch
{
    Ii42UnifiedDeltaIdentity identity;
    Ii42UnifiedDeltaDocument *documents;
    uint32 document_count;
    uint32 pending_count;
    uint64 pending_bytes;
    TimestampTz oldest_pending_since;
    uint32 segment_count;
    uint32 frontier_record_count;
    uint32 frontier_tail_record_count;
    uint64 frontier_payload_bytes;
    uint64 frontier_tail_payload_bytes;
} Ii42UnifiedPendingBatch;

typedef enum Ii42UnifiedDeltaPreloadResult
{
    II42_UNIFIED_DELTA_PRELOAD_NONE = 0,
    II42_UNIFIED_DELTA_PRELOAD_CURRENT,
    II42_UNIFIED_DELTA_PRELOAD_PUBLISHED,
    II42_UNIFIED_DELTA_PRELOAD_ADMISSION_FAILED
} Ii42UnifiedDeltaPreloadResult;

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

void ii42_unified_delta_load(Oid index_oid, Ii42UnifiedDelta *delta_out);
void ii42_unified_delta_load_snapshot(
    const Ii42SemanticReader *reader,
    Ii42UnifiedDelta *delta_out
);
void ii42_unified_delta_load_snapshot_range(
    const Ii42SemanticReader *reader,
    uint32 record_base_count,
    uint64 payload_base_bytes,
    uint32 document_base_count,
    BlockNumber scan_start_blkno,
    uint32 scan_start_offset,
    Ii42UnifiedDelta *delta_out
);
void ii42_unified_delta_free(Ii42UnifiedDelta *delta);
bool ii42_unified_delta_record_maybe_committed(TransactionId record_xid);
void ii42_unified_delta_records_maybe_committed(
    const TransactionId *record_xids,
    bool *committed_out,
    uint32 record_count
);
bool ii42_unified_delta_pending_batch(
    Oid index_oid,
    uint32 document_limit,
    Ii42UnifiedPendingBatch *batch_out
);
void ii42_unified_delta_pending_batch_free(
    Ii42UnifiedPendingBatch *batch
);
void ii42_unified_require_shared_runtime(void);
void ii42_unified_delta_snapshot_lock(Oid index_oid);
void ii42_unified_delta_snapshot_unlock(Oid index_oid);
void ii42_unified_delta_append_lock(Oid index_oid);
void ii42_unified_delta_append_unlock(Oid index_oid);
bool ii42_unified_delta_current_xact_modified(Oid index_oid);
Ii42UnifiedDeltaPreloadResult ii42_unified_delta_cache_preload(
    Oid index_oid
);
bool ii42_unified_delta_shared_available(void);
void ii42_unified_delta_request_background(Oid index_oid);
void ii42_unified_delta_request_compaction(Oid index_oid);
bool ii42_unified_delta_shared_known_oversized(
    Oid index_oid,
    const Ii42UnifiedDeltaIdentity *identity,
    Size *required_bytes_out,
    Size *arena_bytes_out
);
bool ii42_unified_delta_shared_prepare_wait(
    Oid index_oid,
    const Ii42UnifiedDeltaIdentity *identity
);
bool ii42_unified_delta_shared_timed_wait(
    Oid index_oid,
    const Ii42UnifiedDeltaIdentity *identity,
    long timeout_ms
);
void ii42_unified_delta_shared_cancel_wait(bool interrupted);
void ii42_unified_delta_shared_build_lock(Oid index_oid);
void ii42_unified_delta_shared_build_unlock(Oid index_oid);
bool ii42_unified_delta_shared_resolve(
    const Ii42SemanticReader *reader,
    Ii42UnifiedDeltaIdentity *identity_out,
    uint64 *payload_bytes_out,
    const void **payload_out,
    Size *payload_size_out,
    int *lease_out
);
bool ii42_unified_delta_shared_resolve_prefix(
    const Ii42SemanticReader *reader,
    const Ii42UnifiedDeltaIdentity *identity,
    Ii42UnifiedDeltaIdentity *prefix_identity_out,
    const void **payload_out,
    Size *payload_size_out,
    int *lease_out
);
bool ii42_unified_delta_shared_resolve_parent(
    int child_lease,
    const void **payload_out,
    Size *payload_size_out,
    int *parent_lease_out
);
bool ii42_unified_delta_shared_publish(
    Oid index_oid,
    const Ii42UnifiedDeltaIdentity *identity,
    const void *payload,
    Size payload_size,
    int parent_lease
);
void ii42_unified_delta_shared_note_incremental_timing(
    uint64 publish_us,
    uint64 append_lock_us
);
void ii42_unified_delta_shared_invalidate(Oid index_oid);
void ii42_unified_delta_shared_advance(Oid index_oid);
void ii42_unified_delta_shared_release(int lease);
void ii42_unified_local_delta_cache_invalidate(Oid index_oid);
void ii42_unified_local_delta_cache_reset(void);
void ii42_unified_local_delta_cache_stats(
    uint32 *entry_count_out,
    uint64 *retained_bytes_out,
    uint64 *hits_out,
    uint64 *builds_out,
    uint64 *evictions_out
);

extern int ii42_unified_delta_cache_wait_timeout_ms;
extern int ii42_unified_local_delta_cache_max_records;
extern int ii42_unified_local_delta_cache_max_bytes;

#endif
