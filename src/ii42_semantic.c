#include "postgres.h"

#include "access/xact.h"
#include <ctype.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "access/htup_details.h"
#include "access/table.h"
#include "access/tableam.h"
#include "access/transam.h"
#include "catalog/index.h"
#include "catalog/namespace.h"
#include "catalog/pg_class.h"
#include "catalog/pg_authid_d.h"
#include "catalog/pg_database_d.h"
#include "catalog/pg_type_d.h"
#include "common/cryptohash.h"
#include "common/sha2.h"
#include "executor/spi.h"
#include "executor/tuptable.h"
#include "funcapi.h"
#include "lib/stringinfo.h"
#include "miscadmin.h"
#include "postmaster/bgworker.h"
#include "port/atomics.h"
#include "storage/ipc.h"
#include "storage/latch.h"
#include "storage/itemptr.h"
#include "storage/lwlock.h"
#include "storage/proc.h"
#include "storage/procarray.h"
#include "storage/shmem.h"
#include "utils/array.h"
#include "utils/acl.h"
#include "utils/backend_status.h"
#include "utils/builtins.h"
#include "utils/guc.h"
#include "utils/hsearch.h"
#include "utils/jsonb.h"
#include "utils/lsyscache.h"
#include "utils/memutils.h"
#include "utils/snapmgr.h"
#include "utils/syscache.h"
#include "utils/timestamp.h"
#include "utils/tuplestore.h"
#include "utils/varlena.h"

#include "ii42_semantic.h"
#include "ii42_core.h"
#include "ii42_runtime_service.h"
#include "ii42_p2_runtime.h"

#ifdef II42_ENABLE_ONNXRUNTIME
#include <onnxruntime_c_api.h>
#endif

#define SBMX_MAGIC_LEN 8
#define EATM_EVIDENCE_UNIFIED_MAGIC "EATMH004"
#define EATM_EVIDENCE_VERSION 1u
#define EATM_UNIFIED_HEADER_U32_COUNT 21u
#define SBMX_CANDIDATE_RESULT_COLS 22
#define II42_CHECKOUT_MAX_MANIFEST_BYTES (16 * 1024 * 1024)
#define II42_CHECKOUT_MAX_ARTIFACT_TEXT_BYTES (64 * 1024 * 1024)
#define II42_UNIFIED_DELTA_WAIT_WATCHDOG_MS 1000
#define SAE_UNIFIED_DELTA_CACHE_MAGIC UINT32_C(0x55444348)
#define SAE_UNIFIED_DELTA_CACHE_VERSION 9u
#define SAE_UNIFIED_LOCAL_DELTA_CACHE_MAX_ENTRIES 4u

extern int ii42_onnxruntime_session_cache_size;
int ii42_onnxruntime_session_cache_size = 1;
extern int ii42_onnxruntime_intra_op_threads;
int ii42_onnxruntime_intra_op_threads = 0;
int ii42_runtime_worker_count = 2;
int ii42_runtime_liveness_timeout_ms = 300000;
char *ii42_control_database = NULL;
int ii42_unified_delta_cache_wait_timeout_ms = 30000;
int ii42_unified_local_delta_cache_max_records = 100000;
int ii42_unified_local_delta_cache_max_bytes = 256 * 1024 * 1024;

static uint32 ii42_runtime_service_configured_workers(void);
#ifdef II42_ENABLE_ONNXRUNTIME
static uint32 ii42_runtime_active_worker_id =
    II42_RUNTIME_SERVICE_INVALID_WORKER_SLOT;
static uint64 ii42_runtime_active_request_id = 0;
#endif

typedef struct Ii42CheckoutArtifactIdentity
{
    char *path;
    uint64 device;
    uint64 inode;
    int64 size;
    int64 mtime_sec;
    int64 mtime_nsec;
    int64 ctime_sec;
    int64 ctime_nsec;
} Ii42CheckoutArtifactIdentity;

#define II42_CHECKOUT_VALIDATION_CACHE_LIMIT 16

typedef struct Ii42CheckoutValidationCacheEntry
{
    MemoryContext context;
    char *model_path;
    char *canonical_manifest;
    Ii42CheckoutArtifactIdentity *artifacts;
    uint64 artifact_count;
    uint64 access_seq;
} Ii42CheckoutValidationCacheEntry;

static Ii42CheckoutValidationCacheEntry
    ii42_checkout_validation_cache[II42_CHECKOUT_VALIDATION_CACHE_LIMIT];
static uint64 ii42_checkout_validation_cache_access_seq = 0;

typedef struct SaeQueryDim
{
    uint32 global_dim_id;
    float4 query_weight;
} SaeQueryDim;

typedef const char *(*Ii42OrtGetVersionStringFn)(void);

typedef struct Ii42OrtApiBase
{
    const void *(*GetApi)(uint32 api_version);
    Ii42OrtGetVersionStringFn GetVersionString;
} Ii42OrtApiBase;

typedef const Ii42OrtApiBase *(*Ii42OrtGetApiBaseFn)(void);

typedef struct SaeQueryRow
{
    uint32 dim_count;
    SaeQueryDim *dims;
} SaeQueryRow;

typedef void (*SaeEvidenceResidentReadFn)(
    void *context,
    Size offset,
    void *destination,
    Size length
);

typedef struct SaeEvidenceResidentPayload
{
    const uint8 *data;
    SaeEvidenceResidentReadFn read_fn;
    void *read_context;
    Size len;
    uint32 impact_head_size;
    uint32 doc_count;
    uint32 atom_count;
    uint32 doc_pair_count;
    uint32 head_pair_count;
    Size doc_starts_offset;
    Size doc_vectors_offset;
    Size head_starts_offset;
    Size head_pairs_offset;
    uint32 lexical_dims;
    uint32 lexical_pair_count;
    uint32 semantic_frontier_pair_count;
    uint32 lexical_atom_posting_count;
    uint32 semantic_atom_posting_count;
    uint32 semantic_rank_level_count;
    uint32 semantic_rank_candidate_count;
    uint64 total_doc_length;
    uint32 method;
    uint32 idf_method;
    float4 k1;
    float4 b;
    float4 delta;
    float4 semantic_budget_ratio;
    Size doc_lengths_offset;
    Size lexical_starts_offset;
    Size lexical_pairs_offset;
    Size semantic_frontier_starts_offset;
    Size semantic_frontier_pairs_offset;
    Size lexical_atom_starts_offset;
    Size lexical_atom_postings_offset;
    Size semantic_atom_starts_offset;
    Size semantic_atom_postings_offset;
    Size semantic_rank_starts_offset;
    Size semantic_rank_candidates_offset;
} SaeEvidenceResidentPayload;

struct Ii42SemanticDocumentCursor
{
    Ii42SemanticReader *reader;
    SaeEvidenceResidentPayload resident;
};

typedef struct SaeScoreRow
{
    uint32 doc_ord;
    double score;
} SaeScoreRow;

typedef struct SaeUnifiedSemanticPair
{
    uint32 atom_id;
    float4 impact;
} SaeUnifiedSemanticPair;

typedef struct SaeUnifiedLiveDoc
{
    ItemPointerData heap_tid;
    uint32 doc_ord;
    uint32 source_index;
    uint32 doc_length;
    uint32 semantic_start;
    uint32 semantic_count;
    uint32 semantic_keep_count;
    bool base_document;
    bool semantic_extra;
} SaeUnifiedLiveDoc;

typedef struct SaeUnifiedExtraCandidate
{
    ItemPointerData heap_tid;
    uint32 live_doc_ord;
    uint32 atom_id;
    float4 impact;
} SaeUnifiedExtraCandidate;

typedef struct SaeUnifiedHeadCandidate
{
    uint32 live_doc_ord;
    float4 impact;
} SaeUnifiedHeadCandidate;

typedef struct SaeUnifiedScoredDoc
{
    uint32 live_doc_ord;
    uint32 source_doc_ord;
    double score;
} SaeUnifiedScoredDoc;

typedef struct SaeUnifiedDeltaLexicalPosting
{
    uint32 atom_id;
    uint32 delta_index;
    uint32 term_frequency;
} SaeUnifiedDeltaLexicalPosting;

typedef struct SaeUnifiedDeltaSemanticPosting
{
    ItemPointerData heap_tid;
    uint32 atom_id;
    uint32 delta_index;
    uint32 local_rank;
    float4 impact;
} SaeUnifiedDeltaSemanticPosting;

typedef struct SaeUnifiedDeltaRankCandidate
{
    SaeUnifiedExtraCandidate candidate;
    uint32 delta_index;
    uint32 local_rank;
} SaeUnifiedDeltaRankCandidate;

typedef struct SaeUnifiedDeltaDocumentMeta
{
    ItemPointerData heap_tid;
    TransactionId record_xid;
    TimestampTz pending_since;
    uint32 doc_ord;
    uint32 doc_length;
    uint32 lexical_start;
    uint32 lexical_count;
    uint32 semantic_start;
    uint32 semantic_count;
    uint32 serialized_bytes;
    uint16 flags;
    uint8 record_visible;
    uint8 reserved;
    uint8 semantic_input_fingerprint[
        II42_UNIFIED_DELTA_FINGERPRINT_BYTES
    ];
} SaeUnifiedDeltaDocumentMeta;

typedef struct SaeUnifiedDeltaTombstoneMeta
{
    TransactionId record_xid;
    uint32 doc_ord;
    uint8 record_visible;
    uint8 reserved[3];
} SaeUnifiedDeltaTombstoneMeta;

typedef struct SaeUnifiedDeltaLexicalValue
{
    uint32 atom_id;
    uint32 term_frequency;
} SaeUnifiedDeltaLexicalValue;

typedef struct SaeUnifiedDeltaSemanticValue
{
    uint32 atom_id;
    float4 impact;
} SaeUnifiedDeltaSemanticValue;

typedef struct SaeUnifiedDeltaLexicalHeadPatch
{
    uint32 atom_id;
    uint32 candidate_start;
    uint32 candidate_count;
} SaeUnifiedDeltaLexicalHeadPatch;

typedef struct SaeUnifiedDeltaLexicalHeadCandidate
{
    ItemPointerData heap_tid;
    uint32 doc_ord;
    uint32 source_index;
    float4 impact;
    bool base_document;
} SaeUnifiedDeltaLexicalHeadCandidate;

typedef struct SaeUnifiedBaseSemanticAddition
{
    SaeUnifiedExtraCandidate candidate;
    uint32 local_rank;
} SaeUnifiedBaseSemanticAddition;

typedef struct SaeUnifiedSemanticSelection
{
    uint32 base_rank_count;
    bool has_cutoff;
    SaeUnifiedExtraCandidate cutoff;
} SaeUnifiedSemanticSelection;

typedef struct SaeUnifiedDeltaCacheHeader
{
    uint32 magic;
    uint16 version;
    uint16 reserved;
    uint64 total_size;
    uint64 payload_base_bytes;
    uint64 payload_bytes;
    uint32 record_count;
    uint32 record_base_count;
    uint32 segment_record_count;
    uint32 document_count;
    uint32 document_base_count;
    uint32 total_document_count;
    uint32 tombstone_count;
    BlockNumber scan_end_blkno;
    uint32 scan_end_offset;
    uint16 segment_count;
    uint8 exact_head_rebuild;
    uint8 reserved_flags;
    uint32 lexical_posting_count;
    uint32 semantic_posting_count;
    uint32 rank_candidate_count;
    uint32 max_semantic_rank;
    uint32 active_document_count;
    uint32 unique_tombstone_count;
    uint32 lexical_head_patch_count;
    uint32 lexical_head_candidate_count;
    uint32 semantic_addition_count;
    uint32 semantic_head_monotonic;
    uint64 active_total_doc_length;
    uint64 active_lexical_pair_count;
    uint64 active_semantic_pair_count;
    SaeUnifiedSemanticSelection semantic_selection;
    SaeUnifiedSemanticSelection base_semantic_selection;
    uint64 live_documents_offset;
    uint64 live_heap_tids_offset;
    uint64 tombstone_doc_ords_offset;
    uint64 tombstone_records_offset;
    uint64 semantic_rank_counts_offset;
    uint64 documents_offset;
    uint64 lexical_values_offset;
    uint64 semantic_values_offset;
    uint64 lexical_postings_offset;
    uint64 semantic_postings_offset;
    uint64 rank_candidates_offset;
    uint64 lexical_head_patches_offset;
    uint64 lexical_head_candidates_offset;
    uint64 semantic_additions_offset;
} SaeUnifiedDeltaCacheHeader;

typedef struct SaeUnifiedLocalDeltaCacheEntry
    SaeUnifiedLocalDeltaCacheEntry;

typedef struct SaeUnifiedDeltaCache
{
    const SaeUnifiedDeltaCacheHeader *header;
    const bool *live_documents;
    const ItemPointerData *live_heap_tids;
    const uint32 *tombstone_doc_ords;
    const SaeUnifiedDeltaTombstoneMeta *tombstone_records;
    const uint64 *semantic_rank_counts;
    const SaeUnifiedDeltaDocumentMeta *documents;
    const SaeUnifiedDeltaLexicalValue *lexical_values;
    const SaeUnifiedDeltaSemanticValue *semantic_values;
    const SaeUnifiedDeltaLexicalPosting *lexical_postings;
    uint32 lexical_posting_count;
    const SaeUnifiedDeltaSemanticPosting *semantic_postings;
    uint32 semantic_posting_count;
    const SaeUnifiedDeltaRankCandidate *rank_candidates;
    uint32 rank_candidate_count;
    const SaeUnifiedDeltaLexicalHeadPatch *lexical_head_patches;
    uint32 lexical_head_patch_count;
    const SaeUnifiedDeltaLexicalHeadCandidate *lexical_head_candidates;
    uint32 lexical_head_candidate_count;
    const SaeUnifiedBaseSemanticAddition *semantic_additions;
    uint32 semantic_addition_count;
    bool semantic_head_monotonic;
    uint32 max_semantic_rank;
    void *owned_block;
    Size block_size;
    int shared_lease;
    SaeUnifiedLocalDeltaCacheEntry *local_entry;
    struct SaeUnifiedDeltaCache *parent;
} SaeUnifiedDeltaCache;

typedef struct SaeUnifiedLocalSnapshot
{
    bool present;
    SnapshotType snapshot_type;
    TransactionId xmin;
    TransactionId xmax;
    uint32 xcnt;
    int32 subxcnt;
    bool suboverflowed;
    bool taken_during_recovery;
    TransactionId *xip;
    TransactionId *subxip;
} SaeUnifiedLocalSnapshot;

struct SaeUnifiedLocalDeltaCacheEntry
{
    Oid index_oid;
    Ii42UnifiedDeltaIdentity identity;
    SaeUnifiedLocalSnapshot snapshot;
    SaeUnifiedDeltaCache cache;
    MemoryContext context;
    uint64 retained_bytes;
    uint32 pins;
    bool linked;
    bool invalidated;
    SaeUnifiedLocalDeltaCacheEntry *newer;
    SaeUnifiedLocalDeltaCacheEntry *older;
};

typedef struct SaeUnifiedActiveDelta
{
    bool *live_documents;
    ItemPointerData *live_heap_tids;
    uint32 *tombstone_doc_ords;
    uint32 tombstone_count;
    uint32 live_document_count;
    uint32 live_count;
    uint64 total_doc_length;
    uint64 lexical_pair_count;
    uint64 semantic_pair_count;
} SaeUnifiedActiveDelta;

typedef struct SaeUnifiedPostingCandidate
{
    ItemPointerData heap_tid;
    uint32 doc_ord;
    uint32 source_index;
    float4 impact;
    bool base_document;
} SaeUnifiedPostingCandidate;

typedef struct SaeUnifiedQueryCandidate
{
    ItemPointerData heap_tid;
    uint32 doc_ord;
    uint32 source_index;
    bool base_document;
} SaeUnifiedQueryCandidate;

typedef struct SaeUnifiedFinalScore
{
    ItemPointerData heap_tid;
    uint32 doc_ord;
    double score;
} SaeUnifiedFinalScore;

typedef struct SaeUnifiedBaseCandidateMeta
{
    uint32 doc_length;
    uint32 lexical_start;
    uint32 lexical_count;
    uint32 semantic_start;
    uint32 semantic_count;
} SaeUnifiedBaseCandidateMeta;

typedef struct SaeCandidateTrace
{
    uint32 query_terms;
    uint32 selected_terms;
    uint32 candidate_docs;
    uint32 scored_docs;
    uint64 generator_entry_visits;
    uint64 generator_decoded_postings;
    uint64 candidate_postings;
    uint64 rerank_binary_steps;
    uint64 rerank_slice_hits;
    uint64 rerank_score_terms;
    uint64 rerank_doc_terms;
    uint64 overlay_full_scan_calls;
    uint64 overlay_base_docs_scanned;
    uint64 overlay_delta_docs_scanned;
    uint64 delta_cache_builds;
    uint64 delta_cache_hits;
    uint64 delta_cache_misses;
    uint64 delta_cache_decoded_postings;
} SaeCandidateTrace;

typedef struct SaeCandidateResult
{
    SaeScoreRow *rows;
    uint32 row_count;
    SaeCandidateTrace trace;
} SaeCandidateResult;

typedef bool (*SaeTidReadFn)(
    void *context,
    uint32 doc_ord,
    ItemPointerData *destination
);

typedef struct SaeTidMap
{
    Datum *datums;
    bool *nulls;
    int count;
    SaeTidReadFn read;
    void *read_context;
} SaeTidMap;

typedef struct SaeSemanticTidContext
{
    Ii42SemanticReader *reader;
    const Ii42UnifiedDelta *delta;
    const SaeUnifiedDeltaCache *delta_cache;
    uint32 base_doc_count;
    Relation heap_relation;
    IndexFetchTableData *fetch;
    TupleTableSlot *slot;
    Snapshot snapshot;
    HTAB *visibility_cache;
} SaeSemanticTidContext;

typedef struct SaeSemanticTidCacheEntry
{
    uint32 doc_ord;
    ItemPointerData heap_tid;
    bool visible;
} SaeSemanticTidCacheEntry;

static const SaeEvidenceResidentPayload *sae_sort_resident = NULL;
static SaeUnifiedLocalDeltaCacheEntry *sae_local_delta_cache_newest = NULL;
static SaeUnifiedLocalDeltaCacheEntry *sae_local_delta_cache_oldest = NULL;
static uint32 sae_local_delta_cache_entry_count = 0;
static uint64 sae_local_delta_cache_retained_bytes = 0;
static uint64 sae_local_delta_cache_hits = 0;
static uint64 sae_local_delta_cache_builds = 0;
static uint64 sae_local_delta_cache_evictions = 0;

static bool
sae_doc_visible(const SaeTidMap *map, uint32 doc_ord);

static void
sae_unified_delta_cache_free(SaeUnifiedDeltaCache *cache);

static const SaeUnifiedDeltaDocumentMeta *
sae_unified_delta_document_at(
    const SaeUnifiedDeltaCache *cache,
    uint32 delta_index
);

static const SaeUnifiedDeltaCache *
sae_unified_delta_document_segment(
    const SaeUnifiedDeltaCache *cache,
    uint32 delta_index,
    uint32 *local_index_out
);

static void
sae_unified_lexical_head_patches_build(
    const SaeEvidenceResidentPayload *resident,
    Ii42SemanticReader *reader,
    const SaeUnifiedDeltaCache *cache,
    SaeUnifiedDeltaLexicalHeadPatch **patches_out,
    uint32 *patch_count_out,
    SaeUnifiedDeltaLexicalHeadCandidate **candidates_out,
    uint32 *candidate_count_out
);

static void
sae_unified_delta_cache_selections_build(
    const SaeEvidenceResidentPayload *resident,
    Ii42SemanticReader *reader,
    SaeUnifiedDeltaCache *cache
);

static void
sae_unified_delta_cache_semantic_metadata_build(
    const Ii42UnifiedDeltaIdentity *identity,
    const SaeEvidenceResidentPayload *resident,
    Ii42SemanticReader *reader,
    SaeUnifiedDeltaCache *cache
);

pg_noreturn static void
sae_payload_error(const char *message)
{
    ereport(ERROR, (errmsg("invalid SAE block-max payload: %s", message)));
    pg_unreachable();
}

static const uint8 *
sae_resident_read_bytes(
    const SaeEvidenceResidentPayload *resident,
    Size offset,
    Size size)
{
    if (size > resident->len || offset > resident->len - size)
    {
        sae_payload_error("unified semantic payload offset out of range");
    }
    if (resident->data == NULL)
    {
        sae_payload_error("resident payload is not contiguous");
    }
    return resident->data + offset;
}

static void
sae_resident_copy_bytes(
    const SaeEvidenceResidentPayload *resident,
    Size offset,
    void *destination,
    Size size)
{
    if (size > resident->len || offset > resident->len - size)
    {
        sae_payload_error("unified semantic payload offset out of range");
    }
    if (resident->read_fn != NULL)
    {
        resident->read_fn(
            resident->read_context,
            offset,
            destination,
            size);
        return;
    }
    if (resident->data == NULL)
    {
        sae_payload_error("resident payload is not contiguous");
    }
    memcpy(destination, resident->data + offset, size);
}

static uint32
sae_decode_u32(const uint8 *bytes)
{
    return ((uint32) bytes[0])
        | ((uint32) bytes[1] << 8)
        | ((uint32) bytes[2] << 16)
        | ((uint32) bytes[3] << 24);
}

static uint32
sae_resident_read_u32(
    const SaeEvidenceResidentPayload *resident,
    Size offset)
{
    uint8 bytes[sizeof(uint32)];

    sae_resident_copy_bytes(resident, offset, bytes, sizeof(bytes));
    return sae_decode_u32(bytes);
}

static uint64
sae_resident_read_u64(
    const SaeEvidenceResidentPayload *resident,
    Size offset)
{
    uint64 low = sae_resident_read_u32(resident, offset);
    uint64 high = sae_resident_read_u32(
        resident,
        offset + sizeof(uint32));

    return low | (high << 32);
}

static float4
sae_resident_read_f32(
    const SaeEvidenceResidentPayload *resident,
    Size offset)
{
    uint32 bits = sae_resident_read_u32(resident, offset);
    float4 value;

    memcpy(&value, &bits, sizeof(value));
    return value;
}

static Size
sae_resident_add_size(Size left, Size right)
{
    if (right > SIZE_MAX - left)
    {
        sae_payload_error("unified semantic payload size overflow");
    }
    return left + right;
}

static Size
sae_resident_mul_size(Size left, Size right)
{
    if (left != 0 && right > SIZE_MAX / left)
    {
        sae_payload_error("unified semantic payload size overflow");
    }
    return left * right;
}

static uint32
sae_resident_doc_start(
    const SaeEvidenceResidentPayload *resident,
    uint32 doc_ord)
{
    return sae_resident_read_u32(
        resident,
        resident->doc_starts_offset + (Size) doc_ord * sizeof(uint32));
}

static uint32 *
sae_load_resident_doc_starts(const SaeEvidenceResidentPayload *resident)
{
    uint32 *starts;
    Size count = (Size) resident->doc_count + 1u;
    Size bytes;

    if (count > MaxAllocSize / sizeof(*starts))
    {
        sae_payload_error("unified semantic doc starts are too large");
    }
    bytes = count * sizeof(*starts);
    starts = palloc(bytes);
    sae_resident_copy_bytes(
        resident,
        resident->doc_starts_offset,
        starts,
        bytes);

    for (Size i = 0; i < count; i++)
    {
        const uint8 *encoded = (const uint8 *) &starts[i];
        uint32 start = sae_decode_u32(encoded);

        if (start > resident->doc_pair_count ||
            (i > 0 && start < starts[i - 1u]))
        {
            pfree(starts);
            sae_payload_error("unified semantic doc starts are invalid");
        }
        starts[i] = start;
    }
    if (starts[0] != 0u || starts[resident->doc_count] !=
        resident->doc_pair_count)
    {
        pfree(starts);
        sae_payload_error("unified semantic doc starts do not cover pairs");
    }
    return starts;
}

static uint32
sae_resident_doc_length(
    const SaeEvidenceResidentPayload *resident,
    uint32 doc_ord
)
{
    if (doc_ord >= resident->doc_count)
    {
        sae_payload_error("unified evidence document length is unavailable");
    }
    return sae_resident_read_u32(
        resident,
        resident->doc_lengths_offset + (Size) doc_ord * sizeof(uint32)
    );
}

static uint32
sae_resident_lexical_start(
    const SaeEvidenceResidentPayload *resident,
    uint32 doc_ord
)
{
    if (doc_ord > resident->doc_count)
    {
        sae_payload_error("unified lexical start is unavailable");
    }
    return sae_resident_read_u32(
        resident,
        resident->lexical_starts_offset +
            (Size) doc_ord * sizeof(uint32)
    );
}

static uint32
sae_resident_lexical_atom_id(
    const SaeEvidenceResidentPayload *resident,
    uint32 pair_index
)
{
    uint32 atom_id;

    if (pair_index >= resident->lexical_pair_count)
    {
        sae_payload_error("unified lexical pair is out of range");
    }
    atom_id = sae_resident_read_u32(
        resident,
        resident->lexical_pairs_offset + (Size) pair_index * 8u
    );
    if (atom_id >= resident->lexical_dims)
    {
        sae_payload_error("unified lexical atom is out of range");
    }
    return atom_id;
}

static uint32
sae_resident_lexical_term_frequency(
    const SaeEvidenceResidentPayload *resident,
    uint32 pair_index
)
{
    uint32 term_frequency;

    if (pair_index >= resident->lexical_pair_count)
    {
        sae_payload_error("unified lexical pair is out of range");
    }
    term_frequency = sae_resident_read_u32(
        resident,
        resident->lexical_pairs_offset + (Size) pair_index * 8u + 4u
    );
    if (term_frequency == 0)
    {
        sae_payload_error("unified lexical term frequency is zero");
    }
    return term_frequency;
}

static uint32
sae_resident_semantic_frontier_start(
    const SaeEvidenceResidentPayload *resident,
    uint32 doc_ord
)
{
    if (doc_ord > resident->doc_count)
    {
        sae_payload_error("unified semantic frontier is unavailable");
    }
    return sae_resident_read_u32(
        resident,
        resident->semantic_frontier_starts_offset +
            (Size) doc_ord * sizeof(uint32)
    );
}

static uint32
sae_resident_semantic_frontier_atom_id(
    const SaeEvidenceResidentPayload *resident,
    uint32 pair_index
)
{
    uint32 atom_id;

    if (pair_index >= resident->semantic_frontier_pair_count)
    {
        sae_payload_error("unified semantic frontier pair is out of range");
    }
    atom_id = sae_resident_read_u32(
        resident,
        resident->semantic_frontier_pairs_offset +
            (Size) pair_index * 8u
    );
    if (atom_id < resident->lexical_dims ||
        atom_id >= resident->atom_count)
    {
        sae_payload_error("unified semantic frontier atom is out of range");
    }
    return atom_id;
}

static float4
sae_resident_semantic_frontier_impact(
    const SaeEvidenceResidentPayload *resident,
    uint32 pair_index
)
{
    float4 impact;

    if (pair_index >= resident->semantic_frontier_pair_count)
    {
        sae_payload_error("unified semantic frontier pair is out of range");
    }
    impact = sae_resident_read_f32(
        resident,
        resident->semantic_frontier_pairs_offset +
            (Size) pair_index * 8u + 4u
    );
    if (!isfinite((double) impact) || impact <= 0.0f)
    {
        sae_payload_error("unified semantic frontier impact is invalid");
    }
    return impact;
}

static uint32
sae_resident_lexical_atom_start(
    const SaeEvidenceResidentPayload *resident,
    uint32 atom_id
)
{
    if (atom_id > resident->lexical_dims)
    {
        sae_payload_error("unified lexical atom start is unavailable");
    }
    return sae_resident_read_u32(
        resident,
        resident->lexical_atom_starts_offset +
            (Size) atom_id * sizeof(uint32)
    );
}

static uint32
sae_resident_lexical_atom_doc_ord(
    const SaeEvidenceResidentPayload *resident,
    uint32 posting_index
)
{
    uint32 doc_ord;

    if (posting_index >= resident->lexical_atom_posting_count)
    {
        sae_payload_error("unified lexical atom posting is out of range");
    }
    doc_ord = sae_resident_read_u32(
        resident,
        resident->lexical_atom_postings_offset +
            (Size) posting_index * 2u * sizeof(uint32)
    );
    if (doc_ord >= resident->doc_count)
    {
        sae_payload_error("unified lexical atom document is out of range");
    }
    return doc_ord;
}

static uint32
sae_resident_lexical_atom_term_frequency(
    const SaeEvidenceResidentPayload *resident,
    uint32 posting_index
)
{
    uint32 term_frequency;

    if (posting_index >= resident->lexical_atom_posting_count)
    {
        sae_payload_error("unified lexical atom posting is out of range");
    }
    term_frequency = sae_resident_read_u32(
        resident,
        resident->lexical_atom_postings_offset +
            (Size) posting_index * 2u * sizeof(uint32) + sizeof(uint32)
    );
    if (term_frequency == 0)
    {
        sae_payload_error("unified lexical atom term frequency is zero");
    }
    return term_frequency;
}

static uint32
sae_resident_semantic_atom_start(
    const SaeEvidenceResidentPayload *resident,
    uint32 semantic_atom
)
{
    uint32 semantic_dims = resident->atom_count - resident->lexical_dims;

    if (semantic_atom > semantic_dims)
    {
        sae_payload_error("unified semantic atom start is unavailable");
    }
    return sae_resident_read_u32(
        resident,
        resident->semantic_atom_starts_offset +
            (Size) semantic_atom * sizeof(uint32)
    );
}

static uint32
sae_resident_semantic_atom_doc_ord(
    const SaeEvidenceResidentPayload *resident,
    uint32 posting_index
)
{
    uint32 doc_ord;

    if (posting_index >= resident->semantic_atom_posting_count)
    {
        sae_payload_error("unified semantic atom posting is out of range");
    }
    doc_ord = sae_resident_read_u32(
        resident,
        resident->semantic_atom_postings_offset +
            (Size) posting_index * 2u * sizeof(uint32)
    );
    if (doc_ord >= resident->doc_count)
    {
        sae_payload_error("unified semantic atom document is out of range");
    }
    return doc_ord;
}

static uint32
sae_resident_semantic_atom_local_rank(
    const SaeEvidenceResidentPayload *resident,
    uint32 posting_index
)
{
    uint32 local_rank;

    if (posting_index >= resident->semantic_atom_posting_count)
    {
        sae_payload_error("unified semantic atom posting is out of range");
    }
    local_rank = sae_resident_read_u32(
        resident,
        resident->semantic_atom_postings_offset +
            (Size) posting_index * 2u * sizeof(uint32) + sizeof(uint32)
    );
    if (local_rank >= resident->semantic_rank_level_count)
    {
        sae_payload_error("unified semantic atom rank is out of range");
    }
    return local_rank;
}

static uint32
sae_resident_semantic_rank_start(
    const SaeEvidenceResidentPayload *resident,
    uint32 local_rank
)
{
    if (local_rank > resident->semantic_rank_level_count)
    {
        sae_payload_error("unified semantic rank start is unavailable");
    }
    return sae_resident_read_u32(
        resident,
        resident->semantic_rank_starts_offset +
            (Size) local_rank * sizeof(uint32)
    );
}

static uint32
sae_resident_semantic_rank_doc_ord(
    const SaeEvidenceResidentPayload *resident,
    uint32 candidate_index
)
{
    uint32 doc_ord;

    if (candidate_index >= resident->semantic_rank_candidate_count)
    {
        sae_payload_error("unified semantic rank candidate is out of range");
    }
    doc_ord = sae_resident_read_u32(
        resident,
        resident->semantic_rank_candidates_offset +
            (Size) candidate_index * sizeof(uint32)
    );
    if (doc_ord >= resident->doc_count)
    {
        sae_payload_error("unified semantic rank document is out of range");
    }
    return doc_ord;
}

static uint32
sae_resident_head_start(
    const SaeEvidenceResidentPayload *resident,
    uint32 atom_id)
{
    return sae_resident_read_u32(
        resident,
        resident->head_starts_offset + (Size) atom_id * sizeof(uint32));
}

static uint32
sae_resident_head_doc_ord(
    const SaeEvidenceResidentPayload *resident,
    uint32 pair_index)
{
    uint32 doc_ord;

    if (pair_index >= resident->head_pair_count)
    {
        sae_payload_error("unified semantic head pair out of range");
    }
    doc_ord = sae_resident_read_u32(
        resident,
        resident->head_pairs_offset + (Size) pair_index * 8u);
    if (doc_ord >= resident->doc_count)
    {
        sae_payload_error("unified semantic head doc out of range");
    }
    return doc_ord;
}

static float4
sae_resident_head_impact(
    const SaeEvidenceResidentPayload *resident,
    uint32 pair_index
)
{
    float4 impact;

    if (pair_index >= resident->head_pair_count)
    {
        sae_payload_error("unified semantic head pair out of range");
    }
    impact = sae_resident_read_f32(
        resident,
        resident->head_pairs_offset +
            (Size) pair_index * 8u + sizeof(uint32)
    );
    if (!isfinite((double) impact) || impact <= 0.0f)
    {
        sae_payload_error("unified semantic head impact is invalid");
    }
    return impact;
}

static bool
sae_evidence_resident_view_init_source(
    const uint8 *data,
    Size len,
    SaeEvidenceResidentReadFn read_fn,
    void *read_context,
    SaeEvidenceResidentPayload *resident)
{
    uint8 magic[SBMX_MAGIC_LEN];
    Size offset;
    Size doc_start_bytes;
    Size doc_vector_bytes;
    Size head_start_bytes;
    Size head_pair_bytes;
    Size doc_length_bytes;
    Size lexical_start_bytes;
    Size lexical_pair_bytes;
    Size semantic_frontier_start_bytes;
    Size semantic_frontier_pair_bytes;
    Size lexical_atom_start_bytes;
    Size lexical_atom_posting_bytes;
    Size semantic_atom_start_bytes;
    Size semantic_atom_posting_bytes;
    Size semantic_rank_start_bytes;
    Size semantic_rank_candidate_bytes;
    Size expected_len;

    memset(resident, 0, sizeof(*resident));
    if ((data == NULL && read_fn == NULL) || len < SBMX_MAGIC_LEN)
    {
        return false;
    }
    resident->data = data;
    resident->read_fn = read_fn;
    resident->read_context = read_context;
    resident->len = len;
    sae_resident_copy_bytes(resident, 0, magic, sizeof(magic));
    if (memcmp(magic, EATM_EVIDENCE_UNIFIED_MAGIC, SBMX_MAGIC_LEN) != 0)
    {
        return false;
    }
    if (len < SBMX_MAGIC_LEN +
            EATM_UNIFIED_HEADER_U32_COUNT * sizeof(uint32))
    {
        sae_payload_error("unified semantic payload header is truncated");
    }
    if (sae_resident_read_u32(resident, SBMX_MAGIC_LEN)
        != EATM_EVIDENCE_VERSION)
    {
        sae_payload_error("unsupported unified semantic payload version");
    }
    resident->impact_head_size = sae_resident_read_u32(
        resident,
        SBMX_MAGIC_LEN + sizeof(uint32));
    resident->doc_count = sae_resident_read_u32(
        resident,
        SBMX_MAGIC_LEN + 2u * sizeof(uint32));
    resident->atom_count = sae_resident_read_u32(
        resident,
        SBMX_MAGIC_LEN + 3u * sizeof(uint32));
    resident->doc_pair_count = sae_resident_read_u32(
        resident,
        SBMX_MAGIC_LEN + 4u * sizeof(uint32));
    resident->head_pair_count = sae_resident_read_u32(
        resident,
        SBMX_MAGIC_LEN + 5u * sizeof(uint32));
    resident->lexical_dims = sae_resident_read_u32(
        resident,
        SBMX_MAGIC_LEN + 6u * sizeof(uint32));
    resident->lexical_pair_count = sae_resident_read_u32(
        resident,
        SBMX_MAGIC_LEN + 7u * sizeof(uint32));
    resident->semantic_frontier_pair_count = sae_resident_read_u32(
        resident,
        SBMX_MAGIC_LEN + 8u * sizeof(uint32));
    resident->method = sae_resident_read_u32(
        resident,
        SBMX_MAGIC_LEN + 9u * sizeof(uint32));
    resident->idf_method = sae_resident_read_u32(
        resident,
        SBMX_MAGIC_LEN + 10u * sizeof(uint32));
    resident->k1 = sae_resident_read_f32(
        resident,
        SBMX_MAGIC_LEN + 11u * sizeof(uint32));
    resident->b = sae_resident_read_f32(
        resident,
        SBMX_MAGIC_LEN + 12u * sizeof(uint32));
    resident->delta = sae_resident_read_f32(
        resident,
        SBMX_MAGIC_LEN + 13u * sizeof(uint32));
    resident->semantic_budget_ratio = sae_resident_read_f32(
        resident,
        SBMX_MAGIC_LEN + 14u * sizeof(uint32));
    resident->lexical_atom_posting_count = sae_resident_read_u32(
        resident,
        SBMX_MAGIC_LEN + 15u * sizeof(uint32));
    resident->semantic_atom_posting_count = sae_resident_read_u32(
        resident,
        SBMX_MAGIC_LEN + 16u * sizeof(uint32));
    resident->semantic_rank_level_count = sae_resident_read_u32(
        resident,
        SBMX_MAGIC_LEN + 17u * sizeof(uint32));
    resident->semantic_rank_candidate_count = sae_resident_read_u32(
        resident,
        SBMX_MAGIC_LEN + 18u * sizeof(uint32));
    resident->total_doc_length = sae_resident_read_u64(
        resident,
        SBMX_MAGIC_LEN + 19u * sizeof(uint32));
    if (resident->lexical_dims == 0u ||
        resident->lexical_dims >= resident->atom_count ||
        resident->method > 4u || resident->idf_method > 4u ||
        !isfinite((double) resident->k1) || resident->k1 < 0.0f ||
        !isfinite((double) resident->b) || resident->b < 0.0f ||
        resident->b > 1.0f ||
        !isfinite((double) resident->delta) ||
        resident->delta < 0.0f ||
        !isfinite((double) resident->semantic_budget_ratio) ||
        resident->semantic_budget_ratio <= 0.0f)
    {
        sae_payload_error("unified semantic payload contract is invalid");
    }
    if (resident->impact_head_size == 0u)
    {
        sae_payload_error("unified semantic impact head is empty");
    }
    if (resident->atom_count == 0u)
    {
        sae_payload_error("unified semantic atom dimensions are empty");
    }
    if (resident->doc_count == 0u &&
        (resident->doc_pair_count != 0u ||
         resident->head_pair_count != 0u ||
         resident->lexical_pair_count != 0u ||
         resident->semantic_frontier_pair_count != 0u ||
         resident->lexical_atom_posting_count != 0u ||
         resident->semantic_atom_posting_count != 0u ||
         resident->semantic_rank_candidate_count != 0u ||
         resident->total_doc_length != 0u))
    {
        sae_payload_error("empty unified semantic payload contains pairs");
    }
    if (resident->lexical_atom_posting_count !=
            resident->lexical_pair_count ||
        resident->semantic_atom_posting_count !=
            resident->semantic_frontier_pair_count ||
        resident->semantic_rank_candidate_count !=
            resident->semantic_frontier_pair_count)
    {
        sae_payload_error("unified semantic auxiliary postings diverged");
    }

    offset = SBMX_MAGIC_LEN +
        EATM_UNIFIED_HEADER_U32_COUNT * sizeof(uint32);
    resident->doc_starts_offset = offset;
    doc_start_bytes = sae_resident_mul_size(
        (Size) resident->doc_count + 1u,
        sizeof(uint32));
    offset = sae_resident_add_size(offset, doc_start_bytes);
    resident->doc_vectors_offset = offset;
    doc_vector_bytes = sae_resident_mul_size(
        resident->doc_pair_count,
        8u);
    offset = sae_resident_add_size(offset, doc_vector_bytes);
    resident->head_starts_offset = offset;
    head_start_bytes = sae_resident_mul_size(
        (Size) resident->atom_count + 1u,
        sizeof(uint32));
    offset = sae_resident_add_size(offset, head_start_bytes);
    resident->head_pairs_offset = offset;
    head_pair_bytes = sae_resident_mul_size(
        resident->head_pair_count,
        8u);
    offset = sae_resident_add_size(offset, head_pair_bytes);
    resident->doc_lengths_offset = offset;
    doc_length_bytes = sae_resident_mul_size(
        resident->doc_count,
        sizeof(uint32));
    offset = sae_resident_add_size(offset, doc_length_bytes);
    resident->lexical_starts_offset = offset;
    lexical_start_bytes = sae_resident_mul_size(
        (Size) resident->doc_count + 1u,
        sizeof(uint32));
    offset = sae_resident_add_size(offset, lexical_start_bytes);
    resident->lexical_pairs_offset = offset;
    lexical_pair_bytes = sae_resident_mul_size(
        resident->lexical_pair_count,
        2u * sizeof(uint32));
    offset = sae_resident_add_size(offset, lexical_pair_bytes);
    resident->semantic_frontier_starts_offset = offset;
    semantic_frontier_start_bytes = sae_resident_mul_size(
        (Size) resident->doc_count + 1u,
        sizeof(uint32));
    offset = sae_resident_add_size(
        offset,
        semantic_frontier_start_bytes);
    resident->semantic_frontier_pairs_offset = offset;
    semantic_frontier_pair_bytes = sae_resident_mul_size(
        resident->semantic_frontier_pair_count,
        8u);
    offset = sae_resident_add_size(
        offset,
        semantic_frontier_pair_bytes);
    resident->lexical_atom_starts_offset = offset;
    lexical_atom_start_bytes = sae_resident_mul_size(
        (Size) resident->lexical_dims + 1u,
        sizeof(uint32));
    offset = sae_resident_add_size(offset, lexical_atom_start_bytes);
    resident->lexical_atom_postings_offset = offset;
    lexical_atom_posting_bytes = sae_resident_mul_size(
        resident->lexical_atom_posting_count,
        2u * sizeof(uint32));
    offset = sae_resident_add_size(offset, lexical_atom_posting_bytes);
    resident->semantic_atom_starts_offset = offset;
    semantic_atom_start_bytes = sae_resident_mul_size(
        (Size) resident->atom_count - resident->lexical_dims + 1u,
        sizeof(uint32));
    offset = sae_resident_add_size(offset, semantic_atom_start_bytes);
    resident->semantic_atom_postings_offset = offset;
    semantic_atom_posting_bytes = sae_resident_mul_size(
        resident->semantic_atom_posting_count,
        2u * sizeof(uint32));
    offset = sae_resident_add_size(offset, semantic_atom_posting_bytes);
    resident->semantic_rank_starts_offset = offset;
    semantic_rank_start_bytes = sae_resident_mul_size(
        (Size) resident->semantic_rank_level_count + 1u,
        sizeof(uint32));
    offset = sae_resident_add_size(offset, semantic_rank_start_bytes);
    resident->semantic_rank_candidates_offset = offset;
    semantic_rank_candidate_bytes = sae_resident_mul_size(
        resident->semantic_rank_candidate_count,
        sizeof(uint32));
    offset = sae_resident_add_size(
        offset,
        semantic_rank_candidate_bytes);
    expected_len = offset;
    if (expected_len != len)
    {
        sae_payload_error("unified semantic payload length mismatch");
    }

    if (sae_resident_doc_start(resident, 0) != 0u ||
        sae_resident_doc_start(resident, resident->doc_count) !=
            resident->doc_pair_count)
    {
        sae_payload_error("unified semantic doc starts do not cover pairs");
    }
    if (sae_resident_head_start(resident, 0) != 0u ||
        sae_resident_head_start(resident, resident->atom_count) !=
            resident->head_pair_count)
    {
        sae_payload_error("unified semantic head starts do not cover pairs");
    }
    if (sae_resident_read_u32(
             resident,
             resident->lexical_starts_offset) != 0u ||
         sae_resident_read_u32(
             resident,
             resident->lexical_starts_offset +
                 (Size) resident->doc_count * sizeof(uint32)) !=
             resident->lexical_pair_count ||
         sae_resident_read_u32(
             resident,
             resident->semantic_frontier_starts_offset) != 0u ||
         sae_resident_read_u32(
             resident,
             resident->semantic_frontier_starts_offset +
                 (Size) resident->doc_count * sizeof(uint32)) !=
             resident->semantic_frontier_pair_count ||
         sae_resident_read_u32(
             resident,
             resident->lexical_atom_starts_offset) != 0u ||
         sae_resident_read_u32(
             resident,
             resident->lexical_atom_starts_offset +
                 (Size) resident->lexical_dims * sizeof(uint32)) !=
             resident->lexical_atom_posting_count ||
         sae_resident_read_u32(
             resident,
             resident->semantic_atom_starts_offset) != 0u ||
         sae_resident_read_u32(
             resident,
             resident->semantic_atom_starts_offset +
                 ((Size) resident->atom_count - resident->lexical_dims) *
                     sizeof(uint32)) !=
             resident->semantic_atom_posting_count ||
         sae_resident_read_u32(
             resident,
             resident->semantic_rank_starts_offset) != 0u ||
         sae_resident_read_u32(
             resident,
             resident->semantic_rank_starts_offset +
                 (Size) resident->semantic_rank_level_count *
                     sizeof(uint32)) !=
             resident->semantic_rank_candidate_count)
    {
        sae_payload_error("unified evidence supplemental starts are invalid");
    }
    return true;
}

static bool
sae_evidence_resident_reader_view_init(
    Size len,
    SaeEvidenceResidentReadFn read_fn,
    void *read_context,
    SaeEvidenceResidentPayload *resident)
{
    return sae_evidence_resident_view_init_source(
        NULL,
        len,
        read_fn,
        read_context,
        resident);
}

Ii42SemanticDocumentCursor *
ii42_semantic_document_cursor_open(Ii42SemanticReader *reader)
{
    Ii42SemanticDocumentCursor *cursor;

    if (reader == NULL)
    {
        ereport(ERROR, (errmsg("ii42 semantic reader is required")));
    }
    cursor = palloc0(sizeof(*cursor));
    cursor->reader = reader;
    if (!sae_evidence_resident_reader_view_init(
            ii42_semantic_reader_length(reader),
            ii42_semantic_reader_copy,
            reader,
            &cursor->resident))
    {
        pfree(cursor);
        ereport(ERROR, (errmsg("ii42 semantic generation is not unified")));
    }
    if (cursor->resident.doc_count !=
        ii42_semantic_reader_doc_count(reader))
    {
        pfree(cursor);
        ereport(
            ERROR,
            (errmsg("ii42 semantic generation document maps diverged"))
        );
    }
    return cursor;
}

void
ii42_semantic_document_cursor_info(
    const Ii42SemanticDocumentCursor *cursor,
    Ii42SemanticGenerationInfo *info_out)
{
    const SaeEvidenceResidentPayload *resident;

    if (cursor == NULL || info_out == NULL)
    {
        ereport(ERROR, (errmsg("ii42 semantic generation info is required")));
    }
    resident = &cursor->resident;
    memset(info_out, 0, sizeof(*info_out));
    info_out->doc_count = resident->doc_count;
    info_out->lexical_dims = resident->lexical_dims;
    info_out->semantic_dims = resident->atom_count - resident->lexical_dims;
    info_out->method = resident->method;
    info_out->idf_method = resident->idf_method;
    info_out->k1 = resident->k1;
    info_out->b = resident->b;
    info_out->delta = resident->delta;
    info_out->semantic_budget_ratio = resident->semantic_budget_ratio;
}

uint32
ii42_semantic_document_cursor_doc_length(
    const Ii42SemanticDocumentCursor *cursor,
    uint32 doc_ord)
{
    if (cursor == NULL)
    {
        ereport(ERROR, (errmsg("ii42 semantic document cursor is required")));
    }
    return sae_resident_doc_length(&cursor->resident, doc_ord);
}

uint32
ii42_semantic_document_cursor_lexical_count(
    const Ii42SemanticDocumentCursor *cursor,
    uint32 doc_ord)
{
    uint32 start;
    uint32 end;

    if (cursor == NULL)
    {
        ereport(ERROR, (errmsg("ii42 semantic document cursor is required")));
    }
    start = sae_resident_lexical_start(&cursor->resident, doc_ord);
    end = sae_resident_lexical_start(&cursor->resident, doc_ord + 1u);
    if (start > end || end > cursor->resident.lexical_pair_count)
    {
        sae_payload_error("unified lexical document row is invalid");
    }
    return end - start;
}

void
ii42_semantic_document_cursor_lexical_pair(
    const Ii42SemanticDocumentCursor *cursor,
    uint32 doc_ord,
    uint32 pair_offset,
    uint32 *atom_id_out,
    uint32 *term_frequency_out)
{
    uint32 start;
    uint32 count;

    if (cursor == NULL || atom_id_out == NULL ||
        term_frequency_out == NULL)
    {
        ereport(ERROR, (errmsg("ii42 semantic lexical pair is required")));
    }
    start = sae_resident_lexical_start(&cursor->resident, doc_ord);
    count = ii42_semantic_document_cursor_lexical_count(cursor, doc_ord);
    if (pair_offset >= count)
    {
        sae_payload_error("unified lexical pair offset is out of range");
    }
    *atom_id_out = sae_resident_lexical_atom_id(
        &cursor->resident,
        start + pair_offset
    );
    *term_frequency_out = sae_resident_lexical_term_frequency(
        &cursor->resident,
        start + pair_offset
    );
}

uint32
ii42_semantic_document_cursor_semantic_count(
    const Ii42SemanticDocumentCursor *cursor,
    uint32 doc_ord)
{
    uint32 start;
    uint32 end;

    if (cursor == NULL)
    {
        ereport(ERROR, (errmsg("ii42 semantic document cursor is required")));
    }
    start = sae_resident_semantic_frontier_start(
        &cursor->resident,
        doc_ord
    );
    end = sae_resident_semantic_frontier_start(
        &cursor->resident,
        doc_ord + 1u
    );
    if (start > end || end > cursor->resident.semantic_frontier_pair_count)
    {
        sae_payload_error("unified semantic document row is invalid");
    }
    return end - start;
}

void
ii42_semantic_document_cursor_semantic_pair(
    const Ii42SemanticDocumentCursor *cursor,
    uint32 doc_ord,
    uint32 pair_offset,
    uint32 *atom_id_out,
    float4 *impact_out)
{
    uint32 start;
    uint32 count;

    if (cursor == NULL || atom_id_out == NULL || impact_out == NULL)
    {
        ereport(ERROR, (errmsg("ii42 semantic frontier pair is required")));
    }
    start = sae_resident_semantic_frontier_start(
        &cursor->resident,
        doc_ord
    );
    count = ii42_semantic_document_cursor_semantic_count(cursor, doc_ord);
    if (pair_offset >= count)
    {
        sae_payload_error("unified semantic pair offset is out of range");
    }
    *atom_id_out = sae_resident_semantic_frontier_atom_id(
        &cursor->resident,
        start + pair_offset
    );
    *impact_out = sae_resident_semantic_frontier_impact(
        &cursor->resident,
        start + pair_offset
    );
}

void
ii42_semantic_document_cursor_close(Ii42SemanticDocumentCursor *cursor)
{
    if (cursor != NULL)
    {
        pfree(cursor);
    }
}

static int
sae_compare_score_row_resident(const void *left_ptr, const void *right_ptr)
{
    const SaeScoreRow *left = (const SaeScoreRow *) left_ptr;
    const SaeScoreRow *right = (const SaeScoreRow *) right_ptr;

    if (left->score > right->score)
    {
        return -1;
    }
    if (left->score < right->score)
    {
        return 1;
    }
    if (left->doc_ord < right->doc_ord)
    {
        return -1;
    }
    if (left->doc_ord > right->doc_ord)
    {
        return 1;
    }
    return 0;
}

static int
sae_compare_query_dim_id(const void *left_ptr, const void *right_ptr)
{
    const SaeQueryDim *left = (const SaeQueryDim *) left_ptr;
    const SaeQueryDim *right = (const SaeQueryDim *) right_ptr;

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

static void
sae_collect_resident_evidence_candidates_for_dim(
    const SaeEvidenceResidentPayload *resident,
    uint32 dim,
    uint32 *candidate_docs,
    uint32 candidate_capacity,
    uint32 *candidate_count,
    SaeCandidateTrace *trace)
{
    uint32 start;
    uint32 end;
    uint32 count;

    if (dim >= resident->atom_count)
    {
        return;
    }
    start = sae_resident_head_start(resident, dim);
    end = sae_resident_head_start(resident, dim + 1u);
    if (start > end || end > resident->head_pair_count)
    {
        sae_payload_error("unified semantic head starts out of bounds");
    }
    count = end - start;
    if (count > resident->impact_head_size)
    {
        count = resident->impact_head_size;
    }

    trace->generator_entry_visits++;
    for (uint32 i = 0; i < count; i++)
    {
        uint32 doc_ord = sae_resident_head_doc_ord(resident, start + i);

        if (*candidate_count >= candidate_capacity)
        {
            sae_payload_error("unified semantic candidate buffer overflow");
        }
        trace->generator_decoded_postings++;
        trace->candidate_postings++;
        candidate_docs[*candidate_count] = doc_ord;
        (*candidate_count)++;
    }
}

static double
sae_score_resident_doc_vector_scan(
    const SaeEvidenceResidentPayload *resident,
    const float4 *query_weights,
    const uint32 *doc_starts,
    uint8 *doc_vector_buffer,
    Size doc_vector_buffer_bytes,
    uint32 doc_ord,
    SaeCandidateTrace *trace)
{
    uint32 start;
    uint32 end;
    uint32 pair_count;
    Size vector_bytes;
    const uint8 *vector_data;
    double score = 0.0;

    if (doc_ord >= resident->doc_count)
    {
        sae_payload_error("unified semantic scoring doc_ord out of range");
    }
    if (doc_starts != NULL)
    {
        start = doc_starts[doc_ord];
        end = doc_starts[doc_ord + 1u];
    }
    else
    {
        start = sae_resident_doc_start(resident, doc_ord);
        end = sae_resident_doc_start(resident, doc_ord + 1u);
    }
    if (start > end || end > resident->doc_pair_count)
    {
        sae_payload_error("unified semantic doc starts out of bounds");
    }
    pair_count = end - start;
    vector_bytes = sae_resident_mul_size((Size) pair_count, 8u);
    if (resident->read_fn != NULL)
    {
        if (vector_bytes > doc_vector_buffer_bytes ||
            (vector_bytes > 0 && doc_vector_buffer == NULL))
        {
            sae_payload_error(
                "unified semantic doc-vector buffer is too small"
            );
        }
        /*
         * The semantic reader is page-backed. Copy one contiguous document
         * slice instead of issuing two four-byte reader calls per atom.
         */
        sae_resident_copy_bytes(
            resident,
            resident->doc_vectors_offset + (Size) start * 8u,
            doc_vector_buffer,
            vector_bytes);
        vector_data = doc_vector_buffer;
    }
    else
    {
        vector_data = sae_resident_read_bytes(
            resident,
            resident->doc_vectors_offset + (Size) start * 8u,
            vector_bytes);
    }
    for (uint32 i = 0; i < pair_count; i++)
    {
        const uint8 *pair = vector_data + (Size) i * 8u;
        uint32 atom_id = sae_decode_u32(pair);
        uint32 impact_bits;
        float4 impact;
        float4 weight;

        if (atom_id >= resident->atom_count)
        {
            sae_payload_error("unified semantic doc atom out of range");
        }
        impact_bits = sae_decode_u32(pair + 4u);
        memcpy(&impact, &impact_bits, sizeof(impact));
        trace->rerank_doc_terms++;
        weight = query_weights[atom_id];
        if (weight != 0.0f)
        {
            score += (double) weight
                * (double) impact;
            trace->rerank_score_terms++;
        }
    }
    return score;
}

static SaeQueryDim *
sae_prepare_query_dims(
    const SaeQueryRow *query,
    uint32 atom_count,
    uint32 *query_dim_count)
{
    SaeQueryDim *query_dims;
    uint32 filtered_count = 0;
    uint32 merged_count = 0;

    query_dims = palloc0((Size) query->dim_count * sizeof(*query_dims));
    for (uint32 i = 0; i < query->dim_count; i++)
    {
        if (query->dims[i].global_dim_id < atom_count)
        {
            query_dims[filtered_count] = query->dims[i];
            filtered_count++;
        }
    }
    qsort(
        query_dims,
        filtered_count,
        sizeof(*query_dims),
        sae_compare_query_dim_id);
    for (uint32 i = 0; i < filtered_count; i++)
    {
        if (merged_count > 0 &&
            query_dims[merged_count - 1u].global_dim_id ==
                query_dims[i].global_dim_id)
        {
            float4 merged_weight =
                query_dims[merged_count - 1u].query_weight +
                query_dims[i].query_weight;

            if (!isfinite((double) merged_weight))
            {
                ereport(ERROR, (errmsg("merged query weight is not finite")));
            }
            query_dims[merged_count - 1u].query_weight = merged_weight;
        }
        else
        {
            query_dims[merged_count] = query_dims[i];
            merged_count++;
        }
    }
    *query_dim_count = merged_count;
    return query_dims;
}

static int
sae_compare_uint32(const void *left_ptr, const void *right_ptr)
{
    uint32 left = *(const uint32 *) left_ptr;
    uint32 right = *(const uint32 *) right_ptr;

    if (left < right)
    {
        return -1;
    }
    if (left > right)
    {
        return 1;
    }
    return 0;
}

static uint32
sae_select_visible_top_rows(
    SaeScoreRow *rows,
    uint32 row_count,
    const SaeTidMap *visible_map,
    uint32 top_k)
{
    uint32 selected_count = 0;

    for (uint32 i = 0; i < row_count && selected_count < top_k; i++)
    {
        if (!sae_doc_visible(visible_map, rows[i].doc_ord))
        {
            continue;
        }
        if (selected_count != i)
        {
            rows[selected_count] = rows[i];
        }
        selected_count++;
    }
    return selected_count;
}

static SaeCandidateResult
sae_run_evidence_atom_query_resident(
    const SaeEvidenceResidentPayload *resident,
    const SaeQueryRow *query,
    const SaeTidMap *visible_map,
    uint32 top_k)
{
    SaeQueryDim *query_dims;
    float4 *query_weights;
    uint32 *doc_starts = NULL;
    uint8 *doc_vector_buffer = NULL;
    uint32 *candidate_docs;
    SaeScoreRow *rows;
    SaeCandidateResult result;
    Size candidate_capacity_size;
    Size doc_vector_buffer_bytes = 0;
    uint32 query_dim_count;
    uint32 raw_candidate_count = 0;
    uint32 candidate_count = 0;
    uint32 scored_count = 0;
    bool use_reader = resident->read_fn != NULL;

    memset(&result, 0, sizeof(result));
    if (top_k == 0u ||
        resident->impact_head_size == 0u ||
        resident->doc_count == 0u ||
        resident->atom_count == 0u)
    {
        result.rows = palloc0(0);
        return result;
    }

    query_dims = sae_prepare_query_dims(
        query,
        resident->atom_count,
        &query_dim_count);
    if (query_dim_count == 0u)
    {
        result.rows = palloc0(0);
        pfree(query_dims);
        return result;
    }
    candidate_capacity_size = (Size) query_dim_count *
        (Size) resident->impact_head_size;
    if (candidate_capacity_size > (Size) UINT32_MAX ||
        candidate_capacity_size > MaxAllocSize / sizeof(*candidate_docs))
    {
        sae_payload_error("unified semantic candidate set is too large");
    }
    candidate_docs = palloc0(
        candidate_capacity_size * sizeof(*candidate_docs));
    query_weights = palloc0(
        (Size) resident->atom_count * sizeof(*query_weights));
    for (uint32 i = 0; i < query_dim_count; i++)
    {
        uint32 dim = query_dims[i].global_dim_id;

        query_weights[dim] = query_dims[i].query_weight;
    }
    if (use_reader)
    {
        doc_starts = sae_load_resident_doc_starts(resident);
        if (doc_starts == NULL)
        {
            sae_payload_error("unified semantic doc starts are missing");
        }
    }

    result.trace.query_terms = query->dim_count;
    result.trace.selected_terms = query_dim_count;
    for (uint32 i = 0; i < query_dim_count; i++)
    {
        sae_collect_resident_evidence_candidates_for_dim(
            resident,
            query_dims[i].global_dim_id,
            candidate_docs,
            (uint32) candidate_capacity_size,
            &raw_candidate_count,
            &result.trace);
    }
    qsort(
        candidate_docs,
        raw_candidate_count,
        sizeof(*candidate_docs),
        sae_compare_uint32);
    for (uint32 i = 0; i < raw_candidate_count; i++)
    {
        if (candidate_count == 0u ||
            candidate_docs[candidate_count - 1u] != candidate_docs[i])
        {
            candidate_docs[candidate_count] = candidate_docs[i];
            candidate_count++;
        }
    }
    result.trace.candidate_docs = candidate_count;
    rows = palloc0((Size) candidate_count * sizeof(*rows));
    if (use_reader)
    {
        uint32 max_doc_pairs = 0;

        for (uint32 i = 0; i < candidate_count; i++)
        {
            uint32 doc_ord = candidate_docs[i];
            uint32 pair_count =
                doc_starts[doc_ord + 1u] - doc_starts[doc_ord];

            max_doc_pairs = Max(max_doc_pairs, pair_count);
        }
        doc_vector_buffer_bytes = sae_resident_mul_size(
            (Size) max_doc_pairs,
            8u);
        if (doc_vector_buffer_bytes > MaxAllocSize)
        {
            sae_payload_error(
                "unified semantic doc-vector buffer is too large"
            );
        }
        if (doc_vector_buffer_bytes > 0)
        {
            doc_vector_buffer = palloc(doc_vector_buffer_bytes);
        }
    }

    for (uint32 i = 0; i < candidate_count; i++)
    {
        uint32 doc_ord = candidate_docs[i];
        double score;

        score = sae_score_resident_doc_vector_scan(
            resident,
            query_weights,
            doc_starts,
            doc_vector_buffer,
            doc_vector_buffer_bytes,
            doc_ord,
            &result.trace);
        if (score > 0.0)
        {
            rows[scored_count].doc_ord = doc_ord;
            rows[scored_count].score = score;
            scored_count++;
        }
    }
    result.trace.scored_docs = scored_count;
    sae_sort_resident = resident;
    qsort(
        rows,
        scored_count,
        sizeof(*rows),
        sae_compare_score_row_resident);
    result.rows = rows;
    result.row_count = sae_select_visible_top_rows(
        rows,
        scored_count,
        visible_map,
        top_k);

    pfree(candidate_docs);
    pfree(query_weights);
    pfree(query_dims);
    if (doc_starts != NULL)
    {
        pfree(doc_starts);
    }
    if (doc_vector_buffer != NULL)
    {
        pfree(doc_vector_buffer);
    }
    return result;
}

static SaeQueryRow
sae_query_from_arrays(ArrayType *dims_array, ArrayType *weights_array)
{
    Datum *dim_datums;
    Datum *weight_datums;
    bool *dim_nulls;
    bool *weight_nulls;
    int dim_count;
    int weight_count;
    int16 dim_typlen;
    int16 weight_typlen;
    bool dim_typbyval;
    bool weight_typbyval;
    char dim_typalign;
    char weight_typalign;
    SaeQueryRow query;

    memset(&query, 0, sizeof(query));
    get_typlenbyvalalign(INT4OID, &dim_typlen, &dim_typbyval, &dim_typalign);
    get_typlenbyvalalign(
        FLOAT4OID,
        &weight_typlen,
        &weight_typbyval,
        &weight_typalign);
    deconstruct_array(
        dims_array,
        INT4OID,
        dim_typlen,
        dim_typbyval,
        dim_typalign,
        &dim_datums,
        &dim_nulls,
        &dim_count);
    deconstruct_array(
        weights_array,
        FLOAT4OID,
        weight_typlen,
        weight_typbyval,
        weight_typalign,
        &weight_datums,
        &weight_nulls,
        &weight_count);
    if (dim_count != weight_count)
    {
        ereport(ERROR, (errmsg("query_dims and query_weights length mismatch")));
    }
    query.dim_count = (uint32) dim_count;
    query.dims = palloc0((Size) query.dim_count * sizeof(*query.dims));
    for (int i = 0; i < dim_count; i++)
    {
        if (
            (dim_nulls != NULL && dim_nulls[i])
            || (weight_nulls != NULL && weight_nulls[i]))
        {
            ereport(ERROR, (errmsg("query arrays must not contain nulls")));
        }
        if (DatumGetInt32(dim_datums[i]) < 0)
        {
            ereport(ERROR, (errmsg("query dimensions must be non-negative")));
        }
        if (!isfinite((double) DatumGetFloat4(weight_datums[i])))
        {
            ereport(ERROR, (errmsg("query weights must be finite")));
        }
        query.dims[i].global_dim_id = (uint32) DatumGetInt32(dim_datums[i]);
        query.dims[i].query_weight = DatumGetFloat4(weight_datums[i]);
    }
    qsort(
        query.dims,
        query.dim_count,
        sizeof(*query.dims),
        sae_compare_query_dim_id);
    return query;
}

static void
ii42_checkout_require_superuser(void)
{
    if (!superuser())
    {
        ereport(
            ERROR,
            (
                errcode(ERRCODE_INSUFFICIENT_PRIVILEGE),
                errmsg("ii42 model checkout access requires superuser"),
                errhint(
                    "The model path is a server-local filesystem path. "
                    "Register models as a superuser, then expose SQL search "
                    "interfaces to ordinary users.")
            )
        );
    }
}

static void
ii42_checkout_validate_path(const char *model_path)
{
    if (model_path == NULL || model_path[0] == '\0')
    {
        ereport(ERROR, (errmsg("ii42 model path must not be empty")));
    }
    if (model_path[0] != '/')
    {
        ereport(ERROR, (errmsg("ii42 model path must be absolute")));
    }
    if (strchr(model_path, '\n') != NULL ||
        strchr(model_path, '\r') != NULL)
    {
        ereport(ERROR, (errmsg("ii42 model path must not contain newlines")));
    }
}

static char *
ii42_checkout_manifest_path(const char *model_path)
{
    int written;
    char path[MAXPGPATH];

    ii42_checkout_validate_path(model_path);
    written = snprintf(path, sizeof(path), "%s/manifest.json", model_path);
    if (written <= 0 || (size_t) written >= sizeof(path))
    {
        ereport(ERROR, (errmsg("ii42 model manifest path is too long")));
    }
    return pstrdup(path);
}

static char *ii42_checkout_artifact_path(
    const char *model_path,
    const char *artifact_key,
    const char *relpath);

static char *
ii42_checkout_read_manifest_text(const char *model_path, Size *len_out)
{
    char *path = ii42_checkout_manifest_path(model_path);
    struct stat st;
    int fd;
    char *buffer;
    Size len;
    Size pos = 0;

    if (stat(path, &st) != 0)
    {
        ereport(
            ERROR,
            (
                errcode_for_file_access(),
                errmsg("could not stat ii42 model manifest \"%s\": %m", path)
            )
        );
    }
    if (!S_ISREG(st.st_mode))
    {
        ereport(ERROR, (errmsg("ii42 model manifest must be a regular file")));
    }
    if (st.st_size <= 0 || st.st_size > II42_CHECKOUT_MAX_MANIFEST_BYTES)
    {
        ereport(
            ERROR,
            (errmsg("ii42 model manifest size must be between 1 byte and 16 MiB"))
        );
    }

    fd = open(path, O_RDONLY);
    if (fd < 0)
    {
        ereport(
            ERROR,
            (
                errcode_for_file_access(),
                errmsg("could not open ii42 model manifest \"%s\": %m", path)
            )
        );
    }

    len = (Size) st.st_size;
    buffer = palloc(len + 1);
    while (pos < len)
    {
        ssize_t nread = read(fd, buffer + pos, len - pos);

        if (nread < 0)
        {
            int saved_errno = errno;

            close(fd);
            errno = saved_errno;
            ereport(
                ERROR,
                (
                    errcode_for_file_access(),
                    errmsg("could not read ii42 model manifest \"%s\": %m", path)
                )
            );
        }
        if (nread == 0)
        {
            close(fd);
            ereport(ERROR, (errmsg("short read from ii42 model manifest")));
        }
        pos += (Size) nread;
    }
    close(fd);
    buffer[len] = '\0';
    if (len_out != NULL)
    {
        *len_out = len;
    }
    return buffer;
}

#ifdef II42_ENABLE_ONNXRUNTIME
static char *
ii42_checkout_read_artifact_text(
    const char *model_path,
    const char *artifact_key,
    const char *relpath,
    Size *len_out)
{
    char *path = ii42_checkout_artifact_path(model_path, artifact_key, relpath);
    struct stat st;
    int fd;
    char *buffer;
    Size len;
    Size pos = 0;

    if (stat(path, &st) != 0)
    {
        ereport(
            ERROR,
            (
                errcode_for_file_access(),
                errmsg("could not stat II-42 runtime model artifact \"%s\": %m", path)
            )
        );
    }
    if (!S_ISREG(st.st_mode))
    {
        ereport(
            ERROR,
            (
                errmsg("invalid II-42 runtime model artifact"),
                errdetail("artifact \"%s\" must be a regular file.",
                          artifact_key)
            )
        );
    }
    if (st.st_size <= 0 ||
        st.st_size > II42_CHECKOUT_MAX_ARTIFACT_TEXT_BYTES)
    {
        ereport(
            ERROR,
            (
                errmsg("invalid II-42 runtime model artifact"),
                errdetail(
                    "artifact \"%s\" size must be between 1 byte and 64 MiB.",
                    artifact_key)
            )
        );
    }

    fd = open(path, O_RDONLY);
    if (fd < 0)
    {
        ereport(
            ERROR,
            (
                errcode_for_file_access(),
                errmsg("could not open II-42 runtime model artifact \"%s\": %m", path)
            )
        );
    }

    len = (Size) st.st_size;
    buffer = palloc(len + 1);
    while (pos < len)
    {
        ssize_t nread = read(fd, buffer + pos, len - pos);

        if (nread < 0)
        {
            int saved_errno = errno;

            close(fd);
            errno = saved_errno;
            ereport(
                ERROR,
                (
                    errcode_for_file_access(),
                    errmsg("could not read II-42 runtime model artifact \"%s\": %m",
                           path)
                )
            );
        }
        if (nread == 0)
        {
            close(fd);
            ereport(
                ERROR,
                (
                    errmsg("short read from II-42 runtime model artifact \"%s\"", path)
                )
            );
        }
        pos += (Size) nread;
    }
    close(fd);
    buffer[len] = '\0';
    if (len_out != NULL)
    {
        *len_out = len;
    }
    return buffer;
}
#endif

static Datum
ii42_checkout_manifest_jsonb_from_text(const char *manifest_text)
{
    return DirectFunctionCall1(jsonb_in, CStringGetDatum(manifest_text));
}

static bool
ii42_checkout_is_hex_sha256(const char *value)
{
    if (value == NULL || strlen(value) != PG_SHA256_DIGEST_STRING_LENGTH - 1)
    {
        return false;
    }
    for (const char *ptr = value; *ptr != '\0'; ptr++)
    {
        if (!isxdigit((unsigned char) *ptr))
        {
            return false;
        }
    }
    return true;
}

static void
ii42_checkout_validate_artifact_relpath(
    const char *artifact_key,
    const char *relpath)
{
    const char *segment = relpath;

    if (relpath == NULL || relpath[0] == '\0')
    {
        ereport(
            ERROR,
            (
                errmsg("invalid II-42 runtime model artifact"),
                errdetail("artifact \"%s\" path must not be empty.",
                          artifact_key)
            )
        );
    }
    if (relpath[0] == '/')
    {
        ereport(
            ERROR,
            (
                errmsg("invalid II-42 runtime model artifact"),
                errdetail("artifact \"%s\" path must be relative.",
                          artifact_key)
            )
        );
    }
    if (strchr(relpath, '\n') != NULL || strchr(relpath, '\r') != NULL)
    {
        ereport(
            ERROR,
            (
                errmsg("invalid II-42 runtime model artifact"),
                errdetail("artifact \"%s\" path must not contain newlines.",
                          artifact_key)
            )
        );
    }

    while (*segment != '\0')
    {
        const char *slash = strchr(segment, '/');
        Size len = slash == NULL
            ? strlen(segment)
            : (Size) (slash - segment);

        if (len == 0 ||
            (len == 1 && segment[0] == '.') ||
            (len == 2 && segment[0] == '.' && segment[1] == '.'))
        {
            ereport(
                ERROR,
                (
                    errmsg("invalid II-42 runtime model artifact"),
                    errdetail(
                        "artifact \"%s\" path must stay inside the checkout.",
                        artifact_key)
                )
            );
        }
        if (slash == NULL)
        {
            break;
        }
        segment = slash + 1;
    }
}

static char *
ii42_checkout_artifact_path(
    const char *model_path,
    const char *artifact_key,
    const char *relpath)
{
    int written;
    char path[MAXPGPATH];

    ii42_checkout_validate_artifact_relpath(artifact_key, relpath);
    written = snprintf(path, sizeof(path), "%s/%s", model_path, relpath);
    if (written <= 0 || (size_t) written >= sizeof(path))
    {
        ereport(
            ERROR,
            (
                errmsg("invalid II-42 runtime model artifact"),
                errdetail("artifact \"%s\" path is too long.", artifact_key)
            )
        );
    }
    return pstrdup(path);
}

static char *
ii42_checkout_sha256_file(const char *path)
{
    pg_cryptohash_ctx *ctx;
    uint8 digest[PG_SHA256_DIGEST_LENGTH];
    char *hex;
    int fd;
    uint8 buffer[8192];
    static const char hex_chars[] = "0123456789abcdef";

    fd = open(path, O_RDONLY);
    if (fd < 0)
    {
        ereport(
            ERROR,
            (
                errcode_for_file_access(),
                errmsg("could not open II-42 runtime model artifact \"%s\": %m", path)
            )
        );
    }

    ctx = pg_cryptohash_create(PG_SHA256);
    if (ctx == NULL ||
        pg_cryptohash_init(ctx) < 0)
    {
        if (ctx != NULL)
        {
            pg_cryptohash_free(ctx);
        }
        close(fd);
        ereport(ERROR, (errmsg("could not initialize SHA-256 context")));
    }

    for (;;)
    {
        ssize_t nread = read(fd, buffer, sizeof(buffer));

        if (nread < 0)
        {
            int saved_errno = errno;

            pg_cryptohash_free(ctx);
            close(fd);
            errno = saved_errno;
            ereport(
                ERROR,
                (
                    errcode_for_file_access(),
                    errmsg("could not read II-42 runtime model artifact \"%s\": %m",
                           path)
                )
            );
        }
        if (nread == 0)
        {
            break;
        }
        if (pg_cryptohash_update(ctx, buffer, (size_t) nread) < 0)
        {
            const char *detail = pg_cryptohash_error(ctx);

            pg_cryptohash_free(ctx);
            close(fd);
            ereport(
                ERROR,
                (
                    errmsg("could not update SHA-256 context"),
                    errdetail("%s", detail == NULL ? "unknown error" : detail)
                )
            );
        }
    }
    close(fd);

    if (pg_cryptohash_final(ctx, digest, sizeof(digest)) < 0)
    {
        const char *detail = pg_cryptohash_error(ctx);

        pg_cryptohash_free(ctx);
        ereport(
            ERROR,
            (
                errmsg("could not finalize SHA-256 context"),
                errdetail("%s", detail == NULL ? "unknown error" : detail)
            )
        );
    }
    pg_cryptohash_free(ctx);

    hex = palloc(PG_SHA256_DIGEST_STRING_LENGTH);
    for (int i = 0; i < PG_SHA256_DIGEST_LENGTH; i++)
    {
        hex[i * 2] = hex_chars[digest[i] >> 4];
        hex[i * 2 + 1] = hex_chars[digest[i] & 0x0f];
    }
    hex[PG_SHA256_DIGEST_STRING_LENGTH - 1] = '\0';
    return hex;
}

static int64
ii42_checkout_stat_mtime_nsec(const struct stat *st)
{
#if defined(__APPLE__)
    return (int64) st->st_mtimespec.tv_nsec;
#elif defined(_WIN32)
    return 0;
#else
    return (int64) st->st_mtim.tv_nsec;
#endif
}

static int64
ii42_checkout_stat_ctime_nsec(const struct stat *st)
{
#if defined(__APPLE__)
    return (int64) st->st_ctimespec.tv_nsec;
#elif defined(_WIN32)
    return 0;
#else
    return (int64) st->st_ctim.tv_nsec;
#endif
}

static void
ii42_checkout_artifact_identity_set(
    Ii42CheckoutArtifactIdentity *identity,
    const char *path,
    const struct stat *st
)
{
    memset(identity, 0, sizeof(*identity));
    identity->path = (char *) path;
    identity->device = (uint64) st->st_dev;
    identity->inode = (uint64) st->st_ino;
    identity->size = (int64) st->st_size;
    identity->mtime_sec = (int64) st->st_mtime;
    identity->mtime_nsec = ii42_checkout_stat_mtime_nsec(st);
    identity->ctime_sec = (int64) st->st_ctime;
    identity->ctime_nsec = ii42_checkout_stat_ctime_nsec(st);
}

static bool
ii42_checkout_artifact_identity_equal(
    const Ii42CheckoutArtifactIdentity *left,
    const Ii42CheckoutArtifactIdentity *right
)
{
    return left->device == right->device &&
        left->inode == right->inode &&
        left->size == right->size &&
        left->mtime_sec == right->mtime_sec &&
        left->mtime_nsec == right->mtime_nsec &&
        left->ctime_sec == right->ctime_sec &&
        left->ctime_nsec == right->ctime_nsec;
}

static bool
ii42_checkout_validated_artifacts_unchanged(
    const Ii42CheckoutValidationCacheEntry *entry
)
{
    for (uint64 i = 0; i < entry->artifact_count; i++)
    {
        Ii42CheckoutArtifactIdentity current;
        struct stat st;

        if (stat(entry->artifacts[i].path, &st) != 0 ||
            !S_ISREG(st.st_mode))
        {
            return false;
        }
        ii42_checkout_artifact_identity_set(
            &current,
            entry->artifacts[i].path,
            &st
        );
        if (!ii42_checkout_artifact_identity_equal(
                &current,
                &entry->artifacts[i]
            ))
        {
            return false;
        }
    }
    return entry->artifact_count > 0;
}

static void
ii42_checkout_validate_artifact_file(
    const char *model_path,
    const char *artifact_key,
    const char *relpath,
    const char *expected_sha256,
    MemoryContext identity_context,
    Ii42CheckoutArtifactIdentity *identity_out)
{
    char *path;
    struct stat before_stat;
    struct stat after_stat;
    Ii42CheckoutArtifactIdentity before_identity;
    Ii42CheckoutArtifactIdentity after_identity;
    char *actual_sha256;

    if (!ii42_checkout_is_hex_sha256(expected_sha256))
    {
        ereport(
            ERROR,
            (
                errmsg("invalid II-42 runtime model artifact"),
                errdetail("artifact \"%s\" sha256 must be 64 hex chars.",
                          artifact_key)
            )
        );
    }

    path = ii42_checkout_artifact_path(model_path, artifact_key, relpath);
    if (stat(path, &before_stat) != 0)
    {
        ereport(
            ERROR,
            (
                errcode_for_file_access(),
                errmsg("could not stat II-42 runtime model artifact \"%s\": %m", path)
            )
        );
    }
    if (!S_ISREG(before_stat.st_mode))
    {
        ereport(
            ERROR,
            (
                errmsg("invalid II-42 runtime model artifact"),
                errdetail("artifact \"%s\" must be a regular file.",
                          artifact_key)
            )
        );
    }

    ii42_checkout_artifact_identity_set(&before_identity, path, &before_stat);
    actual_sha256 = ii42_checkout_sha256_file(path);
    if (stat(path, &after_stat) != 0 || !S_ISREG(after_stat.st_mode))
    {
        ereport(
            ERROR,
            (
                errcode_for_file_access(),
                errmsg(
                    "could not restat II-42 runtime model artifact \"%s\": %m",
                    path)
            )
        );
    }
    ii42_checkout_artifact_identity_set(&after_identity, path, &after_stat);
    if (!ii42_checkout_artifact_identity_equal(
            &before_identity,
            &after_identity
        ))
    {
        ereport(
            ERROR,
            (
                errmsg("II-42 runtime model artifact changed during validation"),
                errdetail("artifact \"%s\" was modified while hashing.",
                          artifact_key),
                errhint("Publish model checkouts atomically, then REINDEX.")
            )
        );
    }
    if (pg_strcasecmp(actual_sha256, expected_sha256) != 0)
    {
        ereport(
            ERROR,
            (
                errmsg("invalid II-42 runtime model artifact"),
                errdetail(
                    "artifact \"%s\" sha256 mismatch: expected %s got %s.",
                    artifact_key,
                    expected_sha256,
                    actual_sha256)
            )
        );
    }
    *identity_out = after_identity;
    identity_out->path = MemoryContextStrdup(identity_context, path);
}

static void
ii42_checkout_validate_manifest_artifacts(
    Datum manifest,
    const char *model_path)
{
    Oid argtypes[1] = {JSONBOID};
    Datum values[1] = {manifest};
    char nulls[1] = {' '};
    int spi_result;
    MemoryContext caller_context = CurrentMemoryContext;
    const char *query =
        "SELECT key, value->>'path', value->>'sha256' "
        "FROM jsonb_each(COALESCE($1->'artifacts', '{}'::jsonb)) "
        "ORDER BY key";
    char *canonical_manifest;
    Ii42CheckoutArtifactIdentity *validated_artifacts;
    uint64 validated_artifact_count;
    int exact_cache_slot = -1;
    int empty_cache_slot = -1;
    int lru_cache_slot = -1;
    int cache_slot;

    if (model_path == NULL)
    {
        return;
    }
    canonical_manifest = DatumGetCString(DirectFunctionCall1(
        jsonb_out,
        manifest
    ));
    for (int i = 0; i < II42_CHECKOUT_VALIDATION_CACHE_LIMIT; i++)
    {
        Ii42CheckoutValidationCacheEntry *entry =
            &ii42_checkout_validation_cache[i];

        if (entry->context == NULL)
        {
            if (empty_cache_slot < 0)
            {
                empty_cache_slot = i;
            }
            continue;
        }
        if (lru_cache_slot < 0 ||
            entry->access_seq <
                ii42_checkout_validation_cache[lru_cache_slot].access_seq)
        {
            lru_cache_slot = i;
        }
        if (strcmp(entry->model_path, model_path) == 0 &&
            strcmp(entry->canonical_manifest, canonical_manifest) == 0)
        {
            if (ii42_checkout_validated_artifacts_unchanged(entry))
            {
                ii42_checkout_validation_cache_access_seq++;
                entry->access_seq =
                    ii42_checkout_validation_cache_access_seq;
                pfree(canonical_manifest);
                return;
            }
            exact_cache_slot = i;
            break;
        }
    }

    spi_result = SPI_connect();
    if (spi_result != SPI_OK_CONNECT)
    {
        ereport(ERROR, (errmsg("could not connect to SPI")));
    }
    spi_result = SPI_execute_with_args(
        query,
        1,
        argtypes,
        values,
        nulls,
        true,
        0);
    if (spi_result < 0)
    {
        SPI_finish();
        ereport(ERROR, (errmsg("could not validate II-42 runtime model artifacts")));
    }

    validated_artifact_count = SPI_processed;
    if (validated_artifact_count == 0 ||
        validated_artifact_count >
            (uint64) MaxAllocSize / sizeof(*validated_artifacts))
    {
        SPI_finish();
        ereport(
            ERROR,
            (errmsg("II-42 runtime model manifest has invalid artifacts"))
        );
    }
    validated_artifacts = MemoryContextAllocZero(
        caller_context,
        sizeof(*validated_artifacts) * validated_artifact_count
    );

    for (uint64 row = 0; row < SPI_processed; row++)
    {
        bool isnull = false;
        Datum key_datum;
        Datum path_datum;
        Datum sha_datum;
        char *artifact_key;
        char *relpath;
        char *expected_sha256;

        key_datum = SPI_getbinval(
            SPI_tuptable->vals[row],
            SPI_tuptable->tupdesc,
            1,
            &isnull);
        if (isnull)
        {
            SPI_finish();
            ereport(ERROR, (errmsg("II-42 runtime artifact key must not be null")));
        }
        artifact_key = TextDatumGetCString(key_datum);

        path_datum = SPI_getbinval(
            SPI_tuptable->vals[row],
            SPI_tuptable->tupdesc,
            2,
            &isnull);
        if (isnull)
        {
            SPI_finish();
            ereport(
                ERROR,
                (
                    errmsg("invalid II-42 runtime model artifact"),
                    errdetail("artifact \"%s\" path is required.",
                              artifact_key)
                )
            );
        }
        relpath = TextDatumGetCString(path_datum);

        sha_datum = SPI_getbinval(
            SPI_tuptable->vals[row],
            SPI_tuptable->tupdesc,
            3,
            &isnull);
        if (isnull)
        {
            SPI_finish();
            ereport(
                ERROR,
                (
                    errmsg("invalid II-42 runtime model artifact"),
                    errdetail("artifact \"%s\" sha256 is required.",
                              artifact_key)
                )
            );
        }
        expected_sha256 = TextDatumGetCString(sha_datum);
        ii42_checkout_validate_artifact_file(
            model_path,
            artifact_key,
            relpath,
            expected_sha256,
            caller_context,
            &validated_artifacts[row]);
    }
    SPI_finish();

    if (exact_cache_slot >= 0)
    {
        cache_slot = exact_cache_slot;
    }
    else if (empty_cache_slot >= 0)
    {
        cache_slot = empty_cache_slot;
    }
    else
    {
        Assert(lru_cache_slot >= 0);
        cache_slot = lru_cache_slot;
    }
    {
        Ii42CheckoutValidationCacheEntry *entry =
            &ii42_checkout_validation_cache[cache_slot];

        if (entry->context != NULL)
        {
            MemoryContextDelete(entry->context);
        }
        memset(entry, 0, sizeof(*entry));
        entry->context = AllocSetContextCreate(
            TopMemoryContext,
            "ii42 model validation cache entry",
            ALLOCSET_SMALL_SIZES
        );
        entry->model_path = MemoryContextStrdup(
            entry->context,
            model_path
        );
        entry->canonical_manifest = MemoryContextStrdup(
            entry->context,
            canonical_manifest
        );
        entry->artifact_count = validated_artifact_count;
        entry->artifacts = MemoryContextAllocZero(
            entry->context,
            sizeof(*entry->artifacts) * entry->artifact_count
        );
        for (uint64 i = 0; i < entry->artifact_count; i++)
        {
            entry->artifacts[i] = validated_artifacts[i];
            entry->artifacts[i].path = MemoryContextStrdup(
                entry->context,
                validated_artifacts[i].path
            );
            pfree(validated_artifacts[i].path);
        }
        ii42_checkout_validation_cache_access_seq++;
        entry->access_seq = ii42_checkout_validation_cache_access_seq;
    }
    pfree(validated_artifacts);
    pfree(canonical_manifest);
}

static void
ii42_checkout_validation_cache_clear(void)
{
    for (int i = 0; i < II42_CHECKOUT_VALIDATION_CACHE_LIMIT; i++)
    {
        Ii42CheckoutValidationCacheEntry *entry =
            &ii42_checkout_validation_cache[i];

        if (entry->context != NULL)
        {
            MemoryContextDelete(entry->context);
        }
        memset(entry, 0, sizeof(*entry));
    }
    ii42_checkout_validation_cache_access_seq = 0;
}

#ifdef II42_ENABLE_ONNXRUNTIME
static char *
ii42_checkout_manifest_artifact_relpath(
    Datum manifest,
    const char *artifact_key)
{
    Oid argtypes[2] = {JSONBOID, TEXTOID};
    Datum values[2] = {
        manifest,
        CStringGetTextDatum(artifact_key)
    };
    char nulls[2] = {' ', ' '};
    MemoryContext caller_context = CurrentMemoryContext;
    int spi_result;
    bool isnull = false;
    Datum path_datum;
    char *relpath;
    const char *query =
        "SELECT $1#>>ARRAY['artifacts', $2, 'path']";

    spi_result = SPI_connect();
    if (spi_result != SPI_OK_CONNECT)
    {
        ereport(ERROR, (errmsg("could not connect to SPI")));
    }
    spi_result = SPI_execute_with_args(
        query,
        2,
        argtypes,
        values,
        nulls,
        true,
        1);
    if (spi_result < 0 || SPI_processed != 1)
    {
        SPI_finish();
        ereport(ERROR, (errmsg("could not inspect II-42 runtime model artifact")));
    }
    path_datum = SPI_getbinval(
        SPI_tuptable->vals[0],
        SPI_tuptable->tupdesc,
        1,
        &isnull);
    if (isnull)
    {
        SPI_finish();
        ereport(
            ERROR,
            (
                errmsg("invalid II-42 runtime model artifact"),
                errdetail("artifact \"%s\" is not declared.", artifact_key)
            )
        );
    }

    relpath = MemoryContextStrdup(
        caller_context,
        TextDatumGetCString(path_datum));
    SPI_finish();
    return relpath;
}
#endif

static char *
ii42_checkout_manifest_text_path(
    Datum manifest,
    const char *path0,
    const char *path1,
    const char *fallback)
{
    Oid argtypes[3] = {JSONBOID, TEXTOID, TEXTOID};
    Datum values[3] = {
        manifest,
        CStringGetTextDatum(path0),
        CStringGetTextDatum(path1)
    };
    char nulls[3] = {' ', ' ', ' '};
    MemoryContext caller_context = CurrentMemoryContext;
    int spi_result;
    bool isnull = false;
    Datum value_datum;
    char *value;
    const char *query =
        "SELECT $1#>>ARRAY[$2, $3]";

    spi_result = SPI_connect();
    if (spi_result != SPI_OK_CONNECT)
    {
        ereport(ERROR, (errmsg("could not connect to SPI")));
    }
    spi_result = SPI_execute_with_args(
        query,
        3,
        argtypes,
        values,
        nulls,
        true,
        1);
    if (spi_result < 0 || SPI_processed != 1)
    {
        SPI_finish();
        ereport(ERROR, (errmsg("could not inspect II-42 runtime model manifest")));
    }

    value_datum = SPI_getbinval(
        SPI_tuptable->vals[0],
        SPI_tuptable->tupdesc,
        1,
        &isnull);
    if (isnull)
    {
        SPI_finish();
        if (fallback != NULL)
        {
            return MemoryContextStrdup(caller_context, fallback);
        }
        ereport(
            ERROR,
            (
                errmsg("invalid II-42 runtime model manifest"),
                errdetail("manifest path \"%s.%s\" is required.", path0, path1)
            )
        );
    }

    value = TextDatumGetCString(value_datum);
    if (value[0] == '\0')
    {
        SPI_finish();
        if (fallback != NULL)
        {
            return MemoryContextStrdup(caller_context, fallback);
        }
        ereport(
            ERROR,
            (
                errmsg("invalid II-42 runtime model manifest"),
                errdetail(
                    "manifest path \"%s.%s\" must not be empty.",
                    path0,
                    path1)
            )
        );
    }

    value = MemoryContextStrdup(caller_context, value);
    SPI_finish();
    return value;
}

#ifdef II42_ENABLE_ONNXRUNTIME
static char *
ii42_checkout_jsonb_text_key(
    Datum jsonb_value,
    const char *key,
    const char *fallback)
{
    Oid argtypes[2] = {JSONBOID, TEXTOID};
    Datum values[2] = {
        jsonb_value,
        CStringGetTextDatum(key)
    };
    char nulls[2] = {' ', ' '};
    MemoryContext caller_context = CurrentMemoryContext;
    int spi_result;
    bool isnull = false;
    Datum value_datum;
    char *value;
    const char *query = "SELECT $1->>$2";

    spi_result = SPI_connect();
    if (spi_result != SPI_OK_CONNECT)
    {
        ereport(ERROR, (errmsg("could not connect to SPI")));
    }
    spi_result = SPI_execute_with_args(
        query,
        2,
        argtypes,
        values,
        nulls,
        true,
        1);
    if (spi_result < 0 || SPI_processed != 1)
    {
        SPI_finish();
        ereport(ERROR, (errmsg("could not inspect II-42 runtime JSON artifact")));
    }

    value_datum = SPI_getbinval(
        SPI_tuptable->vals[0],
        SPI_tuptable->tupdesc,
        1,
        &isnull);
    if (isnull)
    {
        SPI_finish();
        return fallback == NULL
            ? NULL
            : MemoryContextStrdup(caller_context, fallback);
    }

    value = TextDatumGetCString(value_datum);
    if (value[0] == '\0')
    {
        SPI_finish();
        return fallback == NULL
            ? NULL
            : MemoryContextStrdup(caller_context, fallback);
    }

    value = MemoryContextStrdup(caller_context, value);
    SPI_finish();
    return value;
}
#endif

static char *
ii42_checkout_jsonb_text_path(
    Datum jsonb_value,
    const char *path0,
    const char *path1,
    const char *fallback)
{
    return ii42_checkout_manifest_text_path(
        jsonb_value,
        path0,
        path1,
        fallback);
}

static int32
ii42_checkout_parse_int32_setting(
    const char *value,
    const char *setting,
    int32 fallback,
    int32 min_value,
    int32 max_value)
{
    char *endptr;
    long parsed;

    if (value == NULL)
    {
        return fallback;
    }
    errno = 0;
    parsed = strtol(value, &endptr, 10);
    if (errno != 0 || endptr == value || *endptr != '\0'
        || parsed < min_value || parsed > max_value)
    {
        ereport(
            ERROR,
            (
                errmsg("invalid II-42 runtime setting"),
                errdetail(
                    "%s must be an integer between %d and %d.",
                    setting,
                    min_value,
                    max_value)
            )
        );
    }
    return (int32) parsed;
}

#ifdef II42_ENABLE_ONNXRUNTIME
static int32
ii42_checkout_jsonb_int_key(
    Datum jsonb_value,
    const char *key,
    int32 fallback,
    int32 min_value,
    int32 max_value)
{
    char fallback_text[32];
    char *value;

    snprintf(fallback_text, sizeof(fallback_text), "%d", fallback);
    value = ii42_checkout_jsonb_text_key(jsonb_value, key, fallback_text);

    return ii42_checkout_parse_int32_setting(
        value,
        key,
        fallback,
        min_value,
        max_value);
}
#endif

static int32
ii42_checkout_jsonb_int_path(
    Datum jsonb_value,
    const char *path0,
    const char *path1,
    int32 fallback,
    int32 min_value,
    int32 max_value)
{
    char fallback_text[32];
    char *value;
    char setting[128];

    snprintf(fallback_text, sizeof(fallback_text), "%d", fallback);
    value = ii42_checkout_jsonb_text_path(
        jsonb_value,
        path0,
        path1,
        fallback_text
    );
    snprintf(setting, sizeof(setting), "%s.%s", path0, path1);
    return ii42_checkout_parse_int32_setting(
        value,
        setting,
        fallback,
        min_value,
        max_value);
}

static double
ii42_checkout_parse_double_setting(
    const char *value,
    const char *setting,
    double min_value,
    double max_value)
{
    char *endptr;
    double parsed;

    if (value == NULL)
    {
        ereport(
            ERROR,
            (
                errmsg("missing II-42 runtime setting"),
                errdetail("%s is required.", setting)
            )
        );
    }
    errno = 0;
    parsed = strtod(value, &endptr);
    if (errno != 0 || endptr == value || *endptr != '\0' ||
        !isfinite(parsed) || parsed < min_value || parsed > max_value)
    {
        ereport(
            ERROR,
            (
                errmsg("invalid II-42 runtime setting"),
                errdetail(
                    "%s must be a finite number between %.9g and %.9g.",
                    setting,
                    min_value,
                    max_value
                )
            )
        );
    }
    return parsed;
}

static double
ii42_checkout_jsonb_double_path(
    Datum jsonb_value,
    const char *path0,
    const char *path1,
    double min_value,
    double max_value)
{
    char *value = ii42_checkout_jsonb_text_path(
        jsonb_value,
        path0,
        path1,
        NULL
    );
    char setting[128];

    snprintf(setting, sizeof(setting), "%s.%s", path0, path1);
    return ii42_checkout_parse_double_setting(
        value,
        setting,
        min_value,
        max_value
    );
}

#ifdef II42_ENABLE_ONNXRUNTIME
static Datum
ii42_checkout_artifact_jsonb(
    Datum manifest,
    const char *model_path,
    const char *artifact_key)
{
    char *relpath = ii42_checkout_manifest_artifact_relpath(
        manifest,
        artifact_key);
    char *artifact_text = ii42_checkout_read_artifact_text(
        model_path,
        artifact_key,
        relpath,
        NULL);

    return ii42_checkout_manifest_jsonb_from_text(artifact_text);
}
#endif

static void
ii42_checkout_validate_manifest_shape(
    Datum manifest,
    text *model_id,
    const char *model_path
)
{
    Oid argtypes[2] = {JSONBOID, TEXTOID};
    Datum values[2] = {manifest, (Datum) 0};
    char nulls[2] = {' ', 'n'};
    int spi_result;
    bool isnull = false;
    Datum valid_datum;
    bool valid;
    const char *query =
        "SELECT COALESCE("
        "jsonb_typeof($1) = 'object' "
        "AND $1->'schema_version' = '1'::jsonb "
        "AND NULLIF($1->>'model_id', '') IS NOT NULL "
        "AND ($2 IS NULL OR $1->>'model_id' = $2) "
        "AND $1->>'api_version' = 'ii42_model_v1' "
        "AND NULLIF($1->>'encoder_type', '') IS NOT NULL "
        "AND $1->>'runtime' = 'onnxruntime' "
        "AND $1->>'runtime_abi' = 'ii42_p2_unified_text_atoms_v2' "
        "AND $1->>'model_format' = 'onnx' "
        "AND jsonb_typeof($1->'latent_dims') = 'number' "
        "AND jsonb_typeof($1->'index_compatibility') = 'object' "
        "AND (NOT ($1 ? 'artifacts') "
        "OR (jsonb_typeof($1->'artifacts') = 'object' "
        "AND NOT EXISTS ("
        "SELECT 1 FROM jsonb_each($1->'artifacts') AS artifact(key, value) "
        "WHERE jsonb_typeof(value) <> 'object' "
        "OR NULLIF(value->>'path', '') IS NULL "
        "OR NULLIF(value->>'sha256', '') IS NULL))) "
        "AND jsonb_typeof($1->'runtime_io') = 'object' "
        "AND NULLIF($1#>>'{runtime_io,input_ids}', '') IS NOT NULL "
        "AND NULLIF($1#>>'{runtime_io,attention_mask}', '') IS NOT NULL "
        "AND NULLIF($1#>>'{runtime_io,semantic_ids}', '') IS NOT NULL "
        "AND NULLIF($1#>>'{runtime_io,semantic_weights}', '') IS NOT NULL "
        "AND jsonb_typeof($1->'runtime_output') = 'object' "
        "AND $1#>>'{runtime_output,atom_id_dtype}' = 'int64' "
        "AND $1#>>'{runtime_output,atom_weight_dtype}' = 'float32' "
        "AND NULLIF($1#>>'{runtime_output,max_atoms}', '') IS NOT NULL "
        "AND NULLIF($1#>>'{runtime_output,query_semantic_max_atoms}', '') "
        "IS NOT NULL "
        "AND NULLIF($1#>>'{runtime_output,document_semantic_max_atoms}', '') "
        "IS NOT NULL "
        "AND NULLIF($1#>>'{runtime_output,lexical_dims}', '') IS NOT NULL "
        "AND NULLIF($1#>>'{runtime_output,semantic_dims}', '') IS NOT NULL "
        "AND NULLIF("
        "$1#>>'{runtime_output,document_semantic_budget_ratio}', '') "
        "IS NOT NULL "
        "AND jsonb_typeof($1->'artifacts') = 'object' "
        "AND jsonb_typeof($1#>'{artifacts,scoring_profile}') = 'object' "
        "AND jsonb_typeof($1#>'{artifacts,query_encoder}') = 'object' "
        "AND jsonb_typeof($1#>'{artifacts,document_encoder}') = 'object' "
        "AND jsonb_typeof($1#>'{artifacts,tokenizer_vocabulary}') "
        "= 'object' "
        "AND jsonb_typeof($1#>'{artifacts,tokenizer_merges}') "
        "= 'object' "
        "AND jsonb_typeof($1#>'{artifacts,lexical_vocabulary}') "
        "= 'object' "
        "AND jsonb_typeof($1#>'{artifacts,query_calibration_runtime}') "
        "= 'object' "
        "AND jsonb_typeof($1#>'{artifacts,atom_space}') = 'object' "
        "AND NULLIF("
        "$1#>>'{index_compatibility,atom_space}', '') IS NOT NULL "
        "AND NULLIF("
        "$1#>>'{index_compatibility,scoring}', '') IS NOT NULL, "
        "false)";

    if (model_id != NULL)
    {
        values[1] = PointerGetDatum(model_id);
        nulls[1] = ' ';
    }

    spi_result = SPI_connect();
    if (spi_result != SPI_OK_CONNECT)
    {
        ereport(ERROR, (errmsg("could not connect to SPI")));
    }
    spi_result = SPI_execute_with_args(
        query,
        2,
        argtypes,
        values,
        nulls,
        true,
        1);
    if (spi_result < 0 || SPI_processed != 1)
    {
        SPI_finish();
        ereport(ERROR, (errmsg("could not validate ii42 model manifest")));
    }
    valid_datum = SPI_getbinval(
        SPI_tuptable->vals[0],
        SPI_tuptable->tupdesc,
        1,
        &isnull);
    valid = !isnull && DatumGetBool(valid_datum);
    SPI_finish();

    if (!valid)
    {
        ereport(
            ERROR,
            (
                errmsg("invalid ii42 model manifest"),
                errdetail(
                    "manifest.json must use schema_version=1, "
                    "api_version=ii42_model_v1, and contain model_id, "
                    "encoder_type, runtime, latent_dims, and "
                    "index_compatibility.atom_space/scoring. Manifests must "
                    "use runtime=onnxruntime, "
                    "runtime_abi=ii42_p2_unified_text_atoms_v2, "
                    "model_format=onnx, provide the current runtime IO, "
                    "tokenizer/compiler artifacts, query and document "
                    "encoder artifacts, and "
                    "scoring_profile artifacts. Registered model_id "
                    "must match manifest model_id.")
            )
        );
    }
}

static void
ii42_checkout_validate_manifest(
    Datum manifest,
    text *model_id,
    const char *model_path
)
{
    ii42_checkout_validate_manifest_shape(manifest, model_id, model_path);
    ii42_checkout_validate_manifest_artifacts(manifest, model_path);
}

static void
ii42_checkout_manifest_signature(
    Datum manifest,
    char signature_out[II42_CHECKOUT_SIGNATURE_HEX_LEN + 1]
)
{
    char *canonical_manifest;
    pg_cryptohash_ctx *ctx;
    uint8 digest[PG_SHA256_DIGEST_LENGTH];
    const char *detail;
    static const char hex_chars[] = "0123456789abcdef";

    if (signature_out == NULL)
    {
        ereport(ERROR, (errmsg("ii42 model signature output is required")));
    }

    canonical_manifest = DatumGetCString(DirectFunctionCall1(
        jsonb_out,
        manifest
    ));
    ctx = pg_cryptohash_create(PG_SHA256);
    if (ctx == NULL ||
        pg_cryptohash_init(ctx) < 0 ||
        pg_cryptohash_update(
            ctx,
            (const uint8 *) canonical_manifest,
            strlen(canonical_manifest)
        ) < 0 ||
        pg_cryptohash_final(ctx, digest, sizeof(digest)) < 0)
    {
        detail = ctx == NULL ? NULL : pg_cryptohash_error(ctx);
        if (ctx != NULL)
        {
            pg_cryptohash_free(ctx);
        }
        pfree(canonical_manifest);
        ereport(
            ERROR,
            (
                errmsg("could not identify ii42 model checkout"),
                errdetail(
                    "%s",
                    detail == NULL ? "unknown error" : detail
                )
            )
        );
    }
    pg_cryptohash_free(ctx);

    for (int i = 0; i < PG_SHA256_DIGEST_LENGTH; i++)
    {
        signature_out[i * 2] = hex_chars[digest[i] >> 4];
        signature_out[i * 2 + 1] = hex_chars[digest[i] & 0x0f];
    }
    signature_out[II42_CHECKOUT_SIGNATURE_HEX_LEN] = '\0';
    pfree(canonical_manifest);
}

void
ii42_checkout_signature(
    const char *model_path,
    char signature_out[II42_CHECKOUT_SIGNATURE_HEX_LEN + 1]
)
{
    char *manifest_text;
    Datum manifest;

    if (model_path == NULL || model_path[0] == '\0')
    {
        ereport(ERROR, (errmsg("ii42 model checkout path is required")));
    }
    if (signature_out == NULL)
    {
        ereport(ERROR, (errmsg("ii42 model signature output is required")));
    }

    manifest_text = ii42_checkout_read_manifest_text(model_path, NULL);
    manifest = ii42_checkout_manifest_jsonb_from_text(manifest_text);
    /*
     * The manifest already binds every runtime artifact by SHA-256.  Runtime
     * workers verify those files before inference; generation readers only
     * need the manifest identity and must not re-hash a large model once per
     * PostgreSQL backend.
     */
    ii42_checkout_validate_manifest_shape(manifest, NULL, model_path);
    ii42_checkout_manifest_signature(manifest, signature_out);
    pfree(DatumGetPointer(manifest));
    pfree(manifest_text);
}

void
ii42_checkout_unified_contract(
    const char *model_path,
    uint32 *lexical_dims_out,
    uint32 *total_dims_out,
    float4 *semantic_budget_ratio_out
)
{
    char *manifest_text;
    Datum manifest;
    int32 lexical_dims;
    int32 semantic_dims;
    double semantic_budget_ratio;

    if (model_path == NULL || model_path[0] == '\0' ||
        lexical_dims_out == NULL || total_dims_out == NULL ||
        semantic_budget_ratio_out == NULL)
    {
        ereport(
            ERROR,
            (errmsg("ii42 unified model contract output is required"))
        );
    }

    manifest_text = ii42_checkout_read_manifest_text(model_path, NULL);
    manifest = ii42_checkout_manifest_jsonb_from_text(manifest_text);
    ii42_checkout_validate_manifest_shape(manifest, NULL, model_path);
    lexical_dims = ii42_checkout_jsonb_int_path(
        manifest,
        "runtime_output",
        "lexical_dims",
        1,
        1,
        PG_INT32_MAX
    );
    semantic_dims = ii42_checkout_jsonb_int_path(
        manifest,
        "runtime_output",
        "semantic_dims",
        1,
        1,
        PG_INT32_MAX
    );
    if (lexical_dims > PG_INT32_MAX - semantic_dims)
    {
        pfree(manifest_text);
        ereport(
            ERROR,
            (errmsg("ii42 unified model dimensions overflow"))
        );
    }
    semantic_budget_ratio = ii42_checkout_jsonb_double_path(
        manifest,
        "runtime_output",
        "document_semantic_budget_ratio",
        (double) FLT_MIN,
        (double) FLT_MAX
    );

    *lexical_dims_out = (uint32) lexical_dims;
    *total_dims_out = (uint32) (lexical_dims + semantic_dims);
    *semantic_budget_ratio_out = (float4) semantic_budget_ratio;
    pfree(DatumGetPointer(manifest));
    pfree(manifest_text);
}

static bytea *
sae_stringinfo_to_bytea(StringInfo buf)
{
    bytea *result;

    if ((Size) buf->len > MaxAllocSize - VARHDRSZ)
    {
        ereport(ERROR, (errmsg("evidence atom generation is too large")));
    }
    result = (bytea *) palloc(VARHDRSZ + (Size) buf->len);
    SET_VARSIZE(result, VARHDRSZ + (Size) buf->len);
    memcpy(VARDATA(result), buf->data, (Size) buf->len);
    return result;
}

static bool
sae_semantic_zero_u32_read(void *context, uint32 *value_out)
{
    (void) context;
    *value_out = 0;
    return true;
}

static void
sae_semantic_stringinfo_write(
    void *context,
    const uint8 *bytes,
    size_t length
)
{
    appendBinaryStringInfo(
        (StringInfo) context,
        (const char *) bytes,
        length
    );
}

bytea *
ii42_semantic_build_empty_unified_payload(
    uint32 impact_head_size,
    uint32 atom_count,
    uint32 lexical_dims,
    uint32 method,
    uint32 idf_method,
    float4 k1,
    float4 b,
    float4 delta,
    float4 semantic_budget_ratio
)
{
    StringInfoData buf;
    bytea *result;
    const uint32 empty_starts[1] = {0};
    uint32 *empty_lexical_atom_starts;
    uint32 *empty_semantic_atom_starts;
    Ii42SemanticUnifiedPayloadInput input;

    if (lexical_dims == 0 || lexical_dims >= atom_count)
    {
        ereport(ERROR, (errmsg("empty unified atom dimensions are invalid")));
    }
    initStringInfo(&buf);
    empty_lexical_atom_starts = palloc0(
        sizeof(*empty_lexical_atom_starts) *
            ((Size) lexical_dims + 1)
    );
    empty_semantic_atom_starts = palloc0(
        sizeof(*empty_semantic_atom_starts) *
            ((Size) atom_count - lexical_dims + 1)
    );
    memset(&input, 0, sizeof(input));
    input.impact_head_size = impact_head_size;
    input.atom_count = atom_count;
    input.lexical_dims = lexical_dims;
    input.method = method;
    input.idf_method = idf_method;
    input.k1 = k1;
    input.b = b;
    input.delta = delta;
    input.semantic_budget_ratio = semantic_budget_ratio;
    input.doc_starts = empty_starts;
    input.lexical_starts = empty_starts;
    input.semantic_frontier_starts = empty_starts;
    input.lexical_atom_starts = empty_lexical_atom_starts;
    input.semantic_atom_starts = empty_semantic_atom_starts;
    input.semantic_rank_starts = empty_starts;
    input.head_start_read = sae_semantic_zero_u32_read;
    ii42_semantic_write_unified_payload(
        &input,
        sae_semantic_stringinfo_write,
        &buf
    );

    result = sae_stringinfo_to_bytea(&buf);
    pfree(empty_lexical_atom_starts);
    pfree(empty_semantic_atom_starts);
    pfree(buf.data);
    return result;
}

static void
sae_semantic_payload_write_u32(
    Ii42SemanticPayloadWriteFn write_payload,
    void *write_context,
    uint32 value
)
{
    uint8 bytes[4];

    bytes[0] = (uint8) (value & 0xffu);
    bytes[1] = (uint8) ((value >> 8) & 0xffu);
    bytes[2] = (uint8) ((value >> 16) & 0xffu);
    bytes[3] = (uint8) ((value >> 24) & 0xffu);
    write_payload(write_context, bytes, sizeof(bytes));
}

static void
sae_semantic_payload_write_f32(
    Ii42SemanticPayloadWriteFn write_payload,
    void *write_context,
    float4 value
)
{
    uint32 bits;

    memcpy(&bits, &value, sizeof(bits));
    sae_semantic_payload_write_u32(write_payload, write_context, bits);
}

static void
sae_semantic_payload_write_u64(
    Ii42SemanticPayloadWriteFn write_payload,
    void *write_context,
    uint64 value)
{
    sae_semantic_payload_write_u32(
        write_payload,
        write_context,
        (uint32) value);
    sae_semantic_payload_write_u32(
        write_payload,
        write_context,
        (uint32) (value >> 32));
}

void
ii42_semantic_write_unified_payload(
    const Ii42SemanticUnifiedPayloadInput *input,
    Ii42SemanticPayloadWriteFn write_payload,
    void *write_context
)
{
    uint32 previous_head_start = 0;
    uint32 previous_lexical_atom_start = 0;
    uint32 previous_semantic_atom_start = 0;
    uint32 previous_semantic_rank_start = 0;
    uint32 semantic_dims;

    if (input == NULL || write_payload == NULL ||
        input->impact_head_size == 0 || input->doc_starts == NULL ||
        input->lexical_starts == NULL ||
        input->semantic_frontier_starts == NULL ||
        input->lexical_atom_starts == NULL ||
        input->semantic_atom_starts == NULL ||
        input->semantic_rank_starts == NULL ||
        input->head_start_read == NULL ||
        (input->doc_count > 0 && input->doc_lengths == NULL) ||
        input->lexical_dims == 0 ||
        input->lexical_dims >= input->atom_count ||
        input->method > 4u || input->idf_method > 4u ||
        !isfinite((double) input->k1) || input->k1 < 0.0f ||
        !isfinite((double) input->b) || input->b < 0.0f ||
        input->b > 1.0f ||
        !isfinite((double) input->delta) || input->delta < 0.0f ||
        !isfinite((double) input->semantic_budget_ratio) ||
        input->semantic_budget_ratio <= 0.0f)
    {
        ereport(ERROR, (errmsg("unified semantic payload contract is invalid")));
    }
    if ((input->doc_pair_count > 0 && input->doc_pair_read == NULL) ||
        (input->lexical_pair_count > 0 &&
         input->lexical_pair_read == NULL) ||
        (input->semantic_frontier_pair_count > 0 &&
         input->semantic_frontier_pair_read == NULL) ||
        (input->head_pair_count > 0 && input->head_pair_read == NULL) ||
        (input->lexical_atom_posting_count > 0 &&
         input->lexical_atom_posting_read == NULL) ||
        (input->semantic_atom_posting_count > 0 &&
         input->semantic_atom_posting_read == NULL) ||
        (input->semantic_rank_candidate_count > 0 &&
         input->semantic_rank_candidate_read == NULL) ||
        input->lexical_atom_posting_count != input->lexical_pair_count ||
        input->semantic_atom_posting_count !=
            input->semantic_frontier_pair_count ||
        input->semantic_rank_candidate_count !=
            input->semantic_frontier_pair_count ||
        input->doc_starts[0] != 0 ||
        input->doc_starts[input->doc_count] != input->doc_pair_count ||
        input->lexical_starts[0] != 0 ||
        input->lexical_starts[input->doc_count] !=
            input->lexical_pair_count ||
        input->semantic_frontier_starts[0] != 0 ||
        input->semantic_frontier_starts[input->doc_count] !=
            input->semantic_frontier_pair_count ||
        input->lexical_atom_starts[0] != 0 ||
        input->lexical_atom_starts[input->lexical_dims] !=
            input->lexical_atom_posting_count ||
        input->semantic_atom_starts[0] != 0 ||
        input->semantic_atom_starts[
            input->atom_count - input->lexical_dims] !=
            input->semantic_atom_posting_count ||
        input->semantic_rank_starts[0] != 0 ||
        input->semantic_rank_starts[input->semantic_rank_level_count] !=
            input->semantic_rank_candidate_count)
    {
        ereport(ERROR, (errmsg("unified semantic posting streams are invalid")));
    }

    write_payload(
        write_context,
        (const uint8 *) EATM_EVIDENCE_UNIFIED_MAGIC,
        SBMX_MAGIC_LEN
    );
    sae_semantic_payload_write_u32(
        write_payload,
        write_context,
        EATM_EVIDENCE_VERSION
    );
    sae_semantic_payload_write_u32(
        write_payload,
        write_context,
        input->impact_head_size
    );
    sae_semantic_payload_write_u32(
        write_payload,
        write_context,
        input->doc_count
    );
    sae_semantic_payload_write_u32(
        write_payload,
        write_context,
        input->atom_count
    );
    sae_semantic_payload_write_u32(
        write_payload,
        write_context,
        input->doc_pair_count
    );
    sae_semantic_payload_write_u32(
        write_payload,
        write_context,
        input->head_pair_count
    );
    sae_semantic_payload_write_u32(
        write_payload,
        write_context,
        input->lexical_dims
    );
    sae_semantic_payload_write_u32(
        write_payload,
        write_context,
        input->lexical_pair_count
    );
    sae_semantic_payload_write_u32(
        write_payload,
        write_context,
        input->semantic_frontier_pair_count
    );
    sae_semantic_payload_write_u32(
        write_payload,
        write_context,
        input->method
    );
    sae_semantic_payload_write_u32(
        write_payload,
        write_context,
        input->idf_method
    );
    sae_semantic_payload_write_f32(write_payload, write_context, input->k1);
    sae_semantic_payload_write_f32(write_payload, write_context, input->b);
    sae_semantic_payload_write_f32(write_payload, write_context, input->delta);
    sae_semantic_payload_write_f32(
        write_payload,
        write_context,
        input->semantic_budget_ratio
    );
    sae_semantic_payload_write_u32(
        write_payload,
        write_context,
        input->lexical_atom_posting_count
    );
    sae_semantic_payload_write_u32(
        write_payload,
        write_context,
        input->semantic_atom_posting_count
    );
    sae_semantic_payload_write_u32(
        write_payload,
        write_context,
        input->semantic_rank_level_count
    );
    sae_semantic_payload_write_u32(
        write_payload,
        write_context,
        input->semantic_rank_candidate_count
    );
    sae_semantic_payload_write_u64(
        write_payload,
        write_context,
        input->total_doc_length
    );

    for (uint32 i = 0; i <= input->doc_count; i++)
    {
        if (i > 0 && input->doc_starts[i] < input->doc_starts[i - 1])
        {
            ereport(ERROR, (errmsg("unified semantic doc starts are invalid")));
        }
        sae_semantic_payload_write_u32(
            write_payload,
            write_context,
            input->doc_starts[i]
        );
    }
    for (uint32 i = 0; i < input->doc_pair_count; i++)
    {
        uint32 atom_id;
        float4 impact;

        if (!input->doc_pair_read(
                input->doc_pair_context,
                &atom_id,
                &impact) ||
            atom_id >= input->atom_count ||
            !isfinite((double) impact) || impact <= 0.0f)
        {
            ereport(ERROR, (errmsg("unified semantic document pair is invalid")));
        }
        sae_semantic_payload_write_u32(write_payload, write_context, atom_id);
        sae_semantic_payload_write_f32(write_payload, write_context, impact);
    }
    for (uint32 i = 0; i <= input->atom_count; i++)
    {
        uint32 head_start;

        if (!input->head_start_read(
                input->head_start_context,
                &head_start) ||
            (i == 0 && head_start != 0) ||
            (i > 0 && head_start < previous_head_start) ||
            (i == input->atom_count &&
             head_start != input->head_pair_count))
        {
            ereport(ERROR, (errmsg("unified semantic head starts are invalid")));
        }
        sae_semantic_payload_write_u32(
            write_payload,
            write_context,
            head_start
        );
        previous_head_start = head_start;
    }
    for (uint32 i = 0; i < input->head_pair_count; i++)
    {
        uint32 doc_ord;
        float4 impact;

        if (!input->head_pair_read(
                input->head_pair_context,
                &doc_ord,
                &impact) ||
            doc_ord >= input->doc_count ||
            !isfinite((double) impact) || impact <= 0.0f)
        {
            ereport(ERROR, (errmsg("unified semantic head pair is invalid")));
        }
        sae_semantic_payload_write_u32(write_payload, write_context, doc_ord);
        sae_semantic_payload_write_f32(write_payload, write_context, impact);
    }

    for (uint32 i = 0; i < input->doc_count; i++)
    {
        sae_semantic_payload_write_u32(
            write_payload,
            write_context,
            input->doc_lengths[i]
        );
    }
    for (uint32 i = 0; i <= input->doc_count; i++)
    {
        if (i > 0 &&
            input->lexical_starts[i] < input->lexical_starts[i - 1])
        {
            ereport(ERROR, (errmsg("unified lexical starts are invalid")));
        }
        sae_semantic_payload_write_u32(
            write_payload,
            write_context,
            input->lexical_starts[i]
        );
    }
    for (uint32 i = 0; i < input->lexical_pair_count; i++)
    {
        uint32 atom_id;
        uint32 term_frequency;

        if (!input->lexical_pair_read(
                input->lexical_pair_context,
                &atom_id,
                &term_frequency) ||
            atom_id >= input->lexical_dims || term_frequency == 0)
        {
            ereport(ERROR, (errmsg("unified lexical pair is invalid")));
        }
        sae_semantic_payload_write_u32(write_payload, write_context, atom_id);
        sae_semantic_payload_write_u32(
            write_payload,
            write_context,
            term_frequency
        );
    }
    for (uint32 i = 0; i <= input->doc_count; i++)
    {
        if (i > 0 &&
            input->semantic_frontier_starts[i] <
                input->semantic_frontier_starts[i - 1])
        {
            ereport(
                ERROR,
                (errmsg("unified semantic frontier starts are invalid"))
            );
        }
        sae_semantic_payload_write_u32(
            write_payload,
            write_context,
            input->semantic_frontier_starts[i]
        );
    }
    for (uint32 i = 0; i < input->semantic_frontier_pair_count; i++)
    {
        uint32 atom_id;
        float4 impact;

        if (!input->semantic_frontier_pair_read(
                input->semantic_frontier_pair_context,
                &atom_id,
                &impact) ||
            atom_id < input->lexical_dims || atom_id >= input->atom_count ||
            !isfinite((double) impact) || impact <= 0.0f)
        {
            ereport(
                ERROR,
                (errmsg("unified semantic frontier pair is invalid"))
            );
        }
        sae_semantic_payload_write_u32(write_payload, write_context, atom_id);
        sae_semantic_payload_write_f32(write_payload, write_context, impact);
    }

    for (uint32 i = 0; i <= input->lexical_dims; i++)
    {
        uint32 start = input->lexical_atom_starts[i];

        if ((i == 0 && start != 0) ||
            (i > 0 && start < previous_lexical_atom_start) ||
            (i == input->lexical_dims &&
             start != input->lexical_atom_posting_count))
        {
            ereport(
                ERROR,
                (errmsg("unified lexical atom starts are invalid"))
            );
        }
        sae_semantic_payload_write_u32(
            write_payload,
            write_context,
            start
        );
        previous_lexical_atom_start = start;
    }
    for (uint32 i = 0; i < input->lexical_atom_posting_count; i++)
    {
        uint32 doc_ord;
        uint32 term_frequency;

        if (!input->lexical_atom_posting_read(
                input->lexical_atom_posting_context,
                &doc_ord,
                &term_frequency) ||
            doc_ord >= input->doc_count || term_frequency == 0)
        {
            ereport(
                ERROR,
                (errmsg("unified lexical atom posting is invalid"))
            );
        }
        sae_semantic_payload_write_u32(
            write_payload,
            write_context,
            doc_ord
        );
        sae_semantic_payload_write_u32(
            write_payload,
            write_context,
            term_frequency
        );
    }

    semantic_dims = input->atom_count - input->lexical_dims;
    for (uint32 i = 0; i <= semantic_dims; i++)
    {
        uint32 start = input->semantic_atom_starts[i];

        if ((i == 0 && start != 0) ||
            (i > 0 && start < previous_semantic_atom_start) ||
            (i == semantic_dims &&
             start != input->semantic_atom_posting_count))
        {
            ereport(
                ERROR,
                (errmsg("unified semantic atom starts are invalid"))
            );
        }
        sae_semantic_payload_write_u32(
            write_payload,
            write_context,
            start
        );
        previous_semantic_atom_start = start;
    }
    for (uint32 i = 0; i < input->semantic_atom_posting_count; i++)
    {
        uint32 doc_ord;
        uint32 local_rank;

        if (!input->semantic_atom_posting_read(
                input->semantic_atom_posting_context,
                &doc_ord,
                &local_rank) ||
            doc_ord >= input->doc_count ||
            local_rank >= input->semantic_rank_level_count)
        {
            ereport(
                ERROR,
                (errmsg("unified semantic atom posting is invalid"))
            );
        }
        sae_semantic_payload_write_u32(
            write_payload,
            write_context,
            doc_ord
        );
        sae_semantic_payload_write_u32(
            write_payload,
            write_context,
            local_rank
        );
    }

    for (uint32 i = 0; i <= input->semantic_rank_level_count; i++)
    {
        uint32 start = input->semantic_rank_starts[i];

        if ((i == 0 && start != 0) ||
            (i > 0 && start < previous_semantic_rank_start) ||
            (i == input->semantic_rank_level_count &&
             start != input->semantic_rank_candidate_count))
        {
            ereport(
                ERROR,
                (errmsg("unified semantic rank starts are invalid"))
            );
        }
        sae_semantic_payload_write_u32(
            write_payload,
            write_context,
            start
        );
        previous_semantic_rank_start = start;
    }
    for (uint32 i = 0; i < input->semantic_rank_candidate_count; i++)
    {
        uint32 doc_ord;

        if (!input->semantic_rank_candidate_read(
                input->semantic_rank_candidate_context,
                &doc_ord) ||
            doc_ord >= input->doc_count)
        {
            ereport(
                ERROR,
                (errmsg("unified semantic rank candidate is invalid"))
            );
        }
        sae_semantic_payload_write_u32(
            write_payload,
            write_context,
            doc_ord
        );
    }
}

PG_FUNCTION_INFO_V1(ii42_onnxruntime_probe);
Datum
ii42_onnxruntime_probe(PG_FUNCTION_ARGS)
{
    const char *env_path = getenv("II42_ONNXRUNTIME_LIBRARY");
    const char *candidates[] = {
        "libonnxruntime.so.1",
        "libonnxruntime.so",
        "libonnxruntime.1.dylib",
        "libonnxruntime.dylib",
        NULL
    };
    const char *last_error = NULL;

#ifdef II42_ENABLE_ONNXRUNTIME
    const OrtApiBase *linked_api_base = OrtGetApiBase();

    if (linked_api_base != NULL && linked_api_base->GetVersionString != NULL)
    {
        const char *version = linked_api_base->GetVersionString();

        PG_RETURN_TEXT_P(cstring_to_text(psprintf(
            "available:linked:version=%s",
            version == NULL ? "unknown" : version
        )));
    }
#endif

    if (env_path != NULL && env_path[0] != '\0')
    {
        void *handle;
        Ii42OrtGetApiBaseFn get_api_base;
        const Ii42OrtApiBase *api_base;
        const char *version;

        dlerror();
        handle = dlopen(env_path, RTLD_LAZY | RTLD_LOCAL);
        if (handle != NULL)
        {
            get_api_base = (Ii42OrtGetApiBaseFn) dlsym(
                handle,
                "OrtGetApiBase");
            if (get_api_base == NULL)
            {
                last_error = dlerror();
                dlclose(handle);
                PG_RETURN_TEXT_P(cstring_to_text(psprintf(
                    "missing:%s:OrtGetApiBase:%s",
                    env_path,
                    last_error == NULL ? "symbol not found" : last_error)));
            }
            api_base = get_api_base();
            if (api_base == NULL || api_base->GetVersionString == NULL)
            {
                dlclose(handle);
                PG_RETURN_TEXT_P(cstring_to_text(psprintf(
                    "missing:%s:OrtApiBase incomplete",
                    env_path)));
            }
            version = api_base->GetVersionString();
            dlclose(handle);
            PG_RETURN_TEXT_P(cstring_to_text(psprintf(
                "available:%s:version=%s",
                env_path,
                version == NULL ? "unknown" : version)));
        }
        last_error = dlerror();
    }

    for (int i = 0; candidates[i] != NULL; i++)
    {
        const char *candidate = candidates[i];
        void *handle;
        Ii42OrtGetApiBaseFn get_api_base;
        const Ii42OrtApiBase *api_base;
        const char *version;

        dlerror();
        handle = dlopen(candidate, RTLD_LAZY | RTLD_LOCAL);
        if (handle != NULL)
        {
            get_api_base = (Ii42OrtGetApiBaseFn) dlsym(
                handle,
                "OrtGetApiBase");
            if (get_api_base == NULL)
            {
                last_error = dlerror();
                dlclose(handle);
                continue;
            }
            api_base = get_api_base();
            if (api_base == NULL || api_base->GetVersionString == NULL)
            {
                last_error = "OrtApiBase incomplete";
                dlclose(handle);
                continue;
            }
            version = api_base->GetVersionString();
            dlclose(handle);
            PG_RETURN_TEXT_P(cstring_to_text(psprintf(
                "available:%s:version=%s",
                candidate,
                version == NULL ? "unknown" : version)));
        }

        last_error = dlerror();
    }

    PG_RETURN_TEXT_P(cstring_to_text(psprintf(
        "missing:%s",
        last_error == NULL ? "no candidate library loaded" : last_error)));
}

PG_FUNCTION_INFO_V1(ii42_onnxruntime_build_info);
Datum
ii42_onnxruntime_build_info(PG_FUNCTION_ARGS)
{
#ifdef II42_ENABLE_ONNXRUNTIME
    PG_RETURN_TEXT_P(cstring_to_text(psprintf(
        "enabled:api=%d",
        ORT_API_VERSION)));
#else
    PG_RETURN_TEXT_P(cstring_to_text("disabled"));
#endif
}

static double
ii42_monotonic_ms(void)
{
    struct timespec ts;

    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
    {
        return 0.0;
    }
    return ((double) ts.tv_sec * 1000.0)
        + ((double) ts.tv_nsec / 1000000.0);
}

static void
ii42_append_json_string(StringInfo out, const char *value)
{
    const unsigned char *ptr = (const unsigned char *) value;

    appendStringInfoChar(out, '"');
    while (*ptr != '\0')
    {
        if (*ptr == '"' || *ptr == '\\')
        {
            appendStringInfoChar(out, '\\');
            appendStringInfoChar(out, (char) *ptr);
        }
        else if (*ptr == '\n')
        {
            appendStringInfoString(out, "\\n");
        }
        else if (*ptr == '\r')
        {
            appendStringInfoString(out, "\\r");
        }
        else if (*ptr == '\t')
        {
            appendStringInfoString(out, "\\t");
        }
        else
        {
            appendStringInfoChar(out, (char) *ptr);
        }
        ptr++;
    }
    appendStringInfoChar(out, '"');
}

static int
ii42_runtime_effective_intra_op_threads(void)
{
    long processor_count;
    long thread_count;

    if (ii42_onnxruntime_intra_op_threads > 0)
    {
        return ii42_onnxruntime_intra_op_threads;
    }
    if (ii42_runtime_worker_count <= 1)
    {
        return 0;
    }

    processor_count = sysconf(_SC_NPROCESSORS_ONLN);
    if (processor_count <= 0)
    {
        return 1;
    }

    /*
     * Multiple unrestricted ORT pools oversubscribe the host. Reserve half
     * of the online CPUs for PostgreSQL and divide the other half between
     * inference workers. Explicit GUC values always override this policy.
     */
    thread_count = processor_count / (2L * ii42_runtime_worker_count);
    return (int) Min(Max(thread_count, 1L), 16L);
}

static void
ii42_runtime_record_worker_termination_locked(
    ii42_runtime_service_worker *worker
)
{
    uint32 reason;

    if (worker == NULL || worker->terminate_requested)
    {
        return;
    }
    reason = pg_atomic_read_u32(&worker->termination_reason);
    if (reason == II42_RUNTIME_TERMINATION_NONE)
    {
        return;
    }

    worker->terminate_requested = true;
    worker->runtime_terminations++;
    worker->last_progress_at = GetCurrentTimestamp();
    ii42_runtime_service->runtime_terminations++;
    if (reason == II42_RUNTIME_TERMINATION_LIVENESS)
    {
        worker->runtime_liveness_timeouts++;
        ii42_runtime_service->runtime_liveness_timeouts++;
    }
}

#ifdef II42_ENABLE_ONNXRUNTIME
static uint64 ii42_ort_error_count = 0;

static void
ii42_ort_check(const OrtApi *ort, OrtStatus *status, const char *step)
{
    const char *message;
    char *message_copy;

    if (status == NULL)
    {
        return;
    }
    ii42_ort_error_count++;
    message = ort->GetErrorMessage(status);
    message_copy = pstrdup(message == NULL ? "unknown ONNX Runtime error" : message);
    ort->ReleaseStatus(status);
    ereport(
        ERROR,
        (
            errmsg("ONNX Runtime execution failed during %s", step),
            errdetail("%s", message_copy)
        )
    );
}

#define II42_ORT_TERMINATE_GRACE_MS 5000.0

typedef struct Ii42OrtRunMonitor
{
    pg_atomic_uint32 done;
    const OrtApi *ort;
    OrtRunOptions *run_options;
    pg_atomic_uint32 *cancel_flag;
    pg_atomic_uint32 *termination_reason;
    OrtStatus *terminate_status;
    int liveness_timeout_ms;
    bool cancel_requested;
    bool liveness_timeout;
    bool proc_die_requested;
    bool terminate_requested;
} Ii42OrtRunMonitor;

static double
ii42_ort_monitor_monotonic_ms(void)
{
    struct timespec now;

    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0)
    {
        return 0.0;
    }
    return (double) now.tv_sec * 1000.0 +
        (double) now.tv_nsec / 1000000.0;
}

static void *
ii42_ort_run_monitor_main(void *user_data)
{
    Ii42OrtRunMonitor *monitor = user_data;
    double started_ms = ii42_ort_monitor_monotonic_ms();
    double terminate_started_ms = 0.0;
    struct timespec pause = {
        .tv_sec = 0,
        .tv_nsec = 10000000L
    };

    while (pg_atomic_read_u32(&monitor->done) == 0)
    {
        double now_ms = ii42_ort_monitor_monotonic_ms();
        bool cancel_requested =
            monitor->cancel_flag != NULL &&
            pg_atomic_read_u32(monitor->cancel_flag) != 0;
        bool liveness_timeout =
            monitor->liveness_timeout_ms > 0 &&
            now_ms - started_ms >=
                (double) monitor->liveness_timeout_ms;
        bool proc_die_requested = ProcDiePending;
        uint32 termination_reason = II42_RUNTIME_TERMINATION_NONE;

        if (!monitor->terminate_requested &&
            (
                cancel_requested ||
                liveness_timeout ||
                proc_die_requested
            ))
        {
            if (cancel_requested)
            {
                monitor->cancel_requested = true;
                termination_reason = II42_RUNTIME_TERMINATION_CANCEL;
            }
            else if (liveness_timeout)
            {
                monitor->liveness_timeout = true;
                termination_reason = II42_RUNTIME_TERMINATION_LIVENESS;
            }
            else
            {
                monitor->proc_die_requested = true;
                termination_reason = II42_RUNTIME_TERMINATION_PROC_DIE;
            }
            if (monitor->termination_reason != NULL)
            {
                pg_atomic_write_u32(
                    monitor->termination_reason,
                    termination_reason
                );
            }
            monitor->terminate_status =
                monitor->ort->RunOptionsSetTerminate(
                    monitor->run_options
                );
            monitor->terminate_requested = true;
            terminate_started_ms = now_ms;
        }
        if (monitor->terminate_requested &&
            now_ms - terminate_started_ms >=
                II42_ORT_TERMINATE_GRACE_MS)
        {
            /*
             * Exit only this background-worker process. The postmaster
             * restarts it, while another worker continues serving requests.
             */
            _exit(1);
        }
        (void) nanosleep(&pause, NULL);
    }
    return NULL;
}

static void
ii42_runtime_note_termination(void)
{
    ii42_runtime_service_worker *worker;

    if (ii42_runtime_active_request_id == 0 ||
        ii42_runtime_active_worker_id >=
            II42_RUNTIME_SERVICE_MAX_WORKERS ||
        ii42_runtime_service == NULL ||
        ii42_runtime_service_lock == NULL)
    {
        return;
    }

    LWLockAcquire(ii42_runtime_service_lock, LW_EXCLUSIVE);
    if (
        ii42_runtime_active_worker_id <
            ii42_runtime_service_configured_workers()
    )
    {
        worker = &ii42_runtime_service->workers[
            ii42_runtime_active_worker_id];
        if (worker->processing &&
            worker->processing_request_id ==
                ii42_runtime_active_request_id)
        {
            ii42_runtime_record_worker_termination_locked(worker);
        }
    }
    LWLockRelease(ii42_runtime_service_lock);
}

static void
ii42_ort_run_interruptible(
    const OrtApi *ort,
    OrtSession *session,
    const char *const *input_names,
    const OrtValue *const *inputs,
    size_t input_count,
    const char *const *output_names,
    size_t output_count,
    OrtValue **outputs,
    const char *step
)
{
    Ii42OrtRunMonitor monitor = {0};
    OrtRunOptions *run_options = NULL;
    pthread_t monitor_thread;
    OrtStatus *status;
    int thread_status;

    pg_atomic_init_u32(&monitor.done, 0);
    status = ort->CreateRunOptions(&run_options);
    ii42_ort_check(ort, status, "CreateRunOptions");
    monitor.ort = ort;
    monitor.run_options = run_options;
    monitor.liveness_timeout_ms = ii42_runtime_liveness_timeout_ms;
    if (ii42_runtime_active_worker_id <
            II42_RUNTIME_SERVICE_MAX_WORKERS &&
        ii42_runtime_service != NULL)
    {
        monitor.cancel_flag =
            &ii42_runtime_service->workers[
                ii42_runtime_active_worker_id].cancel_requested;
        monitor.termination_reason =
            &ii42_runtime_service->workers[
                ii42_runtime_active_worker_id].termination_reason;
    }
    thread_status = pthread_create(
        &monitor_thread,
        NULL,
        ii42_ort_run_monitor_main,
        &monitor
    );
    if (thread_status != 0)
    {
        ort->ReleaseRunOptions(run_options);
        ereport(
            ERROR,
            (
                errmsg("could not start isolated ONNX Runtime execution"),
                errdetail("pthread_create failed: %s", strerror(thread_status))
            )
        );
    }
    status = ort->Run(
        session,
        run_options,
        input_names,
        inputs,
        input_count,
        output_names,
        output_count,
        outputs
    );
    pg_atomic_write_u32(&monitor.done, 1);
    thread_status = pthread_join(monitor_thread, NULL);
    ort->ReleaseRunOptions(run_options);
    if (thread_status != 0)
    {
        ereport(
            ERROR,
            (
                errmsg("could not join isolated ONNX Runtime execution"),
                errdetail("pthread_join failed: %s", strerror(thread_status))
            )
        );
    }
    if (monitor.terminate_requested)
    {
        ii42_runtime_note_termination();
    }
    if (monitor.terminate_status != NULL)
    {
        if (status != NULL)
        {
            ort->ReleaseStatus(status);
        }
        ii42_ort_check(
            ort,
            monitor.terminate_status,
            "RunOptionsSetTerminate"
        );
    }
    if (monitor.cancel_requested)
    {
        if (status != NULL)
        {
            ort->ReleaseStatus(status);
        }
        ereport(ERROR, (errmsg("ii42 runtime request was canceled")));
    }
    if (monitor.liveness_timeout)
    {
        if (status != NULL)
        {
            ort->ReleaseStatus(status);
        }
        ereport(
            ERROR,
            (
                errmsg("ii42 ONNX Runtime execution exceeded liveness limit"),
                errdetail(
                    "limit_ms=%d",
                    ii42_runtime_liveness_timeout_ms
                )
            )
        );
    }
    if (monitor.proc_die_requested)
    {
        if (status != NULL)
        {
            ort->ReleaseStatus(status);
        }
        CHECK_FOR_INTERRUPTS();
    }
    ii42_ort_check(ort, status, step);
    CHECK_FOR_INTERRUPTS();
}

#define II42_ORT_SESSION_CACHE_LIMIT 16

typedef struct Ii42OrtSessionCacheEntry
{
    char *model_path;
    char *encoder_path;
    char *requested_provider;
    char *active_provider;
    bool document_mode;
    char checkout_signature[II42_CHECKOUT_SIGNATURE_HEX_LEN + 1];
    OrtEnv *env;
    OrtSessionOptions *session_options;
    OrtSession *session;
    double last_load_ms;
    double last_run_ms;
    size_t last_atom_count;
    TimestampTz loaded_at;
    TimestampTz last_used_at;
    uint64 access_seq;
} Ii42OrtSessionCacheEntry;

typedef struct Ii42OrtSessionCache
{
    Ii42OrtSessionCacheEntry entries[II42_ORT_SESSION_CACHE_LIMIT];
    int entry_count;
    uint64 access_seq;
    uint64 hits;
    uint64 misses;
    uint64 loads;
    uint64 evictions;
    double last_load_ms;
    double last_run_ms;
    size_t last_atom_count;
    TimestampTz loaded_at;
    TimestampTz last_used_at;
    char last_requested_provider[II42_RUNTIME_SERVICE_PROVIDER_MAX_BYTES];
    char last_active_provider[II42_RUNTIME_SERVICE_PROVIDER_MAX_BYTES];
} Ii42OrtSessionCache;

typedef struct Ii42OrtSessionBuild
{
    OrtEnv *env;
    OrtSessionOptions *session_options;
    OrtSession *session;
    char *model_path;
    char *encoder_path;
    char *requested_provider;
    char *active_provider;
} Ii42OrtSessionBuild;

typedef struct Ii42OrtRunResources
{
    const OrtApi *ort;
    OrtEnv *owned_env;
    OrtSessionOptions *owned_session_options;
    OrtSession *owned_session;
    OrtMemoryInfo *memory_info;
    OrtValue *inputs[2];
    OrtValue *outputs[2];
    OrtTensorTypeAndShapeInfo *atom_shape;
    OrtTensorTypeAndShapeInfo *weight_shape;
} Ii42OrtRunResources;

static Ii42OrtSessionCache ii42_ort_session_cache = {0};

static void
ii42_ort_release_session_build(
    const OrtApi *ort,
    Ii42OrtSessionBuild *build
)
{
    if (build->session != NULL)
    {
        ort->ReleaseSession(build->session);
    }
    if (build->session_options != NULL)
    {
        ort->ReleaseSessionOptions(build->session_options);
    }
    if (build->env != NULL)
    {
        ort->ReleaseEnv(build->env);
    }
    if (build->model_path != NULL)
    {
        pfree(build->model_path);
    }
    if (build->encoder_path != NULL)
    {
        pfree(build->encoder_path);
    }
    if (build->requested_provider != NULL)
    {
        pfree(build->requested_provider);
    }
    if (build->active_provider != NULL)
    {
        pfree(build->active_provider);
    }
}

static void
ii42_ort_release_run_resources(Ii42OrtRunResources *resources)
{
    const OrtApi *ort = resources->ort;

    if (resources->atom_shape != NULL)
    {
        ort->ReleaseTensorTypeAndShapeInfo(resources->atom_shape);
        resources->atom_shape = NULL;
    }
    if (resources->weight_shape != NULL)
    {
        ort->ReleaseTensorTypeAndShapeInfo(resources->weight_shape);
        resources->weight_shape = NULL;
    }
    for (int i = 0; i < 2; i++)
    {
        if (resources->outputs[i] != NULL)
        {
            ort->ReleaseValue(resources->outputs[i]);
            resources->outputs[i] = NULL;
        }
        if (resources->inputs[i] != NULL)
        {
            ort->ReleaseValue(resources->inputs[i]);
            resources->inputs[i] = NULL;
        }
    }
    if (resources->memory_info != NULL)
    {
        ort->ReleaseMemoryInfo(resources->memory_info);
        resources->memory_info = NULL;
    }
    if (resources->owned_session != NULL)
    {
        ort->ReleaseSession(resources->owned_session);
        resources->owned_session = NULL;
    }
    if (resources->owned_session_options != NULL)
    {
        ort->ReleaseSessionOptions(resources->owned_session_options);
        resources->owned_session_options = NULL;
    }
    if (resources->owned_env != NULL)
    {
        ort->ReleaseEnv(resources->owned_env);
        resources->owned_env = NULL;
    }
}

static const OrtApi *
ii42_ort_api(void)
{
    const OrtApiBase *api_base;
    const OrtApi *ort;

    api_base = OrtGetApiBase();
    if (api_base == NULL)
    {
        ereport(ERROR, (errmsg("ONNX Runtime API base is unavailable")));
    }
    ort = api_base->GetApi(ORT_API_VERSION);
    if (ort == NULL)
    {
        ereport(ERROR, (errmsg("ONNX Runtime API is unavailable")));
    }
    return ort;
}

static void
ii42_ort_cache_release_entry(
    const OrtApi *ort,
    Ii42OrtSessionCacheEntry *entry)
{
    if (entry->session != NULL)
    {
        ort->ReleaseSession(entry->session);
    }
    if (entry->session_options != NULL)
    {
        ort->ReleaseSessionOptions(entry->session_options);
    }
    if (entry->env != NULL)
    {
        ort->ReleaseEnv(entry->env);
    }

    entry->session = NULL;
    entry->session_options = NULL;
    entry->env = NULL;
    if (entry->model_path != NULL)
    {
        pfree(entry->model_path);
    }
    if (entry->encoder_path != NULL)
    {
        pfree(entry->encoder_path);
    }
    if (entry->requested_provider != NULL)
    {
        pfree(entry->requested_provider);
    }
    if (entry->active_provider != NULL)
    {
        pfree(entry->active_provider);
    }
    memset(entry, 0, sizeof(Ii42OrtSessionCacheEntry));
}

static void
ii42_ort_cache_remove_entry(const OrtApi *ort, int entry_index)
{
    Assert(entry_index >= 0);
    Assert(entry_index < ii42_ort_session_cache.entry_count);

    ii42_ort_cache_release_entry(
        ort,
        &ii42_ort_session_cache.entries[entry_index]);
    if (entry_index + 1 < ii42_ort_session_cache.entry_count)
    {
        memmove(
            &ii42_ort_session_cache.entries[entry_index],
            &ii42_ort_session_cache.entries[entry_index + 1],
            sizeof(Ii42OrtSessionCacheEntry)
                * (size_t) (
                    ii42_ort_session_cache.entry_count - entry_index - 1));
    }
    ii42_ort_session_cache.entry_count--;
    memset(
        &ii42_ort_session_cache.entries[ii42_ort_session_cache.entry_count],
        0,
        sizeof(Ii42OrtSessionCacheEntry));
}

static int
ii42_ort_effective_cache_size(void)
{
    if (ii42_onnxruntime_session_cache_size <= 0)
    {
        return 0;
    }
    if (ii42_onnxruntime_session_cache_size > II42_ORT_SESSION_CACHE_LIMIT)
    {
        return II42_ORT_SESSION_CACHE_LIMIT;
    }
    return ii42_onnxruntime_session_cache_size;
}

static int
ii42_ort_cache_lru_index(void)
{
    int lru_index = 0;

    Assert(ii42_ort_session_cache.entry_count > 0);
    for (int i = 1; i < ii42_ort_session_cache.entry_count; i++)
    {
        if (ii42_ort_session_cache.entries[i].access_seq
            < ii42_ort_session_cache.entries[lru_index].access_seq)
        {
            lru_index = i;
        }
    }
    return lru_index;
}

static void
ii42_ort_cache_apply_size_limit(const OrtApi *ort, int max_sessions)
{
    while (ii42_ort_session_cache.entry_count > max_sessions)
    {
        ii42_ort_session_cache.evictions++;
        ii42_ort_cache_remove_entry(ort, ii42_ort_cache_lru_index());
    }
}

typedef OrtStatus *(ORT_API_CALL *Ii42OrtAppendCoreMLFn)(
    OrtSessionOptions *options,
    uint32_t coreml_flags);

static void
ii42_ort_record_provider(const char *requested_provider, const char *active_provider)
{
    strlcpy(
        ii42_ort_session_cache.last_requested_provider,
        requested_provider,
        sizeof(ii42_ort_session_cache.last_requested_provider));
    strlcpy(
        ii42_ort_session_cache.last_active_provider,
        active_provider,
        sizeof(ii42_ort_session_cache.last_active_provider));
}

static bool
ii42_ort_provider_available(const OrtApi *ort, const char *ort_provider_name)
{
    OrtStatus *status;
    char **providers = NULL;
    int provider_count = 0;
    bool available = false;

    status = ort->GetAvailableProviders(&providers, &provider_count);
    if (status != NULL)
    {
        const char *message = ort->GetErrorMessage(status);

        ereport(
            DEBUG1,
            (
                errmsg("could not inspect ONNX Runtime execution providers"),
                errdetail(
                    "%s",
                    message == NULL ? "unknown ONNX Runtime error" : message)
            )
        );
        ort->ReleaseStatus(status);
        return false;
    }

    for (int i = 0; i < provider_count; i++)
    {
        if (strcmp(providers[i], ort_provider_name) == 0)
        {
            available = true;
            break;
        }
    }
    status = ort->ReleaseAvailableProviders(providers, provider_count);
    if (status != NULL)
    {
        ort->ReleaseStatus(status);
    }
    return available;
}

static void
ii42_ort_append_available_providers_json(const OrtApi *ort, StringInfo out)
{
    OrtStatus *status;
    char **providers = NULL;
    int provider_count = 0;

    status = ort->GetAvailableProviders(&providers, &provider_count);
    if (status != NULL)
    {
        const char *message = ort->GetErrorMessage(status);

        appendStringInfoString(out, "[]");
        ereport(
            DEBUG1,
            (
                errmsg("could not inspect ONNX Runtime execution providers"),
                errdetail(
                    "%s",
                    message == NULL ? "unknown ONNX Runtime error" : message)
            )
        );
        ort->ReleaseStatus(status);
        return;
    }

    appendStringInfoChar(out, '[');
    for (int i = 0; i < provider_count; i++)
    {
        if (i > 0)
        {
            appendStringInfoChar(out, ',');
        }
        ii42_append_json_string(out, providers[i]);
    }
    appendStringInfoChar(out, ']');
    status = ort->ReleaseAvailableProviders(providers, provider_count);
    if (status != NULL)
    {
        ort->ReleaseStatus(status);
    }
}

static char *
ii42_ort_requested_provider(Datum manifest)
{
    char *requested;
    char *ptr;

    requested = ii42_checkout_jsonb_text_path(
        manifest,
        "runtime_parameters",
        "provider",
        "cpu");
    for (ptr = requested; *ptr != '\0'; ptr++)
    {
        *ptr = (char) tolower((unsigned char) *ptr);
    }
    if (strcmp(requested, "auto") == 0)
    {
        return requested;
    }
    if (strcmp(requested, "cpu") == 0)
    {
        return requested;
    }
    if (strcmp(requested, "cuda") == 0)
    {
        return requested;
    }
    if (strcmp(requested, "coreml") == 0)
    {
        return requested;
    }
    ereport(
        ERROR,
        (
            errmsg("unsupported ONNX Runtime execution provider"),
            errdetail(
                "runtime_parameters.provider must be one of auto, cpu, cuda, "
                "or coreml.")
        )
    );
    pg_unreachable();
}

static char *
ii42_ort_active_provider(const OrtApi *ort, const char *requested_provider)
{
    if (strcmp(requested_provider, "auto") == 0)
    {
        if (ii42_ort_provider_available(ort, "CUDAExecutionProvider"))
        {
            return "cuda";
        }
        if (ii42_ort_provider_available(ort, "CoreMLExecutionProvider"))
        {
            return "coreml";
        }
        return "cpu";
    }
    if (strcmp(requested_provider, "cuda") == 0 &&
        !ii42_ort_provider_available(ort, "CUDAExecutionProvider"))
    {
        ereport(
            ERROR,
            (
                errmsg("requested ONNX Runtime CUDA provider is unavailable"),
                errdetail(
                    "Install an ONNX Runtime build with CUDAExecutionProvider "
                    "or set runtime_parameters.provider to cpu/auto.")
            )
        );
    }
    if (strcmp(requested_provider, "coreml") == 0 &&
        !ii42_ort_provider_available(ort, "CoreMLExecutionProvider"))
    {
        ereport(
            ERROR,
            (
                errmsg("requested ONNX Runtime CoreML provider is unavailable"),
                errdetail(
                    "Install an ONNX Runtime build with CoreMLExecutionProvider "
                    "or set runtime_parameters.provider to cpu/auto.")
            )
        );
    }
    return (char *) requested_provider;
}

static char *
ii42_p2_ort_active_provider(
    const OrtApi *ort,
    const char *requested_provider,
    Datum semantic_runtime)
{
    char *validated_provider = ii42_checkout_jsonb_text_path(
        semantic_runtime,
        "validation",
        "provider",
        "CPUExecutionProvider"
    );
    const char *validated_request;

    if (strcmp(validated_provider, "CPUExecutionProvider") == 0)
    {
        validated_request = "cpu";
    }
    else if (strcmp(validated_provider, "CUDAExecutionProvider") == 0)
    {
        validated_request = "cuda";
    }
    else if (strcmp(validated_provider, "CoreMLExecutionProvider") == 0)
    {
        validated_request = "coreml";
    }
    else
    {
        ereport(
            ERROR,
            (
                errmsg("unsupported P2 validation provider"),
                errdetail(
                    "semantic_runtime.validation.provider=%s",
                    validated_provider)
            )
        );
    }

    if (strcmp(requested_provider, "auto") == 0)
    {
        if (strcmp(validated_request, "cpu") == 0)
        {
            return "cpu";
        }
        if (strcmp(validated_request, "cuda") == 0 &&
            ii42_ort_provider_available(ort, "CUDAExecutionProvider"))
        {
            return "cuda";
        }
        if (strcmp(validated_request, "coreml") == 0 &&
            ii42_ort_provider_available(ort, "CoreMLExecutionProvider"))
        {
            return "coreml";
        }
        return "cpu";
    }
    if (strcmp(requested_provider, "cpu") == 0)
    {
        return "cpu";
    }
    if (strcmp(requested_provider, validated_request) != 0)
    {
        ereport(
            ERROR,
            (
                errmsg("requested provider is not validated for this P2 model"),
                errdetail(
                    "requested=%s, semantic_runtime.validation.provider=%s",
                    requested_provider,
                    validated_provider),
                errhint(
                    "Use provider=cpu or publish a checkout validated with "
                    "the requested execution provider.")
            )
        );
    }
    return ii42_ort_active_provider(ort, requested_provider);
}

static void
ii42_ort_append_cuda_provider(
    const OrtApi *ort,
    OrtSessionOptions *session_options,
    Datum manifest)
{
    OrtCUDAProviderOptionsV2 *cuda_options = NULL;
    char device_id[16];
    int32 device = ii42_checkout_jsonb_int_path(
        manifest,
        "runtime_parameters",
        "cuda_device_id",
        0,
        0,
        1024);
    const char *keys[1] = {"device_id"};
    const char *values[1] = {device_id};

    snprintf(device_id, sizeof(device_id), "%d", device);
    ii42_ort_check(
        ort,
        ort->CreateCUDAProviderOptions(&cuda_options),
        "CreateCUDAProviderOptions");
    PG_TRY();
    {
        ii42_ort_check(
            ort,
            ort->UpdateCUDAProviderOptions(cuda_options, keys, values, 1),
            "UpdateCUDAProviderOptions");
        ii42_ort_check(
            ort,
            ort->SessionOptionsAppendExecutionProvider_CUDA_V2(
                session_options,
                cuda_options),
            "SessionOptionsAppendExecutionProvider_CUDA_V2");
    }
    PG_FINALLY();
    {
        if (cuda_options != NULL)
        {
            ort->ReleaseCUDAProviderOptions(cuda_options);
        }
    }
    PG_END_TRY();
}

static void
ii42_ort_append_coreml_provider(
    const OrtApi *ort,
    OrtSessionOptions *session_options,
    Datum manifest)
{
    Ii42OrtAppendCoreMLFn append_coreml;
    int32 flags = ii42_checkout_jsonb_int_path(
        manifest,
        "runtime_parameters",
        "coreml_flags",
        0,
        0,
        PG_INT32_MAX);

    append_coreml = (Ii42OrtAppendCoreMLFn) dlsym(
        RTLD_DEFAULT,
        "OrtSessionOptionsAppendExecutionProvider_CoreML");
    if (append_coreml != NULL)
    {
        ii42_ort_check(
            ort,
            append_coreml(session_options, (uint32_t) flags),
            "OrtSessionOptionsAppendExecutionProvider_CoreML");
        return;
    }

    ii42_ort_check(
        ort,
        ort->SessionOptionsAppendExecutionProvider(
            session_options,
            "CoreML",
            NULL,
            NULL,
            0),
        "SessionOptionsAppendExecutionProvider(CoreML)");
}

static void
ii42_ort_configure_provider(
    const OrtApi *ort,
    OrtSessionOptions *session_options,
    Datum manifest,
    const char *active_provider)
{
    if (strcmp(active_provider, "cpu") == 0)
    {
        return;
    }
    if (strcmp(active_provider, "cuda") == 0)
    {
        ii42_ort_append_cuda_provider(ort, session_options, manifest);
        return;
    }
    if (strcmp(active_provider, "coreml") == 0)
    {
        ii42_ort_append_coreml_provider(ort, session_options, manifest);
        return;
    }
    ereport(
        ERROR,
        (
            errmsg("unsupported ONNX Runtime active provider"),
            errdetail("active_provider=%s", active_provider)
        )
    );
}

static OrtSession *
ii42_ort_cache_session(
    const OrtApi *ort,
    Datum manifest,
    const char *model_path,
    const char *encoder_path,
    bool document_mode,
    const char *requested_provider,
    const char *active_provider,
    const char *checkout_signature,
    OrtEnv **transient_env,
    OrtSessionOptions **transient_session_options,
    bool *cache_hit,
    double *load_ms)
{
    Ii42OrtSessionBuild *build;
    Ii42OrtSessionCacheEntry *entry;
    bool runtime_worker_owner = false;
    double started_ms;
    int max_sessions;

    if (
        ii42_runtime_service != NULL &&
        ii42_runtime_service->magic == II42_RUNTIME_SERVICE_MAGIC &&
        ii42_runtime_service->version == II42_RUNTIME_SERVICE_VERSION
    )
    {
        LWLockAcquire(ii42_runtime_service_lock, LW_SHARED);
        for (uint32 i = 0;
            i < ii42_runtime_service_configured_workers();
            i++)
        {
            if (ii42_runtime_service->workers[i].ready &&
                ii42_runtime_service->workers[i].pid == MyProcPid &&
                ii42_runtime_service->workers[i].proc_number ==
                    MyProcNumber)
            {
                runtime_worker_owner = true;
                break;
            }
        }
        LWLockRelease(ii42_runtime_service_lock);
    }
    if (!runtime_worker_owner)
    {
        ereport(
            ERROR,
            (
                errmsg("ii42 model session requested outside runtime worker"),
                errdetail(
                    "ONNX Runtime sessions are owned only by the shared "
                    "ii42 runtime worker pool."
                )
            )
        );
    }

    *transient_env = NULL;
    *transient_session_options = NULL;
    *cache_hit = false;
    *load_ms = 0.0;

    max_sessions = ii42_ort_effective_cache_size();
    ii42_ort_cache_apply_size_limit(ort, max_sessions);

    if (max_sessions > 0)
    {
        for (int i = 0; i < ii42_ort_session_cache.entry_count; i++)
        {
            entry = &ii42_ort_session_cache.entries[i];
            if (strcmp(entry->model_path, model_path) == 0
                && strcmp(entry->encoder_path, encoder_path) == 0
                && entry->document_mode == document_mode
                && strcmp(entry->requested_provider, requested_provider) == 0
                && strcmp(entry->active_provider, active_provider) == 0
                && strcmp(
                    entry->checkout_signature,
                    checkout_signature
                ) == 0)
            {
                ii42_ort_session_cache.hits++;
                ii42_ort_session_cache.access_seq++;
                ii42_ort_session_cache.last_used_at = GetCurrentTimestamp();
                ii42_ort_record_provider(requested_provider, active_provider);
                entry->last_used_at = ii42_ort_session_cache.last_used_at;
                entry->access_seq = ii42_ort_session_cache.access_seq;
                *cache_hit = true;
                return entry->session;
            }
        }
    }

    ii42_ort_session_cache.misses++;
    build = palloc0(sizeof(*build));
    started_ms = ii42_monotonic_ms();
    PG_TRY();
    {
        ii42_ort_check(
            ort,
            ort->CreateEnv(
                ORT_LOGGING_LEVEL_WARNING,
                "ii42",
                &build->env
            ),
            "CreateEnv"
        );
        ii42_ort_check(
            ort,
            ort->CreateSessionOptions(&build->session_options),
            "CreateSessionOptions"
        );
        if (ii42_runtime_effective_intra_op_threads() > 0)
        {
            ii42_ort_check(
                ort,
                ort->SetIntraOpNumThreads(
                    build->session_options,
                    ii42_runtime_effective_intra_op_threads()
                ),
                "SetIntraOpNumThreads"
            );
        }
        if (document_mode && strcmp(active_provider, "cpu") == 0)
        {
            /*
             * Document completion sees dynamic batch and sequence shapes.
             * Retaining their high-water allocations in the CPU arena can
             * pin several GiB in a long-lived runtime worker. Query sessions
             * retain the arena because foreground latency is more important.
             */
            ii42_ort_check(
                ort,
                ort->DisableMemPattern(build->session_options),
                "DisableMemPattern(document)"
            );
            ii42_ort_check(
                ort,
                ort->DisableCpuMemArena(build->session_options),
                "DisableCpuMemArena(document)"
            );
        }
        ii42_ort_configure_provider(
            ort,
            build->session_options,
            manifest,
            active_provider
        );
        ii42_ort_check(
            ort,
            ort->CreateSession(
                build->env,
                encoder_path,
                build->session_options,
                &build->session
            ),
            "CreateSession"
        );
        if (max_sessions > 0)
        {
            build->model_path = MemoryContextStrdup(
                TopMemoryContext,
                model_path
            );
            build->encoder_path = MemoryContextStrdup(
                TopMemoryContext,
                encoder_path
            );
            build->requested_provider = MemoryContextStrdup(
                TopMemoryContext,
                requested_provider
            );
            build->active_provider = MemoryContextStrdup(
                TopMemoryContext,
                active_provider
            );
        }
    }
    PG_CATCH();
    {
        ii42_ort_release_session_build(ort, build);
        pfree(build);
        PG_RE_THROW();
    }
    PG_END_TRY();

    ii42_ort_session_cache.loads++;
    ii42_ort_session_cache.loaded_at = GetCurrentTimestamp();
    ii42_ort_session_cache.last_used_at = ii42_ort_session_cache.loaded_at;
    ii42_ort_session_cache.last_load_ms = ii42_monotonic_ms() - started_ms;
    ii42_ort_record_provider(requested_provider, active_provider);

    if (max_sessions <= 0)
    {
        OrtSession *session = build->session;

        *transient_env = build->env;
        *transient_session_options = build->session_options;
        *load_ms = ii42_ort_session_cache.last_load_ms;
        pfree(build);
        return session;
    }

    if (ii42_ort_session_cache.entry_count >= max_sessions)
    {
        ii42_ort_session_cache.evictions++;
        ii42_ort_cache_remove_entry(ort, ii42_ort_cache_lru_index());
    }
    Assert(ii42_ort_session_cache.entry_count < max_sessions);
    entry = &ii42_ort_session_cache.entries[
        ii42_ort_session_cache.entry_count
    ];
    memset(entry, 0, sizeof(*entry));
    entry->model_path = build->model_path;
    entry->encoder_path = build->encoder_path;
    entry->requested_provider = build->requested_provider;
    entry->active_provider = build->active_provider;
    entry->document_mode = document_mode;
    strlcpy(
        entry->checkout_signature,
        checkout_signature,
        sizeof(entry->checkout_signature)
    );
    entry->env = build->env;
    entry->session_options = build->session_options;
    entry->session = build->session;
    ii42_ort_session_cache.entry_count++;
    ii42_ort_session_cache.access_seq++;
    entry->loaded_at = ii42_ort_session_cache.loaded_at;
    entry->last_used_at = entry->loaded_at;
    entry->last_load_ms = ii42_ort_session_cache.last_load_ms;
    entry->access_seq = ii42_ort_session_cache.access_seq;

    *load_ms = ii42_ort_session_cache.last_load_ms;
    pfree(build);
    return entry->session;
}
#endif

#ifdef II42_ENABLE_ONNXRUNTIME
#define II42_P2_DEFAULT_WINDOW_OVERLAP 64
#define II42_P2_DEFAULT_MAX_WINDOWS 64
#define II42_P2_MAX_RUNTIME_WINDOWS 256

typedef struct Ii42P2SemanticAtoms
{
    int64 *ids;
    float *weights;
    int32 count;
} Ii42P2SemanticAtoms;

typedef struct Ii42P2WindowReference
{
    uint32 row_index;
    const Ii42P2TokenizedInput *input;
} Ii42P2WindowReference;

typedef struct Ii42P2SemanticCandidate
{
    int64 id;
    float weight;
} Ii42P2SemanticCandidate;

static int
ii42_p2_compare_semantic_candidate(const void *left, const void *right)
{
    const Ii42P2SemanticCandidate *left_candidate = left;
    const Ii42P2SemanticCandidate *right_candidate = right;

    if (left_candidate->weight > right_candidate->weight)
    {
        return -1;
    }
    if (left_candidate->weight < right_candidate->weight)
    {
        return 1;
    }
    if (left_candidate->id < right_candidate->id)
    {
        return -1;
    }
    if (left_candidate->id > right_candidate->id)
    {
        return 1;
    }
    return 0;
}

static void
ii42_p2_semantic_atoms_free(
    Ii42P2SemanticAtoms *semantic,
    uint32 row_count
)
{
    if (semantic == NULL)
    {
        return;
    }
    for (uint32 i = 0; i < row_count; i++)
    {
        if (semantic[i].ids != NULL)
        {
            pfree(semantic[i].ids);
        }
        if (semantic[i].weights != NULL)
        {
            pfree(semantic[i].weights);
        }
    }
    pfree(semantic);
}

static Ii42P2SemanticAtoms *
ii42_p2_run_semantic_windows(
    const OrtApi *ort,
    OrtSession *session,
    const char *const input_names[2],
    const char *const output_names[2],
    const Ii42P2TokenizedWindows *tokenized,
    uint32 row_count,
    int32 semantic_dims,
    int32 semantic_max_atoms,
    int32 max_batch_size
)
{
    Ii42P2WindowReference *references;
    Ii42P2SemanticAtoms *result;
    Ii42P2SemanticCandidate *candidates;
    float *max_weights;
    uint32 total_windows = 0;
    uint32 reference_index = 0;
    uint64 dense_value_count;

    if (row_count == 0 || semantic_dims <= 0 || semantic_max_atoms <= 0 ||
        max_batch_size <= 0)
    {
        ereport(ERROR, (errmsg("invalid P2 semantic window configuration")));
    }
    for (uint32 row = 0; row < row_count; row++)
    {
        if (tokenized[row].window_count <= 0)
        {
            ereport(ERROR, (errmsg("P2 tokenizer produced no windows")));
        }
        if ((uint64) total_windows +
            (uint64) tokenized[row].window_count > PG_UINT32_MAX)
        {
            ereport(ERROR, (errmsg("P2 semantic window count is too large")));
        }
        total_windows += (uint32) tokenized[row].window_count;
    }
    dense_value_count = (uint64) row_count * (uint64) semantic_dims;
    if (dense_value_count > (uint64) MaxAllocSize / sizeof(*max_weights))
    {
        ereport(ERROR, (errmsg("P2 semantic aggregation is too large")));
    }

    references = palloc(
        sizeof(*references) * (Size) total_windows
    );
    result = palloc0(sizeof(*result) * (Size) row_count);
    max_weights = palloc0(
        sizeof(*max_weights) * (Size) dense_value_count
    );
    candidates = palloc(
        sizeof(*candidates) * (Size) semantic_dims
    );
    for (uint32 row = 0; row < row_count; row++)
    {
        for (int32 window = 0;
             window < tokenized[row].window_count;
             window++)
        {
            references[reference_index].row_index = row;
            references[reference_index].input =
                &tokenized[row].windows[window];
            reference_index++;
        }
    }

    for (uint32 offset = 0; offset < total_windows;)
    {
        uint32 chunk_count = Min(
            (uint32) max_batch_size,
            total_windows - offset
        );
        Ii42OrtRunResources *run_resources;
        int64 *input_ids = NULL;
        int64 *attention_mask = NULL;
        int64 input_shape[2];
        int32 sequence_length = 0;

        run_resources = palloc0(sizeof(*run_resources));
        run_resources->ort = ort;
        for (uint32 i = 0; i < chunk_count; i++)
        {
            sequence_length = Max(
                sequence_length,
                references[offset + i].input->token_count
            );
        }
        input_ids = palloc0(
            sizeof(*input_ids) * (Size) chunk_count *
            (Size) sequence_length
        );
        attention_mask = palloc0(
            sizeof(*attention_mask) * (Size) chunk_count *
            (Size) sequence_length
        );
        for (uint32 i = 0; i < chunk_count; i++)
        {
            const Ii42P2TokenizedInput *window =
                references[offset + i].input;
            Size row_offset = (Size) i * (Size) sequence_length;
            Size row_bytes = sizeof(*input_ids) *
                (Size) window->token_count;

            memcpy(input_ids + row_offset, window->input_ids, row_bytes);
            memcpy(
                attention_mask + row_offset,
                window->attention_mask,
                row_bytes
            );
        }
        input_shape[0] = (int64) chunk_count;
        input_shape[1] = (int64) sequence_length;

        PG_TRY();
        {
            size_t atom_dimension_count = 0;
            size_t weight_dimension_count = 0;
            int64 atom_dimensions[2] = {0, 0};
            int64 weight_dimensions[2] = {0, 0};
            size_t atom_count = 0;
            size_t weight_count = 0;
            enum ONNXTensorElementDataType atom_element_type;
            enum ONNXTensorElementDataType weight_element_type;
            int64 *atom_data = NULL;
            float *weight_data = NULL;
            int32 semantic_width;

            ii42_ort_check(
                ort,
                ort->CreateCpuMemoryInfo(
                    OrtArenaAllocator,
                    OrtMemTypeDefault,
                    &run_resources->memory_info
                ),
                "CreateCpuMemoryInfo(P2 windows)"
            );
            ii42_ort_check(
                ort,
                ort->CreateTensorWithDataAsOrtValue(
                    run_resources->memory_info,
                    input_ids,
                    sizeof(*input_ids) * (Size) chunk_count *
                        (Size) sequence_length,
                    input_shape,
                    2,
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                    &run_resources->inputs[0]
                ),
                "CreateTensorWithDataAsOrtValue(P2 window input_ids)"
            );
            ii42_ort_check(
                ort,
                ort->CreateTensorWithDataAsOrtValue(
                    run_resources->memory_info,
                    attention_mask,
                    sizeof(*attention_mask) * (Size) chunk_count *
                        (Size) sequence_length,
                    input_shape,
                    2,
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                    &run_resources->inputs[1]
                ),
                "CreateTensorWithDataAsOrtValue(P2 window attention_mask)"
            );
            ii42_ort_run_interruptible(
                ort,
                session,
                input_names,
                (const OrtValue *const *) run_resources->inputs,
                2,
                output_names,
                2,
                run_resources->outputs,
                "Run(P2 windows)"
            );
            ii42_ort_check(
                ort,
                ort->GetTensorTypeAndShape(
                    run_resources->outputs[0],
                    &run_resources->atom_shape
                ),
                "GetTensorTypeAndShape(P2 window semantic_ids)"
            );
            ii42_ort_check(
                ort,
                ort->GetTensorTypeAndShape(
                    run_resources->outputs[1],
                    &run_resources->weight_shape
                ),
                "GetTensorTypeAndShape(P2 window semantic_weights)"
            );
            ii42_ort_check(
                ort,
                ort->GetDimensionsCount(
                    run_resources->atom_shape,
                    &atom_dimension_count
                ),
                "GetDimensionsCount(P2 window semantic_ids)"
            );
            ii42_ort_check(
                ort,
                ort->GetDimensionsCount(
                    run_resources->weight_shape,
                    &weight_dimension_count
                ),
                "GetDimensionsCount(P2 window semantic_weights)"
            );
            if (atom_dimension_count != 2 || weight_dimension_count != 2)
            {
                ereport(ERROR, (errmsg("invalid P2 ONNX window output rank")));
            }
            ii42_ort_check(
                ort,
                ort->GetDimensions(
                    run_resources->atom_shape,
                    atom_dimensions,
                    2
                ),
                "GetDimensions(P2 window semantic_ids)"
            );
            ii42_ort_check(
                ort,
                ort->GetDimensions(
                    run_resources->weight_shape,
                    weight_dimensions,
                    2
                ),
                "GetDimensions(P2 window semantic_weights)"
            );
            ii42_ort_check(
                ort,
                ort->GetTensorShapeElementCount(
                    run_resources->atom_shape,
                    &atom_count
                ),
                "GetTensorShapeElementCount(P2 window semantic_ids)"
            );
            ii42_ort_check(
                ort,
                ort->GetTensorShapeElementCount(
                    run_resources->weight_shape,
                    &weight_count
                ),
                "GetTensorShapeElementCount(P2 window semantic_weights)"
            );
            ii42_ort_check(
                ort,
                ort->GetTensorElementType(
                    run_resources->atom_shape,
                    &atom_element_type
                ),
                "GetTensorElementType(P2 window semantic_ids)"
            );
            ii42_ort_check(
                ort,
                ort->GetTensorElementType(
                    run_resources->weight_shape,
                    &weight_element_type
                ),
                "GetTensorElementType(P2 window semantic_weights)"
            );
            if (atom_element_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ||
                weight_element_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
                atom_dimensions[0] != (int64) chunk_count ||
                weight_dimensions[0] != (int64) chunk_count ||
                atom_dimensions[1] <= 0 ||
                atom_dimensions[1] > semantic_max_atoms ||
                weight_dimensions[1] != atom_dimensions[1] ||
                atom_count != weight_count)
            {
                ereport(
                    ERROR,
                    (
                        errmsg("invalid P2 ONNX window output shape"),
                        errdetail(
                            "ids=[%lld,%lld] weights=[%lld,%lld] "
                            "batch=%u max=%d",
                            (long long) atom_dimensions[0],
                            (long long) atom_dimensions[1],
                            (long long) weight_dimensions[0],
                            (long long) weight_dimensions[1],
                            chunk_count,
                            semantic_max_atoms
                        )
                    )
                );
            }
            semantic_width = (int32) atom_dimensions[1];
            ii42_ort_check(
                ort,
                ort->GetTensorMutableData(
                    run_resources->outputs[0],
                    (void **) &atom_data
                ),
                "GetTensorMutableData(P2 window semantic_ids)"
            );
            ii42_ort_check(
                ort,
                ort->GetTensorMutableData(
                    run_resources->outputs[1],
                    (void **) &weight_data
                ),
                "GetTensorMutableData(P2 window semantic_weights)"
            );
            for (uint32 i = 0; i < chunk_count; i++)
            {
                uint32 row = references[offset + i].row_index;
                Size semantic_offset = (Size) i * (Size) semantic_width;
                Size dense_offset = (Size) row * (Size) semantic_dims;

                for (int32 j = 0; j < semantic_width; j++)
                {
                    int64 atom_id = atom_data[semantic_offset + (Size) j];
                    float weight = weight_data[semantic_offset + (Size) j];
                    float *current;

                    if (atom_id < 0 || atom_id >= semantic_dims)
                    {
                        ereport(
                            ERROR,
                            (errmsg("P2 semantic atom id is out of range"))
                        );
                    }
                    if (!isfinite((double) weight) || weight < 0.0f)
                    {
                        ereport(
                            ERROR,
                            (errmsg("invalid P2 semantic atom weight"))
                        );
                    }
                    if (weight == 0.0f)
                    {
                        continue;
                    }
                    current = &max_weights[
                        dense_offset + (Size) atom_id
                    ];
                    if (weight > *current)
                    {
                        *current = weight;
                    }
                }
            }
        }
        PG_FINALLY();
        {
            ii42_ort_release_run_resources(run_resources);
            pfree(run_resources);
        }
        PG_END_TRY();

        pfree(input_ids);
        pfree(attention_mask);
        offset += chunk_count;
    }

    for (uint32 row = 0; row < row_count; row++)
    {
        Size dense_offset = (Size) row * (Size) semantic_dims;
        int32 candidate_count = 0;
        int32 output_count;

        for (int32 atom_id = 0; atom_id < semantic_dims; atom_id++)
        {
            float weight = max_weights[dense_offset + (Size) atom_id];

            if (weight > 0.0f)
            {
                candidates[candidate_count].id = atom_id;
                candidates[candidate_count].weight = weight;
                candidate_count++;
            }
        }
        if (candidate_count == 0)
        {
            ereport(ERROR, (errmsg("P2 semantic encoder produced no atoms")));
        }
        qsort(
            candidates,
            candidate_count,
            sizeof(*candidates),
            ii42_p2_compare_semantic_candidate
        );
        output_count = Min(candidate_count, semantic_max_atoms);
        result[row].ids = palloc(
            sizeof(*result[row].ids) * (Size) output_count
        );
        result[row].weights = palloc(
            sizeof(*result[row].weights) * (Size) output_count
        );
        result[row].count = output_count;
        for (int32 i = 0; i < output_count; i++)
        {
            result[row].ids[i] = candidates[i].id;
            result[row].weights[i] = candidates[i].weight;
        }
    }

    pfree(candidates);
    pfree(max_weights);
    pfree(references);
    return result;
}

static char *
ii42_p2_onnxruntime_query_atoms_json(
    const char *model_path,
    const char *query_text,
    Datum manifest,
    const char *encoder_path,
    const char *runtime_abi
)
{
    struct
    {
        Ii42P2TokenizedWindows tokenized;
        Ii42P2SemanticAtoms *semantic;
        Ii42P2CompiledAtoms compiled;
    } *cleanup;
    char *tokenizer_vocabulary_relpath;
    char *tokenizer_merges_relpath;
    char *lexical_vocabulary_relpath;
    char *calibration_relpath;
    char *tokenizer_vocabulary_path;
    char *tokenizer_merges_path;
    char *lexical_vocabulary_path;
    char *calibration_path;
    Datum scoring;
    Datum atom_space;
    Datum semantic_runtime;
    const OrtApi *ort;
    Ii42OrtRunResources *resources;
    OrtSession *session = NULL;
    char *input_ids_name;
    char *attention_mask_name;
    char *semantic_ids_name;
    char *semantic_weights_name;
    char *requested_provider;
    char *active_provider;
    const char *input_names[2];
    const char *output_names[2];
    int32 max_length;
    int32 window_overlap;
    int32 window_stride;
    int32 max_windows;
    int32 max_batch_size;
    int32 max_output_atoms;
    int32 semantic_max_atoms;
    int32 lexical_dims;
    int32 total_dims;
    int32 manifest_dims;
    double global_scale;
    double multiplier;
    double clip_min;
    double clip_max;
    StringInfoData json;
    double started_ms;
    double elapsed_ms;
    double load_ms;
    bool cache_hit;
    char checkout_signature[II42_CHECKOUT_SIGNATURE_HEX_LEN + 1];

    tokenizer_vocabulary_relpath = ii42_checkout_manifest_artifact_relpath(
        manifest,
        "tokenizer_vocabulary"
    );
    tokenizer_merges_relpath = ii42_checkout_manifest_artifact_relpath(
        manifest,
        "tokenizer_merges"
    );
    tokenizer_vocabulary_path = ii42_checkout_artifact_path(
        model_path,
        "tokenizer_vocabulary",
        tokenizer_vocabulary_relpath
    );
    tokenizer_merges_path = ii42_checkout_artifact_path(
        model_path,
        "tokenizer_merges",
        tokenizer_merges_relpath
    );
    lexical_vocabulary_relpath = ii42_checkout_manifest_artifact_relpath(
        manifest,
        "lexical_vocabulary"
    );
    calibration_relpath = ii42_checkout_manifest_artifact_relpath(
        manifest,
        "query_calibration_runtime"
    );
    lexical_vocabulary_path = ii42_checkout_artifact_path(
        model_path,
        "lexical_vocabulary",
        lexical_vocabulary_relpath
    );
    calibration_path = ii42_checkout_artifact_path(
        model_path,
        "query_calibration_runtime",
        calibration_relpath
    );
    scoring = ii42_checkout_artifact_jsonb(
        manifest,
        model_path,
        "scoring_profile"
    );
    atom_space = ii42_checkout_artifact_jsonb(
        manifest,
        model_path,
        "atom_space"
    );
    semantic_runtime = ii42_checkout_artifact_jsonb(
        manifest,
        model_path,
        "semantic_runtime"
    );
    max_length = ii42_checkout_jsonb_int_key(
        semantic_runtime,
        "max_length",
        512,
        3,
        4096
    );
    window_overlap = ii42_checkout_jsonb_int_key(
        semantic_runtime,
        "window_overlap",
        Min(II42_P2_DEFAULT_WINDOW_OVERLAP, max_length - 3),
        0,
        max_length - 3
    );
    window_stride = max_length - 2 - window_overlap;
    max_windows = ii42_checkout_jsonb_int_key(
        semantic_runtime,
        "max_windows",
        II42_P2_DEFAULT_MAX_WINDOWS,
        1,
        II42_P2_MAX_RUNTIME_WINDOWS
    );
    max_batch_size = ii42_checkout_jsonb_int_path(
        manifest,
        "runtime_parameters",
        "max_batch_size",
        II42_RUNTIME_SERVICE_MAX_BATCH_SIZE,
        1,
        II42_RUNTIME_SERVICE_MAX_BATCH_SIZE
    );
    max_output_atoms = ii42_checkout_jsonb_int_path(
        manifest,
        "runtime_output",
        "max_atoms",
        512,
        1,
        65536
    );
    semantic_max_atoms = ii42_checkout_jsonb_int_path(
        manifest,
        "runtime_output",
        "query_semantic_max_atoms",
        50,
        1,
        65536
    );
    lexical_dims = ii42_checkout_jsonb_int_path(
        atom_space,
        "lexical",
        "end_exclusive",
        0,
        1,
        PG_INT32_MAX
    );
    total_dims = ii42_checkout_jsonb_int_key(
        atom_space,
        "latent_dims",
        0,
        lexical_dims + 1,
        PG_INT32_MAX
    );
    manifest_dims = ii42_checkout_jsonb_int_key(
        manifest,
        "latent_dims",
        0,
        lexical_dims + 1,
        PG_INT32_MAX
    );
    if (manifest_dims != total_dims)
    {
        ereport(ERROR, (errmsg("P2 atom-space dimensions do not match")));
    }
    global_scale = ii42_checkout_jsonb_double_path(
        scoring,
        "query_compiler",
        "global_scale",
        0.0,
        1.0e12
    );
    multiplier = ii42_checkout_jsonb_double_path(
        scoring,
        "query_compiler",
        "multiplier",
        0.0,
        1.0e12
    );
    clip_min = ii42_checkout_jsonb_double_path(
        scoring,
        "query_compiler",
        "clip_min",
        0.0,
        1.0e12
    );
    clip_max = ii42_checkout_jsonb_double_path(
        scoring,
        "query_compiler",
        "clip_max",
        clip_min,
        1.0e12
    );

    input_ids_name = ii42_checkout_manifest_text_path(
        manifest,
        "runtime_io",
        "input_ids",
        NULL
    );
    attention_mask_name = ii42_checkout_manifest_text_path(
        manifest,
        "runtime_io",
        "attention_mask",
        NULL
    );
    semantic_ids_name = ii42_checkout_manifest_text_path(
        manifest,
        "runtime_io",
        "semantic_ids",
        NULL
    );
    semantic_weights_name = ii42_checkout_manifest_text_path(
        manifest,
        "runtime_io",
        "semantic_weights",
        NULL
    );
    input_names[0] = input_ids_name;
    input_names[1] = attention_mask_name;
    output_names[0] = semantic_ids_name;
    output_names[1] = semantic_weights_name;

    ort = ii42_ort_api();
    requested_provider = ii42_ort_requested_provider(manifest);
    active_provider = ii42_p2_ort_active_provider(
        ort,
        requested_provider,
        semantic_runtime
    );
    ii42_checkout_manifest_signature(manifest, checkout_signature);
    ii42_ort_record_provider(requested_provider, active_provider);
    resources = palloc0(sizeof(*resources));
    resources->ort = ort;
    cleanup = palloc0(sizeof(*cleanup));
    session = ii42_ort_cache_session(
        ort,
        manifest,
        model_path,
        encoder_path,
        false,
        requested_provider,
        active_provider,
        checkout_signature,
        &resources->owned_env,
        &resources->owned_session_options,
        &cache_hit,
        &load_ms
    );
    if (resources->owned_env != NULL)
    {
        resources->owned_session = session;
    }

    PG_TRY();
    {
        started_ms = ii42_monotonic_ms();
        ii42_p2_tokenize_roberta_windows(
            tokenizer_vocabulary_path,
            tokenizer_merges_path,
            checkout_signature,
            query_text,
            max_length,
            window_stride,
            max_windows,
            &cleanup->tokenized
        );
        cleanup->semantic = ii42_p2_run_semantic_windows(
            ort,
            session,
            input_names,
            output_names,
            &cleanup->tokenized,
            1,
            total_dims - lexical_dims,
            semantic_max_atoms,
            max_batch_size
        );
        ii42_p2_compile_unified_atoms(
            lexical_vocabulary_path,
            calibration_path,
            checkout_signature,
            query_text,
            cleanup->semantic[0].ids,
            cleanup->semantic[0].weights,
            cleanup->semantic[0].count,
            lexical_dims,
            total_dims,
            global_scale,
            multiplier,
            clip_min,
            clip_max,
            &cleanup->compiled
        );
        if (cleanup->compiled.atom_count > max_output_atoms)
        {
            ereport(
                ERROR,
                (
                    errmsg("P2 compiler output exceeds runtime atom limit"),
                    errdetail(
                        "atoms=%d max_atoms=%d",
                        cleanup->compiled.atom_count,
                        max_output_atoms
                    )
                )
            );
        }
        /*
         * A checkout publisher may replace artifacts while inference is
         * running. Revalidate the exact manifest used for this response before
         * exposing its output so an in-place update fails closed.
         */
        ii42_checkout_validate_manifest(manifest, NULL, model_path);
        elapsed_ms = ii42_monotonic_ms() - started_ms;
        ii42_ort_session_cache.last_run_ms =
            elapsed_ms < 0.0 ? 0.0 : elapsed_ms;
        ii42_ort_session_cache.last_atom_count =
            (size_t) cleanup->compiled.atom_count;
        ii42_ort_session_cache.last_used_at = GetCurrentTimestamp();
        for (int i = 0; i < ii42_ort_session_cache.entry_count; i++)
        {
            if (ii42_ort_session_cache.entries[i].session == session)
            {
                ii42_ort_session_cache.entries[i].last_run_ms =
                    ii42_ort_session_cache.last_run_ms;
                ii42_ort_session_cache.entries[i].last_atom_count =
                    (size_t) cleanup->compiled.atom_count;
                ii42_ort_session_cache.entries[i].last_used_at =
                    ii42_ort_session_cache.last_used_at;
                break;
            }
        }

        initStringInfo(&json);
        appendStringInfoString(&json, "{\"atoms\":[");
        for (int32 i = 0; i < cleanup->compiled.atom_count; i++)
        {
            if (i > 0)
            {
                appendStringInfoChar(&json, ',');
            }
            appendStringInfo(
                &json,
                "%d",
                cleanup->compiled.atom_ids[i]
            );
        }
        appendStringInfoString(&json, "],\"weights\":[");
        for (int32 i = 0; i < cleanup->compiled.atom_count; i++)
        {
            if (i > 0)
            {
                appendStringInfoChar(&json, ',');
            }
            appendStringInfo(
                &json,
                "%.9g",
                (double) cleanup->compiled.atom_weights[i]
            );
        }
        appendStringInfoString(
            &json,
            "],\"runtime\":\"onnxruntime\",\"runtime_abi\":"
        );
        ii42_append_json_string(&json, runtime_abi);
        appendStringInfoString(&json, ",\"checkout_signature\":");
        ii42_append_json_string(&json, checkout_signature);
        appendStringInfoString(&json, ",\"runtime_io\":{\"input_ids\":");
        ii42_append_json_string(&json, input_ids_name);
        appendStringInfoString(&json, ",\"attention_mask\":");
        ii42_append_json_string(&json, attention_mask_name);
        appendStringInfoString(&json, ",\"semantic_ids\":");
        ii42_append_json_string(&json, semantic_ids_name);
        appendStringInfoString(&json, ",\"semantic_weights\":");
        ii42_append_json_string(&json, semantic_weights_name);
        appendStringInfoString(&json, "},\"provider\":{\"requested\":");
        ii42_append_json_string(&json, requested_provider);
        appendStringInfoString(&json, ",\"active\":");
        ii42_append_json_string(&json, active_provider);
        appendStringInfoString(&json, ",\"available\":");
        ii42_ort_append_available_providers_json(ort, &json);
        appendStringInfo(
            &json,
            "},\"tokenizer\":{\"type\":\"roberta_byte_bpe\","
            "\"max_length\":%d,\"token_count\":%d,"
            "\"window_count\":%d,\"window_stride\":%d,"
            "\"window_overlap\":%d,\"aggregation\":"
            "\"dimension_max_top_k\",\"truncated\":false},"
            "\"compiler\":{\"lexical_atoms\":%d,"
            "\"semantic_atoms\":%d,\"lexical_proxy\":%.9g,"
            "\"semantic_proxy\":%.9g,\"query_scale\":%.9g},"
            "\"atom_count\":%d,\"latency_ms\":%.3f,"
            "\"session_cache_hit\":%s,\"session_load_ms\":%.3f}",
            max_length,
            cleanup->tokenized.full_token_count,
            cleanup->tokenized.window_count,
            cleanup->tokenized.window_stride,
            window_overlap,
            cleanup->compiled.lexical_atom_count,
            cleanup->compiled.semantic_atom_count,
            cleanup->compiled.lexical_proxy,
            cleanup->compiled.semantic_proxy,
            cleanup->compiled.query_scale,
            cleanup->compiled.atom_count,
            elapsed_ms < 0.0 ? 0.0 : elapsed_ms,
            cache_hit ? "true" : "false",
            load_ms < 0.0 ? 0.0 : load_ms
        );
    }
    PG_FINALLY();
    {
        if (cleanup->compiled.atom_ids != NULL)
        {
            pfree(cleanup->compiled.atom_ids);
        }
        if (cleanup->compiled.atom_weights != NULL)
        {
            pfree(cleanup->compiled.atom_weights);
        }
        ii42_p2_semantic_atoms_free(cleanup->semantic, 1);
        ii42_p2_tokenized_windows_free(&cleanup->tokenized);
        ii42_ort_release_run_resources(resources);
        pfree(resources);
        pfree(cleanup);
    }
    PG_END_TRY();
    return json.data;
}

static void
ii42_p2_append_compiled_atoms_json(
    StringInfo json,
    const Ii42P2CompiledAtoms *compiled,
    const Ii42P2TokenizedWindows *tokenized,
    const char *compiler_role
)
{
    appendStringInfoString(json, "{\"compiler_role\":");
    ii42_append_json_string(json, compiler_role);
    appendStringInfoString(json, ",\"atoms\":[");
    for (int32 i = 0; i < compiled->atom_count; i++)
    {
        if (i > 0)
        {
            appendStringInfoChar(json, ',');
        }
        appendStringInfo(json, "%d", compiled->atom_ids[i]);
    }
    appendStringInfoString(json, "],\"weights\":[");
    for (int32 i = 0; i < compiled->atom_count; i++)
    {
        if (i > 0)
        {
            appendStringInfoChar(json, ',');
        }
        appendStringInfo(
            json,
            "%.9g",
            (double) compiled->atom_weights[i]
        );
    }
    appendStringInfo(
        json,
        "],\"token_count\":%d,\"window_count\":%d,"
        "\"window_stride\":%d,\"aggregation\":"
        "\"dimension_max_top_k\",\"truncated\":false,\"compiler\":{"
        "\"lexical_atoms\":%d,\"semantic_atoms\":%d,"
        "\"lexical_proxy\":%.9g,\"semantic_proxy\":%.9g,"
        "\"query_scale\":%.9g},\"atom_count\":%d}",
        tokenized->full_token_count,
        tokenized->window_count,
        tokenized->window_stride,
        compiled->lexical_atom_count,
        compiled->semantic_atom_count,
        compiled->lexical_proxy,
        compiled->semantic_proxy,
        compiled->query_scale,
        compiled->atom_count
    );
}

static char *
ii42_p2_onnxruntime_atoms_batch_json(
    const char *model_path,
    const char *const *texts,
    uint32 batch_count,
    Datum manifest,
    const char *encoder_path,
    const char *runtime_abi,
    bool document_mode
)
{
    char *tokenizer_vocabulary_relpath;
    char *tokenizer_merges_relpath;
    char *lexical_vocabulary_relpath = NULL;
    char *calibration_relpath = NULL;
    char *tokenizer_vocabulary_path;
    char *tokenizer_merges_path;
    char *lexical_vocabulary_path = NULL;
    char *calibration_path = NULL;
    Datum scoring = (Datum) 0;
    Datum atom_space;
    Datum semantic_runtime;
    const OrtApi *ort;
    Ii42OrtRunResources *resources;
    OrtSession *session = NULL;
    Ii42P2TokenizedWindows *tokenized;
    Ii42P2SemanticAtoms *volatile semantic = NULL;
    Ii42P2CompiledAtoms *compiled;
    char *input_ids_name;
    char *attention_mask_name;
    char *semantic_ids_name;
    char *semantic_weights_name;
    char *requested_provider;
    char *active_provider;
    const char *input_names[2];
    const char *output_names[2];
    int32 max_length;
    int32 window_overlap;
    int32 window_stride;
    int32 max_windows;
    int32 max_output_atoms;
    int32 semantic_max_atoms;
    int32 lexical_dims;
    int32 total_dims;
    int32 manifest_dims;
    int32 max_batch_size;
    int32 sequence_length = 0;
    double global_scale = 0.0;
    double multiplier = 0.0;
    double clip_min = 0.0;
    double clip_max = 0.0;
    StringInfoData json;
    double started_ms;
    double elapsed_ms;
    double load_ms;
    size_t total_compiled_atoms = 0;
    uint32 total_window_count = 0;
    bool cache_hit;
    char checkout_signature[II42_CHECKOUT_SIGNATURE_HEX_LEN + 1];

    if (batch_count == 0 ||
        batch_count > II42_RUNTIME_SERVICE_MAX_BATCH_SIZE)
    {
        ereport(ERROR, (errmsg("invalid P2 ONNX batch size")));
    }
    max_batch_size = ii42_checkout_jsonb_int_path(
        manifest,
        "runtime_parameters",
        "max_batch_size",
        II42_RUNTIME_SERVICE_MAX_BATCH_SIZE,
        1,
        II42_RUNTIME_SERVICE_MAX_BATCH_SIZE
    );
    if (batch_count > (uint32) max_batch_size)
    {
        ereport(
            ERROR,
            (
                errmsg("P2 ONNX batch exceeds the model runtime limit"),
                errdetail(
                    "batch_count=%u max_batch_size=%d",
                    batch_count,
                    max_batch_size
                )
            )
        );
    }

    tokenizer_vocabulary_relpath = ii42_checkout_manifest_artifact_relpath(
        manifest,
        "tokenizer_vocabulary"
    );
    tokenizer_merges_relpath = ii42_checkout_manifest_artifact_relpath(
        manifest,
        "tokenizer_merges"
    );
    tokenizer_vocabulary_path = ii42_checkout_artifact_path(
        model_path,
        "tokenizer_vocabulary",
        tokenizer_vocabulary_relpath
    );
    tokenizer_merges_path = ii42_checkout_artifact_path(
        model_path,
        "tokenizer_merges",
        tokenizer_merges_relpath
    );
    if (!document_mode)
    {
        lexical_vocabulary_relpath = ii42_checkout_manifest_artifact_relpath(
            manifest,
            "lexical_vocabulary"
        );
        calibration_relpath = ii42_checkout_manifest_artifact_relpath(
            manifest,
            "query_calibration_runtime"
        );
        lexical_vocabulary_path = ii42_checkout_artifact_path(
            model_path,
            "lexical_vocabulary",
            lexical_vocabulary_relpath
        );
        calibration_path = ii42_checkout_artifact_path(
            model_path,
            "query_calibration_runtime",
            calibration_relpath
        );
        scoring = ii42_checkout_artifact_jsonb(
            manifest,
            model_path,
            "scoring_profile"
        );
    }
    atom_space = ii42_checkout_artifact_jsonb(
        manifest,
        model_path,
        "atom_space"
    );
    semantic_runtime = ii42_checkout_artifact_jsonb(
        manifest,
        model_path,
        "semantic_runtime"
    );
    max_length = ii42_checkout_jsonb_int_key(
        semantic_runtime,
        "max_length",
        512,
        3,
        4096
    );
    window_overlap = ii42_checkout_jsonb_int_key(
        semantic_runtime,
        "window_overlap",
        Min(II42_P2_DEFAULT_WINDOW_OVERLAP, max_length - 3),
        0,
        max_length - 3
    );
    window_stride = max_length - 2 - window_overlap;
    max_windows = ii42_checkout_jsonb_int_key(
        semantic_runtime,
        "max_windows",
        II42_P2_DEFAULT_MAX_WINDOWS,
        1,
        II42_P2_MAX_RUNTIME_WINDOWS
    );
    max_output_atoms = ii42_checkout_jsonb_int_path(
        manifest,
        "runtime_output",
        "max_atoms",
        512,
        1,
        65536
    );
    semantic_max_atoms = ii42_checkout_jsonb_int_path(
        manifest,
        "runtime_output",
        document_mode
            ? "document_semantic_max_atoms"
            : "query_semantic_max_atoms",
        document_mode ? 192 : 50,
        1,
        65536
    );
    lexical_dims = ii42_checkout_jsonb_int_path(
        atom_space,
        "lexical",
        "end_exclusive",
        0,
        1,
        PG_INT32_MAX
    );
    total_dims = ii42_checkout_jsonb_int_key(
        atom_space,
        "latent_dims",
        0,
        lexical_dims + 1,
        PG_INT32_MAX
    );
    manifest_dims = ii42_checkout_jsonb_int_key(
        manifest,
        "latent_dims",
        0,
        lexical_dims + 1,
        PG_INT32_MAX
    );
    if (manifest_dims != total_dims)
    {
        ereport(ERROR, (errmsg("P2 atom-space dimensions do not match")));
    }
    if (!document_mode)
    {
        global_scale = ii42_checkout_jsonb_double_path(
            scoring,
            "query_compiler",
            "global_scale",
            0.0,
            1.0e12
        );
        multiplier = ii42_checkout_jsonb_double_path(
            scoring,
            "query_compiler",
            "multiplier",
            0.0,
            1.0e12
        );
        clip_min = ii42_checkout_jsonb_double_path(
            scoring,
            "query_compiler",
            "clip_min",
            0.0,
            1.0e12
        );
        clip_max = ii42_checkout_jsonb_double_path(
            scoring,
            "query_compiler",
            "clip_max",
            clip_min,
            1.0e12
        );
    }

    input_ids_name = ii42_checkout_manifest_text_path(
        manifest,
        "runtime_io",
        "input_ids",
        NULL
    );
    attention_mask_name = ii42_checkout_manifest_text_path(
        manifest,
        "runtime_io",
        "attention_mask",
        NULL
    );
    semantic_ids_name = ii42_checkout_manifest_text_path(
        manifest,
        "runtime_io",
        "semantic_ids",
        NULL
    );
    semantic_weights_name = ii42_checkout_manifest_text_path(
        manifest,
        "runtime_io",
        "semantic_weights",
        NULL
    );
    input_names[0] = input_ids_name;
    input_names[1] = attention_mask_name;
    output_names[0] = semantic_ids_name;
    output_names[1] = semantic_weights_name;

    ort = ii42_ort_api();
    requested_provider = ii42_ort_requested_provider(manifest);
    active_provider = ii42_p2_ort_active_provider(
        ort,
        requested_provider,
        semantic_runtime
    );
    ii42_checkout_manifest_signature(manifest, checkout_signature);
    ii42_ort_record_provider(requested_provider, active_provider);
    tokenized = palloc0(sizeof(*tokenized) * (Size) batch_count);
    compiled = palloc0(sizeof(*compiled) * (Size) batch_count);
    resources = palloc0(sizeof(*resources));
    resources->ort = ort;
    session = ii42_ort_cache_session(
        ort,
        manifest,
        model_path,
        encoder_path,
        document_mode,
        requested_provider,
        active_provider,
        checkout_signature,
        &resources->owned_env,
        &resources->owned_session_options,
        &cache_hit,
        &load_ms
    );
    if (resources->owned_env != NULL)
    {
        resources->owned_session = session;
    }

    PG_TRY();
    {
        started_ms = ii42_monotonic_ms();
        for (uint32 i = 0; i < batch_count; i++)
        {
            ii42_p2_tokenize_roberta_windows(
                tokenizer_vocabulary_path,
                tokenizer_merges_path,
                checkout_signature,
                texts[i],
                max_length,
                window_stride,
                max_windows,
                &tokenized[i]
            );
            total_window_count += (uint32) tokenized[i].window_count;
            for (int32 window = 0;
                 window < tokenized[i].window_count;
                 window++)
            {
                sequence_length = Max(
                    sequence_length,
                    tokenized[i].windows[window].token_count
                );
            }
        }
        semantic = ii42_p2_run_semantic_windows(
            ort,
            session,
            input_names,
            output_names,
            tokenized,
            batch_count,
            total_dims - lexical_dims,
            semantic_max_atoms,
            max_batch_size
        );
        for (uint32 i = 0; i < batch_count; i++)
        {
            if (document_mode)
            {
                ii42_p2_compile_document_semantic_atoms(
                    semantic[i].ids,
                    semantic[i].weights,
                    semantic[i].count,
                    lexical_dims,
                    total_dims,
                    &compiled[i]
                );
            }
            else
            {
                ii42_p2_compile_unified_atoms(
                    lexical_vocabulary_path,
                    calibration_path,
                    checkout_signature,
                    texts[i],
                    semantic[i].ids,
                    semantic[i].weights,
                    semantic[i].count,
                    lexical_dims,
                    total_dims,
                    global_scale,
                    multiplier,
                    clip_min,
                    clip_max,
                    &compiled[i]
                );
            }
            if (compiled[i].atom_count > max_output_atoms)
            {
                ereport(
                    ERROR,
                    (
                        errmsg("P2 compiler output exceeds runtime atom limit"),
                        errdetail(
                            "row=%u atoms=%d max_atoms=%d",
                            i + 1,
                            compiled[i].atom_count,
                            max_output_atoms
                        )
                    )
                );
            }
            total_compiled_atoms += (size_t) compiled[i].atom_count;
        }
        /*
         * Keep a completed batch tied to the exact manifest and artifact
         * identities that were validated before inference.
         */
        ii42_checkout_validate_manifest(manifest, NULL, model_path);
        elapsed_ms = ii42_monotonic_ms() - started_ms;
        ii42_ort_session_cache.last_run_ms =
            elapsed_ms < 0.0 ? 0.0 : elapsed_ms;
        ii42_ort_session_cache.last_atom_count = total_compiled_atoms;
        ii42_ort_session_cache.last_used_at = GetCurrentTimestamp();
        for (int i = 0; i < ii42_ort_session_cache.entry_count; i++)
        {
            if (ii42_ort_session_cache.entries[i].session == session)
            {
                ii42_ort_session_cache.entries[i].last_run_ms =
                    ii42_ort_session_cache.last_run_ms;
                ii42_ort_session_cache.entries[i].last_atom_count =
                    total_compiled_atoms;
                ii42_ort_session_cache.entries[i].last_used_at =
                    ii42_ort_session_cache.last_used_at;
                break;
            }
        }

        initStringInfo(&json);
        appendStringInfoString(&json, "{\"results\":[");
        for (uint32 i = 0; i < batch_count; i++)
        {
            if (i > 0)
            {
                appendStringInfoChar(&json, ',');
            }
            ii42_p2_append_compiled_atoms_json(
                &json,
                &compiled[i],
                &tokenized[i],
                document_mode ? "document" : "query"
            );
        }
        appendStringInfoString(
            &json,
            "],\"runtime\":\"onnxruntime\","
            "\"runtime_abi\":"
        );
        ii42_append_json_string(&json, runtime_abi);
        appendStringInfoString(&json, ",\"checkout_signature\":");
        ii42_append_json_string(&json, checkout_signature);
        appendStringInfoString(&json, ",\"compiler_role\":");
        ii42_append_json_string(
            &json,
            document_mode ? "document" : "query"
        );
        appendStringInfoString(&json, ",\"provider\":{\"requested\":");
        ii42_append_json_string(&json, requested_provider);
        appendStringInfoString(&json, ",\"active\":");
        ii42_append_json_string(&json, active_provider);
        appendStringInfo(
            &json,
            "},\"batch_size\":%u,\"sequence_length\":%d,"
            "\"window_count\":%u,"
            "\"latency_ms\":%.3f,\"session_cache_hit\":%s,"
            "\"session_load_ms\":%.3f}",
            batch_count,
            sequence_length,
            total_window_count,
            elapsed_ms < 0.0 ? 0.0 : elapsed_ms,
            cache_hit ? "true" : "false",
            load_ms < 0.0 ? 0.0 : load_ms
        );
    }
    PG_FINALLY();
    {
        for (uint32 i = 0; i < batch_count; i++)
        {
            ii42_p2_tokenized_windows_free(&tokenized[i]);
            if (compiled[i].atom_ids != NULL)
            {
                pfree(compiled[i].atom_ids);
            }
            if (compiled[i].atom_weights != NULL)
            {
                pfree(compiled[i].atom_weights);
            }
        }
        ii42_p2_semantic_atoms_free(semantic, batch_count);
        pfree(tokenized);
        pfree(compiled);
        ii42_ort_release_run_resources(resources);
        pfree(resources);
    }
    PG_END_TRY();
    return json.data;
}

static char *
ii42_p2_query_atoms_json(
    const char *model_path,
    const char *query_text
)
{
    char *manifest_text;
    Datum manifest;
    char *runtime_abi;
    char *encoder_relpath;
    char *encoder_path;

    if (model_path == NULL || model_path[0] == '\0')
    {
        ereport(ERROR, (errmsg("model path is required")));
    }
    if (query_text == NULL || query_text[0] == '\0')
    {
        ereport(ERROR, (errmsg("query text must not be empty")));
    }

    manifest_text = ii42_checkout_read_manifest_text(model_path, NULL);
    manifest = ii42_checkout_manifest_jsonb_from_text(manifest_text);
    ii42_checkout_validate_manifest(manifest, NULL, model_path);
    runtime_abi = ii42_checkout_jsonb_text_key(
        manifest,
        "runtime_abi",
        ""
    );
    if (strcmp(runtime_abi, "ii42_p2_unified_text_atoms_v2") != 0)
    {
        ereport(
            ERROR,
            (
                errmsg("unsupported II-42 ONNX runtime ABI"),
                errdetail(
                    "runtime_abi=%s; expected "
                    "ii42_p2_unified_text_atoms_v2",
                    runtime_abi
                )
            )
        );
    }
    encoder_relpath = ii42_checkout_manifest_artifact_relpath(
        manifest,
        "query_encoder"
    );
    encoder_path = ii42_checkout_artifact_path(
        model_path,
        "query_encoder",
        encoder_relpath
    );
    return ii42_p2_onnxruntime_query_atoms_json(
        model_path,
        query_text,
        manifest,
        encoder_path,
        "ii42_p2_unified_text_atoms_v2"
    );
}

static char *
ii42_onnxruntime_atoms_batch_json(
    const char *model_path,
    const char *const *texts,
    uint32 batch_count,
    bool document_mode
)
{
    char *manifest_text;
    Datum manifest;
    char *runtime_abi;
    char *encoder_relpath;
    char *encoder_path;
    int32 max_batch_size;

    if (model_path == NULL || model_path[0] == '\0')
    {
        ereport(ERROR, (errmsg("model path is required")));
    }
    if (texts == NULL ||
        batch_count == 0 ||
        batch_count > II42_RUNTIME_SERVICE_MAX_BATCH_SIZE)
    {
        ereport(ERROR, (errmsg("invalid ONNX text-to-atoms batch size")));
    }
    for (uint32 i = 0; i < batch_count; i++)
    {
        if (texts[i] == NULL || texts[i][0] == '\0')
        {
            ereport(
                ERROR,
                (errmsg("ONNX text-to-atoms batch must not contain empty text"))
            );
        }
    }

    manifest_text = ii42_checkout_read_manifest_text(model_path, NULL);
    manifest = ii42_checkout_manifest_jsonb_from_text(manifest_text);
    ii42_checkout_validate_manifest(manifest, NULL, model_path);
    max_batch_size = ii42_checkout_jsonb_int_path(
        manifest,
        "runtime_parameters",
        "max_batch_size",
        II42_RUNTIME_SERVICE_MAX_BATCH_SIZE,
        1,
        II42_RUNTIME_SERVICE_MAX_BATCH_SIZE
    );
    if (batch_count > (uint32) max_batch_size)
    {
        ereport(
            ERROR,
            (
                errmsg("ONNX batch exceeds the model runtime limit"),
                errdetail(
                    "batch_count=%u max_batch_size=%d",
                    batch_count,
                    max_batch_size
                )
            )
        );
    }
    runtime_abi = ii42_checkout_jsonb_text_key(
        manifest,
        "runtime_abi",
        ""
    );
    if (strcmp(runtime_abi, "ii42_p2_unified_text_atoms_v2") != 0)
    {
        ereport(
            ERROR,
            (
                errmsg("unsupported II-42 ONNX runtime ABI"),
                errdetail(
                    "runtime_abi=%s; expected "
                    "ii42_p2_unified_text_atoms_v2",
                    runtime_abi
                )
            )
        );
    }
    {
        const char *artifact_name =
            document_mode ? "document_encoder" : "query_encoder";

        encoder_relpath = ii42_checkout_manifest_artifact_relpath(
            manifest,
            artifact_name
        );
        encoder_path = ii42_checkout_artifact_path(
            model_path,
            artifact_name,
            encoder_relpath
        );
    }
    return ii42_p2_onnxruntime_atoms_batch_json(
        model_path,
        texts,
        batch_count,
        manifest,
        encoder_path,
        "ii42_p2_unified_text_atoms_v2",
        document_mode
    );
}
#endif

static bool
ii42_runtime_service_signal_backend(
    pid_t pid,
    ProcNumber proc_number
)
{
    PGPROC *proc;

    if (pid <= 0 || proc_number == INVALID_PROC_NUMBER)
    {
        return false;
    }
    proc = ProcNumberGetProc(proc_number);
    if (proc == NULL || proc->pid != pid)
    {
        return false;
    }
    SetLatch(&proc->procLatch);
    return true;
}

static bool
ii42_runtime_service_signal_worker(pid_t pid, ProcNumber proc_number)
{
    PGPROC *proc;

    if (pid <= 0 || proc_number == INVALID_PROC_NUMBER)
    {
        return false;
    }
    proc = ProcNumberGetProc(proc_number);
    if (proc == NULL || proc->pid != pid)
    {
        return false;
    }
    SetLatch(&proc->procLatch);
    return true;
}

static bool
ii42_runtime_service_preload_configured(void)
{
    const char *preload;
    char *raw_preload;
    List *libraries = NIL;
    ListCell *cell;
    bool configured = false;

    preload = GetConfigOptionByName(
        "shared_preload_libraries",
        NULL,
        true
    );
    if (preload == NULL || preload[0] == '\0')
    {
        return false;
    }

    raw_preload = pstrdup(preload);
    if (!SplitDirectoriesString(raw_preload, ',', &libraries))
    {
        list_free(libraries);
        pfree(raw_preload);
        return false;
    }

    foreach (cell, libraries)
    {
        const char *library = lfirst(cell);
        const char *basename = last_dir_separator(library);

        basename = basename == NULL ? library : basename + 1;
        if (strcmp(basename, "ii42") == 0)
        {
            configured = true;
            break;
        }
    }

    list_free(libraries);
    pfree(raw_preload);
    return configured;
}

void
ii42_runtime_service_initialize_control(ii42_runtime_service_control *control)
{
    uint32 configured_workers = (uint32) Max(ii42_runtime_worker_count, 1);

    memset(control, 0, sizeof(*control));
    control->magic = II42_RUNTIME_SERVICE_MAGIC;
    control->version = II42_RUNTIME_SERVICE_VERSION;
    control->configured_worker_count = Min(
        configured_workers,
        (uint32) II42_RUNTIME_SERVICE_MAX_WORKERS
    );
    for (uint32 i = 0; i < II42_RUNTIME_SERVICE_MAX_WORKERS; i++)
    {
        pg_atomic_init_u32(&control->workers[i].cancel_requested, 0);
        pg_atomic_init_u32(&control->workers[i].termination_reason, 0);
        control->workers[i].processing_response_slot =
            II42_RUNTIME_SERVICE_INVALID_RESPONSE_SLOT;
        control->workers[i].proc_number = INVALID_PROC_NUMBER;
        control->workers[i].processing_owner_proc_number =
            INVALID_PROC_NUMBER;
        snprintf(
            control->workers[i].provider,
            sizeof(control->workers[i].provider),
            "auto"
        );
        snprintf(
            control->workers[i].active_provider,
            sizeof(control->workers[i].active_provider),
            "cpu"
        );
    }
    snprintf(control->provider, sizeof(control->provider), "auto");
    snprintf(control->active_provider, sizeof(control->active_provider), "cpu");
}

static uint32
ii42_runtime_service_configured_workers(void)
{
    if (ii42_runtime_service == NULL)
    {
        return 0;
    }
    return Min(
        ii42_runtime_service->configured_worker_count,
        (uint32) II42_RUNTIME_SERVICE_MAX_WORKERS
    );
}

static bool
ii42_runtime_service_attach_if_possible(void)
{
    bool found;

    if (ii42_runtime_service != NULL &&
        ii42_runtime_service->magic == II42_RUNTIME_SERVICE_MAGIC &&
        ii42_runtime_service->version == II42_RUNTIME_SERVICE_VERSION)
    {
        return true;
    }
    if (!ii42_runtime_service_preload_configured())
    {
        return false;
    }

    if (ii42_runtime_service_lock == NULL)
    {
        LWLockPadded *locks =
            GetNamedLWLockTranche(II42_LWLOCK_TRANCHE_NAME);

        ii42_runtime_service_lock =
            &locks[II42_RUNTIME_SERVICE_LOCK_INDEX].lock;
    }
    LWLockAcquire(AddinShmemInitLock, LW_EXCLUSIVE);
    ii42_runtime_service = ShmemInitStruct(
        "ii42 runtime service",
        MAXALIGN(sizeof(ii42_runtime_service_control)),
        &found
    );
    if (!found)
    {
        ii42_runtime_service_initialize_control(ii42_runtime_service);
    }
    else if (
        ii42_runtime_service->magic != II42_RUNTIME_SERVICE_MAGIC ||
        ii42_runtime_service->version != II42_RUNTIME_SERVICE_VERSION
    )
    {
        uint32 found_magic = ii42_runtime_service->magic;
        uint32 found_version = ii42_runtime_service->version;

        LWLockRelease(AddinShmemInitLock);
        ereport(
            ERROR,
            (
                errcode(ERRCODE_OBJECT_NOT_IN_PREREQUISITE_STATE),
                errmsg("ii42 shared runtime ABI does not match this binary"),
                errdetail(
                    "found magic=%08x version=%u, expected magic=%08x "
                    "version=%u",
                    found_magic,
                    found_version,
                    II42_RUNTIME_SERVICE_MAGIC,
                    II42_RUNTIME_SERVICE_VERSION
                ),
                errhint(
                    "Restart the PostgreSQL postmaster after installing or "
                    "upgrading ii42."
                )
            )
        );
    }
    LWLockRelease(AddinShmemInitLock);

    return ii42_runtime_service->magic == II42_RUNTIME_SERVICE_MAGIC &&
        ii42_runtime_service->version == II42_RUNTIME_SERVICE_VERSION;
}

static bool
ii42_runtime_service_available(void)
{
    (void) ii42_runtime_service_attach_if_possible();
    return ii42_runtime_service != NULL &&
        ii42_runtime_service->magic == II42_RUNTIME_SERVICE_MAGIC &&
        ii42_runtime_service->version == II42_RUNTIME_SERVICE_VERSION;
}

void
ii42_unified_require_shared_runtime(void)
{
    if (!ii42_runtime_service_available())
    {
        ereport(
            ERROR,
            (
                errmsg("ii42 SAE runtime service is not available"),
                errdetail(
                    "SAE indexes require shared_preload_libraries='ii42' "
                    "so the runtime worker pool owns model sessions."
                ),
                errhint(
                    "Add ii42 to shared_preload_libraries and restart "
                    "PostgreSQL."
                )
            )
        );
    }
    if (!ii42_unified_delta_shared_available())
    {
        ereport(
            ERROR,
            (
                errmsg("ii42 SAE shared arena is not available"),
                errdetail(
                    "SAE indexes require a positive "
                    "ii42.shared_generation_cache_size so mutable unified "
                    "posting caches are never duplicated by query backends."
                ),
                errhint(
                    "Set ii42.shared_generation_cache_size to cover hot "
                    "unified delta caches and restart PostgreSQL."
                )
            )
        );
    }
}

static void ii42_runtime_service_clear_response_locked(uint32 response_slot);

static pid_t
ii42_runtime_service_mark_worker_unavailable_locked(
    uint32 worker_id,
    pid_t expected_pid,
    ProcNumber expected_proc_number,
    const char *message,
    ProcNumber *owner_proc_number_out
)
{
    ii42_runtime_service_worker *worker;
    pid_t owner_pid = 0;

    if (owner_proc_number_out != NULL)
    {
        *owner_proc_number_out = INVALID_PROC_NUMBER;
    }
    if (worker_id >= ii42_runtime_service_configured_workers())
    {
        return 0;
    }
    worker = &ii42_runtime_service->workers[worker_id];
    if ((expected_pid > 0 && worker->pid != expected_pid) ||
        (expected_proc_number != INVALID_PROC_NUMBER &&
         worker->proc_number != expected_proc_number))
    {
        return 0;
    }

    if (worker->processing && worker->processing_request_id != 0)
    {
        uint32 response_slot = worker->processing_response_slot;

        ii42_runtime_record_worker_termination_locked(worker);
        owner_pid = worker->processing_owner_pid;
        if (owner_proc_number_out != NULL)
        {
            *owner_proc_number_out =
                worker->processing_owner_proc_number;
        }
        if (response_slot < II42_RUNTIME_SERVICE_RESPONSE_CAPACITY)
        {
            ii42_runtime_service_response *response =
                &ii42_runtime_service->responses[response_slot];

            if (response->occupied &&
                response->request_id == worker->processing_request_id)
            {
                response->writing = false;
                response->error = true;
                response->result_len = 0;
                response->result_json[0] = '\0';
                strlcpy(
                    response->error_message,
                    message,
                    sizeof(response->error_message)
                );
                if (response->owner_pid > 0 &&
                    response->owner_proc_number != INVALID_PROC_NUMBER)
                {
                    response->ready = true;
                    ii42_runtime_service->last_completed_request_id =
                        response->request_id;
                    ii42_runtime_service->last_response_at =
                        GetCurrentTimestamp();
                }
                else
                {
                    ii42_runtime_service_clear_response_locked(response_slot);
                    owner_pid = 0;
                    if (owner_proc_number_out != NULL)
                    {
                        *owner_proc_number_out = INVALID_PROC_NUMBER;
                    }
                    ii42_runtime_service->orphan_responses++;
                }
            }
        }
        worker->failures++;
        ii42_runtime_service->failures++;
    }

    worker->ready = false;
    worker->processing = false;
    worker->processing_document = false;
    pg_atomic_write_u32(&worker->cancel_requested, 0);
    pg_atomic_write_u32(
        &worker->termination_reason,
        II42_RUNTIME_TERMINATION_NONE
    );
    worker->terminate_requested = false;
    worker->pid = 0;
    worker->proc_number = INVALID_PROC_NUMBER;
    worker->processing_request_id = 0;
    worker->processing_owner_pid = 0;
    worker->processing_owner_proc_number = INVALID_PROC_NUMBER;
    worker->processing_response_slot =
        II42_RUNTIME_SERVICE_INVALID_RESPONSE_SLOT;
    worker->processing_batch_count = 0;
    worker->processing_started_at = 0;
    worker->last_progress_at = 0;
    worker->affinity_model_path[0] = '\0';
    worker->active_provider[0] = '\0';
    return owner_pid;
}

static uint32
ii42_runtime_service_ready_worker_count(void)
{
    pid_t worker_pids[II42_RUNTIME_SERVICE_MAX_WORKERS] = {0};
    ProcNumber worker_proc_numbers[II42_RUNTIME_SERVICE_MAX_WORKERS];
    pid_t interrupted_owners[II42_RUNTIME_SERVICE_MAX_WORKERS] = {0};
    ProcNumber interrupted_owner_proc_numbers[
        II42_RUNTIME_SERVICE_MAX_WORKERS
    ];
    uint32 configured_workers;
    uint32 ready_workers = 0;

    for (uint32 i = 0; i < II42_RUNTIME_SERVICE_MAX_WORKERS; i++)
    {
        worker_proc_numbers[i] = INVALID_PROC_NUMBER;
        interrupted_owner_proc_numbers[i] = INVALID_PROC_NUMBER;
    }
    if (!ii42_runtime_service_available())
    {
        return 0;
    }

    LWLockAcquire(ii42_runtime_service_lock, LW_SHARED);
    configured_workers = ii42_runtime_service_configured_workers();
    for (uint32 i = 0; i < configured_workers; i++)
    {
        if (ii42_runtime_service->workers[i].ready)
        {
            worker_pids[i] = ii42_runtime_service->workers[i].pid;
            worker_proc_numbers[i] =
                ii42_runtime_service->workers[i].proc_number;
        }
    }
    LWLockRelease(ii42_runtime_service_lock);

    for (uint32 i = 0; i < configured_workers; i++)
    {
        PGPROC *proc = worker_proc_numbers[i] == INVALID_PROC_NUMBER
            ? NULL
            : ProcNumberGetProc(worker_proc_numbers[i]);

        if (worker_pids[i] > 0 &&
            (proc == NULL || proc->pid != worker_pids[i]))
        {
            LWLockAcquire(ii42_runtime_service_lock, LW_EXCLUSIVE);
            interrupted_owners[i] =
                ii42_runtime_service_mark_worker_unavailable_locked(
                    i,
                    worker_pids[i],
                    worker_proc_numbers[i],
                    "ii42 SAE runtime worker exited while processing request",
                    &interrupted_owner_proc_numbers[i]
                );
            LWLockRelease(ii42_runtime_service_lock);
        }
    }

    LWLockAcquire(ii42_runtime_service_lock, LW_SHARED);
    for (uint32 i = 0; i < configured_workers; i++)
    {
        if (ii42_runtime_service->workers[i].ready &&
            ii42_runtime_service->workers[i].pid > 0)
        {
            ready_workers++;
        }
    }
    LWLockRelease(ii42_runtime_service_lock);

    for (uint32 i = 0; i < configured_workers; i++)
    {
        (void) ii42_runtime_service_signal_backend(
            interrupted_owners[i],
            interrupted_owner_proc_numbers[i]
        );
    }
    return ready_workers;
}

static bool
ii42_runtime_service_worker_is_ready(void)
{
    return ii42_runtime_service_ready_worker_count() > 0;
}

static void
ii42_runtime_service_signal_workers(void)
{
    pid_t worker_pids[II42_RUNTIME_SERVICE_MAX_WORKERS] = {0};
    ProcNumber worker_proc_numbers[II42_RUNTIME_SERVICE_MAX_WORKERS];
    uint32 configured_workers;

    for (uint32 i = 0; i < II42_RUNTIME_SERVICE_MAX_WORKERS; i++)
    {
        worker_proc_numbers[i] = INVALID_PROC_NUMBER;
    }
    if (!ii42_runtime_service_available())
    {
        return;
    }

    LWLockAcquire(ii42_runtime_service_lock, LW_SHARED);
    configured_workers = ii42_runtime_service_configured_workers();
    for (uint32 i = 0; i < configured_workers; i++)
    {
        if (ii42_runtime_service->workers[i].ready)
        {
            worker_pids[i] = ii42_runtime_service->workers[i].pid;
            worker_proc_numbers[i] =
                ii42_runtime_service->workers[i].proc_number;
        }
    }
    LWLockRelease(ii42_runtime_service_lock);

    for (uint32 i = 0; i < configured_workers; i++)
    {
        (void) ii42_runtime_service_signal_worker(
            worker_pids[i],
            worker_proc_numbers[i]
        );
    }
}

static void
ii42_runtime_service_clear_response_locked(uint32 response_slot)
{
    ii42_runtime_service_response *response;

    if (response_slot >= II42_RUNTIME_SERVICE_RESPONSE_CAPACITY)
    {
        return;
    }
    response = &ii42_runtime_service->responses[response_slot];
    response->occupied = false;
    response->ready = false;
    response->writing = false;
    response->error = false;
    response->request_id = 0;
    response->owner_pid = 0;
    response->owner_proc_number = INVALID_PROC_NUMBER;
    response->request_kind = 0;
    response->result_len = 0;
    response->result_json[0] = '\0';
    response->error_message[0] = '\0';
}

static uint32
ii42_runtime_service_find_response_slot_locked(void)
{
    for (uint32 i = 0; i < II42_RUNTIME_SERVICE_RESPONSE_CAPACITY; i++)
    {
        if (!ii42_runtime_service->responses[i].occupied)
        {
            return i;
        }
    }
    return II42_RUNTIME_SERVICE_INVALID_RESPONSE_SLOT;
}

static void
ii42_runtime_service_cancel_request(uint64 request_id)
{
    bool canceled = false;
    pid_t worker_pids[II42_RUNTIME_SERVICE_MAX_WORKERS] = {0};
    ProcNumber worker_proc_numbers[II42_RUNTIME_SERVICE_MAX_WORKERS];
    uint32 configured_workers;

    for (uint32 i = 0; i < II42_RUNTIME_SERVICE_MAX_WORKERS; i++)
    {
        worker_proc_numbers[i] = INVALID_PROC_NUMBER;
    }
    if (request_id == 0 || !ii42_runtime_service_available())
    {
        return;
    }

    LWLockAcquire(ii42_runtime_service_lock, LW_EXCLUSIVE);
    for (uint32 i = 0; i < II42_RUNTIME_SERVICE_QUEUE_CAPACITY; i++)
    {
        ii42_runtime_service_request *request =
            &ii42_runtime_service->queue[i];

        if (request->occupied && request->request_id == request_id)
        {
            request->canceled = true;
            if (request->response_slot <
                    II42_RUNTIME_SERVICE_RESPONSE_CAPACITY &&
                ii42_runtime_service->responses[
                    request->response_slot].request_id == request_id)
            {
                ii42_runtime_service_clear_response_locked(
                    request->response_slot
                );
            }
            canceled = true;
            break;
        }
    }
    configured_workers = ii42_runtime_service_configured_workers();
    for (uint32 i = 0; i < configured_workers; i++)
    {
        ii42_runtime_service_worker *worker =
            &ii42_runtime_service->workers[i];

        if (!worker->processing ||
            worker->processing_request_id != request_id)
        {
            continue;
        }

        /*
         * A dedicated monitor thread polls this flag while the worker runs
         * ONNX Runtime and requests cooperative termination.
         */
        pg_atomic_write_u32(&worker->cancel_requested, 1);
        worker->processing_owner_pid = 0;
        worker->processing_owner_proc_number = INVALID_PROC_NUMBER;
        if (worker->processing_response_slot <
            II42_RUNTIME_SERVICE_RESPONSE_CAPACITY)
        {
            ii42_runtime_service->responses[
                worker->processing_response_slot].owner_pid = 0;
            ii42_runtime_service->responses[
                worker->processing_response_slot].owner_proc_number =
                INVALID_PROC_NUMBER;
        }
        worker_pids[i] = worker->pid;
        worker_proc_numbers[i] = worker->proc_number;
        canceled = true;
    }
    for (uint32 i = 0; i < II42_RUNTIME_SERVICE_RESPONSE_CAPACITY; i++)
    {
        ii42_runtime_service_response *response =
            &ii42_runtime_service->responses[i];

        if (!response->occupied || response->request_id != request_id)
        {
            continue;
        }
        response->owner_pid = 0;
        response->owner_proc_number = INVALID_PROC_NUMBER;
        if (response->ready)
        {
            ii42_runtime_service_clear_response_locked(i);
        }
        canceled = true;
        break;
    }
    if (canceled)
    {
        ii42_runtime_service->canceled_requests++;
    }
    LWLockRelease(ii42_runtime_service_lock);
    for (uint32 i = 0; i < configured_workers; i++)
    {
        (void) ii42_runtime_service_signal_worker(
            worker_pids[i],
            worker_proc_numbers[i]
        );
    }
    if (canceled)
    {
        ii42_runtime_service_signal_workers();
    }
}

static void
ii42_runtime_service_drop_orphan_responses(void)
{
    if (!ii42_runtime_service_available())
    {
        return;
    }

    for (uint32 slot = 0;
         slot < II42_RUNTIME_SERVICE_RESPONSE_CAPACITY;
         slot++)
    {
        bool occupied;
        pid_t owner_pid;
        ProcNumber owner_proc_number;
        uint64 request_id;
        PGPROC *owner_proc;

        LWLockAcquire(ii42_runtime_service_lock, LW_SHARED);
        occupied = ii42_runtime_service->responses[slot].occupied;
        owner_pid = ii42_runtime_service->responses[slot].owner_pid;
        owner_proc_number =
            ii42_runtime_service->responses[slot].owner_proc_number;
        request_id = ii42_runtime_service->responses[slot].request_id;
        LWLockRelease(ii42_runtime_service_lock);

        owner_proc = owner_proc_number == INVALID_PROC_NUMBER
            ? NULL
            : ProcNumberGetProc(owner_proc_number);
        if (!occupied || owner_pid <= 0 ||
            (owner_proc != NULL && owner_proc->pid == owner_pid))
        {
            continue;
        }

        LWLockAcquire(ii42_runtime_service_lock, LW_EXCLUSIVE);
        if (ii42_runtime_service->responses[slot].occupied &&
            ii42_runtime_service->responses[slot].owner_pid == owner_pid &&
            ii42_runtime_service->responses[
                slot].owner_proc_number == owner_proc_number &&
            ii42_runtime_service->responses[slot].request_id == request_id)
        {
            bool processing = false;

            for (uint32 i = 0;
                 i < ii42_runtime_service_configured_workers();
                 i++)
            {
                ii42_runtime_service_worker *worker =
                    &ii42_runtime_service->workers[i];

                if (worker->processing &&
                    worker->processing_request_id == request_id)
                {
                    worker->processing_owner_pid = 0;
                    worker->processing_owner_proc_number =
                        INVALID_PROC_NUMBER;
                    processing = true;
                    break;
                }
            }
            if (processing ||
                ii42_runtime_service->responses[slot].writing)
            {
                ii42_runtime_service->responses[slot].owner_pid = 0;
                ii42_runtime_service->responses[
                    slot].owner_proc_number = INVALID_PROC_NUMBER;
            }
            else
            {
                for (uint32 i = 0;
                     i < II42_RUNTIME_SERVICE_QUEUE_CAPACITY;
                     i++)
                {
                    ii42_runtime_service_request *request =
                        &ii42_runtime_service->queue[i];

                    if (request->occupied &&
                        request->request_id == request_id)
                    {
                        request->canceled = true;
                        break;
                    }
                }
                ii42_runtime_service_clear_response_locked(slot);
                ii42_runtime_service->orphan_responses++;
            }
        }
        LWLockRelease(ii42_runtime_service_lock);
    }
}

static void
ii42_runtime_service_drop_canceled_requests_locked(void)
{
    for (uint32 slot = 0;
         slot < II42_RUNTIME_SERVICE_QUEUE_CAPACITY;
         slot++)
    {
        ii42_runtime_service_request *request =
            &ii42_runtime_service->queue[slot];
        uint32 response_slot =
            request->response_slot;
        uint64 request_id = request->request_id;

        if (!request->occupied || !request->canceled)
        {
            continue;
        }
        if (response_slot < II42_RUNTIME_SERVICE_RESPONSE_CAPACITY &&
            ii42_runtime_service->responses[
                response_slot].request_id == request_id)
        {
            ii42_runtime_service_clear_response_locked(response_slot);
        }
        memset(
            &ii42_runtime_service->queue[slot],
            0,
            sizeof(ii42_runtime_service->queue[slot])
        );
        if (ii42_runtime_service->queue_count > 0)
        {
            ii42_runtime_service->queue_count--;
        }
    }
    ii42_runtime_service->request_pending =
        ii42_runtime_service->queue_count > 0;
}

static uint32
ii42_runtime_service_find_request_slot_locked(void)
{
    for (uint32 i = 0; i < II42_RUNTIME_SERVICE_QUEUE_CAPACITY; i++)
    {
        if (!ii42_runtime_service->queue[i].occupied)
        {
            return i;
        }
    }
    return II42_RUNTIME_SERVICE_QUEUE_CAPACITY;
}

static uint32
ii42_runtime_service_pending_document_requests_locked(void)
{
    uint32 pending = 0;

    for (uint32 i = 0; i < II42_RUNTIME_SERVICE_QUEUE_CAPACITY; i++)
    {
        const ii42_runtime_service_request *request =
            &ii42_runtime_service->queue[i];

        if (
            request->occupied &&
            !request->canceled &&
            request->request_kind == II42_RUNTIME_REQUEST_DOCUMENT
        )
        {
            pending++;
        }
    }
    return pending;
}

static uint32
ii42_runtime_service_document_response_slots_locked(void)
{
    uint32 occupied = 0;

    for (uint32 i = 0;
         i < II42_RUNTIME_SERVICE_RESPONSE_CAPACITY;
         i++)
    {
        const ii42_runtime_service_response *response =
            &ii42_runtime_service->responses[i];

        if (response->occupied &&
            response->request_kind == II42_RUNTIME_REQUEST_DOCUMENT)
        {
            occupied++;
        }
    }
    return occupied;
}

static uint32
ii42_runtime_service_active_document_workers_locked(void)
{
    uint32 active = 0;

    for (uint32 i = 0;
         i < ii42_runtime_service_configured_workers();
         i++)
    {
        const ii42_runtime_service_worker *worker =
            &ii42_runtime_service->workers[i];

        if (worker->ready &&
            worker->processing &&
            worker->processing_document)
        {
            active++;
        }
    }
    return active;
}

static uint32
ii42_runtime_service_max_document_workers_locked(void)
{
    uint32 ready_workers = 0;

    for (uint32 i = 0;
         i < ii42_runtime_service_configured_workers();
         i++)
    {
        if (ii42_runtime_service->workers[i].ready)
        {
            ready_workers++;
        }
    }
    return ready_workers > 1 ? ready_workers - 1 : ready_workers;
}

static bool
ii42_runtime_service_other_idle_worker_has_affinity_locked(
    uint32 worker_id,
    const char *model_path,
    uint32 request_kind
)
{
    uint32 configured_workers =
        ii42_runtime_service_configured_workers();

    for (uint32 i = 0; i < configured_workers; i++)
    {
        const ii42_runtime_service_worker *worker =
            &ii42_runtime_service->workers[i];

        if (i == worker_id ||
            !worker->ready ||
            worker->processing ||
            worker->affinity_model_path[0] == '\0')
        {
            continue;
        }
        if (worker->affinity_request_kind == request_kind &&
            strcmp(worker->affinity_model_path, model_path) == 0)
        {
            return true;
        }
    }
    return false;
}

static bool
ii42_runtime_service_model_has_additional_request_locked(
    uint64 request_id,
    const char *model_path,
    uint32 request_kind,
    bool document_capacity
)
{
    for (uint32 i = 0; i < II42_RUNTIME_SERVICE_QUEUE_CAPACITY; i++)
    {
        const ii42_runtime_service_request *request =
            &ii42_runtime_service->queue[i];

        if (!request->occupied ||
            request->canceled ||
            request->request_id == request_id ||
            request->request_kind != request_kind ||
            strcmp(request->model_path, model_path) != 0)
        {
            continue;
        }
        if (request->request_kind == II42_RUNTIME_REQUEST_DOCUMENT &&
            !document_capacity)
        {
            continue;
        }
        return true;
    }
    return false;
}

static uint32
ii42_runtime_service_select_request_locked(uint32 worker_id)
{
    const ii42_runtime_service_worker *worker =
        &ii42_runtime_service->workers[worker_id];
    uint32 oldest_slot = II42_RUNTIME_SERVICE_QUEUE_CAPACITY;
    uint32 affinity_slot = II42_RUNTIME_SERVICE_QUEUE_CAPACITY;
    uint64 oldest_id = UINT64_MAX;
    uint64 affinity_id = UINT64_MAX;
    uint32 max_document_workers;
    bool document_capacity;

    max_document_workers =
        ii42_runtime_service_max_document_workers_locked();
    document_capacity =
        ii42_runtime_service_active_document_workers_locked() <
            max_document_workers;

    for (uint32 i = 0; i < II42_RUNTIME_SERVICE_QUEUE_CAPACITY; i++)
    {
        const ii42_runtime_service_request *request =
            &ii42_runtime_service->queue[i];

        if (!request->occupied || request->canceled)
        {
            continue;
        }
        if (request->request_kind == II42_RUNTIME_REQUEST_DOCUMENT &&
            !document_capacity)
        {
            continue;
        }
        if (
            (worker->affinity_model_path[0] == '\0' ||
             worker->affinity_request_kind != request->request_kind ||
             strcmp(worker->affinity_model_path, request->model_path) != 0) &&
            ii42_runtime_service_other_idle_worker_has_affinity_locked(
                worker_id,
                request->model_path,
                request->request_kind
            ) &&
            !ii42_runtime_service_model_has_additional_request_locked(
                request->request_id,
                request->model_path,
                request->request_kind,
                document_capacity
            )
        )
        {
            continue;
        }
        if (request->request_id < oldest_id)
        {
            oldest_id = request->request_id;
            oldest_slot = i;
        }
        if (worker->affinity_model_path[0] != '\0' &&
            worker->affinity_request_kind == request->request_kind &&
            strcmp(worker->affinity_model_path, request->model_path) == 0 &&
            request->request_id < affinity_id)
        {
            affinity_id = request->request_id;
            affinity_slot = i;
        }
    }

    if (affinity_slot < II42_RUNTIME_SERVICE_QUEUE_CAPACITY &&
        affinity_id >= oldest_id &&
        affinity_id - oldest_id <=
            II42_RUNTIME_SERVICE_AFFINITY_BYPASS_LIMIT)
    {
        ii42_runtime_service->affinity_dispatches++;
        if (affinity_slot != oldest_slot)
        {
            ii42_runtime_service->affinity_bypasses++;
        }
        return affinity_slot;
    }
    return oldest_slot;
}

static void
ii42_runtime_service_copy_status(StringInfoData *json)
{
    bool available;
    bool worker_started = false;
    bool worker_ready = false;
    bool request_pending = false;
    bool request_processing = false;
    bool response_ready = false;
    pid_t worker_pid = 0;
    pid_t processing_owner_pid = 0;
    uint32 configured_workers = 0;
    uint32 ready_workers = 0;
    uint32 busy_workers = 0;
    uint32 document_workers_busy = 0;
    uint32 document_worker_limit = 0;
    uint64 request_id = 0;
    uint64 processing_request_id = 0;
    uint64 completed_request_id = 0;
    uint64 requests = 0;
    uint64 successes = 0;
    uint64 failures = 0;
    uint64 busy_rejections = 0;
    uint64 canceled_requests = 0;
    uint64 orphan_responses = 0;
    uint64 worker_recoveries = 0;
    uint64 queue_waits = 0;
    uint64 queue_total_wait_ms = 0;
    uint64 queue_max_wait_ms = 0;
    uint64 runtime_runs = 0;
    uint64 runtime_total_us = 0;
    uint64 runtime_max_us = 0;
    uint64 encoded_texts = 0;
    uint64 batch_successes = 0;
    uint64 runtime_terminations = 0;
    uint64 runtime_liveness_timeouts = 0;
    uint64 affinity_dispatches = 0;
    uint64 affinity_bypasses = 0;
    uint64 query_dispatches = 0;
    uint64 document_dispatches = 0;
    uint64 session_cache_hits = 0;
    uint64 session_cache_misses = 0;
    uint64 session_cache_loads = 0;
    uint64 session_cache_evictions = 0;
    uint32 queue_depth = 0;
    uint32 queue_capacity = II42_RUNTIME_SERVICE_QUEUE_CAPACITY;
    uint32 queue_max_depth = 0;
    uint32 response_slots_in_use = 0;
    uint32 response_slots_ready = 0;
    uint32 response_slots_writing = 0;
    uint32 document_response_slots_in_use = 0;
    uint32 processing_response_slot =
        II42_RUNTIME_SERVICE_INVALID_RESPONSE_SLOT;
    uint32 processing_batch_count = 0;
    uint32 termination_reasons[II42_RUNTIME_SERVICE_MAX_WORKERS] = {0};
    uint32 last_batch_size = 0;
    uint32 max_observed_batch_size = 0;
    TimestampTz worker_started_at = 0;
    TimestampTz last_request_at = 0;
    TimestampTz last_response_at = 0;
    char provider[II42_RUNTIME_SERVICE_PROVIDER_MAX_BYTES];
    char active_provider[II42_RUNTIME_SERVICE_PROVIDER_MAX_BYTES];
    ii42_runtime_service_worker
        workers[II42_RUNTIME_SERVICE_MAX_WORKERS] = {0};

    provider[0] = '\0';
    active_provider[0] = '\0';
    available = ii42_runtime_service_available();
    if (available)
    {
        (void) ii42_runtime_service_ready_worker_count();
    }
    if (available)
    {
        LWLockAcquire(ii42_runtime_service_lock, LW_SHARED);
        request_pending = ii42_runtime_service->request_pending;
        configured_workers = ii42_runtime_service_configured_workers();
        memcpy(
            workers,
            ii42_runtime_service->workers,
            sizeof(workers)
        );
        for (uint32 i = 0; i < configured_workers; i++)
        {
            const ii42_runtime_service_worker *worker = &workers[i];

            termination_reasons[i] = pg_atomic_read_u32(
                &ii42_runtime_service->workers[i].termination_reason
            );
            worker_started = worker_started || worker->started;
            if (worker->ready)
            {
                ready_workers++;
                worker_ready = true;
                if (worker_pid == 0)
                {
                    worker_pid = worker->pid;
                }
            }
            if (worker->processing)
            {
                busy_workers++;
                request_processing = true;
                if (worker->processing_document)
                {
                    document_workers_busy++;
                }
                if (processing_request_id == 0)
                {
                    processing_owner_pid =
                        worker->processing_owner_pid;
                    processing_request_id =
                        worker->processing_request_id;
                    processing_response_slot =
                        worker->processing_response_slot;
                    processing_batch_count =
                        worker->processing_batch_count;
                }
            }
            if (worker->started_at > 0 &&
                (worker_started_at == 0 ||
                 worker->started_at < worker_started_at))
            {
                worker_started_at = worker->started_at;
            }
            session_cache_hits += worker->session_cache_hits;
            session_cache_misses += worker->session_cache_misses;
            session_cache_loads += worker->session_cache_loads;
            session_cache_evictions += worker->session_cache_evictions;
        }
        request_id = ii42_runtime_service->request_id;
        completed_request_id =
            ii42_runtime_service->last_completed_request_id;
        requests = ii42_runtime_service->requests;
        successes = ii42_runtime_service->successes;
        failures = ii42_runtime_service->failures;
        busy_rejections = ii42_runtime_service->busy_rejections;
        canceled_requests = ii42_runtime_service->canceled_requests;
        orphan_responses = ii42_runtime_service->orphan_responses;
        worker_recoveries = ii42_runtime_service->worker_recoveries;
        queue_waits = ii42_runtime_service->queue_waits;
        queue_total_wait_ms = ii42_runtime_service->queue_total_wait_ms;
        queue_max_wait_ms = ii42_runtime_service->queue_max_wait_ms;
        runtime_runs = ii42_runtime_service->runtime_runs;
        runtime_total_us = ii42_runtime_service->runtime_total_us;
        runtime_max_us = ii42_runtime_service->runtime_max_us;
        encoded_texts = ii42_runtime_service->encoded_texts;
        batch_successes = ii42_runtime_service->batch_successes;
        runtime_terminations =
            ii42_runtime_service->runtime_terminations;
        runtime_liveness_timeouts =
            ii42_runtime_service->runtime_liveness_timeouts;
        affinity_dispatches = ii42_runtime_service->affinity_dispatches;
        affinity_bypasses = ii42_runtime_service->affinity_bypasses;
        query_dispatches = ii42_runtime_service->query_dispatches;
        document_dispatches = ii42_runtime_service->document_dispatches;
        queue_depth = ii42_runtime_service->queue_count;
        queue_max_depth = ii42_runtime_service->queue_max_depth;
        for (uint32 i = 0;
             i < II42_RUNTIME_SERVICE_RESPONSE_CAPACITY;
             i++)
        {
            if (ii42_runtime_service->responses[i].occupied)
            {
                response_slots_in_use++;
                if (ii42_runtime_service->responses[i].request_kind ==
                    II42_RUNTIME_REQUEST_DOCUMENT)
                {
                    document_response_slots_in_use++;
                }
            }
            if (ii42_runtime_service->responses[i].ready)
            {
                response_slots_ready++;
            }
            if (ii42_runtime_service->responses[i].writing)
            {
                response_slots_writing++;
            }
        }
        response_ready = response_slots_ready > 0;
        document_worker_limit = ready_workers > 1
            ? ready_workers - 1
            : ready_workers;
        last_batch_size = ii42_runtime_service->last_batch_size;
        max_observed_batch_size =
            ii42_runtime_service->max_observed_batch_size;
        last_request_at = ii42_runtime_service->last_request_at;
        last_response_at = ii42_runtime_service->last_response_at;
        strlcpy(provider, ii42_runtime_service->provider, sizeof(provider));
        strlcpy(
            active_provider,
            ii42_runtime_service->active_provider,
            sizeof(active_provider)
        );
        LWLockRelease(ii42_runtime_service_lock);
    }

    initStringInfo(json);
    appendStringInfoString(
        json,
        "{\"api_version\":\"ii42_index_v1\","
        "\"operation\":\"runtime_service_status\","
    );
    appendStringInfo(json, "\"shared_memory_available\":%s,",
        available ? "true" : "false");
    appendStringInfo(json, "\"worker_started\":%s,",
        worker_started ? "true" : "false");
    appendStringInfo(json, "\"worker_ready\":%s,",
        worker_ready ? "true" : "false");
    appendStringInfo(json, "\"request_pending\":%s,",
        request_pending ? "true" : "false");
    appendStringInfo(json, "\"request_processing\":%s,",
        request_processing ? "true" : "false");
    appendStringInfo(json, "\"response_ready\":%s,",
        response_ready ? "true" : "false");
    appendStringInfo(json, "\"worker_pid\":%d,", (int) worker_pid);
    appendStringInfo(
        json,
        "\"worker_count_configured\":%u,",
        configured_workers
    );
    appendStringInfo(json, "\"worker_count_ready\":%u,", ready_workers);
    appendStringInfo(json, "\"worker_count_busy\":%u,", busy_workers);
    appendStringInfo(
        json,
        "\"document_workers_busy\":%u,",
        document_workers_busy
    );
    appendStringInfo(
        json,
        "\"document_worker_limit\":%u,",
        document_worker_limit
    );
    appendStringInfo(
        json,
        "\"reserved_query_worker_slots\":%u,",
        ready_workers > 1 ? 1u : 0u
    );
    appendStringInfo(
        json,
        "\"query_execution_lane_reserved\":%s,",
        ready_workers > 1 ? "true" : "false"
    );
    appendStringInfo(
        json,
        "\"processing_owner_pid\":%d,",
        (int) processing_owner_pid
    );
    appendStringInfo(json, "\"request_id\":%llu,",
        (unsigned long long) request_id);
    appendStringInfo(
        json,
        "\"processing_request_id\":%llu,",
        (unsigned long long) processing_request_id
    );
    appendStringInfo(json, "\"completed_request_id\":%llu,",
        (unsigned long long) completed_request_id);
    appendStringInfo(json, "\"requests\":%llu,",
        (unsigned long long) requests);
    appendStringInfo(json, "\"successes\":%llu,",
        (unsigned long long) successes);
    appendStringInfo(json, "\"failures\":%llu,",
        (unsigned long long) failures);
    appendStringInfo(json, "\"busy_rejections\":%llu,",
        (unsigned long long) busy_rejections);
    appendStringInfo(json, "\"canceled_requests\":%llu,",
        (unsigned long long) canceled_requests);
    appendStringInfo(json, "\"orphan_responses\":%llu,",
        (unsigned long long) orphan_responses);
    appendStringInfo(json, "\"worker_recoveries\":%llu,",
        (unsigned long long) worker_recoveries);
    appendStringInfo(json, "\"queue_waits\":%llu,",
        (unsigned long long) queue_waits);
    appendStringInfo(json, "\"queue_total_wait_ms\":%llu,",
        (unsigned long long) queue_total_wait_ms);
    appendStringInfo(json, "\"queue_max_wait_ms\":%llu,",
        (unsigned long long) queue_max_wait_ms);
    appendStringInfo(json, "\"runtime_runs\":%llu,",
        (unsigned long long) runtime_runs);
    appendStringInfo(json, "\"runtime_total_us\":%llu,",
        (unsigned long long) runtime_total_us);
    appendStringInfo(json, "\"runtime_max_us\":%llu,",
        (unsigned long long) runtime_max_us);
    appendStringInfo(json, "\"encoded_texts\":%llu,",
        (unsigned long long) encoded_texts);
    appendStringInfo(json, "\"batch_successes\":%llu,",
        (unsigned long long) batch_successes);
    appendStringInfo(json, "\"runtime_terminations\":%llu,",
        (unsigned long long) runtime_terminations);
    appendStringInfo(json, "\"runtime_liveness_timeouts\":%llu,",
        (unsigned long long) runtime_liveness_timeouts);
    appendStringInfo(json, "\"affinity_dispatches\":%llu,",
        (unsigned long long) affinity_dispatches);
    appendStringInfo(json, "\"affinity_bypasses\":%llu,",
        (unsigned long long) affinity_bypasses);
    appendStringInfo(json, "\"query_dispatches\":%llu,",
        (unsigned long long) query_dispatches);
    appendStringInfo(json, "\"document_dispatches\":%llu,",
        (unsigned long long) document_dispatches);
    appendStringInfo(json, "\"session_cache_hits\":%llu,",
        (unsigned long long) session_cache_hits);
    appendStringInfo(json, "\"session_cache_misses\":%llu,",
        (unsigned long long) session_cache_misses);
    appendStringInfo(json, "\"session_cache_loads\":%llu,",
        (unsigned long long) session_cache_loads);
    appendStringInfo(json, "\"session_cache_evictions\":%llu,",
        (unsigned long long) session_cache_evictions);
    appendStringInfo(json, "\"queue_depth\":%u,", queue_depth);
    appendStringInfo(json, "\"queue_capacity\":%u,", queue_capacity);
    appendStringInfo(
        json,
        "\"response_capacity\":%u,",
        II42_RUNTIME_SERVICE_RESPONSE_CAPACITY
    );
    appendStringInfo(
        json,
        "\"response_slots_in_use\":%u,",
        response_slots_in_use
    );
    appendStringInfo(
        json,
        "\"response_slots_ready\":%u,",
        response_slots_ready
    );
    appendStringInfo(
        json,
        "\"response_slots_writing\":%u,",
        response_slots_writing
    );
    appendStringInfo(
        json,
        "\"document_response_slots_in_use\":%u,",
        document_response_slots_in_use
    );
    appendStringInfo(
        json,
        "\"document_queue_limit\":%u,",
        II42_RUNTIME_SERVICE_MAX_PENDING_DOCUMENT_REQUESTS
    );
    appendStringInfo(
        json,
        "\"reserved_query_response_slots\":%u,",
        II42_RUNTIME_SERVICE_RESERVED_QUERY_RESPONSES
    );
    appendStringInfo(
        json,
        "\"document_response_limit\":%u,",
        II42_RUNTIME_SERVICE_RESPONSE_CAPACITY -
            II42_RUNTIME_SERVICE_RESERVED_QUERY_RESPONSES
    );
    appendStringInfo(json, "\"queue_max_depth\":%u,", queue_max_depth);
    appendStringInfo(
        json,
        "\"processing_batch_count\":%u,",
        processing_batch_count
    );
    appendStringInfo(
        json,
        "\"processing_response_slot\":%u,",
        processing_response_slot
    );
    appendStringInfo(json, "\"last_batch_size\":%u,", last_batch_size);
    appendStringInfo(
        json,
        "\"max_observed_batch_size\":%u,",
        max_observed_batch_size
    );
    appendStringInfo(
        json,
        "\"max_supported_batch_size\":%u,",
        II42_RUNTIME_SERVICE_MAX_BATCH_SIZE
    );
    appendStringInfo(
        json,
        "\"onnxruntime_intra_op_threads\":%d,",
        ii42_onnxruntime_intra_op_threads
    );
    appendStringInfo(
        json,
        "\"onnxruntime_effective_intra_op_threads\":%d,",
        ii42_runtime_effective_intra_op_threads()
    );
    appendStringInfoString(
        json,
        "\"queue_policy\":\"bounded_affinity_worker_pool\","
    );
    appendStringInfoString(json, "\"queue_timeout_policy\":\"none\",");
    appendStringInfo(json, "\"worker_started_at\":%lld,",
        (long long) worker_started_at);
    appendStringInfo(json, "\"last_request_at\":%lld,",
        (long long) last_request_at);
    appendStringInfo(json, "\"last_response_at\":%lld,",
        (long long) last_response_at);
    appendStringInfoString(json, "\"provider\":");
    ii42_append_json_string(json, provider[0] == '\0' ? "auto" : provider);
    appendStringInfoString(json, ",\"active_provider\":");
    ii42_append_json_string(
        json,
        active_provider[0] == '\0' ? "cpu" : active_provider
    );
    appendStringInfoString(
        json,
        ",\"model_owner\":\"runtime_worker_pool\","
    );
    appendStringInfo(
        json,
        "\"runtime_liveness_timeout_ms\":%d,",
        ii42_runtime_liveness_timeout_ms
    );
    appendStringInfoString(json, "\"control_database\":");
    ii42_append_json_string(
        json,
        ii42_control_database == NULL ? "" : ii42_control_database
    );
    appendStringInfoString(json, ",\"workers\":[");
    for (uint32 i = 0; i < configured_workers; i++)
    {
        const ii42_runtime_service_worker *worker = &workers[i];

        if (i > 0)
        {
            appendStringInfoChar(json, ',');
        }
        appendStringInfo(
            json,
            "{\"slot\":%u,\"pid\":%d,\"started\":%s,\"ready\":%s,"
            "\"processing\":%s,\"processing_document\":%s,"
            "\"processing_request_id\":%llu,\"starts\":%llu,"
            "\"recoveries\":%llu,\"runtime_runs\":%llu,"
            "\"successes\":%llu,\"failures\":%llu,"
            "\"runtime_total_us\":%llu,\"runtime_max_us\":%llu,"
            "\"encoded_texts\":%llu,\"runtime_terminations\":%llu,"
            "\"runtime_liveness_timeouts\":%llu,"
            "\"terminate_requested\":%s,"
            "\"processing_started_at\":%lld,\"last_progress_at\":%lld,"
            "\"session_cache_hits\":%llu,"
            "\"session_cache_misses\":%llu,\"session_cache_loads\":%llu,"
            "\"session_cache_evictions\":%llu,"
            "\"affinity_model_loaded\":%s,\"affinity_role\":",
            i,
            (int) worker->pid,
            worker->started ? "true" : "false",
            worker->ready ? "true" : "false",
            worker->processing ? "true" : "false",
            worker->processing_document ? "true" : "false",
            (unsigned long long) worker->processing_request_id,
            (unsigned long long) worker->starts,
            (unsigned long long) worker->recoveries,
            (unsigned long long) worker->runtime_runs,
            (unsigned long long) worker->successes,
            (unsigned long long) worker->failures,
            (unsigned long long) worker->runtime_total_us,
            (unsigned long long) worker->runtime_max_us,
            (unsigned long long) worker->encoded_texts,
            (unsigned long long) worker->runtime_terminations,
            (unsigned long long) worker->runtime_liveness_timeouts,
            (
                worker->terminate_requested ||
                termination_reasons[i] != II42_RUNTIME_TERMINATION_NONE
            ) ? "true" : "false",
            (long long) worker->processing_started_at,
            (long long) worker->last_progress_at,
            (unsigned long long) worker->session_cache_hits,
            (unsigned long long) worker->session_cache_misses,
            (unsigned long long) worker->session_cache_loads,
            (unsigned long long) worker->session_cache_evictions,
            worker->affinity_model_path[0] != '\0' ? "true" : "false"
        );
        ii42_append_json_string(
            json,
            worker->affinity_request_kind == II42_RUNTIME_REQUEST_DOCUMENT
                ? "document"
                : worker->affinity_request_kind ==
                    II42_RUNTIME_REQUEST_QUERY
                    ? "query"
                    : "none"
        );
        appendStringInfoString(json, ",\"provider\":");
        ii42_append_json_string(
            json,
            worker->provider[0] == '\0' ? "auto" : worker->provider
        );
        appendStringInfoString(json, ",\"active_provider\":");
        ii42_append_json_string(
            json,
            worker->active_provider[0] == '\0'
                ? "cpu"
                : worker->active_provider
        );
        appendStringInfoChar(json, '}');
    }
    appendStringInfoString(json, "],");
    appendStringInfoString(json, "\"backend_model_loading_allowed\":false,");
    appendStringInfoString(json, "\"cpu_builtin\":");
#ifdef II42_ENABLE_ONNXRUNTIME
    appendStringInfoString(json, "true,");
#else
    appendStringInfoString(json, "false,");
#endif
    appendStringInfoString(
        json,
        "\"accelerator_packages\":[\"cuda\",\"coreml\"],"
        "\"fallback_order\":[\"cuda\",\"coreml\",\"cpu\"],"
        "\"ready_for_text_encoding\":"
    );
#ifdef II42_ENABLE_ONNXRUNTIME
    appendStringInfoString(json, worker_ready ? "true" : "false");
#else
    appendStringInfoString(json, "false");
#endif
    appendStringInfoChar(json, '}');
}

PG_FUNCTION_INFO_V1(ii42_runtime_service_status);
Datum
ii42_runtime_service_status(PG_FUNCTION_ARGS)
{
    StringInfoData json;

    ii42_runtime_service_copy_status(&json);
    PG_RETURN_DATUM(DirectFunctionCall1(jsonb_in, CStringGetDatum(json.data)));
}

static void
ii42_runtime_service_finish_request_locked(
    uint32 worker_id,
    uint64 request_id,
    uint32 batch_count,
    uint64 runtime_us,
    bool is_error
)
{
    ii42_runtime_service_worker *worker;

    if (worker_id >= ii42_runtime_service_configured_workers())
    {
        return;
    }
    worker = &ii42_runtime_service->workers[worker_id];
    if (!worker->processing ||
        worker->processing_request_id != request_id)
    {
        return;
    }

    worker->processing = false;
    worker->processing_document = false;
    pg_atomic_write_u32(&worker->cancel_requested, 0);
    pg_atomic_write_u32(
        &worker->termination_reason,
        II42_RUNTIME_TERMINATION_NONE
    );
    worker->terminate_requested = false;
    worker->processing_request_id = 0;
    worker->processing_owner_pid = 0;
    worker->processing_owner_proc_number = INVALID_PROC_NUMBER;
    worker->processing_response_slot =
        II42_RUNTIME_SERVICE_INVALID_RESPONSE_SLOT;
    worker->processing_batch_count = 0;
    worker->processing_started_at = 0;
    worker->last_progress_at = GetCurrentTimestamp();
    worker->runtime_runs++;
    worker->runtime_total_us += runtime_us;
    worker->runtime_max_us = Max(worker->runtime_max_us, runtime_us);
    worker->last_response_at = GetCurrentTimestamp();
    ii42_runtime_service->runtime_runs++;
    ii42_runtime_service->runtime_total_us += runtime_us;
    ii42_runtime_service->runtime_max_us = Max(
        ii42_runtime_service->runtime_max_us,
        runtime_us
    );
    ii42_runtime_service->last_batch_size = batch_count;
    ii42_runtime_service->max_observed_batch_size = Max(
        ii42_runtime_service->max_observed_batch_size,
        batch_count
    );
    if (is_error)
    {
        worker->failures++;
        ii42_runtime_service->failures++;
    }
    else
    {
        worker->successes++;
        worker->encoded_texts += batch_count;
        ii42_runtime_service->successes++;
        ii42_runtime_service->encoded_texts += batch_count;
        if (batch_count > 1)
        {
            worker->batch_successes++;
            ii42_runtime_service->batch_successes++;
        }
    }
}

static void
ii42_runtime_service_store_response(
    uint32 worker_id,
    uint64 request_id,
    uint32 response_slot,
    uint32 batch_count,
    uint64 runtime_us,
    const char *result_json,
    const char *error_message
)
{
    ii42_runtime_service_response *response;
    bool deliver = false;
    bool is_error;
    Size result_len = 0;
    pid_t response_owner_pid = 0;
    ProcNumber response_owner_proc_number = INVALID_PROC_NUMBER;

    if (error_message == NULL && result_json == NULL)
    {
        error_message = "runtime returned no result";
    }
    is_error = error_message != NULL;
    if (!is_error)
    {
        result_len = strlen(result_json);
        if (result_len >= II42_RUNTIME_SERVICE_RESULT_MAX_BYTES)
        {
            result_len = II42_RUNTIME_SERVICE_RESULT_MAX_BYTES - 1;
        }
    }

    LWLockAcquire(ii42_runtime_service_lock, LW_EXCLUSIVE);
    if (response_slot < II42_RUNTIME_SERVICE_RESPONSE_CAPACITY)
    {
        response = &ii42_runtime_service->responses[response_slot];
        if (response->occupied &&
            response->request_id == request_id &&
            response->owner_pid > 0 &&
            response->owner_proc_number != INVALID_PROC_NUMBER)
        {
            response->ready = false;
            response->writing = true;
            response->error = is_error;
            response->result_len = result_len;
            response_owner_pid = response->owner_pid;
            response_owner_proc_number = response->owner_proc_number;
            deliver = true;
        }
        else if (response->occupied &&
                 response->request_id == request_id)
        {
            ii42_runtime_service_clear_response_locked(response_slot);
            ii42_runtime_service->orphan_responses++;
        }
    }
    if (!deliver)
    {
        ii42_runtime_service_finish_request_locked(
            worker_id,
            request_id,
            batch_count,
            runtime_us,
            is_error
        );
    }
    LWLockRelease(ii42_runtime_service_lock);

    if (!deliver)
    {
        return;
    }

    response = &ii42_runtime_service->responses[response_slot];
    if (is_error)
    {
        strlcpy(
            response->error_message,
            error_message,
            sizeof(response->error_message)
        );
        response->result_json[0] = '\0';
    }
    else
    {
        response->error_message[0] = '\0';
        memcpy(response->result_json, result_json, result_len);
        response->result_json[result_len] = '\0';
    }

    LWLockAcquire(ii42_runtime_service_lock, LW_EXCLUSIVE);
    response = &ii42_runtime_service->responses[response_slot];
    if (response->occupied &&
        response->request_id == request_id &&
        response->owner_pid == response_owner_pid &&
        response->owner_proc_number == response_owner_proc_number)
    {
        response->writing = false;
        response->ready = true;
        ii42_runtime_service->last_completed_request_id = request_id;
        ii42_runtime_service->last_response_at = GetCurrentTimestamp();
    }
    else
    {
        ii42_runtime_service_clear_response_locked(response_slot);
        response_owner_pid = 0;
        response_owner_proc_number = INVALID_PROC_NUMBER;
        ii42_runtime_service->orphan_responses++;
    }
    ii42_runtime_service_finish_request_locked(
        worker_id,
        request_id,
        batch_count,
        runtime_us,
        is_error
    );
    LWLockRelease(ii42_runtime_service_lock);
    (void) ii42_runtime_service_signal_backend(
        response_owner_pid,
        response_owner_proc_number
    );
}

static void
ii42_runtime_service_enqueue(
    const char *model_path,
    const char *const *texts,
    uint32 batch_count,
    ii42_runtime_request_kind request_kind,
    bool batch_response,
    Ii42RuntimeRequestHandle *handle
)
{
    Size text_lengths[II42_RUNTIME_SERVICE_MAX_BATCH_SIZE];
    Size query_len = 0;

    if (handle == NULL)
    {
        ereport(ERROR, (errmsg("ii42 runtime request handle is missing")));
    }
    memset(handle, 0, sizeof(*handle));
    handle->response_slot = II42_RUNTIME_SERVICE_INVALID_RESPONSE_SLOT;
    if (model_path == NULL || model_path[0] == '\0')
    {
        ereport(ERROR, (errmsg("model path must not be empty")));
    }
    if (batch_count == 0 ||
        batch_count > II42_RUNTIME_SERVICE_MAX_BATCH_SIZE)
    {
        ereport(
            ERROR,
            (
                errmsg("invalid ii42 runtime batch size"),
                errdetail(
                    "batch_count=%u max_batch_size=%u",
                    batch_count,
                    II42_RUNTIME_SERVICE_MAX_BATCH_SIZE
                )
            )
        );
    }
    if (
        request_kind != II42_RUNTIME_REQUEST_QUERY &&
        request_kind != II42_RUNTIME_REQUEST_DOCUMENT
    )
    {
        ereport(ERROR, (errmsg("invalid ii42 runtime request kind")));
    }
    if (request_kind == II42_RUNTIME_REQUEST_DOCUMENT && !batch_response)
    {
        ereport(
            ERROR,
            (errmsg("ii42 document runtime requests require batch output"))
        );
    }
    if (strlen(model_path) >= MAXPGPATH)
    {
        ereport(ERROR, (errmsg("model path is too long for ii42 runtime service")));
    }
    for (uint32 i = 0; i < batch_count; i++)
    {
        Size text_len;

        if (texts[i] == NULL || texts[i][0] == '\0')
        {
            ereport(
                ERROR,
                (errmsg("runtime batch text %u must not be empty", i + 1))
            );
        }
        text_len = strlen(texts[i]);
        if (text_len >= II42_RUNTIME_SERVICE_TEXT_MAX_BYTES ||
            query_len > II42_RUNTIME_SERVICE_TEXT_MAX_BYTES - text_len - 1)
        {
            ereport(
                ERROR,
                (
                    errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
                    errmsg(
                        "ii42 runtime service text batch exceeds the "
                        "transport limit"
                    ),
                    errdetail(
                        "batch_count=%u total_limit=%u bytes",
                        batch_count,
                        II42_RUNTIME_SERVICE_TEXT_MAX_BYTES - 1
                    )
                )
            );
        }
        text_lengths[i] = text_len;
        query_len += text_len + 1;
    }
    if (!ii42_runtime_service_available())
    {
        ereport(
            ERROR,
            (
                errmsg("ii42 SAE runtime service is not available"),
                errdetail(
                    "Load ii42 through shared_preload_libraries so the "
                    "shared runtime worker pool owns model sessions.")
            )
        );
    }

    for (;;)
    {
        bool queue_full;
        uint32 pending_document_requests;
        uint32 document_response_slots;
        uint32 slot;

        CHECK_FOR_INTERRUPTS();
        ResetLatch(&MyProc->procLatch);
        if (!ii42_runtime_service_worker_is_ready())
        {
            ereport(
                ERROR,
                (
                    errmsg("no ii42 SAE runtime worker is ready"),
                    errhint(
                        "Retry after a shared runtime worker has started "
                        "or restarted."
                    )
                )
            );
        }
        ii42_runtime_service_drop_orphan_responses();

        LWLockAcquire(ii42_runtime_service_lock, LW_EXCLUSIVE);
        pending_document_requests =
            ii42_runtime_service_pending_document_requests_locked();
        document_response_slots =
            ii42_runtime_service_document_response_slots_locked();
        handle->response_slot =
            ii42_runtime_service_find_response_slot_locked();
        slot = ii42_runtime_service_find_request_slot_locked();
        queue_full = ii42_runtime_service->queue_count >=
                II42_RUNTIME_SERVICE_QUEUE_CAPACITY ||
            slot >= II42_RUNTIME_SERVICE_QUEUE_CAPACITY ||
            handle->response_slot ==
                II42_RUNTIME_SERVICE_INVALID_RESPONSE_SLOT ||
            (
                request_kind == II42_RUNTIME_REQUEST_DOCUMENT &&
                (
                    pending_document_requests >=
                        II42_RUNTIME_SERVICE_MAX_PENDING_DOCUMENT_REQUESTS ||
                    document_response_slots >=
                        II42_RUNTIME_SERVICE_RESPONSE_CAPACITY -
                            II42_RUNTIME_SERVICE_RESERVED_QUERY_RESPONSES
                )
            );
        if (!queue_full)
        {
            ii42_runtime_service->request_id++;
            handle->request_id = ii42_runtime_service->request_id;
            ii42_runtime_service->requests++;
            ii42_runtime_service->last_request_at = GetCurrentTimestamp();
            ii42_runtime_service_clear_response_locked(
                handle->response_slot
            );
            ii42_runtime_service->responses[
                handle->response_slot].occupied = true;
            ii42_runtime_service->responses[
                handle->response_slot].request_id = handle->request_id;
            ii42_runtime_service->responses[
                handle->response_slot].owner_pid =
                MyProcPid;
            ii42_runtime_service->responses[
                handle->response_slot].owner_proc_number =
                MyProcNumber;
            ii42_runtime_service->responses[
                handle->response_slot].request_kind = request_kind;
            ii42_runtime_service->queue[slot].occupied = true;
            ii42_runtime_service->queue[slot].canceled = false;
            ii42_runtime_service->queue[slot].request_id =
                handle->request_id;
            ii42_runtime_service->queue[slot].caller_pid = MyProcPid;
            ii42_runtime_service->queue[slot].caller_proc_number =
                MyProcNumber;
            ii42_runtime_service->queue[slot].response_slot =
                handle->response_slot;
            ii42_runtime_service->queue[slot].enqueued_ms =
                ii42_monotonic_ms();
            ii42_runtime_service->queue[slot].request_kind = request_kind;
            ii42_runtime_service->queue[slot].batch_response =
                batch_response;
            ii42_runtime_service->queue[slot].batch_count = batch_count;
            strlcpy(
                ii42_runtime_service->queue[slot].model_path,
                model_path,
                sizeof(ii42_runtime_service->queue[slot].model_path)
            );
            query_len = 0;
            for (uint32 i = 0; i < batch_count; i++)
            {
                ii42_runtime_service->queue[slot].text_offsets[i] =
                    (uint32) query_len;
                memcpy(
                    ii42_runtime_service->queue[slot].query_text + query_len,
                    texts[i],
                    text_lengths[i]
                );
                query_len += text_lengths[i];
                ii42_runtime_service->queue[slot].query_text[query_len++] =
                    '\0';
            }
            ii42_runtime_service->queue[slot].text_offsets[batch_count] =
                (uint32) query_len;
            ii42_runtime_service->queue[slot].query_len = query_len;
            ii42_runtime_service->queue_count++;
            ii42_runtime_service->request_pending =
                ii42_runtime_service->queue_count > 0;
            if (
                ii42_runtime_service->queue_count >
                ii42_runtime_service->queue_max_depth
            )
            {
                ii42_runtime_service->queue_max_depth =
                    ii42_runtime_service->queue_count;
            }
            LWLockRelease(ii42_runtime_service_lock);
            handle->active = true;
            ii42_runtime_service_signal_workers();
            return;
        }
        LWLockRelease(ii42_runtime_service_lock);
        (void) WaitLatch(
            &MyProc->procLatch,
            WL_LATCH_SET | WL_TIMEOUT | WL_EXIT_ON_PM_DEATH,
            10,
            0
        );
    }
}

char *
ii42_runtime_service_wait_async(Ii42RuntimeRequestHandle *handle)
{
    char *result_json = NULL;
    char *error_message = NULL;

    if (handle == NULL || !handle->active ||
        handle->request_id == 0 ||
        handle->response_slot >= II42_RUNTIME_SERVICE_RESPONSE_CAPACITY)
    {
        ereport(ERROR, (errmsg("ii42 runtime request handle is not active")));
    }

    PG_TRY();
    {
        for (;;)
        {
            bool ready;
            bool is_error = false;
            Size result_len = 0;
            char local_error[II42_RUNTIME_SERVICE_ERROR_MAX_BYTES];
            ii42_runtime_service_response *response;

            CHECK_FOR_INTERRUPTS();
            ResetLatch(&MyProc->procLatch);
            local_error[0] = '\0';
            LWLockAcquire(ii42_runtime_service_lock, LW_SHARED);
            response = &ii42_runtime_service->responses[
                handle->response_slot];
            ready = response->occupied &&
                response->ready &&
                response->request_id == handle->request_id &&
                response->owner_pid == MyProcPid &&
                response->owner_proc_number == MyProcNumber;
            if (ready)
            {
                is_error = response->error;
                if (is_error)
                {
                    strlcpy(
                        local_error,
                        response->error_message,
                        sizeof(local_error)
                    );
                }
                else
                {
                    result_len = response->result_len;
                }
            }
            LWLockRelease(ii42_runtime_service_lock);
            if (ready)
            {
                if (is_error)
                {
                    error_message = pstrdup(local_error);
                }
                else
                {
                    result_json = palloc(result_len + 1);
                    memcpy(
                        result_json,
                        ii42_runtime_service->responses[
                            handle->response_slot].result_json,
                        result_len
                    );
                    result_json[result_len] = '\0';
                }
                LWLockAcquire(ii42_runtime_service_lock, LW_EXCLUSIVE);
                response = &ii42_runtime_service->responses[
                    handle->response_slot];
                if (response->occupied &&
                    response->ready &&
                    response->request_id == handle->request_id &&
                    response->owner_pid == MyProcPid &&
                    response->owner_proc_number == MyProcNumber)
                {
                    ii42_runtime_service_clear_response_locked(
                        handle->response_slot
                    );
                    handle->active = false;
                    LWLockRelease(ii42_runtime_service_lock);
                    ii42_runtime_service_signal_workers();
                    break;
                }
                LWLockRelease(ii42_runtime_service_lock);
                if (result_json != NULL)
                {
                    pfree(result_json);
                    result_json = NULL;
                }
                if (error_message != NULL)
                {
                    pfree(error_message);
                    error_message = NULL;
                }
                continue;
            }

            if (!ii42_runtime_service_worker_is_ready())
            {
                ereport(
                    ERROR,
                    (
                        errmsg("all ii42 SAE runtime workers became unavailable"),
                        errhint(
                            "Retry after a shared runtime worker has "
                            "restarted."
                        )
                    )
                );
            }

            (void) WaitLatch(
                &MyProc->procLatch,
                WL_LATCH_SET | WL_TIMEOUT | WL_EXIT_ON_PM_DEATH,
                1000,
                0
            );
        }
    }
    PG_CATCH();
    {
        ii42_runtime_service_cancel_request(handle->request_id);
        handle->active = false;
        PG_RE_THROW();
    }
    PG_END_TRY();

    if (error_message != NULL)
    {
        ereport(
            ERROR,
            (
                errmsg("ii42 SAE runtime service failed"),
                errdetail("%s", error_message)
            )
        );
    }

    return result_json;
}

void
ii42_runtime_service_cancel_async(Ii42RuntimeRequestHandle *handle)
{
    if (handle == NULL || !handle->active)
    {
        return;
    }
    ii42_runtime_service_cancel_request(handle->request_id);
    handle->active = false;
}

void
ii42_runtime_service_submit_document_async(
    const char *model_path,
    const char *const *texts,
    uint32 batch_count,
    Ii42RuntimeRequestHandle *handle
)
{
    ii42_runtime_service_enqueue(
        model_path,
        texts,
        batch_count,
        II42_RUNTIME_REQUEST_DOCUMENT,
        true,
        handle
    );
}

static char *
ii42_runtime_service_submit(
    const char *model_path,
    const char *const *texts,
    uint32 batch_count,
    ii42_runtime_request_kind request_kind,
    bool batch_response
)
{
    Ii42RuntimeRequestHandle handle = {0};
    char *result_json = NULL;

    PG_TRY();
    {
        ii42_runtime_service_enqueue(
            model_path,
            texts,
            batch_count,
            request_kind,
            batch_response,
            &handle
        );
        result_json = ii42_runtime_service_wait_async(&handle);
    }
    PG_CATCH();
    {
        ii42_runtime_service_cancel_async(&handle);
        PG_RE_THROW();
    }
    PG_END_TRY();
    return result_json;
}

PG_FUNCTION_INFO_V1(ii42_runtime_service_query_atoms);
Datum
ii42_runtime_service_query_atoms(PG_FUNCTION_ARGS)
{
    char *model_path;
    char *query_text;
    const char *texts[1];
    char *result_json;

    if (PG_ARGISNULL(0) || PG_ARGISNULL(1))
    {
        ereport(ERROR, (errmsg("model path and query text are required")));
    }

    ii42_checkout_require_superuser();
    model_path = text_to_cstring(PG_GETARG_TEXT_PP(0));
    query_text = text_to_cstring(PG_GETARG_TEXT_PP(1));
    texts[0] = query_text;
    result_json = ii42_runtime_service_submit(
        model_path,
        texts,
        1,
        II42_RUNTIME_REQUEST_QUERY,
        false
    );

    PG_RETURN_DATUM(DirectFunctionCall1(
        jsonb_in,
        CStringGetDatum(result_json)
    ));
}

static Datum
ii42_runtime_service_atoms_batch(
    FunctionCallInfo fcinfo,
    ii42_runtime_request_kind request_kind
)
{
    char *model_path;
    ArrayType *texts_array;
    Datum *text_datums;
    bool *text_nulls;
    int text_count;
    const char *texts[II42_RUNTIME_SERVICE_MAX_BATCH_SIZE];
    char *result_json;

    if (PG_ARGISNULL(0) || PG_ARGISNULL(1))
    {
        ereport(ERROR, (errmsg("model path and text batch are required")));
    }
    ii42_checkout_require_superuser();
    model_path = text_to_cstring(PG_GETARG_TEXT_PP(0));
    texts_array = PG_GETARG_ARRAYTYPE_P(1);
    if (ARR_NDIM(texts_array) != 1)
    {
        ereport(ERROR, (errmsg("ii42 runtime text batch must be one-dimensional")));
    }
    deconstruct_array(
        texts_array,
        TEXTOID,
        -1,
        false,
        TYPALIGN_INT,
        &text_datums,
        &text_nulls,
        &text_count
    );
    if (text_count <= 0 ||
        text_count > II42_RUNTIME_SERVICE_MAX_BATCH_SIZE)
    {
        ereport(
            ERROR,
            (
                errmsg("invalid ii42 runtime text batch size"),
                errdetail(
                    "batch_count=%d max_batch_size=%u",
                    text_count,
                    II42_RUNTIME_SERVICE_MAX_BATCH_SIZE
                )
            )
        );
    }
    for (int i = 0; i < text_count; i++)
    {
        if (text_nulls[i])
        {
            ereport(
                ERROR,
                (errmsg("ii42 runtime text batch must not contain nulls"))
            );
        }
        texts[i] = text_to_cstring(DatumGetTextPP(text_datums[i]));
    }
    result_json = ii42_runtime_service_submit(
        model_path,
        texts,
        (uint32) text_count,
        request_kind,
        true
    );

    PG_RETURN_DATUM(DirectFunctionCall1(
        jsonb_in,
        CStringGetDatum(result_json)
    ));
}

PG_FUNCTION_INFO_V1(ii42_runtime_service_query_atoms_batch);
Datum
ii42_runtime_service_query_atoms_batch(PG_FUNCTION_ARGS)
{
    return ii42_runtime_service_atoms_batch(
        fcinfo,
        II42_RUNTIME_REQUEST_QUERY
    );
}

PG_FUNCTION_INFO_V1(ii42_runtime_service_document_atoms_batch);
Datum
ii42_runtime_service_document_atoms_batch(PG_FUNCTION_ARGS)
{
    return ii42_runtime_service_atoms_batch(
        fcinfo,
        II42_RUNTIME_REQUEST_DOCUMENT
    );
}

static void
ii42_runtime_worker_shmem_exit(int code, Datum arg)
{
    uint32 worker_id = DatumGetUInt32(arg);
    pid_t interrupted_owner_pid = 0;
    ProcNumber interrupted_owner_proc_number = INVALID_PROC_NUMBER;

    (void) code;
    if (ii42_runtime_service == NULL ||
        ii42_runtime_service_lock == NULL ||
        worker_id >= II42_RUNTIME_SERVICE_MAX_WORKERS)
    {
        return;
    }

    LWLockAcquire(ii42_runtime_service_lock, LW_EXCLUSIVE);
    interrupted_owner_pid =
        ii42_runtime_service_mark_worker_unavailable_locked(
            worker_id,
            MyProcPid,
            MyProcNumber,
            "ii42 SAE runtime worker exited while processing request",
            &interrupted_owner_proc_number
        );
    LWLockRelease(ii42_runtime_service_lock);
    (void) ii42_runtime_service_signal_backend(
        interrupted_owner_pid,
        interrupted_owner_proc_number
    );
}

PGDLLEXPORT void
ii42_runtime_worker_main(Datum main_arg)
{
    uint32 worker_id = DatumGetUInt32(main_arg);
    pid_t interrupted_owner_pid = 0;
    ProcNumber interrupted_owner_proc_number = INVALID_PROC_NUMBER;
    ii42_runtime_service_worker *worker;

    BackgroundWorkerUnblockSignals();
    BackgroundWorkerInitializeConnection(
        ii42_control_database,
        NULL,
        BGWORKER_BYPASS_ALLOWCONN | BGWORKER_BYPASS_ROLELOGINCHECK
    );
    pgstat_report_appname("ii42 runtime service");

    if (worker_id >= II42_RUNTIME_SERVICE_MAX_WORKERS)
    {
        ereport(
            FATAL,
            (
                errmsg("ii42 runtime worker slot is invalid"),
                errdetail("worker_slot=%u", worker_id)
            )
        );
    }
    if (ii42_runtime_service_available())
    {
        LWLockAcquire(ii42_runtime_service_lock, LW_EXCLUSIVE);
        if (worker_id >= ii42_runtime_service_configured_workers())
        {
            LWLockRelease(ii42_runtime_service_lock);
            ereport(
                FATAL,
                (
                    errmsg("ii42 runtime worker slot is not configured"),
                    errdetail(
                        "worker_slot=%u configured_workers=%u",
                        worker_id,
                        ii42_runtime_service->configured_worker_count
                    )
                )
            );
        }
        worker = &ii42_runtime_service->workers[worker_id];
        if (worker->started)
        {
            worker->recoveries++;
            ii42_runtime_service->worker_recoveries++;
        }
        interrupted_owner_pid =
            ii42_runtime_service_mark_worker_unavailable_locked(
                worker_id,
                0,
                INVALID_PROC_NUMBER,
                "ii42 SAE runtime worker restarted while processing request",
                &interrupted_owner_proc_number
            );
        worker = &ii42_runtime_service->workers[worker_id];
        worker->started = true;
        worker->ready = true;
        worker->pid = MyProcPid;
        worker->proc_number = MyProcNumber;
        worker->starts++;
        worker->started_at = GetCurrentTimestamp();
        snprintf(
            worker->provider,
            sizeof(worker->provider),
            "auto"
        );
        snprintf(
            worker->active_provider,
            sizeof(worker->active_provider),
            "cpu"
        );
        LWLockRelease(ii42_runtime_service_lock);
        before_shmem_exit(
            ii42_runtime_worker_shmem_exit,
            UInt32GetDatum(worker_id)
        );
        (void) ii42_runtime_service_signal_backend(
            interrupted_owner_pid,
            interrupted_owner_proc_number
        );
    }

    for (;;)
    {
        bool has_request = false;
        uint64 request_id = 0;
        pid_t owner_pid = 0;
        ProcNumber owner_proc_number = INVALID_PROC_NUMBER;
        uint32 response_slot =
            II42_RUNTIME_SERVICE_INVALID_RESPONSE_SLOT;
        uint32 batch_count = 0;
        uint32 request_kind = II42_RUNTIME_REQUEST_QUERY;
        bool batch_response = false;
        char model_path[MAXPGPATH];
        char text_data[II42_RUNTIME_SERVICE_TEXT_MAX_BYTES];
        const char *texts[II42_RUNTIME_SERVICE_MAX_BATCH_SIZE] = {0};
        uint32 text_offsets[II42_RUNTIME_SERVICE_MAX_BATCH_SIZE + 1];
        char *result_json = NULL;
        char error_message[II42_RUNTIME_SERVICE_ERROR_MAX_BYTES];
#ifdef II42_ENABLE_ONNXRUNTIME
        MemoryContext request_context = NULL;
        volatile bool started_xact = false;
        volatile bool pushed_snapshot = false;
#endif
        double runtime_started_ms = 0.0;
        uint64 runtime_us = 0;

        CHECK_FOR_INTERRUPTS();
        ResetLatch(&MyProc->procLatch);
        if (!ii42_runtime_service_available())
        {
            (void) WaitLatch(
                &MyProc->procLatch,
                WL_LATCH_SET | WL_TIMEOUT | WL_EXIT_ON_PM_DEATH,
                1000,
                0
            );
            continue;
        }
        ii42_runtime_service_drop_orphan_responses();

        error_message[0] = '\0';
        LWLockAcquire(ii42_runtime_service_lock, LW_EXCLUSIVE);
        ii42_runtime_service_drop_canceled_requests_locked();
        worker = &ii42_runtime_service->workers[worker_id];
        if (ii42_runtime_service->queue_count > 0 &&
            worker->ready &&
            !worker->processing)
        {
            uint32 slot =
                ii42_runtime_service_select_request_locked(worker_id);

            if (slot < II42_RUNTIME_SERVICE_QUEUE_CAPACITY)
            {
                Size query_len =
                    ii42_runtime_service->queue[slot].query_len;
                double queued_ms;

                has_request = true;
                request_id =
                    ii42_runtime_service->queue[slot].request_id;
                owner_pid =
                    ii42_runtime_service->queue[slot].caller_pid;
                owner_proc_number =
                    ii42_runtime_service->queue[
                        slot].caller_proc_number;
                response_slot =
                    ii42_runtime_service->queue[slot].response_slot;
                batch_count =
                    ii42_runtime_service->queue[slot].batch_count;
                request_kind =
                    ii42_runtime_service->queue[slot].request_kind;
                batch_response =
                    ii42_runtime_service->queue[slot].batch_response;
                worker->processing = true;
                worker->processing_document =
                    request_kind == II42_RUNTIME_REQUEST_DOCUMENT;
                pg_atomic_write_u32(&worker->cancel_requested, 0);
                pg_atomic_write_u32(
                    &worker->termination_reason,
                    II42_RUNTIME_TERMINATION_NONE
                );
                worker->terminate_requested = false;
                worker->processing_request_id = request_id;
                worker->processing_owner_pid = owner_pid;
                worker->processing_owner_proc_number =
                    owner_proc_number;
                worker->processing_response_slot = response_slot;
                worker->processing_batch_count = batch_count;
                worker->processing_started_at = GetCurrentTimestamp();
                worker->last_progress_at = worker->processing_started_at;
                worker->last_request_at = worker->processing_started_at;
                if (worker->processing_document)
                {
                    ii42_runtime_service->document_dispatches++;
                }
                else
                {
                    ii42_runtime_service->query_dispatches++;
                }
                strlcpy(
                    model_path,
                    ii42_runtime_service->queue[slot].model_path,
                    sizeof(model_path)
                );
                memcpy(
                    text_data,
                    ii42_runtime_service->queue[slot].query_text,
                    query_len
                );
                memcpy(
                    text_offsets,
                    ii42_runtime_service->queue[slot].text_offsets,
                    sizeof(uint32) * (batch_count + 1)
                );
                queued_ms = Max(
                    ii42_monotonic_ms() -
                        ii42_runtime_service->queue[slot].enqueued_ms,
                    0.0
                );
                if (queued_ms >= 1.0)
                {
                    uint64 wait_ms = (uint64) queued_ms;

                    ii42_runtime_service->queue_waits++;
                    ii42_runtime_service->queue_total_wait_ms += wait_ms;
                    if (wait_ms >
                        ii42_runtime_service->queue_max_wait_ms)
                    {
                        ii42_runtime_service->queue_max_wait_ms = wait_ms;
                    }
                }
                memset(
                    &ii42_runtime_service->queue[slot],
                    0,
                    sizeof(ii42_runtime_service->queue[slot])
                );
                ii42_runtime_service->queue_count--;
                ii42_runtime_service->request_pending =
                    ii42_runtime_service->queue_count > 0;
            }
        }
        LWLockRelease(ii42_runtime_service_lock);

        if (!has_request)
        {
            (void) WaitLatch(
                &MyProc->procLatch,
                WL_LATCH_SET | WL_TIMEOUT | WL_EXIT_ON_PM_DEATH,
                1000,
                0
            );
            continue;
        }

        if (batch_count == 0 ||
            batch_count > II42_RUNTIME_SERVICE_MAX_BATCH_SIZE ||
            text_offsets[batch_count] == 0 ||
            text_offsets[batch_count] > II42_RUNTIME_SERVICE_TEXT_MAX_BYTES)
        {
            snprintf(
                error_message,
                sizeof(error_message),
                "runtime request contains an invalid text batch"
            );
        }
        else if (
            request_kind != II42_RUNTIME_REQUEST_QUERY &&
            request_kind != II42_RUNTIME_REQUEST_DOCUMENT
        )
        {
            snprintf(
                error_message,
                sizeof(error_message),
                "runtime request contains an invalid compiler role"
            );
        }
        else if (
            request_kind == II42_RUNTIME_REQUEST_DOCUMENT &&
            !batch_response
        )
        {
            snprintf(
                error_message,
                sizeof(error_message),
                "document runtime request requires batch output"
            );
        }
        else
        {
            for (uint32 i = 0; i < batch_count; i++)
            {
                if (text_offsets[i] >= text_offsets[i + 1] ||
                    text_data[text_offsets[i + 1] - 1] != '\0')
                {
                    snprintf(
                        error_message,
                        sizeof(error_message),
                        "runtime request contains invalid text offsets"
                    );
                    break;
                }
                texts[i] = text_data + text_offsets[i];
            }
        }
        runtime_started_ms = ii42_monotonic_ms();

#ifdef II42_ENABLE_ONNXRUNTIME
        if (error_message[0] == '\0')
        {
            StartTransactionCommand();
            started_xact = true;
            PushActiveSnapshot(GetTransactionSnapshot());
            pushed_snapshot = true;
            request_context = AllocSetContextCreate(
                TopMemoryContext,
                "ii42 runtime request",
                ALLOCSET_DEFAULT_SIZES
            );
            MemoryContextSwitchTo(request_context);
            ii42_runtime_active_worker_id = worker_id;
            ii42_runtime_active_request_id = request_id;
            PG_TRY();
            {
                char *request_result;

                if (request_kind == II42_RUNTIME_REQUEST_DOCUMENT)
                {
                    result_json = ii42_onnxruntime_atoms_batch_json(
                        model_path,
                        texts,
                        batch_count,
                        true
                    );
                }
                else if (batch_response)
                {
                    result_json = ii42_onnxruntime_atoms_batch_json(
                        model_path,
                        texts,
                        batch_count,
                        false
                    );
                }
                else
                {
                    if (batch_count != 1)
                    {
                        ereport(
                            ERROR,
                            (errmsg("single runtime request has batch size %u",
                                batch_count))
                        );
                    }
                    result_json = ii42_p2_query_atoms_json(
                        model_path,
                        texts[0]
                    );
                }
                if (result_json == NULL)
                {
                    ereport(ERROR, (errmsg("runtime returned no result")));
                }
                request_result = result_json;
                if (strlen(request_result) >=
                    II42_RUNTIME_SERVICE_RESULT_MAX_BYTES)
                {
                    snprintf(
                        error_message,
                        sizeof(error_message),
                        "runtime result exceeds shared response buffer"
                    );
                    result_json = NULL;
                }
                else
                {
                    MemoryContextSwitchTo(TopMemoryContext);
                    result_json = pstrdup(request_result);
                }
                PopActiveSnapshot();
                pushed_snapshot = false;
                CommitTransactionCommand();
                started_xact = false;
            }
            PG_CATCH();
            {
                ErrorData *edata;
                const char *error_detail;

                MemoryContextSwitchTo(TopMemoryContext);
                edata = CopyErrorData();
                FlushErrorState();
                if (pushed_snapshot)
                {
                    PopActiveSnapshot();
                    pushed_snapshot = false;
                }
                if (started_xact)
                {
                    AbortCurrentTransaction();
                    started_xact = false;
                }
                error_detail = edata->detail_log != NULL
                    ? edata->detail_log
                    : edata->detail;
                if (error_detail != NULL && error_detail[0] != '\0')
                {
                    snprintf(
                        error_message,
                        sizeof(error_message),
                        "%s: %s",
                        edata->message != NULL
                            ? edata->message
                            : "unknown runtime error",
                        error_detail
                    );
                }
                else
                {
                    snprintf(
                        error_message,
                        sizeof(error_message),
                        "%s",
                        edata->message != NULL
                            ? edata->message
                            : "unknown runtime error"
                    );
                }
                FreeErrorData(edata);
                result_json = NULL;
            }
            PG_END_TRY();
            ii42_runtime_active_request_id = 0;
            ii42_runtime_active_worker_id =
                II42_RUNTIME_SERVICE_INVALID_WORKER_SLOT;
            MemoryContextSwitchTo(TopMemoryContext);
            MemoryContextDelete(request_context);
            request_context = NULL;
        }
#else
        snprintf(
            error_message,
            sizeof(error_message),
            "ii42 was built without ONNX Runtime CPU support"
        );
#endif

        runtime_us = (uint64) Max(
            (ii42_monotonic_ms() - runtime_started_ms) * 1000.0,
            0.0
        );

        if (ii42_runtime_service_available())
        {
            LWLockAcquire(ii42_runtime_service_lock, LW_EXCLUSIVE);
            worker = &ii42_runtime_service->workers[worker_id];
#ifdef II42_ENABLE_ONNXRUNTIME
            if (ii42_ort_session_cache.last_requested_provider[0] != '\0')
            {
                strlcpy(
                    ii42_runtime_service->provider,
                    ii42_ort_session_cache.last_requested_provider,
                    sizeof(ii42_runtime_service->provider)
                );
                strlcpy(
                    worker->provider,
                    ii42_ort_session_cache.last_requested_provider,
                    sizeof(worker->provider)
                );
            }
            if (ii42_ort_session_cache.last_active_provider[0] != '\0')
            {
                strlcpy(
                    ii42_runtime_service->active_provider,
                    ii42_ort_session_cache.last_active_provider,
                    sizeof(ii42_runtime_service->active_provider)
                );
                strlcpy(
                    worker->active_provider,
                    ii42_ort_session_cache.last_active_provider,
                    sizeof(worker->active_provider)
                );
            }
            worker->session_cache_hits = ii42_ort_session_cache.hits;
            worker->session_cache_misses = ii42_ort_session_cache.misses;
            worker->session_cache_loads = ii42_ort_session_cache.loads;
            worker->session_cache_evictions =
                ii42_ort_session_cache.evictions;
            if (error_message[0] == '\0' &&
                ii42_ort_effective_cache_size() > 0)
            {
                worker->affinity_request_kind = request_kind;
                strlcpy(
                    worker->affinity_model_path,
                    model_path,
                    sizeof(worker->affinity_model_path)
                );
            }
            else if (ii42_ort_effective_cache_size() == 0)
            {
                worker->affinity_request_kind = 0;
                worker->affinity_model_path[0] = '\0';
            }
#endif
            LWLockRelease(ii42_runtime_service_lock);
        }

        ii42_runtime_service_store_response(
            worker_id,
            request_id,
            response_slot,
            batch_count,
            runtime_us,
            result_json,
            error_message[0] == '\0' ? NULL : error_message
        );
        ii42_runtime_service_signal_workers();
        if (result_json != NULL)
        {
            pfree(result_json);
        }
    }
}

PG_FUNCTION_INFO_V1(ii42_index_checkout_manifest_internal_c);
Datum
ii42_index_checkout_manifest_internal_c(PG_FUNCTION_ARGS)
{
    char *model_path;
    char *manifest_text;
    Datum manifest;

    if (PG_ARGISNULL(0))
    {
        ereport(ERROR, (errmsg("ii42 model path is required")));
    }

    ii42_checkout_require_superuser();
    model_path = text_to_cstring(PG_GETARG_TEXT_PP(0));
    manifest_text = ii42_checkout_read_manifest_text(model_path, NULL);
    manifest = ii42_checkout_manifest_jsonb_from_text(manifest_text);
    /* Artifact bytes are verified by the runtime worker before inference. */
    ii42_checkout_validate_manifest_shape(manifest, NULL, model_path);
    PG_RETURN_DATUM(manifest);
}

PG_FUNCTION_INFO_V1(ii42_checkout_manifest_signature_internal_c);
Datum
ii42_checkout_manifest_signature_internal_c(PG_FUNCTION_ARGS)
{
    char signature[II42_CHECKOUT_SIGNATURE_HEX_LEN + 1];

    if (PG_ARGISNULL(0))
    {
        ereport(ERROR, (errmsg("ii42 checkout manifest is required")));
    }

    ii42_checkout_manifest_signature(PG_GETARG_DATUM(0), signature);
    PG_RETURN_TEXT_P(cstring_to_text(signature));
}

PG_FUNCTION_INFO_V1(ii42_index_checkout_validate_internal_c);
Datum
ii42_index_checkout_validate_internal_c(PG_FUNCTION_ARGS)
{
    char *model_path;
    char *manifest_text;
    Datum manifest;

    if (PG_ARGISNULL(0))
    {
        ereport(ERROR, (errmsg("ii42 model path is required")));
    }

    ii42_checkout_require_superuser();
    model_path = text_to_cstring(PG_GETARG_TEXT_PP(0));
    manifest_text = ii42_checkout_read_manifest_text(model_path, NULL);
    manifest = ii42_checkout_manifest_jsonb_from_text(manifest_text);
    /* Status is the authoritative deep audit, not a runtime cache lookup. */
    ii42_checkout_validation_cache_clear();
    ii42_checkout_validate_manifest(manifest, NULL, model_path);
    PG_RETURN_BOOL(true);
}

static bool
sae_tid_for_doc_ord(const SaeTidMap *map, uint32 doc_ord, Datum *datum_out)
{
    ItemPointer src;
    ItemPointerData *copy;

    if (map == NULL || doc_ord >= (uint32) map->count)
    {
        return false;
    }
    if (map->read != NULL)
    {
        copy = palloc(sizeof(*copy));
        if (!map->read(map->read_context, doc_ord, copy) ||
            !ItemPointerIsValid(copy))
        {
            pfree(copy);
            return false;
        }
        *datum_out = ItemPointerGetDatum(copy);
        return true;
    }
    if (map->datums == NULL)
    {
        return false;
    }
    if (map->nulls != NULL && map->nulls[doc_ord])
    {
        return false;
    }
    src = DatumGetItemPointer(map->datums[doc_ord]);
    copy = palloc(sizeof(*copy));
    *copy = *src;
    *datum_out = ItemPointerGetDatum(copy);
    return true;
}

static bool
sae_semantic_reader_read_raw_tid(
    void *context,
    uint32 doc_ord,
    ItemPointerData *destination
)
{
    SaeSemanticTidContext *tid_context =
        (SaeSemanticTidContext *) context;

    if (tid_context == NULL || tid_context->reader == NULL)
    {
        return false;
    }
    if (doc_ord < tid_context->base_doc_count)
    {
        return ii42_semantic_reader_read_tid(
            tid_context->reader,
            doc_ord,
            destination
        );
    }
    else
    {
        uint32 delta_index = doc_ord - tid_context->base_doc_count;
        const SaeUnifiedDeltaDocumentMeta *document;

        if (tid_context->delta_cache != NULL &&
            delta_index <
                tid_context->delta_cache->header->total_document_count)
        {
            document = sae_unified_delta_document_at(
                tid_context->delta_cache,
                delta_index
            );
            if (document == NULL)
            {
                return false;
            }
            *destination = document->heap_tid;
            return ItemPointerIsValid(destination);
        }
        if (tid_context->delta == NULL ||
            delta_index >= tid_context->delta->document_count)
        {
            return false;
        }
        *destination =
            tid_context->delta->documents[delta_index].heap_tid;
        return ItemPointerIsValid(destination);
    }
}

static bool
sae_semantic_reader_read_tid(
    void *context,
    uint32 doc_ord,
    ItemPointerData *destination
)
{
    SaeSemanticTidContext *tid_context =
        (SaeSemanticTidContext *) context;
    SaeSemanticTidCacheEntry *cache_entry;
    ItemPointerData heap_tid;
    bool call_again = false;
    bool all_dead = false;
    bool found;

    if (tid_context == NULL || tid_context->reader == NULL ||
        tid_context->fetch == NULL || tid_context->slot == NULL ||
        tid_context->snapshot == NULL)
    {
        return false;
    }
    if (tid_context->visibility_cache == NULL)
    {
        HASHCTL hash_control;

        memset(&hash_control, 0, sizeof(hash_control));
        hash_control.keysize = sizeof(uint32);
        hash_control.entrysize = sizeof(SaeSemanticTidCacheEntry);
        tid_context->visibility_cache = hash_create(
            "ii42 semantic TID visibility cache",
            128,
            &hash_control,
            HASH_ELEM | HASH_BLOBS
        );
    }
    cache_entry = hash_search(
        tid_context->visibility_cache,
        &doc_ord,
        HASH_FIND,
        &found
    );
    if (found)
    {
        if (cache_entry->visible)
        {
            *destination = cache_entry->heap_tid;
        }
        return cache_entry->visible;
    }

    if (doc_ord < tid_context->base_doc_count)
    {
        if (!ii42_semantic_reader_read_tid(
                tid_context->reader,
                doc_ord,
                &heap_tid))
        {
            return false;
        }
    }
    else
    {
        uint32 delta_index = doc_ord - tid_context->base_doc_count;
        const SaeUnifiedDeltaDocumentMeta *document;

        if (tid_context->delta_cache != NULL &&
            delta_index <
                tid_context->delta_cache->header->total_document_count)
        {
            document = sae_unified_delta_document_at(
                tid_context->delta_cache,
                delta_index
            );
            if (document == NULL)
            {
                return false;
            }
            heap_tid = document->heap_tid;
        }
        else if (tid_context->delta == NULL ||
                 delta_index >= tid_context->delta->document_count)
        {
            return false;
        }
        else
        {
            heap_tid = tid_context->delta->documents[delta_index].heap_tid;
        }
    }

    table_index_fetch_reset(tid_context->fetch);
    do
    {
        if (table_index_fetch_tuple(
                tid_context->fetch,
                &heap_tid,
                tid_context->snapshot,
                tid_context->slot,
                &call_again,
                &all_dead))
        {
            if (ItemPointerIsValid(&tid_context->slot->tts_tid))
            {
                *destination = tid_context->slot->tts_tid;
            }
            else
            {
                *destination = heap_tid;
            }
            cache_entry = hash_search(
                tid_context->visibility_cache,
                &doc_ord,
                HASH_ENTER,
                &found
            );
            cache_entry->heap_tid = *destination;
            cache_entry->visible = true;
            ExecClearTuple(tid_context->slot);
            return true;
        }
        ExecClearTuple(tid_context->slot);
    } while (call_again);

    cache_entry = hash_search(
        tid_context->visibility_cache,
        &doc_ord,
        HASH_ENTER,
        &found
    );
    ItemPointerSetInvalid(&cache_entry->heap_tid);
    cache_entry->visible = false;
    return false;
}

static bool
sae_doc_visible(const SaeTidMap *map, uint32 doc_ord)
{
    ItemPointerData visible_tid;

    if (map == NULL)
    {
        return true;
    }
    if (doc_ord >= (uint32) map->count)
    {
        return false;
    }
    if (map->read != NULL)
    {
        return map->read(map->read_context, doc_ord, &visible_tid);
    }
    if (map->datums == NULL)
    {
        return true;
    }
    if (map->nulls != NULL && map->nulls[doc_ord])
    {
        return false;
    }
    return true;
}

static void
sae_emit_candidate_row(
    Tuplestorestate *tupstore,
    TupleDesc tupdesc,
    const SaeCandidateResult *result,
    const SaeTidMap *tid_map,
    uint32 rank,
    uint64 memory_bytes)
{
    const SaeScoreRow *row = &result->rows[rank];
    Datum values[SBMX_CANDIDATE_RESULT_COLS];
    bool nulls[SBMX_CANDIDATE_RESULT_COLS] = {false};
    Datum tid_datum;

    values[0] = Int32GetDatum((int32) rank + 1);
    if (sae_tid_for_doc_ord(tid_map, row->doc_ord, &tid_datum))
    {
        values[1] = tid_datum;
    }
    else
    {
        nulls[1] = true;
        values[1] = (Datum) 0;
    }
    values[2] = Int32GetDatum((int32) row->doc_ord);
    values[3] = Float8GetDatum(row->score);
    values[4] =
        Int32GetDatum((int32) result->trace.selected_terms);
    values[5] =
        Int32GetDatum((int32) result->trace.candidate_docs);
    values[6] =
        Int32GetDatum((int32) result->trace.scored_docs);
    values[7] = Int64GetDatum(
        (int64) result->trace.generator_entry_visits);
    values[8] = Int64GetDatum(
        (int64) result->trace.generator_decoded_postings);
    values[9] =
        Int64GetDatum((int64) result->trace.candidate_postings);
    values[10] =
        Int64GetDatum((int64) result->trace.rerank_binary_steps);
    values[11] =
        Int64GetDatum((int64) result->trace.rerank_slice_hits);
    values[12] =
        Int64GetDatum((int64) result->trace.rerank_score_terms);
    values[13] =
        Int64GetDatum((int64) result->trace.rerank_doc_terms);
    values[14] = Int64GetDatum((int64) memory_bytes);
    values[15] = Int64GetDatum(
        (int64) result->trace.overlay_full_scan_calls);
    values[16] = Int64GetDatum(
        (int64) result->trace.overlay_base_docs_scanned);
    values[17] = Int64GetDatum(
        (int64) result->trace.overlay_delta_docs_scanned);
    values[18] =
        Int64GetDatum((int64) result->trace.delta_cache_builds);
    values[19] =
        Int64GetDatum((int64) result->trace.delta_cache_hits);
    values[20] =
        Int64GetDatum((int64) result->trace.delta_cache_misses);
    values[21] = Int64GetDatum(
        (int64) result->trace.delta_cache_decoded_postings);
    tuplestore_putvalues(tupstore, tupdesc, values, nulls);
}


PG_FUNCTION_INFO_V1(ii42_index_semantic_query_internal);

static int
sae_compare_item_pointer_data(
    const ItemPointerData *left,
    const ItemPointerData *right
)
{
    BlockNumber left_block = ItemPointerGetBlockNumberNoCheck(left);
    BlockNumber right_block = ItemPointerGetBlockNumberNoCheck(right);
    OffsetNumber left_offset;
    OffsetNumber right_offset;

    if (left_block < right_block)
    {
        return -1;
    }
    if (left_block > right_block)
    {
        return 1;
    }
    left_offset = ItemPointerGetOffsetNumberNoCheck(left);
    right_offset = ItemPointerGetOffsetNumberNoCheck(right);
    if (left_offset < right_offset)
    {
        return -1;
    }
    if (left_offset > right_offset)
    {
        return 1;
    }
    return 0;
}

static int
sae_compare_unified_live_doc(const void *left_ptr, const void *right_ptr)
{
    const SaeUnifiedLiveDoc *left = left_ptr;
    const SaeUnifiedLiveDoc *right = right_ptr;

    return sae_compare_item_pointer_data(&left->heap_tid, &right->heap_tid);
}

static int
sae_compare_unified_semantic_pair(
    const void *left_ptr,
    const void *right_ptr
)
{
    const SaeUnifiedSemanticPair *left = left_ptr;
    const SaeUnifiedSemanticPair *right = right_ptr;

    if (left->impact > right->impact)
    {
        return -1;
    }
    if (left->impact < right->impact)
    {
        return 1;
    }
    if (left->atom_id < right->atom_id)
    {
        return -1;
    }
    if (left->atom_id > right->atom_id)
    {
        return 1;
    }
    return 0;
}

static int
sae_compare_unified_extra_candidate(
    const void *left_ptr,
    const void *right_ptr
)
{
    const SaeUnifiedExtraCandidate *left = left_ptr;
    const SaeUnifiedExtraCandidate *right = right_ptr;
    int tid_comparison;

    if (left->impact > right->impact)
    {
        return -1;
    }
    if (left->impact < right->impact)
    {
        return 1;
    }
    tid_comparison = sae_compare_item_pointer_data(
        &left->heap_tid,
        &right->heap_tid
    );
    if (tid_comparison != 0)
    {
        return tid_comparison;
    }
    if (left->atom_id < right->atom_id)
    {
        return -1;
    }
    if (left->atom_id > right->atom_id)
    {
        return 1;
    }
    return 0;
}

static int
sae_compare_unified_head_candidate(
    const void *left_ptr,
    const void *right_ptr
)
{
    const SaeUnifiedHeadCandidate *left = left_ptr;
    const SaeUnifiedHeadCandidate *right = right_ptr;

    if (left->impact > right->impact)
    {
        return -1;
    }
    if (left->impact < right->impact)
    {
        return 1;
    }
    if (left->live_doc_ord < right->live_doc_ord)
    {
        return -1;
    }
    if (left->live_doc_ord > right->live_doc_ord)
    {
        return 1;
    }
    return 0;
}

static int
sae_compare_unified_scored_doc(
    const void *left_ptr,
    const void *right_ptr
)
{
    const SaeUnifiedScoredDoc *left = left_ptr;
    const SaeUnifiedScoredDoc *right = right_ptr;

    if (left->score > right->score)
    {
        return -1;
    }
    if (left->score < right->score)
    {
        return 1;
    }
    if (left->live_doc_ord < right->live_doc_ord)
    {
        return -1;
    }
    if (left->live_doc_ord > right->live_doc_ord)
    {
        return 1;
    }
    return 0;
}

static int
sae_compare_uint32_value(const void *left_ptr, const void *right_ptr)
{
    uint32 left = *(const uint32 *) left_ptr;
    uint32 right = *(const uint32 *) right_ptr;

    if (left < right)
    {
        return -1;
    }
    if (left > right)
    {
        return 1;
    }
    return 0;
}

static int
sae_compare_delta_lexical_posting(
    const void *left_ptr,
    const void *right_ptr
)
{
    const SaeUnifiedDeltaLexicalPosting *left = left_ptr;
    const SaeUnifiedDeltaLexicalPosting *right = right_ptr;

    if (left->atom_id < right->atom_id)
    {
        return -1;
    }
    if (left->atom_id > right->atom_id)
    {
        return 1;
    }
    if (left->delta_index < right->delta_index)
    {
        return -1;
    }
    if (left->delta_index > right->delta_index)
    {
        return 1;
    }
    return 0;
}

static int
sae_compare_delta_semantic_posting(
    const void *left_ptr,
    const void *right_ptr
)
{
    const SaeUnifiedDeltaSemanticPosting *left = left_ptr;
    const SaeUnifiedDeltaSemanticPosting *right = right_ptr;
    int tid_comparison;

    if (left->atom_id < right->atom_id)
    {
        return -1;
    }
    if (left->atom_id > right->atom_id)
    {
        return 1;
    }
    if (left->local_rank < right->local_rank)
    {
        return -1;
    }
    if (left->local_rank > right->local_rank)
    {
        return 1;
    }
    if (left->impact > right->impact)
    {
        return -1;
    }
    if (left->impact < right->impact)
    {
        return 1;
    }
    tid_comparison = sae_compare_item_pointer_data(
        &left->heap_tid,
        &right->heap_tid
    );
    if (tid_comparison != 0)
    {
        return tid_comparison;
    }
    return 0;
}

static int
sae_compare_delta_rank_candidate(
    const void *left_ptr,
    const void *right_ptr
)
{
    const SaeUnifiedDeltaRankCandidate *left = left_ptr;
    const SaeUnifiedDeltaRankCandidate *right = right_ptr;

    if (left->local_rank < right->local_rank)
    {
        return -1;
    }
    if (left->local_rank > right->local_rank)
    {
        return 1;
    }
    return sae_compare_unified_extra_candidate(
        &left->candidate,
        &right->candidate
    );
}

static int
sae_compare_base_semantic_addition(
    const void *left_ptr,
    const void *right_ptr
)
{
    const SaeUnifiedBaseSemanticAddition *left = left_ptr;
    const SaeUnifiedBaseSemanticAddition *right = right_ptr;

    if (left->candidate.atom_id < right->candidate.atom_id)
    {
        return -1;
    }
    if (left->candidate.atom_id > right->candidate.atom_id)
    {
        return 1;
    }
    return sae_compare_unified_extra_candidate(
        &left->candidate,
        &right->candidate
    );
}

static int
sae_compare_posting_candidate(
    const void *left_ptr,
    const void *right_ptr
)
{
    const SaeUnifiedPostingCandidate *left = left_ptr;
    const SaeUnifiedPostingCandidate *right = right_ptr;
    int tid_comparison;

    if (left->impact > right->impact)
    {
        return -1;
    }
    if (left->impact < right->impact)
    {
        return 1;
    }
    tid_comparison = sae_compare_item_pointer_data(
        &left->heap_tid,
        &right->heap_tid
    );
    if (tid_comparison != 0)
    {
        return tid_comparison;
    }
    if (left->doc_ord < right->doc_ord)
    {
        return -1;
    }
    if (left->doc_ord > right->doc_ord)
    {
        return 1;
    }
    return 0;
}

static int
sae_compare_final_score(const void *left_ptr, const void *right_ptr)
{
    const SaeUnifiedFinalScore *left = left_ptr;
    const SaeUnifiedFinalScore *right = right_ptr;
    int tid_comparison;

    if (left->score > right->score)
    {
        return -1;
    }
    if (left->score < right->score)
    {
        return 1;
    }
    tid_comparison = sae_compare_item_pointer_data(
        &left->heap_tid,
        &right->heap_tid
    );
    if (tid_comparison != 0)
    {
        return tid_comparison;
    }
    if (left->doc_ord < right->doc_ord)
    {
        return -1;
    }
    if (left->doc_ord > right->doc_ord)
    {
        return 1;
    }
    return 0;
}

static void
sae_unified_final_score_heap_sift(
    SaeUnifiedFinalScore *scores,
    uint32 score_count,
    uint32 root
)
{
    for (;;)
    {
        uint32 best = root;
        uint32 left = root * 2u + 1u;
        uint32 right = left + 1u;

        if (left < score_count &&
            sae_compare_final_score(
                &scores[left],
                &scores[best]) < 0)
        {
            best = left;
        }
        if (right < score_count &&
            sae_compare_final_score(
                &scores[right],
                &scores[best]) < 0)
        {
            best = right;
        }
        if (best == root)
        {
            return;
        }
        {
            SaeUnifiedFinalScore swap = scores[root];

            scores[root] = scores[best];
            scores[best] = swap;
        }
        root = best;
    }
}

static uint32
sae_select_visible_top_unified_scores(
    SaeUnifiedFinalScore *scores,
    uint32 score_count,
    const SaeTidMap *visible_map,
    uint32 top_k,
    SaeScoreRow *rows
)
{
    uint32 heap_count = score_count;
    uint32 selected_count = 0;

    for (uint32 parent = heap_count / 2u; parent > 0; parent--)
    {
        sae_unified_final_score_heap_sift(
            scores,
            heap_count,
            parent - 1u
        );
    }
    while (heap_count > 0 && selected_count < top_k)
    {
        SaeUnifiedFinalScore best = scores[0];

        heap_count--;
        if (heap_count > 0)
        {
            scores[0] = scores[heap_count];
            sae_unified_final_score_heap_sift(
                scores,
                heap_count,
                0
            );
        }
        if (!sae_doc_visible(visible_map, best.doc_ord))
        {
            continue;
        }
        rows[selected_count].doc_ord = best.doc_ord;
        rows[selected_count].score = best.score;
        selected_count++;
    }
    return selected_count;
}

static bool
sae_uint32_sorted_contains(
    const uint32 *values,
    uint32 count,
    uint32 target
)
{
    uint32 low = 0;
    uint32 high = count;

    while (low < high)
    {
        uint32 middle = low + (high - low) / 2u;

        if (values[middle] < target)
        {
            low = middle + 1u;
        }
        else
        {
            high = middle;
        }
    }
    return low < count && values[low] == target;
}

static bool
sae_unified_delta_record_visible(
    TransactionId record_xid,
    Snapshot snapshot,
    bool *known_out
)
{
    if (known_out != NULL)
    {
        *known_out = true;
    }
    if (!TransactionIdIsValid(record_xid))
    {
        if (known_out != NULL)
        {
            *known_out = false;
        }
        /*
         * Version-2 delta headers left these aligned bytes zeroed. Preserve
         * read compatibility, then force a snapshot-local rebuild before
         * such a cache can answer a query.
         */
        return true;
    }
    if (record_xid == FrozenTransactionId)
    {
        return true;
    }
    if (record_xid == BootstrapTransactionId)
    {
        return false;
    }
    if (!TransactionIdIsNormal(record_xid))
    {
        return true;
    }
    if (TransactionIdIsCurrentTransactionId(record_xid))
    {
        return true;
    }
    if (snapshot != NULL && XidInMVCCSnapshot(record_xid, snapshot))
    {
        return false;
    }
    return ii42_unified_delta_record_maybe_committed(record_xid);
}

static Size
sae_unified_delta_cache_layout(
    uint32 document_count,
    uint32 tombstone_count,
    uint32 unique_tombstone_count,
    uint32 max_semantic_rank,
    uint32 lexical_posting_count,
    uint32 semantic_posting_count,
    uint32 rank_candidate_count,
    uint32 lexical_head_patch_count,
    uint32 lexical_head_candidate_count,
    uint32 semantic_addition_count,
    Size *live_documents_offset,
    Size *live_heap_tids_offset,
    Size *tombstone_doc_ords_offset,
    Size *tombstone_records_offset,
    Size *semantic_rank_counts_offset,
    Size *documents_offset,
    Size *lexical_values_offset,
    Size *semantic_values_offset,
    Size *lexical_postings_offset,
    Size *semantic_postings_offset,
    Size *rank_candidates_offset,
    Size *lexical_head_patches_offset,
    Size *lexical_head_candidates_offset,
    Size *semantic_additions_offset
)
{
    Size cursor = MAXALIGN(sizeof(SaeUnifiedDeltaCacheHeader));

    *live_documents_offset = cursor;
    cursor = sae_resident_add_size(
        cursor,
        sae_resident_mul_size(
            (Size) document_count,
            sizeof(bool)
        )
    );
    cursor = MAXALIGN(cursor);
    *live_heap_tids_offset = cursor;
    cursor = sae_resident_add_size(
        cursor,
        sae_resident_mul_size(
            (Size) document_count,
            sizeof(ItemPointerData)
        )
    );
    cursor = MAXALIGN(cursor);
    *tombstone_doc_ords_offset = cursor;
    cursor = sae_resident_add_size(
        cursor,
        sae_resident_mul_size(
            (Size) unique_tombstone_count,
            sizeof(uint32)
        )
    );
    cursor = MAXALIGN(cursor);
    *tombstone_records_offset = cursor;
    cursor = sae_resident_add_size(
        cursor,
        sae_resident_mul_size(
            (Size) tombstone_count,
            sizeof(SaeUnifiedDeltaTombstoneMeta)
        )
    );
    cursor = MAXALIGN(cursor);
    *semantic_rank_counts_offset = cursor;
    cursor = sae_resident_add_size(
        cursor,
        sae_resident_mul_size(
            (Size) max_semantic_rank,
            sizeof(uint64)
        )
    );
    cursor = MAXALIGN(cursor);
    *documents_offset = cursor;
    cursor = sae_resident_add_size(
        cursor,
        sae_resident_mul_size(
            (Size) document_count,
            sizeof(SaeUnifiedDeltaDocumentMeta)
        )
    );
    cursor = MAXALIGN(cursor);
    *lexical_values_offset = cursor;
    cursor = sae_resident_add_size(
        cursor,
        sae_resident_mul_size(
            (Size) lexical_posting_count,
            sizeof(SaeUnifiedDeltaLexicalValue)
        )
    );
    cursor = MAXALIGN(cursor);
    *semantic_values_offset = cursor;
    cursor = sae_resident_add_size(
        cursor,
        sae_resident_mul_size(
            (Size) semantic_posting_count,
            sizeof(SaeUnifiedDeltaSemanticValue)
        )
    );
    cursor = MAXALIGN(cursor);
    *lexical_postings_offset = cursor;
    cursor = sae_resident_add_size(
        cursor,
        sae_resident_mul_size(
            (Size) lexical_posting_count,
            sizeof(SaeUnifiedDeltaLexicalPosting)
        )
    );
    cursor = MAXALIGN(cursor);
    *semantic_postings_offset = cursor;
    cursor = sae_resident_add_size(
        cursor,
        sae_resident_mul_size(
            (Size) semantic_posting_count,
            sizeof(SaeUnifiedDeltaSemanticPosting)
        )
    );
    cursor = MAXALIGN(cursor);
    *rank_candidates_offset = cursor;
    cursor = sae_resident_add_size(
        cursor,
        sae_resident_mul_size(
            (Size) rank_candidate_count,
            sizeof(SaeUnifiedDeltaRankCandidate)
        )
    );
    cursor = MAXALIGN(cursor);
    *lexical_head_patches_offset = cursor;
    cursor = sae_resident_add_size(
        cursor,
        sae_resident_mul_size(
            (Size) lexical_head_patch_count,
            sizeof(SaeUnifiedDeltaLexicalHeadPatch)
        )
    );
    cursor = MAXALIGN(cursor);
    *lexical_head_candidates_offset = cursor;
    cursor = sae_resident_add_size(
        cursor,
        sae_resident_mul_size(
            (Size) lexical_head_candidate_count,
            sizeof(SaeUnifiedDeltaLexicalHeadCandidate)
        )
    );
    cursor = MAXALIGN(cursor);
    *semantic_additions_offset = cursor;
    cursor = sae_resident_add_size(
        cursor,
        sae_resident_mul_size(
            (Size) semantic_addition_count,
            sizeof(SaeUnifiedBaseSemanticAddition)
        )
    );
    return MAXALIGN(cursor);
}

static bool
sae_unified_delta_cache_view_init(
    const void *block,
    Size block_size,
    const Ii42UnifiedDeltaIdentity *identity,
    SaeUnifiedDeltaCache *cache
)
{
    const SaeUnifiedDeltaCacheHeader *header;
    Size live_documents_offset;
    Size live_heap_tids_offset;
    Size tombstone_doc_ords_offset;
    Size tombstone_records_offset;
    Size semantic_rank_counts_offset;
    Size documents_offset;
    Size lexical_values_offset;
    Size semantic_values_offset;
    Size lexical_postings_offset;
    Size semantic_postings_offset;
    Size rank_candidates_offset;
    Size lexical_head_patches_offset;
    Size lexical_head_candidates_offset;
    Size semantic_additions_offset;
    Size expected_size;

    memset(cache, 0, sizeof(*cache));
    cache->shared_lease = -1;
    if (block == NULL ||
        block_size < sizeof(SaeUnifiedDeltaCacheHeader))
    {
        return false;
    }
    header = block;
    if (header->magic != SAE_UNIFIED_DELTA_CACHE_MAGIC ||
        header->version != SAE_UNIFIED_DELTA_CACHE_VERSION ||
        header->reserved != 0 ||
        header->reserved_flags != 0 ||
        header->total_size != (uint64) block_size ||
        header->payload_base_bytes > header->payload_bytes ||
        (identity != NULL &&
         header->record_count != identity->delta_record_count) ||
        header->record_base_count > header->record_count ||
        header->segment_record_count !=
            header->record_count - header->record_base_count ||
        header->document_base_count > header->total_document_count ||
        header->document_count !=
            header->total_document_count -
                header->document_base_count ||
        header->scan_end_offset == 0 ||
        header->scan_end_offset >
            BLCKSZ - SizeOfPageHeaderData ||
        header->segment_count == 0 ||
        header->segment_count >
            II42_UNIFIED_DELTA_CACHE_MAX_SEGMENTS ||
        header->exact_head_rebuild > 1u ||
        (header->segment_count == 1u &&
         (header->record_base_count != 0 ||
          header->document_base_count != 0 ||
          header->payload_base_bytes != 0 ||
          header->exact_head_rebuild != 0)) ||
        (header->segment_count > 1u &&
         (header->record_base_count == 0 ||
          header->exact_head_rebuild == 0)) ||
        header->rank_candidate_count !=
            header->semantic_posting_count ||
        header->active_document_count > header->document_count ||
        header->unique_tombstone_count > header->tombstone_count ||
        header->max_semantic_rank >
            header->semantic_posting_count)
    {
        return false;
    }
    expected_size = sae_unified_delta_cache_layout(
        header->document_count,
        header->tombstone_count,
        header->unique_tombstone_count,
        header->max_semantic_rank,
        header->lexical_posting_count,
        header->semantic_posting_count,
        header->rank_candidate_count,
        header->lexical_head_patch_count,
        header->lexical_head_candidate_count,
        header->semantic_addition_count,
        &live_documents_offset,
        &live_heap_tids_offset,
        &tombstone_doc_ords_offset,
        &tombstone_records_offset,
        &semantic_rank_counts_offset,
        &documents_offset,
        &lexical_values_offset,
        &semantic_values_offset,
        &lexical_postings_offset,
        &semantic_postings_offset,
        &rank_candidates_offset,
        &lexical_head_patches_offset,
        &lexical_head_candidates_offset,
        &semantic_additions_offset
    );
    if (expected_size != block_size ||
        header->live_documents_offset !=
            (uint64) live_documents_offset ||
        header->live_heap_tids_offset !=
            (uint64) live_heap_tids_offset ||
        header->tombstone_doc_ords_offset !=
            (uint64) tombstone_doc_ords_offset ||
        header->tombstone_records_offset !=
            (uint64) tombstone_records_offset ||
        header->semantic_rank_counts_offset !=
            (uint64) semantic_rank_counts_offset ||
        header->documents_offset != (uint64) documents_offset ||
        header->lexical_values_offset !=
            (uint64) lexical_values_offset ||
        header->semantic_values_offset !=
            (uint64) semantic_values_offset ||
        header->lexical_postings_offset !=
            (uint64) lexical_postings_offset ||
        header->semantic_postings_offset !=
            (uint64) semantic_postings_offset ||
        header->rank_candidates_offset !=
            (uint64) rank_candidates_offset ||
        header->lexical_head_patches_offset !=
            (uint64) lexical_head_patches_offset ||
        header->lexical_head_candidates_offset !=
            (uint64) lexical_head_candidates_offset ||
        header->semantic_additions_offset !=
            (uint64) semantic_additions_offset ||
        header->semantic_head_monotonic > 1u ||
        (!header->semantic_head_monotonic &&
         header->semantic_addition_count > 0))
    {
        return false;
    }

    cache->header = header;
    cache->live_documents =
        (const bool *)
            ((const char *) block + live_documents_offset);
    cache->live_heap_tids =
        (const ItemPointerData *)
            ((const char *) block + live_heap_tids_offset);
    cache->tombstone_doc_ords =
        (const uint32 *)
            ((const char *) block + tombstone_doc_ords_offset);
    cache->tombstone_records =
        (const SaeUnifiedDeltaTombstoneMeta *)
            ((const char *) block + tombstone_records_offset);
    cache->semantic_rank_counts =
        (const uint64 *)
            ((const char *) block + semantic_rank_counts_offset);
    cache->documents =
        (const SaeUnifiedDeltaDocumentMeta *)
            ((const char *) block + documents_offset);
    cache->lexical_values =
        (const SaeUnifiedDeltaLexicalValue *)
            ((const char *) block + lexical_values_offset);
    cache->semantic_values =
        (const SaeUnifiedDeltaSemanticValue *)
            ((const char *) block + semantic_values_offset);
    cache->lexical_postings =
        (const SaeUnifiedDeltaLexicalPosting *)
            ((const char *) block + lexical_postings_offset);
    cache->lexical_posting_count = header->lexical_posting_count;
    cache->semantic_postings =
        (const SaeUnifiedDeltaSemanticPosting *)
            ((const char *) block + semantic_postings_offset);
    cache->semantic_posting_count = header->semantic_posting_count;
    cache->rank_candidates =
        (const SaeUnifiedDeltaRankCandidate *)
            ((const char *) block + rank_candidates_offset);
    cache->rank_candidate_count = header->rank_candidate_count;
    cache->lexical_head_patches =
        (const SaeUnifiedDeltaLexicalHeadPatch *)
            ((const char *) block + lexical_head_patches_offset);
    cache->lexical_head_patch_count =
        header->lexical_head_patch_count;
    cache->lexical_head_candidates =
        (const SaeUnifiedDeltaLexicalHeadCandidate *)
            ((const char *) block + lexical_head_candidates_offset);
    cache->lexical_head_candidate_count =
        header->lexical_head_candidate_count;
    cache->semantic_additions =
        (const SaeUnifiedBaseSemanticAddition *)
            ((const char *) block + semantic_additions_offset);
    cache->semantic_addition_count = header->semantic_addition_count;
    cache->semantic_head_monotonic =
        header->semantic_head_monotonic != 0;
    cache->max_semantic_rank = header->max_semantic_rank;
    cache->block_size = block_size;
    for (uint32 i = 0; i < header->document_count; i++)
    {
        if (cache->documents[i].record_visible > 1u ||
            cache->documents[i].reserved != 0 ||
            (cache->documents[i].flags &
                ~II42_UNIFIED_DELTA_FLAG_KNOWN_MASK) != 0 ||
            (((cache->documents[i].flags &
                    II42_UNIFIED_DELTA_FLAG_SEMANTIC_PENDING) != 0) !=
                (cache->documents[i].pending_since != 0)))
        {
            return false;
        }
    }
    for (uint32 i = 0; i < header->tombstone_count; i++)
    {
        if (cache->tombstone_records[i].record_visible > 1u ||
            cache->tombstone_records[i].reserved[0] != 0 ||
            cache->tombstone_records[i].reserved[1] != 0 ||
            cache->tombstone_records[i].reserved[2] != 0)
        {
            return false;
        }
    }
    for (uint32 i = 0; i < cache->lexical_head_patch_count; i++)
    {
        const SaeUnifiedDeltaLexicalHeadPatch *patch =
            &cache->lexical_head_patches[i];
        uint64 patch_end =
            (uint64) patch->candidate_start +
                (uint64) patch->candidate_count;

        if ((i > 0 &&
             cache->lexical_head_patches[i - 1u].atom_id >=
                patch->atom_id) ||
            patch_end > cache->lexical_head_candidate_count)
        {
            return false;
        }
    }
    return true;
}

static bool
sae_unified_delta_cache_shared_view_init(
    const void *block,
    Size block_size,
    const Ii42UnifiedDeltaIdentity *identity,
    int shared_lease,
    SaeUnifiedDeltaCache *cache
)
{
    SaeUnifiedDeltaCache *child;

    if (shared_lease < 0 ||
        !sae_unified_delta_cache_view_init(
            block,
            block_size,
            identity,
            cache))
    {
        return false;
    }
    cache->shared_lease = shared_lease;
    child = cache;
    while (child->header->segment_count > 1u)
    {
        const void *parent_payload = NULL;
        Size parent_payload_size = 0;
        int parent_lease = -1;
        SaeUnifiedDeltaCache *parent;

        if (!ii42_unified_delta_shared_resolve_parent(
                child->shared_lease,
                &parent_payload,
                &parent_payload_size,
                &parent_lease))
        {
            cache->shared_lease = -1;
            sae_unified_delta_cache_free(cache);
            return false;
        }
        parent = palloc0(sizeof(*parent));
        if (!sae_unified_delta_cache_view_init(
                parent_payload,
                parent_payload_size,
                NULL,
                parent))
        {
            ii42_unified_delta_shared_release(parent_lease);
            pfree(parent);
            cache->shared_lease = -1;
            sae_unified_delta_cache_free(cache);
            return false;
        }
        parent->shared_lease = parent_lease;
        if (child->header->record_base_count !=
                parent->header->record_count ||
            child->header->payload_base_bytes !=
                parent->header->payload_bytes ||
            child->header->document_base_count !=
                parent->header->total_document_count ||
            child->header->segment_count !=
                parent->header->segment_count + 1u)
        {
            sae_unified_delta_cache_free(parent);
            pfree(parent);
            cache->shared_lease = -1;
            sae_unified_delta_cache_free(cache);
            return false;
        }
        child->parent = parent;
        child = parent;
    }
    if (child->header->record_base_count != 0 ||
        child->header->document_base_count != 0 ||
        child->header->payload_base_bytes != 0)
    {
        cache->shared_lease = -1;
        sae_unified_delta_cache_free(cache);
        return false;
    }
    return true;
}

static const SaeUnifiedDeltaDocumentMeta *
sae_unified_delta_document_at(
    const SaeUnifiedDeltaCache *cache,
    uint32 delta_index
)
{
    const SaeUnifiedDeltaCache *segment;

    for (segment = cache; segment != NULL; segment = segment->parent)
    {
        uint32 base = segment->header->document_base_count;
        uint32 count = segment->header->document_count;

        if (delta_index >= base && delta_index - base < count)
        {
            return &segment->documents[delta_index - base];
        }
    }
    return NULL;
}

static const SaeUnifiedDeltaCache *
sae_unified_delta_document_segment(
    const SaeUnifiedDeltaCache *cache,
    uint32 delta_index,
    uint32 *local_index_out
)
{
    const SaeUnifiedDeltaCache *segment;

    for (segment = cache; segment != NULL; segment = segment->parent)
    {
        uint32 base = segment->header->document_base_count;
        uint32 count = segment->header->document_count;

        if (delta_index >= base && delta_index - base < count)
        {
            if (local_index_out != NULL)
            {
                *local_index_out = delta_index - base;
            }
            return segment;
        }
    }
    return NULL;
}

static uint32
sae_unified_delta_max_semantic_rank(
    const SaeUnifiedDeltaCache *cache
)
{
    uint32 max_rank = 0;

    for (const SaeUnifiedDeltaCache *segment = cache;
         segment != NULL;
         segment = segment->parent)
    {
        max_rank = Max(max_rank, segment->max_semantic_rank);
    }
    return max_rank;
}

static void
sae_unified_delta_cache_expand_lexical_heads(
    const Ii42UnifiedDeltaIdentity *identity,
    SaeUnifiedDeltaCache *cache,
    const SaeUnifiedDeltaLexicalHeadPatch *patches,
    uint32 patch_count,
    const SaeUnifiedDeltaLexicalHeadCandidate *candidates,
    uint32 candidate_count
)
{
    const SaeUnifiedDeltaCacheHeader *old_header = cache->header;
    SaeUnifiedDeltaCacheHeader *new_header;
    SaeUnifiedDeltaCache expanded;
    void *old_block = cache->owned_block;
    void *new_block;
    Size live_documents_offset;
    Size live_heap_tids_offset;
    Size tombstone_doc_ords_offset;
    Size tombstone_records_offset;
    Size semantic_rank_counts_offset;
    Size documents_offset;
    Size lexical_values_offset;
    Size semantic_values_offset;
    Size lexical_postings_offset;
    Size semantic_postings_offset;
    Size rank_candidates_offset;
    Size lexical_head_patches_offset;
    Size lexical_head_candidates_offset;
    Size semantic_additions_offset;
    Size new_size;

    if (old_block == NULL || cache->shared_lease >= 0 ||
        old_header == NULL)
    {
        sae_payload_error("unified delta cache cannot be expanded");
    }
    if (patch_count == 0 && candidate_count > 0)
    {
        sae_payload_error("unified lexical head patch counts diverged");
    }
    new_size = sae_unified_delta_cache_layout(
        old_header->document_count,
        old_header->tombstone_count,
        old_header->unique_tombstone_count,
        old_header->max_semantic_rank,
        old_header->lexical_posting_count,
        old_header->semantic_posting_count,
        old_header->rank_candidate_count,
        patch_count,
        candidate_count,
        old_header->semantic_addition_count,
        &live_documents_offset,
        &live_heap_tids_offset,
        &tombstone_doc_ords_offset,
        &tombstone_records_offset,
        &semantic_rank_counts_offset,
        &documents_offset,
        &lexical_values_offset,
        &semantic_values_offset,
        &lexical_postings_offset,
        &semantic_postings_offset,
        &rank_candidates_offset,
        &lexical_head_patches_offset,
        &lexical_head_candidates_offset,
        &semantic_additions_offset
    );
    if (new_size > MaxAllocSize)
    {
        sae_payload_error("unified lexical head patches are too large");
    }
    new_block = palloc0(new_size);
    new_header = new_block;
    *new_header = *old_header;
    new_header->total_size = (uint64) new_size;
    new_header->lexical_head_patch_count = patch_count;
    new_header->lexical_head_candidate_count = candidate_count;
    new_header->live_documents_offset =
        (uint64) live_documents_offset;
    new_header->live_heap_tids_offset =
        (uint64) live_heap_tids_offset;
    new_header->tombstone_doc_ords_offset =
        (uint64) tombstone_doc_ords_offset;
    new_header->tombstone_records_offset =
        (uint64) tombstone_records_offset;
    new_header->semantic_rank_counts_offset =
        (uint64) semantic_rank_counts_offset;
    new_header->documents_offset = (uint64) documents_offset;
    new_header->lexical_values_offset =
        (uint64) lexical_values_offset;
    new_header->semantic_values_offset =
        (uint64) semantic_values_offset;
    new_header->lexical_postings_offset =
        (uint64) lexical_postings_offset;
    new_header->semantic_postings_offset =
        (uint64) semantic_postings_offset;
    new_header->rank_candidates_offset =
        (uint64) rank_candidates_offset;
    new_header->lexical_head_patches_offset =
        (uint64) lexical_head_patches_offset;
    new_header->lexical_head_candidates_offset =
        (uint64) lexical_head_candidates_offset;
    new_header->semantic_additions_offset =
        (uint64) semantic_additions_offset;

#define SAE_COPY_DELTA_CACHE_SECTION(destination, source, count, type) \
    do \
    { \
        if ((count) > 0) \
        { \
            memcpy( \
                (char *) new_block + (destination), \
                (source), \
                (Size) (count) * sizeof(type) \
            ); \
        } \
    } while (0)

    SAE_COPY_DELTA_CACHE_SECTION(
        live_documents_offset,
        cache->live_documents,
        old_header->document_count,
        bool
    );
    SAE_COPY_DELTA_CACHE_SECTION(
        live_heap_tids_offset,
        cache->live_heap_tids,
        old_header->document_count,
        ItemPointerData
    );
    SAE_COPY_DELTA_CACHE_SECTION(
        tombstone_doc_ords_offset,
        cache->tombstone_doc_ords,
        old_header->unique_tombstone_count,
        uint32
    );
    SAE_COPY_DELTA_CACHE_SECTION(
        tombstone_records_offset,
        cache->tombstone_records,
        old_header->tombstone_count,
        SaeUnifiedDeltaTombstoneMeta
    );
    SAE_COPY_DELTA_CACHE_SECTION(
        semantic_rank_counts_offset,
        cache->semantic_rank_counts,
        old_header->max_semantic_rank,
        uint64
    );
    SAE_COPY_DELTA_CACHE_SECTION(
        documents_offset,
        cache->documents,
        old_header->document_count,
        SaeUnifiedDeltaDocumentMeta
    );
    SAE_COPY_DELTA_CACHE_SECTION(
        lexical_values_offset,
        cache->lexical_values,
        old_header->lexical_posting_count,
        SaeUnifiedDeltaLexicalValue
    );
    SAE_COPY_DELTA_CACHE_SECTION(
        semantic_values_offset,
        cache->semantic_values,
        old_header->semantic_posting_count,
        SaeUnifiedDeltaSemanticValue
    );
    SAE_COPY_DELTA_CACHE_SECTION(
        lexical_postings_offset,
        cache->lexical_postings,
        old_header->lexical_posting_count,
        SaeUnifiedDeltaLexicalPosting
    );
    SAE_COPY_DELTA_CACHE_SECTION(
        semantic_postings_offset,
        cache->semantic_postings,
        old_header->semantic_posting_count,
        SaeUnifiedDeltaSemanticPosting
    );
    SAE_COPY_DELTA_CACHE_SECTION(
        rank_candidates_offset,
        cache->rank_candidates,
        old_header->rank_candidate_count,
        SaeUnifiedDeltaRankCandidate
    );
    SAE_COPY_DELTA_CACHE_SECTION(
        lexical_head_patches_offset,
        patches,
        patch_count,
        SaeUnifiedDeltaLexicalHeadPatch
    );
    SAE_COPY_DELTA_CACHE_SECTION(
        lexical_head_candidates_offset,
        candidates,
        candidate_count,
        SaeUnifiedDeltaLexicalHeadCandidate
    );
    SAE_COPY_DELTA_CACHE_SECTION(
        semantic_additions_offset,
        cache->semantic_additions,
        old_header->semantic_addition_count,
        SaeUnifiedBaseSemanticAddition
    );
#undef SAE_COPY_DELTA_CACHE_SECTION

    if (!sae_unified_delta_cache_view_init(
            new_block,
            new_size,
            identity,
            &expanded))
    {
        pfree(new_block);
        sae_payload_error("expanded unified delta cache is invalid");
    }
    expanded.owned_block = new_block;
    pfree(old_block);
    *cache = expanded;
}

static void
sae_unified_delta_cache_build(
    const Ii42UnifiedDelta *delta,
    const SaeEvidenceResidentPayload *resident,
    Ii42SemanticReader *reader,
    Snapshot snapshot,
    uint16 segment_count,
    SaeUnifiedDeltaCache *cache
)
{
    SaeUnifiedDeltaCacheHeader *header;
    bool *live_documents;
    ItemPointerData *live_heap_tids;
    uint32 *tombstone_doc_ords;
    SaeUnifiedDeltaTombstoneMeta *tombstone_records;
    uint64 *semantic_rank_counts;
    SaeUnifiedDeltaDocumentMeta *documents;
    SaeUnifiedDeltaLexicalValue *lexical_values;
    SaeUnifiedDeltaSemanticValue *semantic_values;
    SaeUnifiedDeltaLexicalPosting *lexical_postings;
    SaeUnifiedDeltaSemanticPosting *semantic_postings;
    SaeUnifiedDeltaRankCandidate *rank_candidates;
    SaeUnifiedDeltaLexicalHeadPatch *lexical_head_patches = NULL;
    SaeUnifiedDeltaLexicalHeadCandidate *lexical_head_candidates = NULL;
    bool *document_visible = NULL;
    bool *tombstone_visible = NULL;
    uint32 *sorted_tombstones = NULL;
    void *block;
    Size live_documents_offset;
    Size live_heap_tids_offset;
    Size tombstone_doc_ords_offset;
    Size tombstone_records_offset;
    Size semantic_rank_counts_offset;
    Size documents_offset;
    Size lexical_values_offset;
    Size semantic_values_offset;
    Size lexical_postings_offset;
    Size semantic_postings_offset;
    Size rank_candidates_offset;
    Size lexical_head_patches_offset;
    Size lexical_head_candidates_offset;
    Size semantic_additions_offset;
    Size block_size;
    uint64 lexical_count = 0;
    uint64 semantic_count = 0;
    uint64 active_total_doc_length = 0;
    uint64 active_lexical_pair_count = 0;
    uint64 active_semantic_pair_count = 0;
    uint32 active_document_count = 0;
    uint32 unique_tombstone_count = 0;
    uint32 max_semantic_rank = 0;
    uint32 lexical_cursor = 0;
    uint32 semantic_cursor = 0;
    uint32 rank_cursor = 0;
    uint32 lexical_value_cursor = 0;
    uint32 semantic_value_cursor = 0;
    uint32 lexical_head_patch_count = 0;
    uint32 lexical_head_candidate_count = 0;

    if (delta->document_count > 0)
    {
        document_visible = palloc(
            (Size) delta->document_count * sizeof(*document_visible)
        );
        if (snapshot == NULL)
        {
            TransactionId *record_xids = palloc(
                (Size) delta->document_count * sizeof(*record_xids)
            );

            for (uint32 i = 0; i < delta->document_count; i++)
            {
                record_xids[i] = delta->documents[i].record_xid;
            }
            ii42_unified_delta_records_maybe_committed(
                record_xids,
                document_visible,
                delta->document_count
            );
            pfree(record_xids);
        }
        else
        {
            for (uint32 i = 0; i < delta->document_count; i++)
            {
                document_visible[i] = sae_unified_delta_record_visible(
                    delta->documents[i].record_xid,
                    snapshot,
                    NULL
                );
            }
        }
    }
    if (delta->tombstone_count > 0)
    {
        uint32 visible_tombstone_count = 0;

        tombstone_visible = palloc(
            (Size) delta->tombstone_count * sizeof(*tombstone_visible)
        );
        sorted_tombstones = palloc(
            (Size) delta->tombstone_count * sizeof(*sorted_tombstones)
        );
        if (snapshot == NULL)
        {
            ii42_unified_delta_records_maybe_committed(
                delta->tombstone_xids,
                tombstone_visible,
                delta->tombstone_count
            );
        }
        for (uint32 i = 0; i < delta->tombstone_count; i++)
        {
            uint32 doc_ord = delta->tombstone_doc_ords[i];

            if (snapshot != NULL)
            {
                tombstone_visible[i] =
                    sae_unified_delta_record_visible(
                        delta->tombstone_xids[i],
                        snapshot,
                        NULL
                    );
            }
            if ((uint64) doc_ord >=
                (uint64) delta->identity.base_doc_count +
                    (uint64) delta->document_base_count +
                    (uint64) delta->document_count)
            {
                pfree(sorted_tombstones);
                sae_payload_error(
                    "unified delta cache tombstone is out of range"
                );
            }
            if (tombstone_visible[i])
            {
                sorted_tombstones[visible_tombstone_count++] = doc_ord;
            }
        }
        if (visible_tombstone_count > 1)
        {
            qsort(
                sorted_tombstones,
                visible_tombstone_count,
                sizeof(*sorted_tombstones),
                sae_compare_uint32_value
            );
        }
        for (uint32 i = 0; i < visible_tombstone_count; i++)
        {
            uint32 doc_ord = sorted_tombstones[i];

            if (unique_tombstone_count == 0 ||
                sorted_tombstones[unique_tombstone_count - 1u] != doc_ord)
            {
                sorted_tombstones[unique_tombstone_count++] = doc_ord;
            }
        }
    }
    for (uint32 i = 0; i < delta->document_count; i++)
    {
        const Ii42UnifiedDeltaDocument *document = &delta->documents[i];

        if (!document_visible[i] ||
            sae_uint32_sorted_contains(
                sorted_tombstones,
                unique_tombstone_count,
                document->doc_ord))
        {
            continue;
        }
        active_document_count++;
        active_total_doc_length += document->doc_length;
        active_lexical_pair_count += document->lexical_atom_count;
        active_semantic_pair_count += document->semantic_atom_count;
        lexical_count += document->lexical_atom_count;
        semantic_count += document->semantic_atom_count;
        max_semantic_rank = Max(
            max_semantic_rank,
            document->semantic_atom_count
        );
    }
    if (lexical_count > UINT32_MAX ||
        semantic_count > UINT32_MAX)
    {
        sae_payload_error("unified delta cache is too large");
    }
    block_size = sae_unified_delta_cache_layout(
        delta->document_count,
        delta->tombstone_count,
        unique_tombstone_count,
        max_semantic_rank,
        (uint32) lexical_count,
        (uint32) semantic_count,
        (uint32) semantic_count,
        0,
        0,
        0,
        &live_documents_offset,
        &live_heap_tids_offset,
        &tombstone_doc_ords_offset,
        &tombstone_records_offset,
        &semantic_rank_counts_offset,
        &documents_offset,
        &lexical_values_offset,
        &semantic_values_offset,
        &lexical_postings_offset,
        &semantic_postings_offset,
        &rank_candidates_offset,
        &lexical_head_patches_offset,
        &lexical_head_candidates_offset,
        &semantic_additions_offset
    );
    if (block_size > MaxAllocSize)
    {
        sae_payload_error("unified delta cache is too large");
    }
    block = palloc0(block_size);
    header = block;
    header->magic = SAE_UNIFIED_DELTA_CACHE_MAGIC;
    header->version = SAE_UNIFIED_DELTA_CACHE_VERSION;
    header->total_size = (uint64) block_size;
    if (segment_count == 0 ||
        segment_count > II42_UNIFIED_DELTA_CACHE_MAX_SEGMENTS ||
        (delta->record_base_count == 0 && segment_count != 1) ||
        (delta->record_base_count > 0 && segment_count == 1))
    {
        pfree(block);
        sae_payload_error("unified delta segment count is invalid");
    }
    header->payload_base_bytes = delta->payload_base_bytes;
    header->payload_bytes = delta->identity.delta_bytes_len;
    header->record_count = delta->identity.delta_record_count;
    header->record_base_count = delta->record_base_count;
    header->segment_record_count = delta->record_count;
    header->document_count = delta->document_count;
    header->document_base_count = delta->document_base_count;
    header->total_document_count =
        delta->document_base_count + delta->document_count;
    header->tombstone_count = delta->tombstone_count;
    header->scan_end_blkno = delta->scan_end_blkno;
    header->scan_end_offset = delta->scan_end_offset;
    header->segment_count = segment_count;
    header->exact_head_rebuild =
        delta->record_base_count > 0 ? 1u : 0u;
    header->lexical_posting_count = (uint32) lexical_count;
    header->semantic_posting_count = (uint32) semantic_count;
    header->rank_candidate_count = (uint32) semantic_count;
    header->max_semantic_rank = max_semantic_rank;
    header->active_document_count = active_document_count;
    header->unique_tombstone_count = unique_tombstone_count;
    header->active_total_doc_length = active_total_doc_length;
    header->active_lexical_pair_count = active_lexical_pair_count;
    header->active_semantic_pair_count = active_semantic_pair_count;
    header->live_documents_offset = (uint64) live_documents_offset;
    header->live_heap_tids_offset = (uint64) live_heap_tids_offset;
    header->tombstone_doc_ords_offset =
        (uint64) tombstone_doc_ords_offset;
    header->tombstone_records_offset =
        (uint64) tombstone_records_offset;
    header->semantic_rank_counts_offset =
        (uint64) semantic_rank_counts_offset;
    header->documents_offset = (uint64) documents_offset;
    header->lexical_values_offset = (uint64) lexical_values_offset;
    header->semantic_values_offset = (uint64) semantic_values_offset;
    header->lexical_postings_offset =
        (uint64) lexical_postings_offset;
    header->semantic_postings_offset =
        (uint64) semantic_postings_offset;
    header->rank_candidates_offset =
        (uint64) rank_candidates_offset;
    header->lexical_head_patches_offset =
        (uint64) lexical_head_patches_offset;
    header->lexical_head_candidates_offset =
        (uint64) lexical_head_candidates_offset;
    header->semantic_additions_offset =
        (uint64) semantic_additions_offset;
    if (!sae_unified_delta_cache_view_init(
            block,
            block_size,
            &delta->identity,
            cache))
    {
        pfree(block);
        sae_payload_error("unified delta cache layout is invalid");
    }
    cache->owned_block = block;
    live_documents =
        (bool *) ((char *) block + live_documents_offset);
    live_heap_tids =
        (ItemPointerData *) ((char *) block + live_heap_tids_offset);
    tombstone_doc_ords =
        (uint32 *) ((char *) block + tombstone_doc_ords_offset);
    tombstone_records =
        (SaeUnifiedDeltaTombstoneMeta *)
            ((char *) block + tombstone_records_offset);
    semantic_rank_counts =
        (uint64 *) ((char *) block + semantic_rank_counts_offset);
    documents =
        (SaeUnifiedDeltaDocumentMeta *)
            ((char *) block + documents_offset);
    lexical_values =
        (SaeUnifiedDeltaLexicalValue *)
            ((char *) block + lexical_values_offset);
    semantic_values =
        (SaeUnifiedDeltaSemanticValue *)
            ((char *) block + semantic_values_offset);
    lexical_postings =
        (SaeUnifiedDeltaLexicalPosting *)
            ((char *) block + lexical_postings_offset);
    semantic_postings =
        (SaeUnifiedDeltaSemanticPosting *)
            ((char *) block + semantic_postings_offset);
    rank_candidates =
        (SaeUnifiedDeltaRankCandidate *)
            ((char *) block + rank_candidates_offset);
    if (unique_tombstone_count > 0)
    {
        memcpy(
            tombstone_doc_ords,
            sorted_tombstones,
            (Size) unique_tombstone_count * sizeof(*tombstone_doc_ords)
        );
    }
    for (uint32 i = 0; i < delta->tombstone_count; i++)
    {
        tombstone_records[i].record_xid = delta->tombstone_xids[i];
        tombstone_records[i].doc_ord = delta->tombstone_doc_ords[i];
        tombstone_records[i].record_visible =
            tombstone_visible[i] ? 1u : 0u;
    }

    for (uint32 delta_index = 0;
         delta_index < delta->document_count;
         delta_index++)
    {
        const Ii42UnifiedDeltaDocument *document =
            &delta->documents[delta_index];
        SaeUnifiedDeltaDocumentMeta *document_meta =
            &documents[delta_index];
        SaeUnifiedSemanticPair *row = NULL;

        document_meta->heap_tid = document->heap_tid;
        document_meta->record_xid = document->record_xid;
        document_meta->pending_since = document->pending_since;
        document_meta->doc_ord = document->doc_ord;
        document_meta->doc_length = document->doc_length;
        document_meta->lexical_start = lexical_value_cursor;
        document_meta->semantic_start = semantic_value_cursor;
        document_meta->serialized_bytes = document->serialized_bytes;
        document_meta->flags = document->flags;
        document_meta->record_visible =
            document_visible[delta_index] ? 1u : 0u;
        memcpy(
            document_meta->semantic_input_fingerprint,
            document->semantic_input_fingerprint,
            sizeof(document_meta->semantic_input_fingerprint)
        );
        if (!document_meta->record_visible ||
            sae_uint32_sorted_contains(
                sorted_tombstones,
                unique_tombstone_count,
                document->doc_ord))
        {
            continue;
        }
        live_documents[delta_index] = true;
        live_heap_tids[delta_index] = document->heap_tid;
        document_meta->lexical_count = document->lexical_atom_count;
        document_meta->semantic_count = document->semantic_atom_count;
        for (uint32 i = 0; i < document->lexical_atom_count; i++)
        {
            SaeUnifiedDeltaLexicalPosting *posting =
                &lexical_postings[lexical_cursor++];
            SaeUnifiedDeltaLexicalValue *value =
                &lexical_values[lexical_value_cursor++];

            posting->atom_id = document->lexical_atom_ids[i];
            posting->delta_index =
                delta->document_base_count + delta_index;
            posting->term_frequency =
                document->lexical_term_frequencies[i];
            value->atom_id = document->lexical_atom_ids[i];
            value->term_frequency =
                document->lexical_term_frequencies[i];
        }
        if (document->semantic_atom_count > 0)
        {
            row = palloc(
                (Size) document->semantic_atom_count * sizeof(*row)
            );
        }
        for (uint32 i = 0; i < document->semantic_atom_count; i++)
        {
            row[i].atom_id = document->semantic_atom_ids[i];
            row[i].impact = document->semantic_atom_weights[i];
        }
        if (document->semantic_atom_count > 1)
        {
            qsort(
                row,
                document->semantic_atom_count,
                sizeof(*row),
                sae_compare_unified_semantic_pair
            );
        }
        for (uint32 local_rank = 0;
             local_rank < document->semantic_atom_count;
             local_rank++)
        {
            SaeUnifiedDeltaSemanticPosting *posting =
                &semantic_postings[semantic_cursor++];
            SaeUnifiedDeltaRankCandidate *rank =
                &rank_candidates[rank_cursor++];

            posting->heap_tid = document->heap_tid;
            posting->atom_id = row[local_rank].atom_id;
            posting->delta_index =
                delta->document_base_count + delta_index;
            posting->local_rank = local_rank;
            posting->impact = row[local_rank].impact;
            rank->candidate.heap_tid = document->heap_tid;
            rank->candidate.live_doc_ord = document->doc_ord;
            rank->candidate.atom_id = row[local_rank].atom_id;
            rank->candidate.impact = row[local_rank].impact;
            rank->delta_index =
                delta->document_base_count + delta_index;
            rank->local_rank = local_rank;
            semantic_values[semantic_value_cursor].atom_id =
                row[local_rank].atom_id;
            semantic_values[semantic_value_cursor].impact =
                row[local_rank].impact;
            semantic_value_cursor++;
            semantic_rank_counts[local_rank]++;
        }
        if (row != NULL)
        {
            pfree(row);
        }
    }
    if (lexical_cursor != cache->lexical_posting_count ||
        semantic_cursor != cache->semantic_posting_count ||
        rank_cursor != cache->rank_candidate_count)
    {
        sae_payload_error("unified delta cache counts diverged");
    }
    if (cache->lexical_posting_count > 1)
    {
        qsort(
            lexical_postings,
            cache->lexical_posting_count,
            sizeof(*lexical_postings),
            sae_compare_delta_lexical_posting
        );
    }
    if (lexical_value_cursor != cache->lexical_posting_count ||
        semantic_value_cursor != cache->semantic_posting_count)
    {
        sae_payload_error("unified delta document values diverged");
    }
    if (cache->semantic_posting_count > 1)
    {
        qsort(
            semantic_postings,
            cache->semantic_posting_count,
            sizeof(*semantic_postings),
            sae_compare_delta_semantic_posting
        );
        qsort(
            rank_candidates,
            cache->rank_candidate_count,
            sizeof(*rank_candidates),
            sae_compare_delta_rank_candidate
        );
    }
    if (!header->exact_head_rebuild)
    {
        sae_unified_lexical_head_patches_build(
            resident,
            reader,
            cache,
            &lexical_head_patches,
            &lexical_head_patch_count,
            &lexical_head_candidates,
            &lexical_head_candidate_count
        );
        if (lexical_head_patch_count > 0)
        {
            sae_unified_delta_cache_expand_lexical_heads(
                &delta->identity,
                cache,
                lexical_head_patches,
                lexical_head_patch_count,
                lexical_head_candidates,
                lexical_head_candidate_count
            );
        }
        sae_unified_delta_cache_selections_build(
            resident,
            reader,
            cache
        );
        sae_unified_delta_cache_semantic_metadata_build(
            &delta->identity,
            resident,
            reader,
            cache
        );
    }
    if (lexical_head_patches != NULL)
    {
        pfree(lexical_head_patches);
    }
    if (lexical_head_candidates != NULL)
    {
        pfree(lexical_head_candidates);
    }
    if (sorted_tombstones != NULL)
    {
        pfree(sorted_tombstones);
    }
    if (tombstone_visible != NULL)
    {
        pfree(tombstone_visible);
    }
    if (document_visible != NULL)
    {
        pfree(document_visible);
    }
}

static bool
sae_unified_delta_identity_matches(
    const Ii42UnifiedDeltaIdentity *left,
    const Ii42UnifiedDeltaIdentity *right
)
{
    return left != NULL &&
        right != NULL &&
        left->locator.spcOid == right->locator.spcOid &&
        left->locator.dbOid == right->locator.dbOid &&
        left->locator.relNumber == right->locator.relNumber &&
        left->meta_magic == right->meta_magic &&
        left->meta_version == right->meta_version &&
        left->page_kind == right->page_kind &&
        left->cache_epoch == right->cache_epoch &&
        left->flags == right->flags &&
        left->source_type == right->source_type &&
        left->storage_version == right->storage_version &&
        left->active_generation == right->active_generation &&
        left->active_start_blkno == right->active_start_blkno &&
        left->active_data_pages == right->active_data_pages &&
        left->base_doc_count == right->base_doc_count &&
        left->tid_bytes_len == right->tid_bytes_len &&
        left->index_bytes_len == right->index_bytes_len &&
        left->semantic_start_blkno == right->semantic_start_blkno &&
        left->semantic_data_pages == right->semantic_data_pages &&
        left->semantic_record_count == right->semantic_record_count &&
        left->semantic_bytes_len == right->semantic_bytes_len &&
        memcmp(
            left->semantic_signature,
            right->semantic_signature,
            sizeof(left->semantic_signature)
        ) == 0 &&
        left->delta_start_blkno == right->delta_start_blkno &&
        left->delta_data_pages == right->delta_data_pages &&
        left->delta_record_count == right->delta_record_count &&
        left->delta_bytes_len == right->delta_bytes_len &&
        left->pending_write_tuples == right->pending_write_tuples &&
        left->pending_delete_tuples == right->pending_delete_tuples;
}

static bool
sae_unified_local_snapshot_matches(
    const SaeUnifiedLocalSnapshot *cached,
    Snapshot current
)
{
    if (cached == NULL || cached->present != (current != NULL))
    {
        return false;
    }
    if (!cached->present)
    {
        return true;
    }
    if (cached->snapshot_type != current->snapshot_type ||
        cached->xmin != current->xmin ||
        cached->xmax != current->xmax ||
        cached->xcnt != current->xcnt ||
        cached->subxcnt != current->subxcnt ||
        cached->suboverflowed != current->suboverflowed ||
        cached->taken_during_recovery != current->takenDuringRecovery)
    {
        return false;
    }
    if (cached->xcnt > 0 &&
        memcmp(
            cached->xip,
            current->xip,
            (Size) cached->xcnt * sizeof(*cached->xip)
        ) != 0)
    {
        return false;
    }
    return cached->subxcnt <= 0 ||
        memcmp(
            cached->subxip,
            current->subxip,
            (Size) cached->subxcnt * sizeof(*cached->subxip)
        ) == 0;
}

static uint64
sae_unified_local_snapshot_copy(
    SaeUnifiedLocalSnapshot *destination,
    Snapshot source
)
{
    Size xip_bytes = 0;
    Size subxip_bytes = 0;

    memset(destination, 0, sizeof(*destination));
    destination->present = source != NULL;
    if (source == NULL)
    {
        return 0;
    }
    if (source->subxcnt < 0 ||
        (source->xcnt > 0 && source->xip == NULL) ||
        (source->subxcnt > 0 && source->subxip == NULL))
    {
        ereport(
            ERROR,
            (errmsg("invalid MVCC snapshot for ii42 local delta cache"))
        );
    }

    destination->snapshot_type = source->snapshot_type;
    destination->xmin = source->xmin;
    destination->xmax = source->xmax;
    destination->xcnt = source->xcnt;
    destination->subxcnt = source->subxcnt;
    destination->suboverflowed = source->suboverflowed;
    destination->taken_during_recovery = source->takenDuringRecovery;
    xip_bytes = sae_resident_mul_size(
        (Size) source->xcnt,
        sizeof(*source->xip)
    );
    subxip_bytes = sae_resident_mul_size(
        (Size) source->subxcnt,
        sizeof(*source->subxip)
    );
    if (xip_bytes > 0)
    {
        destination->xip = palloc(xip_bytes);
        memcpy(destination->xip, source->xip, xip_bytes);
    }
    if (subxip_bytes > 0)
    {
        destination->subxip = palloc(subxip_bytes);
        memcpy(destination->subxip, source->subxip, subxip_bytes);
    }
    return (uint64) xip_bytes + (uint64) subxip_bytes;
}

static void
sae_unified_local_delta_cache_unlink(
    SaeUnifiedLocalDeltaCacheEntry *entry
)
{
    if (entry == NULL || !entry->linked)
    {
        return;
    }
    if (entry->newer != NULL)
    {
        entry->newer->older = entry->older;
    }
    else
    {
        sae_local_delta_cache_newest = entry->older;
    }
    if (entry->older != NULL)
    {
        entry->older->newer = entry->newer;
    }
    else
    {
        sae_local_delta_cache_oldest = entry->newer;
    }
    entry->newer = NULL;
    entry->older = NULL;
    entry->linked = false;
    Assert(sae_local_delta_cache_entry_count > 0);
    sae_local_delta_cache_entry_count--;
    Assert(
        sae_local_delta_cache_retained_bytes >= entry->retained_bytes
    );
    sae_local_delta_cache_retained_bytes -= entry->retained_bytes;
}

static void
sae_unified_local_delta_cache_link_newest(
    SaeUnifiedLocalDeltaCacheEntry *entry
)
{
    Assert(entry != NULL);
    Assert(!entry->linked);

    entry->newer = NULL;
    entry->older = sae_local_delta_cache_newest;
    if (sae_local_delta_cache_newest != NULL)
    {
        sae_local_delta_cache_newest->newer = entry;
    }
    else
    {
        sae_local_delta_cache_oldest = entry;
    }
    sae_local_delta_cache_newest = entry;
    entry->linked = true;
    sae_local_delta_cache_entry_count++;
    sae_local_delta_cache_retained_bytes += entry->retained_bytes;
}

static void
sae_unified_local_delta_cache_touch(
    SaeUnifiedLocalDeltaCacheEntry *entry
)
{
    if (entry == NULL || entry == sae_local_delta_cache_newest)
    {
        return;
    }
    sae_unified_local_delta_cache_unlink(entry);
    sae_unified_local_delta_cache_link_newest(entry);
}

static void
sae_unified_local_delta_cache_destroy(
    SaeUnifiedLocalDeltaCacheEntry *entry
)
{
    Assert(entry != NULL);
    Assert(!entry->linked);
    Assert(entry->pins == 0);
    if (entry->context != NULL)
    {
        MemoryContextDelete(entry->context);
    }
    pfree(entry);
}

static void
sae_unified_local_delta_cache_retire(
    SaeUnifiedLocalDeltaCacheEntry *entry
)
{
    if (entry == NULL)
    {
        return;
    }
    sae_unified_local_delta_cache_unlink(entry);
    entry->invalidated = true;
    if (entry->pins == 0)
    {
        sae_unified_local_delta_cache_destroy(entry);
    }
}

static void
sae_unified_local_delta_cache_release(
    SaeUnifiedLocalDeltaCacheEntry *entry
)
{
    if (entry == NULL)
    {
        return;
    }
    Assert(entry->pins > 0);
    entry->pins--;
    if (entry->pins == 0 && entry->invalidated)
    {
        sae_unified_local_delta_cache_destroy(entry);
    }
}

void
ii42_unified_local_delta_cache_invalidate(Oid index_oid)
{
    SaeUnifiedLocalDeltaCacheEntry *entry =
        sae_local_delta_cache_newest;

    while (entry != NULL)
    {
        SaeUnifiedLocalDeltaCacheEntry *older = entry->older;

        if (!OidIsValid(index_oid) || entry->index_oid == index_oid)
        {
            sae_unified_local_delta_cache_retire(entry);
        }
        entry = older;
    }
}

void
ii42_unified_local_delta_cache_reset(void)
{
    ii42_unified_local_delta_cache_invalidate(InvalidOid);
}

void
ii42_unified_local_delta_cache_stats(
    uint32 *entry_count_out,
    uint64 *retained_bytes_out,
    uint64 *hits_out,
    uint64 *builds_out,
    uint64 *evictions_out
)
{
    if (entry_count_out != NULL)
    {
        *entry_count_out = sae_local_delta_cache_entry_count;
    }
    if (retained_bytes_out != NULL)
    {
        *retained_bytes_out = sae_local_delta_cache_retained_bytes;
    }
    if (hits_out != NULL)
    {
        *hits_out = sae_local_delta_cache_hits;
    }
    if (builds_out != NULL)
    {
        *builds_out = sae_local_delta_cache_builds;
    }
    if (evictions_out != NULL)
    {
        *evictions_out = sae_local_delta_cache_evictions;
    }
}

static SaeUnifiedLocalDeltaCacheEntry *
sae_unified_local_delta_cache_find(
    Oid index_oid,
    const Ii42UnifiedDeltaIdentity *identity,
    Snapshot snapshot
)
{
    SaeUnifiedLocalDeltaCacheEntry *entry =
        sae_local_delta_cache_newest;

    while (entry != NULL)
    {
        if (!entry->invalidated &&
            entry->index_oid == index_oid &&
            sae_unified_delta_identity_matches(
                &entry->identity,
                identity
            ) &&
            sae_unified_local_snapshot_matches(
                &entry->snapshot,
                snapshot
            ))
        {
            return entry;
        }
        entry = entry->older;
    }
    return NULL;
}

static void
sae_unified_local_delta_cache_pin(
    SaeUnifiedLocalDeltaCacheEntry *entry,
    SaeUnifiedDeltaCache *cache
)
{
    Assert(entry != NULL);
    Assert(entry->linked);
    Assert(!entry->invalidated);
    Assert(cache != NULL);

    sae_unified_local_delta_cache_touch(entry);
    entry->pins++;
    *cache = entry->cache;
    cache->owned_block = NULL;
    cache->shared_lease = -1;
    cache->local_entry = entry;
}

static bool
sae_unified_local_delta_cache_make_room(uint64 retained_bytes)
{
    uint64 max_bytes = (uint64) ii42_unified_local_delta_cache_max_bytes;

    while (sae_local_delta_cache_entry_count >=
               SAE_UNIFIED_LOCAL_DELTA_CACHE_MAX_ENTRIES ||
           retained_bytes > max_bytes -
               Min(max_bytes, sae_local_delta_cache_retained_bytes))
    {
        SaeUnifiedLocalDeltaCacheEntry *victim =
            sae_local_delta_cache_oldest;

        while (victim != NULL && victim->pins > 0)
        {
            victim = victim->newer;
        }
        if (victim == NULL)
        {
            return false;
        }
        sae_local_delta_cache_evictions++;
        sae_unified_local_delta_cache_retire(victim);
    }
    return true;
}

static void
sae_unified_local_delta_cache_limit_error(
    Oid index_oid,
    uint32 record_count,
    uint64 required_bytes
)
{
    ereport(
        ERROR,
        (
            errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
            errmsg(
                "ii42 transaction-local SAE delta cache exceeds its "
                "configured limit"
            ),
            errdetail(
                "Index %u requires delta_records=%u and at least %llu bytes; "
                "limits are %d records and %d bytes.",
                index_oid,
                record_count,
                (unsigned long long) required_bytes,
                ii42_unified_local_delta_cache_max_records,
                ii42_unified_local_delta_cache_max_bytes
            ),
            errhint(
                "Commit local writes or compact the index delta. For a "
                "trusted session with sufficient memory, raise "
                "ii42.sae_local_delta_cache_max_records or "
                "ii42.sae_local_delta_cache_max_bytes."
            )
        )
    );
}

static bool
sae_unified_delta_cache_acquire_local(
    Oid index_oid,
    Ii42SemanticReader *reader,
    const SaeEvidenceResidentPayload *resident,
    Ii42UnifiedDeltaIdentity *identity_out,
    uint64 *payload_bytes_out,
    SaeUnifiedDeltaCache *cache,
    SaeCandidateTrace *trace,
    Snapshot visibility_snapshot
)
{
    SaeUnifiedLocalDeltaCacheEntry *entry;
    MemoryContext build_context;
    MemoryContext old_context;
    Ii42UnifiedDelta delta;
    SaeUnifiedDeltaCache built;
    uint64 snapshot_bytes = 0;
    uint64 retained_bytes;
    uint32 built_record_count = 0;

    entry = sae_unified_local_delta_cache_find(
        index_oid,
        identity_out,
        visibility_snapshot
    );
    if (entry != NULL)
    {
        sae_unified_local_delta_cache_pin(entry, cache);
        trace->delta_cache_hits++;
        sae_local_delta_cache_hits++;
        return true;
    }

    trace->delta_cache_misses++;
    if (identity_out->delta_record_count >
            (uint32) ii42_unified_local_delta_cache_max_records ||
        identity_out->delta_bytes_len >
            (uint64) ii42_unified_local_delta_cache_max_bytes)
    {
        sae_unified_local_delta_cache_limit_error(
            index_oid,
            identity_out->delta_record_count,
            identity_out->delta_bytes_len
        );
    }
    if (!IsTransactionState() || TopTransactionContext == NULL)
    {
        ereport(
            ERROR,
            (errmsg("ii42 local delta cache requires a transaction"))
        );
    }

    build_context = AllocSetContextCreate(
        TopTransactionContext,
        "ii42 transaction-local SAE delta cache",
        ALLOCSET_DEFAULT_SIZES
    );
    entry = MemoryContextAllocZero(
        TopTransactionContext,
        sizeof(*entry)
    );
    entry->index_oid = index_oid;
    entry->context = build_context;
    memset(&delta, 0, sizeof(delta));
    memset(&built, 0, sizeof(built));
    built.shared_lease = -1;
    old_context = MemoryContextSwitchTo(build_context);
    PG_TRY();
    {
        ii42_unified_delta_load_snapshot(reader, &delta);
        *identity_out = delta.identity;
        if (payload_bytes_out != NULL)
        {
            *payload_bytes_out = delta.payload_bytes;
        }
        if (delta.identity.delta_record_count >
                (uint32) ii42_unified_local_delta_cache_max_records ||
            delta.payload_bytes >
                (uint64) ii42_unified_local_delta_cache_max_bytes)
        {
            sae_unified_local_delta_cache_limit_error(
                index_oid,
                delta.identity.delta_record_count,
                delta.payload_bytes
            );
        }
        sae_unified_delta_cache_build(
            &delta,
            resident,
            reader,
            visibility_snapshot,
            1,
            &built
        );
        snapshot_bytes = sae_unified_local_snapshot_copy(
            &entry->snapshot,
            visibility_snapshot
        );
        built_record_count = delta.identity.delta_record_count;
        ii42_unified_delta_free(&delta);
    }
    PG_CATCH();
    {
        MemoryContextSwitchTo(old_context);
        MemoryContextDelete(build_context);
        pfree(entry);
        PG_RE_THROW();
    }
    PG_END_TRY();
    MemoryContextSwitchTo(old_context);

    retained_bytes = (uint64) sizeof(*entry) +
        (uint64) built.block_size +
        snapshot_bytes;
    if (retained_bytes >
            (uint64) ii42_unified_local_delta_cache_max_bytes ||
        !sae_unified_local_delta_cache_make_room(retained_bytes))
    {
        MemoryContextDelete(build_context);
        pfree(entry);
        sae_unified_local_delta_cache_limit_error(
            index_oid,
            built_record_count,
            retained_bytes
        );
    }

    entry->identity = *identity_out;
    entry->cache = built;
    entry->retained_bytes = retained_bytes;
    sae_unified_local_delta_cache_link_newest(entry);
    sae_unified_local_delta_cache_pin(entry, cache);
    trace->overlay_delta_docs_scanned = built.header->document_count;
    trace->delta_cache_builds++;
    sae_local_delta_cache_builds++;
    return true;
}

static void
sae_unified_delta_cache_free(SaeUnifiedDeltaCache *cache)
{
    if (cache->parent != NULL)
    {
        sae_unified_delta_cache_free(cache->parent);
        pfree(cache->parent);
    }
    if (cache->shared_lease >= 0)
    {
        ii42_unified_delta_shared_release(cache->shared_lease);
    }
    if (cache->owned_block != NULL)
    {
        pfree(cache->owned_block);
    }
    if (cache->local_entry != NULL)
    {
        sae_unified_local_delta_cache_release(cache->local_entry);
    }
    memset(cache, 0, sizeof(*cache));
    cache->shared_lease = -1;
}

static bool
sae_unified_delta_cache_matches_snapshot(
    const SaeUnifiedDeltaCache *cache,
    Snapshot snapshot
)
{
    const SaeUnifiedDeltaCache *segment;

    if (cache == NULL || cache->header == NULL)
    {
        return false;
    }
    for (segment = cache; segment != NULL; segment = segment->parent)
    {
        for (uint32 i = 0;
             i < segment->header->document_count;
             i++)
        {
            bool known;
            bool visible = sae_unified_delta_record_visible(
                segment->documents[i].record_xid,
                snapshot,
                &known
            );

            if (!known ||
                visible !=
                    (segment->documents[i].record_visible != 0))
            {
                return false;
            }
        }
        for (uint32 i = 0;
             i < segment->header->tombstone_count;
             i++)
        {
            bool known;
            bool visible = sae_unified_delta_record_visible(
                segment->tombstone_records[i].record_xid,
                snapshot,
                &known
            );

            if (!known ||
                visible !=
                    (segment->tombstone_records[i].record_visible != 0))
            {
                return false;
            }
        }
    }
    return true;
}

static void
sae_unified_delta_cache_unlock_build(
    Oid index_oid,
    volatile bool *append_lock_held,
    volatile bool *build_lock_held
)
{
    if (*append_lock_held)
    {
        ii42_unified_delta_append_unlock(index_oid);
        *append_lock_held = false;
    }
    if (*build_lock_held)
    {
        ii42_unified_delta_shared_build_unlock(index_oid);
        *build_lock_held = false;
    }
}

static void
sae_unified_delta_fail_if_known_oversized(
    Oid index_oid,
    const Ii42UnifiedDeltaIdentity *identity
)
{
    Size required_bytes = 0;
    Size arena_bytes = 0;

    if (!ii42_unified_delta_shared_known_oversized(
            index_oid,
            identity,
            &required_bytes,
            &arena_bytes))
    {
        return;
    }

    ii42_unified_delta_request_compaction(index_oid);
    ereport(
        ERROR,
        (
            errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
            errmsg(
                "ii42 SAE delta cache cannot fit in the shared arena"
            ),
            errdetail(
                "Index %u requires %zu bytes for the current exact delta "
                "identity, but the shared arena is %zu bytes.",
                index_oid,
                (size_t) required_bytes,
                (size_t) arena_bytes
            ),
            errhint(
                "Allow background incremental compaction to finish, increase "
                "ii42.shared_generation_cache_size, or lower the index "
                "auto_rebuild_delta_bytes threshold."
            )
        )
    );
}

static bool
sae_unified_delta_cache_acquire(
    Oid index_oid,
    Ii42SemanticReader *reader,
    const SaeEvidenceResidentPayload *resident,
    Ii42UnifiedDeltaIdentity *identity_out,
    uint64 *payload_bytes_out,
    SaeUnifiedDeltaCache *cache,
    SaeCandidateTrace *trace,
    bool publisher,
    bool local_only,
    Snapshot visibility_snapshot,
    bool *admission_failed_out
)
{
    Ii42UnifiedDelta *delta = NULL;
    const void *shared_payload = NULL;
    Size shared_payload_size = 0;
    int shared_lease = -1;
    const void *prefix_payload = NULL;
    Size prefix_payload_size = 0;
    int prefix_lease = -1;
    Ii42UnifiedDeltaIdentity prefix_identity;
    SaeUnifiedDeltaCache prefix_view;
    bool incremental_build = false;
    uint16 build_segment_count = 1;
    volatile bool build_lock_held = false;
    volatile bool append_lock_held = false;
    TimestampTz append_lock_started_at = 0;
    TimestampTz incremental_started_at = 0;
    uint64 append_lock_us = 0;
    bool shared_attached;

    if (admission_failed_out != NULL)
    {
        *admission_failed_out = false;
    }
    memset(&prefix_identity, 0, sizeof(prefix_identity));
    memset(&prefix_view, 0, sizeof(prefix_view));
    prefix_view.shared_lease = -1;
    ii42_unified_require_shared_runtime();
    shared_attached = ii42_unified_delta_shared_resolve(
            reader,
            identity_out,
            payload_bytes_out,
            &shared_payload,
            &shared_payload_size,
            &shared_lease
    );
    if (identity_out->delta_record_count == 0)
    {
        if (shared_attached)
        {
            ii42_unified_delta_shared_release(shared_lease);
        }
        return false;
    }
    if (local_only)
    {
        if (shared_attached)
        {
            ii42_unified_delta_shared_release(shared_lease);
        }
        return sae_unified_delta_cache_acquire_local(
            index_oid,
            reader,
            resident,
            identity_out,
            payload_bytes_out,
            cache,
            trace,
            visibility_snapshot
        );
    }
    if (shared_attached)
    {
        if (!sae_unified_delta_cache_shared_view_init(
                shared_payload,
                shared_payload_size,
                identity_out,
                shared_lease,
                cache))
        {
            ii42_unified_delta_shared_release(shared_lease);
            sae_payload_error("shared unified delta cache is invalid");
        }
        trace->delta_cache_hits++;
        return true;
    }

    if (!publisher)
    {
        TimestampTz started_at = GetCurrentTimestamp();
        TimestampTz last_wakeup = 0;
        volatile bool wait_prepared = false;
        bool wait_result = false;

        trace->delta_cache_misses++;
        sae_unified_delta_fail_if_known_oversized(
            index_oid,
            identity_out
        );
        if (!ii42_unified_delta_shared_prepare_wait(
                index_oid,
                identity_out))
        {
            ereport(
                ERROR,
                (errmsg("ii42 shared delta waiter is unavailable"))
            );
        }
        wait_prepared = true;
        PG_TRY();
        {
            for (;;)
            {
                TimestampTz now = GetCurrentTimestamp();
                long elapsed_ms;
                long remaining_ms;
                long sleep_ms;

                CHECK_FOR_INTERRUPTS();
                if (last_wakeup == 0 ||
                    TimestampDifferenceExceeds(last_wakeup, now, 1000))
                {
                    ii42_unified_delta_request_background(index_oid);
                    last_wakeup = now;
                }
                shared_attached = ii42_unified_delta_shared_resolve(
                    reader,
                    identity_out,
                    payload_bytes_out,
                    &shared_payload,
                    &shared_payload_size,
                    &shared_lease
                );
                if (identity_out->delta_record_count == 0)
                {
                    if (shared_attached)
                    {
                        ii42_unified_delta_shared_release(shared_lease);
                    }
                    break;
                }
                if (shared_attached)
                {
                    if (!sae_unified_delta_cache_shared_view_init(
                            shared_payload,
                            shared_payload_size,
                            identity_out,
                            shared_lease,
                            cache))
                    {
                        ii42_unified_delta_shared_release(shared_lease);
                        sae_payload_error(
                            "shared unified delta cache is invalid"
                        );
                    }
                    trace->delta_cache_hits++;
                    wait_result = true;
                    break;
                }
                sae_unified_delta_fail_if_known_oversized(
                    index_oid,
                    identity_out
                );
                if (ii42_semantic_reader_refresh_delta_snapshot(reader))
                {
                    /*
                     * Appends do not replace the generation protected by this
                     * reader, but they can advance its immutable delta prefix.
                     * Move the waiter to the latest identity instead of
                     * holding an obsolete cache request until timeout.
                     */
                    ii42_unified_delta_shared_cancel_wait(false);
                    wait_prepared = false;
                    shared_attached = ii42_unified_delta_shared_resolve(
                        reader,
                        identity_out,
                        payload_bytes_out,
                        &shared_payload,
                        &shared_payload_size,
                        &shared_lease
                    );
                    if (identity_out->delta_record_count == 0)
                    {
                        if (shared_attached)
                        {
                            ii42_unified_delta_shared_release(shared_lease);
                        }
                        break;
                    }
                    if (shared_attached)
                    {
                        if (!sae_unified_delta_cache_shared_view_init(
                                shared_payload,
                                shared_payload_size,
                                identity_out,
                                shared_lease,
                                cache))
                        {
                            ii42_unified_delta_shared_release(shared_lease);
                            sae_payload_error(
                                "shared unified delta cache is invalid"
                            );
                        }
                        trace->delta_cache_hits++;
                        wait_result = true;
                        break;
                    }
                    sae_unified_delta_fail_if_known_oversized(
                        index_oid,
                        identity_out
                    );
                    if (!ii42_unified_delta_shared_prepare_wait(
                            index_oid,
                            identity_out))
                    {
                        ereport(
                            ERROR,
                            (errmsg(
                                "ii42 shared delta waiter is unavailable"
                            ))
                        );
                    }
                    wait_prepared = true;
                    last_wakeup = 0;
                    continue;
                }

                elapsed_ms = TimestampDifferenceMilliseconds(
                    started_at,
                    now
                );
                remaining_ms =
                    (long) ii42_unified_delta_cache_wait_timeout_ms -
                    elapsed_ms;
                if (remaining_ms <= 0)
                {
                    ereport(
                        ERROR,
                        (
                            errmsg(
                                "timed out waiting for the shared ii42 SAE "
                                "delta cache"
                            ),
                            errdetail(
                                "Index %u did not publish delta_records=%u "
                                "within %d ms.",
                                index_oid,
                                identity_out->delta_record_count,
                                ii42_unified_delta_cache_wait_timeout_ms
                            ),
                            errhint(
                                "Commit any writes in the current "
                                "transaction, check ii42 background workers "
                                "and shared arena capacity, or compact the "
                                "index delta."
                            )
                        )
                    );
                }
                sleep_ms = Min(
                    remaining_ms,
                    (long) II42_UNIFIED_DELTA_WAIT_WATCHDOG_MS
                );
                (void) ii42_unified_delta_shared_timed_wait(
                    index_oid,
                    identity_out,
                    sleep_ms
                );
            }
        }
        PG_CATCH();
        {
            if (wait_prepared)
            {
                ii42_unified_delta_shared_cancel_wait(true);
            }
            PG_RE_THROW();
        }
        PG_END_TRY();
        ii42_unified_delta_shared_cancel_wait(false);
        wait_prepared = false;
        return wait_result;
    }

    ii42_unified_delta_shared_build_lock(index_oid);
    build_lock_held = true;
    ii42_unified_delta_append_lock(index_oid);
    append_lock_held = true;
    append_lock_started_at = GetCurrentTimestamp();
    PG_TRY();
    {
        (void) ii42_semantic_reader_refresh_delta_snapshot(reader);
        shared_attached = ii42_unified_delta_shared_resolve(
            reader,
            identity_out,
            payload_bytes_out,
            &shared_payload,
            &shared_payload_size,
            &shared_lease
        );
        if (identity_out->delta_record_count > 0 &&
            shared_attached &&
            !sae_unified_delta_cache_shared_view_init(
                shared_payload,
                shared_payload_size,
                identity_out,
                shared_lease,
                cache))
        {
            ii42_unified_delta_shared_release(shared_lease);
            sae_payload_error(
                "shared unified delta cache is invalid"
            );
        }
    }
    PG_CATCH();
    {
        sae_unified_delta_cache_unlock_build(
            index_oid,
            &append_lock_held,
            &build_lock_held
        );
        PG_RE_THROW();
    }
    PG_END_TRY();
    if (identity_out->delta_record_count == 0)
    {
        if (shared_attached)
        {
            ii42_unified_delta_shared_release(shared_lease);
        }
        sae_unified_delta_cache_unlock_build(
            index_oid,
            &append_lock_held,
            &build_lock_held
        );
        return false;
    }
    if (shared_attached)
    {
        trace->delta_cache_hits++;
        sae_unified_delta_cache_unlock_build(
            index_oid,
            &append_lock_held,
            &build_lock_held
        );
        return true;
    }

    /*
     * The refreshed metapage fixes an immutable logical prefix. Later
     * appends either extend the last page under its buffer lock or move the
     * segment before adding a page; the loader stops at this captured record
     * count. Keep single-flight ownership, but do not fence writers while
     * reading, compiling, publishing, or reattaching that exact prefix.
     */
    append_lock_us = (uint64) Max(
        TimestampDifferenceMicroseconds(
            append_lock_started_at,
            GetCurrentTimestamp()
        ),
        INT64CONST(0)
    );
    ii42_unified_delta_append_unlock(index_oid);
    append_lock_held = false;
    incremental_started_at = GetCurrentTimestamp();

    trace->delta_cache_misses++;
    delta = palloc0(sizeof(*delta));
    PG_TRY();
    {
        bool published;

        if (ii42_unified_delta_shared_resolve_prefix(
                reader,
                identity_out,
                &prefix_identity,
                &prefix_payload,
                &prefix_payload_size,
                &prefix_lease) &&
            sae_unified_delta_cache_view_init(
                prefix_payload,
                prefix_payload_size,
                &prefix_identity,
                &prefix_view) &&
            prefix_view.header->segment_count <
                II42_UNIFIED_DELTA_CACHE_MAX_SEGMENTS &&
            prefix_view.header->payload_bytes ==
                prefix_identity.delta_bytes_len &&
            identity_out->delta_bytes_len >
                prefix_view.header->payload_bytes &&
            identity_out->delta_bytes_len -
                prefix_view.header->payload_bytes <=
                    II42_UNIFIED_DELTA_CACHE_MAX_SEGMENT_BYTES)
        {
            incremental_build = true;
            build_segment_count =
                prefix_view.header->segment_count + 1u;
            ii42_unified_delta_load_snapshot_range(
                reader,
                prefix_view.header->record_count,
                prefix_view.header->payload_bytes,
                prefix_view.header->total_document_count,
                prefix_view.header->scan_end_blkno,
                prefix_view.header->scan_end_offset,
                delta
            );
        }
        else
        {
            if (prefix_lease >= 0)
            {
                ii42_unified_delta_shared_release(prefix_lease);
                prefix_lease = -1;
            }
            ii42_unified_delta_load_snapshot(reader, delta);
        }
        *identity_out = delta->identity;
        if (payload_bytes_out != NULL)
        {
            *payload_bytes_out = delta->payload_bytes;
        }
        sae_unified_delta_cache_build(
            delta,
            resident,
            reader,
            NULL,
            build_segment_count,
            cache
        );
        trace->overlay_delta_docs_scanned = delta->document_count;
        trace->delta_cache_builds++;
        published = ii42_unified_delta_shared_publish(
            index_oid,
            &delta->identity,
            cache->owned_block,
            cache->block_size,
            incremental_build ? prefix_lease : -1
        );
        prefix_lease = -1;
        if (published && incremental_build)
        {
            ii42_unified_delta_shared_note_incremental_timing(
                (uint64) Max(
                    TimestampDifferenceMicroseconds(
                        incremental_started_at,
                        GetCurrentTimestamp()
                    ),
                    INT64CONST(0)
                ),
                append_lock_us
            );
        }
        if (!published)
        {
            if (admission_failed_out != NULL)
            {
                *admission_failed_out = true;
            }
            sae_unified_delta_cache_free(cache);
            ii42_unified_delta_free(delta);
            sae_unified_delta_cache_unlock_build(
                index_oid,
                &append_lock_held,
                &build_lock_held
            );
        }
        else
        {
            sae_unified_delta_cache_free(cache);
            shared_attached = ii42_unified_delta_shared_resolve(
                reader,
                identity_out,
                payload_bytes_out,
                &shared_payload,
                &shared_payload_size,
                &shared_lease
            );
            if (!shared_attached ||
                !sae_unified_delta_cache_shared_view_init(
                    shared_payload,
                    shared_payload_size,
                    identity_out,
                    shared_lease,
                    cache))
            {
                if (shared_attached)
                {
                    ii42_unified_delta_shared_release(shared_lease);
                }
                if (admission_failed_out != NULL)
                {
                    *admission_failed_out = true;
                }
                sae_unified_delta_cache_free(cache);
                ii42_unified_delta_free(delta);
                sae_unified_delta_cache_unlock_build(
                    index_oid,
                    &append_lock_held,
                    &build_lock_held
                );
            }
            else
            {
                ii42_unified_delta_free(delta);
                sae_unified_delta_cache_unlock_build(
                    index_oid,
                    &append_lock_held,
                    &build_lock_held
                );
            }
        }
    }
    PG_CATCH();
    {
        if (prefix_lease >= 0)
        {
            ii42_unified_delta_shared_release(prefix_lease);
            prefix_lease = -1;
        }
        ii42_unified_delta_free(delta);
        sae_unified_delta_cache_free(cache);
        sae_unified_delta_cache_unlock_build(
            index_oid,
            &append_lock_held,
            &build_lock_held
        );
        pfree(delta);
        PG_RE_THROW();
    }
    PG_END_TRY();
    pfree(delta);
    return admission_failed_out == NULL || !*admission_failed_out;
}

Ii42UnifiedDeltaPreloadResult
ii42_unified_delta_cache_preload(Oid index_oid)
{
    Ii42SemanticReader *volatile reader = NULL;
    SaeEvidenceResidentPayload resident;
    Ii42UnifiedDeltaIdentity identity;
    SaeUnifiedDeltaCache *cache;
    SaeCandidateTrace trace;
    uint64 payload_bytes = 0;
    bool has_delta = false;
    bool admission_failed = false;

    ii42_unified_require_shared_runtime();
    memset(&resident, 0, sizeof(resident));
    memset(&identity, 0, sizeof(identity));
    cache = palloc0(sizeof(*cache));
    memset(&trace, 0, sizeof(trace));
    cache->shared_lease = -1;

    PG_TRY();
    {
        /*
         * Open a reader-owned stable snapshot so the semantic base, delta pages,
         * and published identity come from one generation. The single-flight
         * publisher fences appends only while it captures the exact prefix.
         * Prefix pages are immutable up to that record boundary, so loading,
         * compilation, and publication do not block later writers.
         */
        reader = ii42_semantic_reader_open_delta_snapshot(index_oid);
        if (!sae_evidence_resident_reader_view_init(
                ii42_semantic_reader_length(reader),
                ii42_semantic_reader_copy,
                reader,
                &resident))
        {
            ereport(
                ERROR,
                (errmsg("unsupported ii42 semantic payload"))
            );
        }
        has_delta = sae_unified_delta_cache_acquire(
            index_oid,
            reader,
            &resident,
            &identity,
            &payload_bytes,
            cache,
            &trace,
            true,
            false,
            NULL,
            &admission_failed
        );
        sae_unified_delta_cache_free(cache);
        ii42_semantic_reader_close(reader);
        reader = NULL;
    }
    PG_CATCH();
    {
        sae_unified_delta_cache_free(cache);
        if (reader != NULL)
        {
            ii42_semantic_reader_close(reader);
        }
        pfree(cache);
        PG_RE_THROW();
    }
    PG_END_TRY();
    pfree(cache);

    if (admission_failed)
    {
        return II42_UNIFIED_DELTA_PRELOAD_ADMISSION_FAILED;
    }
    if (!has_delta)
    {
        return II42_UNIFIED_DELTA_PRELOAD_NONE;
    }
    return trace.delta_cache_builds > 0
        ? II42_UNIFIED_DELTA_PRELOAD_PUBLISHED
        : II42_UNIFIED_DELTA_PRELOAD_CURRENT;
}

void
ii42_unified_delta_pending_batch_free(
    Ii42UnifiedPendingBatch *batch
)
{
    if (batch == NULL)
    {
        return;
    }
    if (batch->documents != NULL)
    {
        for (uint32 i = 0; i < batch->document_count; i++)
        {
            if (batch->documents[i].lexical_atom_ids != NULL)
            {
                pfree(batch->documents[i].lexical_atom_ids);
            }
            if (batch->documents[i].lexical_term_frequencies != NULL)
            {
                pfree(
                    batch->documents[i].lexical_term_frequencies
                );
            }
            if (batch->documents[i].semantic_atom_ids != NULL)
            {
                pfree(batch->documents[i].semantic_atom_ids);
            }
            if (batch->documents[i].semantic_atom_weights != NULL)
            {
                pfree(batch->documents[i].semantic_atom_weights);
            }
        }
        pfree(batch->documents);
    }
    memset(batch, 0, sizeof(*batch));
}

static uint32 *
sae_unified_pending_tombstones(
    const SaeUnifiedDeltaCache *cache,
    uint32 *count_out
)
{
    const SaeUnifiedDeltaCache *segment;
    uint32 capacity = 0;
    uint32 cursor = 0;
    uint32 unique_count = 0;
    uint32 *doc_ords;

    for (segment = cache; segment != NULL; segment = segment->parent)
    {
        if (capacity >
            UINT32_MAX - segment->header->unique_tombstone_count)
        {
            sae_payload_error("unified tombstone count overflow");
        }
        capacity += segment->header->unique_tombstone_count;
    }
    doc_ords = palloc(
        (Size) Max(capacity, 1u) * sizeof(*doc_ords)
    );
    for (segment = cache; segment != NULL; segment = segment->parent)
    {
        uint32 count = segment->header->unique_tombstone_count;

        if (count > 0)
        {
            memcpy(
                doc_ords + cursor,
                segment->tombstone_doc_ords,
                (Size) count * sizeof(*doc_ords)
            );
            cursor += count;
        }
    }
    if (cursor > 1)
    {
        qsort(
            doc_ords,
            cursor,
            sizeof(*doc_ords),
            sae_compare_uint32_value
        );
    }
    for (uint32 i = 0; i < cursor; i++)
    {
        if (unique_count == 0 ||
            doc_ords[unique_count - 1u] != doc_ords[i])
        {
            doc_ords[unique_count++] = doc_ords[i];
        }
    }
    *count_out = unique_count;
    return doc_ords;
}

static void
sae_unified_pending_document_copy(
    const SaeUnifiedDeltaCache *segment,
    const SaeUnifiedDeltaDocumentMeta *source,
    Ii42UnifiedDeltaDocument *destination
)
{
    uint64 lexical_end =
        (uint64) source->lexical_start +
        (uint64) source->lexical_count;

    if (lexical_end > segment->header->lexical_posting_count ||
        source->semantic_count != 0)
    {
        sae_payload_error("unified pending document is invalid");
    }
    memset(destination, 0, sizeof(*destination));
    destination->heap_tid = source->heap_tid;
    destination->record_xid = source->record_xid;
    destination->flags = source->flags;
    destination->serialized_bytes = source->serialized_bytes;
    destination->pending_since = source->pending_since;
    memcpy(
        destination->semantic_input_fingerprint,
        source->semantic_input_fingerprint,
        sizeof(destination->semantic_input_fingerprint)
    );
    destination->doc_ord = source->doc_ord;
    destination->doc_length = source->doc_length;
    destination->lexical_atom_count = source->lexical_count;
    if (source->lexical_count == 0)
    {
        return;
    }
    destination->lexical_atom_ids = palloc(
        (Size) source->lexical_count *
            sizeof(*destination->lexical_atom_ids)
    );
    destination->lexical_term_frequencies = palloc(
        (Size) source->lexical_count *
            sizeof(*destination->lexical_term_frequencies)
    );
    for (uint32 i = 0; i < source->lexical_count; i++)
    {
        const SaeUnifiedDeltaLexicalValue *value =
            &segment->lexical_values[source->lexical_start + i];

        destination->lexical_atom_ids[i] = value->atom_id;
        destination->lexical_term_frequencies[i] =
            value->term_frequency;
    }
}

bool
ii42_unified_delta_pending_batch(
    Oid index_oid,
    uint32 document_limit,
    Ii42UnifiedPendingBatch *batch_out
)
{
    struct Ii42UnifiedPendingCleanup
    {
        Ii42SemanticReader *reader;
        SaeEvidenceResidentPayload resident;
        Ii42UnifiedDeltaIdentity identity;
        SaeUnifiedDeltaCache cache;
        SaeCandidateTrace trace;
        uint32 *tombstones;
        uint32 tombstone_count;
        bool has_delta;
        bool success;
    } *cleanup;
    const SaeUnifiedDeltaCache *segments[
        II42_UNIFIED_DELTA_CACHE_MAX_SEGMENTS
    ];
    uint32 segment_count = 0;
    uint32 output_limit;
    uint64 payload_bytes = 0;
    bool admission_failed = false;

    if (batch_out == NULL)
    {
        ereport(ERROR, (errmsg("ii42 pending batch output is required")));
    }
    memset(batch_out, 0, sizeof(*batch_out));
    cleanup = palloc0(sizeof(*cleanup));
    cleanup->cache.shared_lease = -1;

    PG_TRY();
    {
        cleanup->reader =
            ii42_semantic_reader_open_delta_snapshot(index_oid);
        if (!sae_evidence_resident_reader_view_init(
                ii42_semantic_reader_length(cleanup->reader),
                ii42_semantic_reader_copy,
                cleanup->reader,
                &cleanup->resident))
        {
            sae_payload_error("unsupported ii42 semantic payload");
        }
        cleanup->has_delta = sae_unified_delta_cache_acquire(
            index_oid,
            cleanup->reader,
            &cleanup->resident,
            &cleanup->identity,
            &payload_bytes,
            &cleanup->cache,
            &cleanup->trace,
            true,
            false,
            NULL,
            &admission_failed
        );
        if (cleanup->has_delta &&
            !sae_unified_delta_cache_matches_snapshot(
                &cleanup->cache,
                NULL))
        {
            sae_unified_delta_cache_free(&cleanup->cache);
            ii42_unified_delta_shared_invalidate(index_oid);
            cleanup->cache.shared_lease = -1;
            cleanup->has_delta = sae_unified_delta_cache_acquire(
                index_oid,
                cleanup->reader,
                &cleanup->resident,
                &cleanup->identity,
                &payload_bytes,
                &cleanup->cache,
                &cleanup->trace,
                true,
                false,
                NULL,
                &admission_failed
            );
            if (cleanup->has_delta &&
                !sae_unified_delta_cache_matches_snapshot(
                    &cleanup->cache,
                    NULL))
            {
                sae_payload_error(
                    "unified pending frontier visibility is unstable"
                );
            }
        }
        if (admission_failed)
        {
            ereport(
                ERROR,
                (
                    errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
                    errmsg(
                        "ii42 pending frontier cannot fit in shared memory"
                    )
                )
            );
        }
        if (!cleanup->has_delta)
        {
            cleanup->success = true;
        }
        else
        {
            const SaeUnifiedDeltaCache *segment;

            for (segment = &cleanup->cache;
                 segment != NULL;
                 segment = segment->parent)
            {
                if (segment_count >=
                    II42_UNIFIED_DELTA_CACHE_MAX_SEGMENTS)
                {
                    sae_payload_error(
                        "unified pending frontier is too deep"
                    );
                }
                segments[segment_count++] = segment;
            }
            cleanup->tombstones = sae_unified_pending_tombstones(
                &cleanup->cache,
                &cleanup->tombstone_count
            );
            output_limit = Min(
                document_limit,
                cleanup->identity.delta_record_count
            );
            if (output_limit > 0)
            {
                if ((Size) output_limit >
                    MaxAllocSize / sizeof(*batch_out->documents))
                {
                    sae_payload_error(
                        "unified pending batch is too large"
                    );
                }
                batch_out->documents = palloc0(
                    (Size) output_limit *
                        sizeof(*batch_out->documents)
                );
            }

            for (uint32 reverse_index = segment_count;
                 reverse_index > 0;
                 reverse_index--)
            {
                const SaeUnifiedDeltaCache *current =
                    segments[reverse_index - 1u];

                for (uint32 i = 0;
                     i < current->header->document_count;
                     i++)
                {
                    const SaeUnifiedDeltaDocumentMeta *document =
                        &current->documents[i];

                    if (!document->record_visible ||
                        (document->flags &
                            II42_UNIFIED_DELTA_FLAG_SEMANTIC_PENDING) == 0 ||
                        sae_uint32_sorted_contains(
                            cleanup->tombstones,
                            cleanup->tombstone_count,
                            document->doc_ord))
                    {
                        continue;
                    }
                    batch_out->pending_count++;
                    if (UINT64_MAX - batch_out->pending_bytes <
                        (uint64) document->serialized_bytes)
                    {
                        batch_out->pending_bytes = UINT64_MAX;
                    }
                    else
                    {
                        batch_out->pending_bytes +=
                            (uint64) document->serialized_bytes;
                    }
                    if (batch_out->oldest_pending_since == 0 ||
                        document->pending_since <
                            batch_out->oldest_pending_since)
                    {
                        batch_out->oldest_pending_since =
                            document->pending_since;
                    }
                    if (batch_out->document_count < output_limit)
                    {
                        sae_unified_pending_document_copy(
                            current,
                            document,
                            &batch_out->documents[
                                batch_out->document_count++
                            ]
                        );
                    }
                }
            }
            batch_out->identity = cleanup->identity;
            batch_out->segment_count = segment_count;
            batch_out->frontier_record_count =
                cleanup->cache.header->record_count;
            batch_out->frontier_tail_record_count =
                cleanup->cache.header->segment_record_count;
            batch_out->frontier_payload_bytes =
                cleanup->cache.header->payload_bytes;
            batch_out->frontier_tail_payload_bytes =
                cleanup->cache.header->payload_bytes -
                cleanup->cache.header->payload_base_bytes;
            cleanup->success = true;
        }
    }
    PG_FINALLY();
    {
        if (cleanup->tombstones != NULL)
        {
            pfree(cleanup->tombstones);
        }
        sae_unified_delta_cache_free(&cleanup->cache);
        if (cleanup->reader != NULL)
        {
            ii42_semantic_reader_close(cleanup->reader);
        }
        if (!cleanup->success)
        {
            ii42_unified_delta_pending_batch_free(batch_out);
        }
        pfree(cleanup);
    }
    PG_END_TRY();
    return batch_out->pending_count > 0;
}

static uint32
sae_delta_lexical_lower_bound(
    const SaeUnifiedDeltaCache *cache,
    uint32 atom_id
)
{
    uint32 low = 0;
    uint32 high = cache->lexical_posting_count;

    while (low < high)
    {
        uint32 middle = low + (high - low) / 2u;

        if (cache->lexical_postings[middle].atom_id < atom_id)
        {
            low = middle + 1u;
        }
        else
        {
            high = middle;
        }
    }
    return low;
}

static const SaeUnifiedDeltaLexicalHeadPatch *
sae_delta_lexical_head_patch(
    const SaeUnifiedDeltaCache *cache,
    uint32 atom_id
)
{
    uint32 low = 0;
    uint32 high = cache->lexical_head_patch_count;

    while (low < high)
    {
        uint32 middle = low + (high - low) / 2u;
        const SaeUnifiedDeltaLexicalHeadPatch *patch =
            &cache->lexical_head_patches[middle];

        if (patch->atom_id < atom_id)
        {
            low = middle + 1u;
        }
        else
        {
            high = middle;
        }
    }
    if (low < cache->lexical_head_patch_count &&
        cache->lexical_head_patches[low].atom_id == atom_id)
    {
        return &cache->lexical_head_patches[low];
    }
    return NULL;
}

static uint32
sae_delta_semantic_lower_bound(
    const SaeUnifiedDeltaCache *cache,
    uint32 atom_id
)
{
    uint32 low = 0;
    uint32 high = cache->semantic_posting_count;

    while (low < high)
    {
        uint32 middle = low + (high - low) / 2u;

        if (cache->semantic_postings[middle].atom_id < atom_id)
        {
            low = middle + 1u;
        }
        else
        {
            high = middle;
        }
    }
    return low;
}

static uint32
sae_delta_rank_lower_bound(
    const SaeUnifiedDeltaCache *cache,
    uint32 local_rank
)
{
    uint32 low = 0;
    uint32 high = cache->rank_candidate_count;

    while (low < high)
    {
        uint32 middle = low + (high - low) / 2u;

        if (cache->rank_candidates[middle].local_rank < local_rank)
        {
            low = middle + 1u;
        }
        else
        {
            high = middle;
        }
    }
    return low;
}

static bool
sae_active_tombstone_contains(
    const SaeUnifiedActiveDelta *active,
    uint32 doc_ord
)
{
    return sae_uint32_sorted_contains(
        active->tombstone_doc_ords,
        active->tombstone_count,
        doc_ord
    );
}

static void
sae_unified_active_delta_build(
    const SaeEvidenceResidentPayload *resident,
    const SaeUnifiedDeltaCache *cache,
    SaeUnifiedActiveDelta *active
)
{
    const SaeUnifiedDeltaCache *segment;
    uint32 total_document_count;
    uint32 tombstone_capacity = 0;
    uint32 tombstone_cursor = 0;

    memset(active, 0, sizeof(*active));
    total_document_count = cache->header->total_document_count;
    if (resident->doc_count >
        UINT32_MAX - total_document_count)
    {
        sae_payload_error("unified active document count overflow");
    }
    for (segment = cache; segment != NULL; segment = segment->parent)
    {
        if (tombstone_capacity >
            UINT32_MAX - segment->header->unique_tombstone_count)
        {
            sae_payload_error("unified tombstone count overflow");
        }
        tombstone_capacity +=
            segment->header->unique_tombstone_count;
    }
    active->live_documents = palloc0(
        (Size) Max(total_document_count, 1u) *
            sizeof(*active->live_documents)
    );
    active->live_heap_tids = palloc0(
        (Size) Max(total_document_count, 1u) *
            sizeof(*active->live_heap_tids)
    );
    active->tombstone_doc_ords = palloc(
        (Size) Max(tombstone_capacity, 1u) *
            sizeof(*active->tombstone_doc_ords)
    );
    for (segment = cache; segment != NULL; segment = segment->parent)
    {
        uint32 count = segment->header->unique_tombstone_count;

        if (count > 0)
        {
            memcpy(
                active->tombstone_doc_ords + tombstone_cursor,
                segment->tombstone_doc_ords,
                (Size) count * sizeof(*active->tombstone_doc_ords)
            );
            tombstone_cursor += count;
        }
    }
    if (tombstone_cursor > 1)
    {
        qsort(
            active->tombstone_doc_ords,
            tombstone_cursor,
            sizeof(*active->tombstone_doc_ords),
            sae_compare_uint32_value
        );
    }
    for (uint32 i = 0; i < tombstone_cursor; i++)
    {
        uint32 doc_ord = active->tombstone_doc_ords[i];

        if (active->tombstone_count == 0 ||
            active->tombstone_doc_ords[
                active->tombstone_count - 1u
            ] != doc_ord)
        {
            active->tombstone_doc_ords[
                active->tombstone_count++
            ] = doc_ord;
        }
    }
    active->total_doc_length = resident->total_doc_length;
    active->lexical_pair_count = resident->lexical_pair_count;
    active->semantic_pair_count = resident->semantic_frontier_pair_count;
    active->live_count = resident->doc_count;

    for (uint32 i = 0; i < active->tombstone_count; i++)
    {
        uint32 doc_ord = active->tombstone_doc_ords[i];

        if (doc_ord >= resident->doc_count)
        {
            continue;
        }
        if (active->live_count == 0)
        {
            sae_payload_error("unified active document count underflow");
        }
        active->live_count--;
        active->total_doc_length -= sae_resident_doc_length(
            resident,
            doc_ord
        );
        active->lexical_pair_count -=
            sae_resident_lexical_start(resident, doc_ord + 1u) -
            sae_resident_lexical_start(resident, doc_ord);
        active->semantic_pair_count -=
            sae_resident_semantic_frontier_start(resident, doc_ord + 1u) -
            sae_resident_semantic_frontier_start(resident, doc_ord);
    }
    for (segment = cache; segment != NULL; segment = segment->parent)
    {
        uint32 base = segment->header->document_base_count;

        for (uint32 i = 0;
             i < segment->header->document_count;
             i++)
        {
            const SaeUnifiedDeltaDocumentMeta *document =
                &segment->documents[i];
            uint32 delta_index = base + i;

            if (!document->record_visible ||
                sae_active_tombstone_contains(
                    active,
                    document->doc_ord))
            {
                continue;
            }
            if (delta_index >= total_document_count ||
                active->live_documents[delta_index])
            {
                sae_payload_error(
                    "unified delta document range is invalid"
                );
            }
            active->live_documents[delta_index] = true;
            active->live_heap_tids[delta_index] = document->heap_tid;
            active->live_document_count++;
            active->live_count++;
            active->total_doc_length += document->doc_length;
            active->lexical_pair_count += document->lexical_count;
            active->semantic_pair_count += document->semantic_count;
        }
    }
}

static void
sae_unified_active_delta_free(SaeUnifiedActiveDelta *active)
{
    if (active->live_documents != NULL)
    {
        pfree(active->live_documents);
    }
    if (active->live_heap_tids != NULL)
    {
        pfree(active->live_heap_tids);
    }
    if (active->tombstone_doc_ords != NULL)
    {
        pfree(active->tombstone_doc_ords);
    }
    memset(active, 0, sizeof(*active));
}

static void
sae_base_semantic_pair_at_rank(
    const SaeEvidenceResidentPayload *resident,
    uint32 doc_ord,
    uint32 local_rank,
    uint32 *atom_id_out,
    float4 *impact_out
)
{
    uint32 start = sae_resident_semantic_frontier_start(
        resident,
        doc_ord
    );
    uint32 end = sae_resident_semantic_frontier_start(
        resident,
        doc_ord + 1u
    );
    uint32 pair_index;

    if (local_rank >= end - start)
    {
        sae_payload_error("unified semantic local rank is out of range");
    }
    pair_index = start + local_rank;
    *atom_id_out = sae_resident_semantic_frontier_atom_id(
        resident,
        pair_index
    );
    *impact_out = sae_resident_semantic_frontier_impact(
        resident,
        pair_index
    );
}

static bool
sae_next_base_rank_candidate(
    const SaeEvidenceResidentPayload *resident,
    const SaeUnifiedActiveDelta *active,
    const SaeTidMap *tid_map,
    uint32 local_rank,
    uint32 end,
    uint32 *cursor,
    SaeUnifiedExtraCandidate *candidate_out
)
{
    while (*cursor < end)
    {
        uint32 doc_ord = sae_resident_semantic_rank_doc_ord(
            resident,
            (*cursor)++
        );
        ItemPointerData heap_tid;
        uint32 atom_id;
        float4 impact;

        if (sae_active_tombstone_contains(active, doc_ord) ||
            tid_map == NULL || tid_map->read == NULL ||
            !tid_map->read(tid_map->read_context, doc_ord, &heap_tid))
        {
            continue;
        }
        sae_base_semantic_pair_at_rank(
            resident,
            doc_ord,
            local_rank,
            &atom_id,
            &impact
        );
        candidate_out->heap_tid = heap_tid;
        candidate_out->live_doc_ord = doc_ord;
        candidate_out->atom_id = atom_id;
        candidate_out->impact = impact;
        return true;
    }
    return false;
}

static bool
sae_next_delta_rank_candidate(
    const SaeUnifiedDeltaCache *cache,
    const SaeUnifiedActiveDelta *active,
    uint32 local_rank,
    uint32 end,
    uint32 *cursor,
    SaeUnifiedExtraCandidate *candidate_out
)
{
    while (*cursor < end)
    {
        const SaeUnifiedDeltaRankCandidate *rank =
            &cache->rank_candidates[(*cursor)++];

        if (rank->local_rank != local_rank ||
            !active->live_documents[rank->delta_index])
        {
            continue;
        }
        *candidate_out = rank->candidate;
        candidate_out->heap_tid =
            active->live_heap_tids[rank->delta_index];
        return true;
    }
    return false;
}

static bool
sae_base_rank_candidate_at(
    const SaeEvidenceResidentPayload *resident,
    const SaeTidMap *tid_map,
    uint32 local_rank,
    uint32 candidate_index,
    SaeUnifiedExtraCandidate *candidate_out
)
{
    uint32 doc_ord = sae_resident_semantic_rank_doc_ord(
        resident,
        candidate_index
    );

    if (tid_map == NULL || tid_map->read == NULL ||
        !tid_map->read(
            tid_map->read_context,
            doc_ord,
            &candidate_out->heap_tid))
    {
        return false;
    }
    candidate_out->live_doc_ord = doc_ord;
    sae_base_semantic_pair_at_rank(
        resident,
        doc_ord,
        local_rank,
        &candidate_out->atom_id,
        &candidate_out->impact
    );
    return true;
}

static bool
sae_delta_rank_candidate_at(
    const SaeUnifiedDeltaCache *cache,
    const SaeUnifiedActiveDelta *active,
    uint32 local_rank,
    uint32 candidate_index,
    SaeUnifiedExtraCandidate *candidate_out
)
{
    const SaeUnifiedDeltaRankCandidate *rank;

    if (candidate_index >= cache->rank_candidate_count)
    {
        return false;
    }
    rank = &cache->rank_candidates[candidate_index];
    if (rank->local_rank != local_rank ||
        !active->live_documents[rank->delta_index])
    {
        return false;
    }
    *candidate_out = rank->candidate;
    candidate_out->heap_tid =
        active->live_heap_tids[rank->delta_index];
    return true;
}

static bool
sae_unified_rank_cutoff_fast(
    const SaeEvidenceResidentPayload *resident,
    const SaeUnifiedDeltaCache *cache,
    const SaeUnifiedActiveDelta *active,
    const SaeTidMap *tid_map,
    uint32 local_rank,
    uint32 base_start,
    uint32 base_end,
    uint32 delta_start,
    uint32 delta_end,
    uint32 selected_count,
    SaeUnifiedExtraCandidate *cutoff_out
)
{
    uint32 base_count = base_end - base_start;
    uint32 delta_count = delta_end - delta_start;
    uint32 low;
    uint32 high;

    if (active->tombstone_count != 0 ||
        selected_count == 0 ||
        selected_count > base_count + delta_count ||
        (cache->rank_candidate_count > 0 &&
         (cache->header == NULL ||
          cache->header->active_document_count !=
              cache->header->document_count)))
    {
        return false;
    }
    low = selected_count > delta_count
        ? selected_count - delta_count
        : 0;
    high = Min(selected_count, base_count);
    while (low <= high)
    {
        uint32 base_left_count = low + (high - low) / 2u;
        uint32 delta_left_count =
            selected_count - base_left_count;
        SaeUnifiedExtraCandidate base_left;
        SaeUnifiedExtraCandidate base_right;
        SaeUnifiedExtraCandidate delta_left;
        SaeUnifiedExtraCandidate delta_right;
        bool has_base_left = base_left_count > 0;
        bool has_base_right = base_left_count < base_count;
        bool has_delta_left = delta_left_count > 0;
        bool has_delta_right = delta_left_count < delta_count;

        if (has_base_left &&
            !sae_base_rank_candidate_at(
                resident,
                tid_map,
                local_rank,
                base_start + base_left_count - 1u,
                &base_left))
        {
            return false;
        }
        if (has_base_right &&
            !sae_base_rank_candidate_at(
                resident,
                tid_map,
                local_rank,
                base_start + base_left_count,
                &base_right))
        {
            return false;
        }
        if (has_delta_left &&
            !sae_delta_rank_candidate_at(
                cache,
                active,
                local_rank,
                delta_start + delta_left_count - 1u,
                &delta_left))
        {
            return false;
        }
        if (has_delta_right &&
            !sae_delta_rank_candidate_at(
                cache,
                active,
                local_rank,
                delta_start + delta_left_count,
                &delta_right))
        {
            return false;
        }

        if (has_base_left && has_delta_right &&
            sae_compare_unified_extra_candidate(
                &base_left,
                &delta_right) > 0)
        {
            high = base_left_count - 1u;
            continue;
        }
        if (has_delta_left && has_base_right &&
            sae_compare_unified_extra_candidate(
                &delta_left,
                &base_right) > 0)
        {
            low = base_left_count + 1u;
            continue;
        }
        if (!has_base_left)
        {
            *cutoff_out = delta_left;
        }
        else if (!has_delta_left)
        {
            *cutoff_out = base_left;
        }
        else if (sae_compare_unified_extra_candidate(
                     &base_left,
                     &delta_left) >= 0)
        {
            *cutoff_out = base_left;
        }
        else
        {
            *cutoff_out = delta_left;
        }
        return true;
    }
    return false;
}

static void
sae_unified_semantic_selection_build(
    const SaeEvidenceResidentPayload *resident,
    const SaeUnifiedDeltaCache *cache,
    const SaeUnifiedActiveDelta *active,
    const SaeTidMap *tid_map,
    SaeUnifiedSemanticSelection *selection
)
{
    uint32 max_rank = Max(
        resident->semantic_rank_level_count,
        sae_unified_delta_max_semantic_rank(cache)
    );
    uint64 *rank_counts;
    uint32 target;
    uint64 selected = 0;
    uint32 remainder;

    memset(selection, 0, sizeof(*selection));
    if (active->semantic_pair_count == 0 || max_rank == 0)
    {
        return;
    }
    if (max_rank > MaxAllocSize / sizeof(*rank_counts))
    {
        sae_payload_error("unified semantic rank counts are too large");
    }
    rank_counts = palloc0((Size) max_rank * sizeof(*rank_counts));
    for (uint32 rank = 0;
         rank < resident->semantic_rank_level_count;
         rank++)
    {
        rank_counts[rank] =
            sae_resident_semantic_rank_start(resident, rank + 1u) -
            sae_resident_semantic_rank_start(resident, rank);
    }
    for (uint32 i = 0; i < active->tombstone_count; i++)
    {
        uint32 doc_ord = active->tombstone_doc_ords[i];
        uint32 semantic_count;

        if (doc_ord >= resident->doc_count)
        {
            continue;
        }
        semantic_count =
            sae_resident_semantic_frontier_start(resident, doc_ord + 1u) -
            sae_resident_semantic_frontier_start(resident, doc_ord);
        for (uint32 rank = 0; rank < semantic_count; rank++)
        {
            if (rank_counts[rank] == 0)
            {
                pfree(rank_counts);
                sae_payload_error("unified semantic rank count underflow");
            }
            rank_counts[rank]--;
        }
    }
    for (const SaeUnifiedDeltaCache *segment = cache;
         segment != NULL;
         segment = segment->parent)
    {
        uint32 base = segment->header->document_base_count;

        for (uint32 i = 0;
             i < segment->header->document_count;
             i++)
        {
            const SaeUnifiedDeltaDocumentMeta *document =
                &segment->documents[i];
            uint32 delta_index = base + i;

            if (!active->live_documents[delta_index])
            {
                continue;
            }
            for (uint32 rank = 0;
                 rank < document->semantic_count;
                 rank++)
            {
                rank_counts[rank]++;
            }
        }
    }
    {
        double requested = rint(
            (double) active->lexical_pair_count *
                (double) resident->semantic_budget_ratio
        );

        requested = Max(1.0, requested);
        target = requested >= (double) active->semantic_pair_count
            ? (uint32) active->semantic_pair_count
            : (uint32) requested;
    }
    while (selection->base_rank_count < max_rank &&
           selected + rank_counts[selection->base_rank_count] <= target)
    {
        selected += rank_counts[selection->base_rank_count];
        selection->base_rank_count++;
    }
    if (selected > target)
    {
        pfree(rank_counts);
        sae_payload_error("unified semantic selected count overflow");
    }
    remainder = target - (uint32) selected;
    if (remainder > 0)
    {
        uint32 local_rank = selection->base_rank_count;
        uint32 base_cursor;
        uint32 base_end;
        uint32 delta_cursor;
        uint32 delta_end;
        bool base_ready = false;
        bool delta_ready = false;
        SaeUnifiedExtraCandidate base_candidate;
        SaeUnifiedExtraCandidate delta_candidate;

        if (local_rank >= max_rank ||
            remainder > rank_counts[local_rank])
        {
            pfree(rank_counts);
            sae_payload_error("unified semantic remainder is invalid");
        }
        if (local_rank < resident->semantic_rank_level_count)
        {
            base_cursor = sae_resident_semantic_rank_start(
                resident,
                local_rank
            );
            base_end = sae_resident_semantic_rank_start(
                resident,
                local_rank + 1u
            );
        }
        else
        {
            base_cursor = 0;
            base_end = 0;
        }
        if (cache->parent != NULL)
        {
            const SaeUnifiedDeltaCache *segments[
                II42_UNIFIED_DELTA_CACHE_MAX_SEGMENTS
            ];
            uint32 cursors[II42_UNIFIED_DELTA_CACHE_MAX_SEGMENTS];
            uint32 ends[II42_UNIFIED_DELTA_CACHE_MAX_SEGMENTS];
            bool ready[II42_UNIFIED_DELTA_CACHE_MAX_SEGMENTS];
            SaeUnifiedExtraCandidate candidates[
                II42_UNIFIED_DELTA_CACHE_MAX_SEGMENTS
            ];
            uint32 segment_count = 0;
            bool chain_base_ready = false;
            SaeUnifiedExtraCandidate chain_base_candidate;

            memset(ready, 0, sizeof(ready));
            for (const SaeUnifiedDeltaCache *segment = cache;
                 segment != NULL;
                 segment = segment->parent)
            {
                if (segment_count >=
                    II42_UNIFIED_DELTA_CACHE_MAX_SEGMENTS)
                {
                    pfree(rank_counts);
                    sae_payload_error(
                        "unified delta segment chain is too deep"
                    );
                }
                segments[segment_count] = segment;
                cursors[segment_count] =
                    sae_delta_rank_lower_bound(segment, local_rank);
                ends[segment_count] =
                    sae_delta_rank_lower_bound(
                        segment,
                        local_rank + 1u
                    );
                segment_count++;
            }
            for (uint32 picked = 0; picked < remainder; picked++)
            {
                int best_segment = -1;
                bool choose_base = false;

                if (!chain_base_ready)
                {
                    chain_base_ready = sae_next_base_rank_candidate(
                        resident,
                        active,
                        tid_map,
                        local_rank,
                        base_end,
                        &base_cursor,
                        &chain_base_candidate
                    );
                }
                for (uint32 i = 0; i < segment_count; i++)
                {
                    if (!ready[i])
                    {
                        ready[i] = sae_next_delta_rank_candidate(
                            segments[i],
                            active,
                            local_rank,
                            ends[i],
                            &cursors[i],
                            &candidates[i]
                        );
                    }
                    if (ready[i] &&
                        (best_segment < 0 ||
                         sae_compare_unified_extra_candidate(
                             &candidates[i],
                             &candidates[best_segment]
                         ) <= 0))
                    {
                        best_segment = (int) i;
                    }
                }
                choose_base = chain_base_ready &&
                    (best_segment < 0 ||
                     sae_compare_unified_extra_candidate(
                         &chain_base_candidate,
                         &candidates[best_segment]
                     ) <= 0);
                if (choose_base)
                {
                    selection->cutoff = chain_base_candidate;
                    chain_base_ready = false;
                }
                else if (best_segment >= 0)
                {
                    selection->cutoff =
                        candidates[best_segment];
                    ready[best_segment] = false;
                }
                else
                {
                    pfree(rank_counts);
                    sae_payload_error(
                        "unified semantic cutoff cannot be satisfied"
                    );
                }
            }
            selection->has_cutoff = true;
            pfree(rank_counts);
            return;
        }
        delta_cursor = sae_delta_rank_lower_bound(cache, local_rank);
        delta_end = sae_delta_rank_lower_bound(cache, local_rank + 1u);
        if (sae_unified_rank_cutoff_fast(
                resident,
                cache,
                active,
                tid_map,
                local_rank,
                base_cursor,
                base_end,
                delta_cursor,
                delta_end,
                remainder,
                &selection->cutoff))
        {
            selection->has_cutoff = true;
            pfree(rank_counts);
            return;
        }
        for (uint32 picked = 0; picked < remainder; picked++)
        {
            if (!base_ready)
            {
                base_ready = sae_next_base_rank_candidate(
                    resident,
                    active,
                    tid_map,
                    local_rank,
                    base_end,
                    &base_cursor,
                    &base_candidate
                );
            }
            if (!delta_ready)
            {
                delta_ready = sae_next_delta_rank_candidate(
                    cache,
                    active,
                    local_rank,
                    delta_end,
                    &delta_cursor,
                    &delta_candidate
                );
            }
            if (!base_ready && !delta_ready)
            {
                pfree(rank_counts);
                sae_payload_error(
                    "unified semantic cutoff cannot be satisfied"
                );
            }
            if (base_ready &&
                (!delta_ready ||
                 sae_compare_unified_extra_candidate(
                     &base_candidate,
                     &delta_candidate
                 ) <= 0))
            {
                selection->cutoff = base_candidate;
                base_ready = false;
            }
            else
            {
                selection->cutoff = delta_candidate;
                delta_ready = false;
            }
        }
        selection->has_cutoff = true;
    }
    pfree(rank_counts);
}

static bool
sae_unified_semantic_candidate_selected(
    const SaeUnifiedSemanticSelection *selection,
    const ItemPointerData *heap_tid,
    uint32 doc_ord,
    uint32 atom_id,
    float4 impact,
    uint32 local_rank
)
{
    SaeUnifiedExtraCandidate candidate;

    if (local_rank < selection->base_rank_count)
    {
        return true;
    }
    if (local_rank > selection->base_rank_count ||
        !selection->has_cutoff)
    {
        return false;
    }
    candidate.heap_tid = *heap_tid;
    candidate.live_doc_ord = doc_ord;
    candidate.atom_id = atom_id;
    candidate.impact = impact;
    return sae_compare_unified_extra_candidate(
        &candidate,
        &selection->cutoff
    ) <= 0;
}

static bool
sae_unified_semantic_selection_extends(
    const SaeUnifiedSemanticSelection *base,
    const SaeUnifiedSemanticSelection *current
)
{
    if (current->base_rank_count > base->base_rank_count)
    {
        return true;
    }
    if (current->base_rank_count < base->base_rank_count)
    {
        return false;
    }
    if (!base->has_cutoff)
    {
        return true;
    }
    if (!current->has_cutoff)
    {
        return false;
    }
    return sae_compare_unified_extra_candidate(
        &current->cutoff,
        &base->cutoff
    ) >= 0;
}

static void
sae_unified_base_semantic_selection_build(
    const SaeEvidenceResidentPayload *resident,
    const SaeTidMap *tid_map,
    SaeUnifiedSemanticSelection *selection
)
{
    double requested;
    uint32 target;
    uint64 selected = 0;

    memset(selection, 0, sizeof(*selection));
    if (resident->semantic_frontier_pair_count == 0 ||
        resident->semantic_rank_level_count == 0)
    {
        return;
    }
    requested = rint(
        (double) resident->lexical_pair_count *
            (double) resident->semantic_budget_ratio
    );
    requested = Max(1.0, requested);
    target = requested >=
            (double) resident->semantic_frontier_pair_count
        ? resident->semantic_frontier_pair_count
        : (uint32) requested;

    while (
        selection->base_rank_count <
            resident->semantic_rank_level_count
    )
    {
        uint32 rank = selection->base_rank_count;
        uint32 start = sae_resident_semantic_rank_start(
            resident,
            rank
        );
        uint32 end = sae_resident_semantic_rank_start(
            resident,
            rank + 1u
        );
        uint64 count = (uint64) end - (uint64) start;

        if (selected + count > target)
        {
            break;
        }
        selected += count;
        selection->base_rank_count++;
    }
    if (selected < target)
    {
        uint32 local_rank = selection->base_rank_count;
        uint32 start;
        uint32 selected_index;

        if (local_rank >= resident->semantic_rank_level_count)
        {
            sae_payload_error(
                "base semantic selection exceeds rank levels"
            );
        }
        start = sae_resident_semantic_rank_start(
            resident,
            local_rank
        );
        selected_index = target - (uint32) selected - 1u;
        if (!sae_base_rank_candidate_at(
                resident,
                tid_map,
                local_rank,
                start + selected_index,
                &selection->cutoff))
        {
            sae_payload_error(
                "base semantic selection cutoff is unavailable"
            );
        }
        selection->has_cutoff = true;
    }
}

static void
sae_unified_delta_cache_selections_build(
    const SaeEvidenceResidentPayload *resident,
    Ii42SemanticReader *reader,
    SaeUnifiedDeltaCache *cache
)
{
    SaeUnifiedDeltaCacheHeader *header;
    SaeUnifiedActiveDelta active;
    SaeSemanticTidContext tid_context;
    SaeTidMap tid_map;
    SaeUnifiedSemanticSelection selection;
    SaeUnifiedSemanticSelection base_selection;
    uint64 document_count;

    if (resident == NULL || reader == NULL || cache == NULL ||
        cache->header == NULL || cache->owned_block == NULL)
    {
        sae_payload_error(
            "unified delta cache semantic selection inputs are invalid"
        );
    }
    document_count =
        (uint64) resident->doc_count + cache->header->document_count;
    if (document_count > INT_MAX)
    {
        sae_payload_error(
            "unified delta cache semantic selection is too large"
        );
    }

    memset(&tid_context, 0, sizeof(tid_context));
    memset(&tid_map, 0, sizeof(tid_map));
    tid_context.reader = reader;
    tid_context.delta_cache = cache;
    tid_context.base_doc_count = resident->doc_count;
    tid_map.count = (int) document_count;
    tid_map.read = sae_semantic_reader_read_raw_tid;
    tid_map.read_context = &tid_context;

    sae_unified_active_delta_build(resident, cache, &active);
    sae_unified_semantic_selection_build(
        resident,
        cache,
        &active,
        &tid_map,
        &selection
    );
    sae_unified_base_semantic_selection_build(
        resident,
        &tid_map,
        &base_selection
    );
    sae_unified_active_delta_free(&active);

    header = (SaeUnifiedDeltaCacheHeader *) cache->owned_block;
    header->semantic_selection = selection;
    header->base_semantic_selection = base_selection;
}

static void
sae_unified_delta_cache_selections_validate(
    const SaeEvidenceResidentPayload *resident,
    const SaeUnifiedDeltaCache *cache,
    const SaeUnifiedSemanticSelection *selection,
    const SaeUnifiedSemanticSelection *base_selection
)
{
    uint32 max_rank = Max(
        resident->semantic_rank_level_count,
        cache->max_semantic_rank
    );
    uint64 document_count =
        (uint64) resident->doc_count + cache->header->document_count;

    if (selection->base_rank_count > max_rank ||
        base_selection->base_rank_count >
            resident->semantic_rank_level_count)
    {
        sae_payload_error(
            "cached unified semantic selection rank is invalid"
        );
    }
    if ((selection->has_cutoff &&
         (selection->base_rank_count >= max_rank ||
          !ItemPointerIsValid(&selection->cutoff.heap_tid) ||
          selection->cutoff.live_doc_ord >= document_count ||
          selection->cutoff.atom_id < resident->lexical_dims ||
          selection->cutoff.atom_id >= resident->atom_count ||
          !isfinite((double) selection->cutoff.impact) ||
          selection->cutoff.impact <= 0.0f)) ||
        (base_selection->has_cutoff &&
         (base_selection->base_rank_count >=
              resident->semantic_rank_level_count ||
          !ItemPointerIsValid(&base_selection->cutoff.heap_tid) ||
          base_selection->cutoff.live_doc_ord >= resident->doc_count ||
          base_selection->cutoff.atom_id < resident->lexical_dims ||
          base_selection->cutoff.atom_id >= resident->atom_count ||
          !isfinite((double) base_selection->cutoff.impact) ||
          base_selection->cutoff.impact <= 0.0f)))
    {
        sae_payload_error("cached unified semantic cutoff is invalid");
    }
}

static uint32
sae_base_rank_selected_prefix(
    const SaeEvidenceResidentPayload *resident,
    const SaeTidMap *tid_map,
    uint32 local_rank,
    const SaeUnifiedSemanticSelection *selection
)
{
    uint32 start = sae_resident_semantic_rank_start(
        resident,
        local_rank
    );
    uint32 end = sae_resident_semantic_rank_start(
        resident,
        local_rank + 1u
    );
    uint32 count = end - start;
    uint32 low = 0;
    uint32 high = count;

    if (local_rank < selection->base_rank_count)
    {
        return count;
    }
    if (local_rank > selection->base_rank_count ||
        !selection->has_cutoff)
    {
        return 0;
    }
    while (low < high)
    {
        uint32 middle = low + (high - low) / 2u;
        SaeUnifiedExtraCandidate candidate;

        if (!sae_base_rank_candidate_at(
                resident,
                tid_map,
                local_rank,
                start + middle,
                &candidate))
        {
            sae_payload_error(
                "unified base semantic boundary is unavailable"
            );
        }
        if (sae_compare_unified_extra_candidate(
                &candidate,
                &selection->cutoff) <= 0)
        {
            low = middle + 1u;
        }
        else
        {
            high = middle;
        }
    }
    return low;
}

static SaeUnifiedBaseSemanticAddition *
sae_unified_base_semantic_additions_build(
    const SaeEvidenceResidentPayload *resident,
    const SaeUnifiedActiveDelta *active,
    const SaeTidMap *tid_map,
    const SaeUnifiedSemanticSelection *base_selection,
    const SaeUnifiedSemanticSelection *selection,
    uint32 *addition_count_out
)
{
    SaeUnifiedBaseSemanticAddition *additions = NULL;
    uint32 addition_count = 0;
    uint32 addition_capacity = 0;
    uint32 first_rank;
    uint32 last_rank;

    *addition_count_out = 0;
    if (active->tombstone_count > 0 ||
        selection->base_rank_count <
            base_selection->base_rank_count ||
        resident->semantic_rank_level_count == 0)
    {
        return NULL;
    }
    first_rank = base_selection->base_rank_count;
    if (first_rank >= resident->semantic_rank_level_count)
    {
        return NULL;
    }
    last_rank = Min(
        selection->base_rank_count,
        resident->semantic_rank_level_count - 1u
    );
    for (uint32 local_rank = first_rank;
         local_rank <= last_rank;
         local_rank++)
    {
        uint32 start = sae_resident_semantic_rank_start(
            resident,
            local_rank
        );
        uint32 old_count = sae_base_rank_selected_prefix(
            resident,
            tid_map,
            local_rank,
            base_selection
        );
        uint32 new_count = sae_base_rank_selected_prefix(
            resident,
            tid_map,
            local_rank,
            selection
        );

        for (uint32 selected_index = old_count;
             selected_index < new_count;
             selected_index++)
        {
            SaeUnifiedExtraCandidate candidate;

            if (!sae_base_rank_candidate_at(
                    resident,
                    tid_map,
                    local_rank,
                    start + selected_index,
                    &candidate))
            {
                if (additions != NULL)
                {
                    pfree(additions);
                }
                sae_payload_error(
                    "unified base semantic addition is unavailable"
                );
            }
            if (addition_count == addition_capacity)
            {
                uint32 next_capacity = addition_capacity == 0
                    ? 64u
                    : addition_capacity * 2u;

                if (next_capacity < addition_capacity ||
                    (Size) next_capacity >
                        MaxAllocSize / sizeof(*additions))
                {
                    if (additions != NULL)
                    {
                        pfree(additions);
                    }
                    sae_payload_error(
                        "unified semantic additions are too large"
                    );
                }
                additions = additions == NULL
                    ? palloc(
                        (Size) next_capacity * sizeof(*additions))
                    : repalloc(
                        additions,
                        (Size) next_capacity * sizeof(*additions));
                addition_capacity = next_capacity;
            }
            additions[addition_count].candidate = candidate;
            additions[addition_count].local_rank = local_rank;
            addition_count++;
        }
    }
    if (addition_count > 1)
    {
        qsort(
            additions,
            addition_count,
            sizeof(*additions),
            sae_compare_base_semantic_addition
        );
    }
    *addition_count_out = addition_count;
    return additions;
}

static void
sae_unified_delta_cache_semantic_metadata_build(
    const Ii42UnifiedDeltaIdentity *identity,
    const SaeEvidenceResidentPayload *resident,
    Ii42SemanticReader *reader,
    SaeUnifiedDeltaCache *cache
)
{
    const SaeUnifiedDeltaCacheHeader *old_header;
    SaeUnifiedDeltaCacheHeader *mutable_header;
    SaeUnifiedDeltaCacheHeader *new_header;
    SaeUnifiedDeltaCache expanded;
    SaeUnifiedActiveDelta active;
    SaeSemanticTidContext tid_context;
    SaeTidMap tid_map;
    SaeUnifiedBaseSemanticAddition *additions = NULL;
    uint32 addition_count = 0;
    bool semantic_head_monotonic;
    void *old_block;
    void *new_block;
    Size live_documents_offset;
    Size live_heap_tids_offset;
    Size tombstone_doc_ords_offset;
    Size tombstone_records_offset;
    Size semantic_rank_counts_offset;
    Size documents_offset;
    Size lexical_values_offset;
    Size semantic_values_offset;
    Size lexical_postings_offset;
    Size semantic_postings_offset;
    Size rank_candidates_offset;
    Size lexical_head_patches_offset;
    Size lexical_head_candidates_offset;
    Size semantic_additions_offset;
    Size new_size;
    uint64 document_count;

    if (identity == NULL || resident == NULL || reader == NULL ||
        cache == NULL || cache->header == NULL ||
        cache->owned_block == NULL || cache->shared_lease >= 0)
    {
        sae_payload_error(
            "unified delta cache semantic metadata inputs are invalid"
        );
    }
    old_header = cache->header;
    old_block = cache->owned_block;
    document_count =
        (uint64) resident->doc_count + old_header->document_count;
    if (document_count > INT_MAX)
    {
        sae_payload_error(
            "unified delta cache semantic metadata is too large"
        );
    }

    memset(&tid_context, 0, sizeof(tid_context));
    memset(&tid_map, 0, sizeof(tid_map));
    tid_context.reader = reader;
    tid_context.delta_cache = cache;
    tid_context.base_doc_count = resident->doc_count;
    tid_map.count = (int) document_count;
    tid_map.read = sae_semantic_reader_read_raw_tid;
    tid_map.read_context = &tid_context;

    sae_unified_active_delta_build(resident, cache, &active);
    semantic_head_monotonic =
        active.tombstone_count == 0 &&
        sae_unified_semantic_selection_extends(
            &old_header->base_semantic_selection,
            &old_header->semantic_selection
        );
    if (semantic_head_monotonic)
    {
        additions = sae_unified_base_semantic_additions_build(
            resident,
            &active,
            &tid_map,
            &old_header->base_semantic_selection,
            &old_header->semantic_selection,
            &addition_count
        );
    }
    sae_unified_active_delta_free(&active);

    if (addition_count == 0)
    {
        mutable_header = (SaeUnifiedDeltaCacheHeader *) old_block;
        mutable_header->semantic_head_monotonic =
            semantic_head_monotonic ? 1u : 0u;
        cache->semantic_head_monotonic = semantic_head_monotonic;
        return;
    }

    new_size = sae_unified_delta_cache_layout(
        old_header->document_count,
        old_header->tombstone_count,
        old_header->unique_tombstone_count,
        old_header->max_semantic_rank,
        old_header->lexical_posting_count,
        old_header->semantic_posting_count,
        old_header->rank_candidate_count,
        old_header->lexical_head_patch_count,
        old_header->lexical_head_candidate_count,
        addition_count,
        &live_documents_offset,
        &live_heap_tids_offset,
        &tombstone_doc_ords_offset,
        &tombstone_records_offset,
        &semantic_rank_counts_offset,
        &documents_offset,
        &lexical_values_offset,
        &semantic_values_offset,
        &lexical_postings_offset,
        &semantic_postings_offset,
        &rank_candidates_offset,
        &lexical_head_patches_offset,
        &lexical_head_candidates_offset,
        &semantic_additions_offset
    );
    if (new_size > MaxAllocSize ||
        semantic_additions_offset != cache->block_size)
    {
        pfree(additions);
        sae_payload_error(
            "unified semantic addition cache layout is invalid"
        );
    }
    new_block = palloc0(new_size);
    memcpy(new_block, old_block, cache->block_size);
    new_header = new_block;
    new_header->total_size = (uint64) new_size;
    new_header->semantic_addition_count = addition_count;
    new_header->semantic_head_monotonic = 1u;
    new_header->semantic_additions_offset =
        (uint64) semantic_additions_offset;
    memcpy(
        (char *) new_block + semantic_additions_offset,
        additions,
        (Size) addition_count * sizeof(*additions)
    );
    if (!sae_unified_delta_cache_view_init(
            new_block,
            new_size,
            identity,
            &expanded))
    {
        pfree(new_block);
        pfree(additions);
        sae_payload_error(
            "expanded unified semantic metadata cache is invalid"
        );
    }
    expanded.owned_block = new_block;
    pfree(old_block);
    pfree(additions);
    *cache = expanded;
}

static uint32
sae_base_semantic_addition_lower_bound(
    const SaeUnifiedBaseSemanticAddition *additions,
    uint32 addition_count,
    uint32 atom_id
)
{
    uint32 low = 0;
    uint32 high = addition_count;

    while (low < high)
    {
        uint32 middle = low + (high - low) / 2u;

        if (additions[middle].candidate.atom_id < atom_id)
        {
            low = middle + 1u;
        }
        else
        {
            high = middle;
        }
    }
    return low;
}

static void
sae_unified_head_insert(
    SaeUnifiedPostingCandidate *head,
    uint32 *head_count,
    uint32 capacity,
    const SaeUnifiedPostingCandidate *candidate
)
{
    uint32 insert_at;

    if (capacity == 0)
    {
        return;
    }
    insert_at = *head_count;
    if (*head_count == capacity)
    {
        if (sae_compare_posting_candidate(
                candidate,
                &head[capacity - 1u]) >= 0)
        {
            return;
        }
        insert_at = capacity - 1u;
    }
    else
    {
        (*head_count)++;
    }
    while (insert_at > 0 &&
           sae_compare_posting_candidate(
               candidate,
               &head[insert_at - 1u]) < 0)
    {
        if (insert_at < capacity)
        {
            head[insert_at] = head[insert_at - 1u];
        }
        insert_at--;
    }
    head[insert_at] = *candidate;
}

static void
sae_unified_query_candidate_add(
    SaeUnifiedQueryCandidate *candidates,
    uint32 *candidate_count,
    uint32 capacity,
    uint32 *candidate_slots,
    uint32 candidate_slot_count,
    const SaeUnifiedPostingCandidate *source
)
{
    uint32 slot_mask = candidate_slot_count - 1u;
    uint32 slot = (
        source->doc_ord * UINT32_C(2654435761)
    ) & slot_mask;

    while (candidate_slots[slot] != UINT32_MAX)
    {
        uint32 candidate_index = candidate_slots[slot];

        if (candidates[candidate_index].doc_ord == source->doc_ord)
        {
            return;
        }
        slot = (slot + 1u) & slot_mask;
    }
    if (*candidate_count >= capacity)
    {
        sae_payload_error("unified query candidate capacity exceeded");
    }
    candidate_slots[slot] = *candidate_count;
    candidates[*candidate_count].heap_tid = source->heap_tid;
    candidates[*candidate_count].doc_ord = source->doc_ord;
    candidates[*candidate_count].source_index = source->source_index;
    candidates[*candidate_count].base_document = source->base_document;
    (*candidate_count)++;
}

static int
sae_compare_unified_query_candidate_doc_ord(
    const void *left_ptr,
    const void *right_ptr
)
{
    const SaeUnifiedQueryCandidate *left = left_ptr;
    const SaeUnifiedQueryCandidate *right = right_ptr;

    if (left->doc_ord < right->doc_ord)
    {
        return -1;
    }
    if (left->doc_ord > right->doc_ord)
    {
        return 1;
    }
    return 0;
}

static SaeUnifiedLiveDoc *
sae_load_unified_live_docs(
    const SaeEvidenceResidentPayload *resident,
    const Ii42UnifiedDelta *delta,
    const SaeTidMap *tid_map,
    Snapshot snapshot,
    uint32 *live_count_out,
    uint64 *lexical_pair_count_out,
    SaeUnifiedSemanticPair **semantic_pairs_out,
    uint32 *semantic_pair_count_out
)
{
    Size capacity = (Size) resident->doc_count + delta->document_count;
    SaeUnifiedLiveDoc *live_docs;
    SaeUnifiedSemanticPair *semantic_pairs;
    bool *tombstoned;
    uint64 lexical_pair_count = 0;
    uint64 semantic_pair_count = 0;
    uint32 live_count = 0;
    uint32 semantic_cursor = 0;

    if (capacity > MaxAllocSize / sizeof(*live_docs))
    {
        sae_payload_error("unified live document set is too large");
    }
    live_docs = palloc0(capacity * sizeof(*live_docs));
    tombstoned = palloc0(capacity * sizeof(*tombstoned));
    for (uint32 i = 0; i < delta->tombstone_count; i++)
    {
        uint32 doc_ord = delta->tombstone_doc_ords[i];

        if (!sae_unified_delta_record_visible(
                delta->tombstone_xids[i],
                snapshot,
                NULL))
        {
            continue;
        }
        if ((Size) doc_ord >= capacity)
        {
            pfree(tombstoned);
            pfree(live_docs);
            sae_payload_error("unified tombstone is out of range");
        }
        tombstoned[doc_ord] = true;
    }
    for (uint32 doc_ord = 0; doc_ord < resident->doc_count; doc_ord++)
    {
        ItemPointerData heap_tid;
        uint32 lexical_start;
        uint32 lexical_end;
        uint32 semantic_start;
        uint32 semantic_end;

        if (tombstoned[doc_ord] ||
            tid_map == NULL || tid_map->read == NULL ||
            !tid_map->read(tid_map->read_context, doc_ord, &heap_tid))
        {
            continue;
        }
        lexical_start = sae_resident_lexical_start(resident, doc_ord);
        lexical_end = sae_resident_lexical_start(resident, doc_ord + 1u);
        semantic_start = sae_resident_semantic_frontier_start(
            resident,
            doc_ord
        );
        semantic_end = sae_resident_semantic_frontier_start(
            resident,
            doc_ord + 1u
        );
        if (lexical_start > lexical_end ||
            lexical_end > resident->lexical_pair_count ||
            semantic_start > semantic_end ||
            semantic_end > resident->semantic_frontier_pair_count)
        {
            sae_payload_error("unified base document row is invalid");
        }
        live_docs[live_count].heap_tid = heap_tid;
        live_docs[live_count].doc_ord = doc_ord;
        live_docs[live_count].source_index = doc_ord;
        live_docs[live_count].doc_length = sae_resident_doc_length(
            resident,
            doc_ord
        );
        live_docs[live_count].semantic_count =
            semantic_end - semantic_start;
        live_docs[live_count].base_document = true;
        lexical_pair_count += lexical_end - lexical_start;
        semantic_pair_count += semantic_end - semantic_start;
        live_count++;
    }
    for (uint32 i = 0; i < delta->document_count; i++)
    {
        const Ii42UnifiedDeltaDocument *source = &delta->documents[i];
        ItemPointerData heap_tid;

        if (!sae_unified_delta_record_visible(
                source->record_xid,
                snapshot,
                NULL) ||
            tombstoned[source->doc_ord] ||
            tid_map == NULL || tid_map->read == NULL ||
            !tid_map->read(
                tid_map->read_context,
                source->doc_ord,
                &heap_tid))
        {
            continue;
        }
        live_docs[live_count].heap_tid = heap_tid;
        live_docs[live_count].doc_ord = source->doc_ord;
        live_docs[live_count].source_index = i;
        live_docs[live_count].doc_length = source->doc_length;
        live_docs[live_count].semantic_count = source->semantic_atom_count;
        live_docs[live_count].base_document = false;
        lexical_pair_count += source->lexical_atom_count;
        semantic_pair_count += source->semantic_atom_count;
        live_count++;
    }
    pfree(tombstoned);
    if (semantic_pair_count > UINT32_MAX ||
        semantic_pair_count > MaxAllocSize / sizeof(*semantic_pairs))
    {
        pfree(live_docs);
        sae_payload_error("unified semantic frontier is too large");
    }
    qsort(
        live_docs,
        live_count,
        sizeof(*live_docs),
        sae_compare_unified_live_doc
    );
    semantic_pairs = palloc0(
        (Size) semantic_pair_count * sizeof(*semantic_pairs)
    );
    for (uint32 i = 0; i < live_count; i++)
    {
        SaeUnifiedLiveDoc *document = &live_docs[i];

        document->semantic_start = semantic_cursor;
        if (document->base_document)
        {
            uint32 source_start = sae_resident_semantic_frontier_start(
                resident,
                document->source_index
            );

            for (uint32 j = 0; j < document->semantic_count; j++)
            {
                semantic_pairs[semantic_cursor + j].atom_id =
                    sae_resident_semantic_frontier_atom_id(
                        resident,
                        source_start + j
                    );
                semantic_pairs[semantic_cursor + j].impact =
                    sae_resident_semantic_frontier_impact(
                        resident,
                        source_start + j
                    );
            }
        }
        else
        {
            const Ii42UnifiedDeltaDocument *source =
                &delta->documents[document->source_index];

            for (uint32 j = 0; j < document->semantic_count; j++)
            {
                uint32 atom_id = source->semantic_atom_ids[j];
                float4 impact = source->semantic_atom_weights[j];

                if (atom_id < resident->lexical_dims ||
                    atom_id >= resident->atom_count ||
                    !isfinite((double) impact) || impact <= 0.0f)
                {
                    pfree(semantic_pairs);
                    pfree(live_docs);
                    sae_payload_error("unified delta semantic row is invalid");
                }
                semantic_pairs[semantic_cursor + j].atom_id = atom_id;
                semantic_pairs[semantic_cursor + j].impact = impact;
            }
        }
        if (document->semantic_count > 1)
        {
            qsort(
                semantic_pairs + semantic_cursor,
                document->semantic_count,
                sizeof(*semantic_pairs),
                sae_compare_unified_semantic_pair
            );
        }
        semantic_cursor += document->semantic_count;
    }
    *live_count_out = live_count;
    *lexical_pair_count_out = lexical_pair_count;
    *semantic_pairs_out = semantic_pairs;
    *semantic_pair_count_out = (uint32) semantic_pair_count;
    return live_docs;
}

static void
sae_select_unified_semantic_budget(
    const SaeEvidenceResidentPayload *resident,
    SaeUnifiedLiveDoc *live_docs,
    uint32 live_count,
    uint64 lexical_pair_count,
    SaeUnifiedSemanticPair *semantic_pairs,
    uint32 semantic_pair_count
)
{
    uint32 low = 0;
    uint32 high = 0;
    uint32 base_k;
    uint32 target = 0;
    uint64 base_count = 0;
    uint32 remainder;
    SaeUnifiedExtraCandidate *extras;
    uint32 extra_count = 0;

    if (semantic_pair_count == 0)
    {
        return;
    }
    {
        double requested = rint(
            (double) lexical_pair_count *
                (double) resident->semantic_budget_ratio
        );

        requested = Max(1.0, requested);
        target = requested >= (double) semantic_pair_count
            ? semantic_pair_count
            : (uint32) requested;
    }
    for (uint32 i = 0; i < live_count; i++)
    {
        high = Max(high, live_docs[i].semantic_count);
    }
    while (low < high)
    {
        uint32 middle = low + (high - low + 1u) / 2u;
        uint64 required = 0;

        for (uint32 i = 0; i < live_count; i++)
        {
            required += Min(live_docs[i].semantic_count, middle);
            if (required > target)
            {
                break;
            }
        }
        if (required <= target)
        {
            low = middle;
        }
        else
        {
            high = middle - 1u;
        }
    }
    base_k = low;
    extras = palloc0((Size) live_count * sizeof(*extras));
    for (uint32 i = 0; i < live_count; i++)
    {
        SaeUnifiedLiveDoc *document = &live_docs[i];

        document->semantic_keep_count = Min(
            document->semantic_count,
            base_k
        );
        base_count += document->semantic_keep_count;
        if (document->semantic_count > document->semantic_keep_count)
        {
            const SaeUnifiedSemanticPair *candidate =
                &semantic_pairs[
                    document->semantic_start +
                    document->semantic_keep_count
                ];

            extras[extra_count].heap_tid = document->heap_tid;
            extras[extra_count].live_doc_ord = i;
            extras[extra_count].atom_id = candidate->atom_id;
            extras[extra_count].impact = candidate->impact;
            extra_count++;
        }
    }
    if (base_count > target)
    {
        pfree(extras);
        sae_payload_error("unified semantic base budget overflow");
    }
    remainder = target - (uint32) base_count;
    if (remainder > extra_count)
    {
        pfree(extras);
        sae_payload_error("unified semantic budget cannot be satisfied");
    }
    qsort(
        extras,
        extra_count,
        sizeof(*extras),
        sae_compare_unified_extra_candidate
    );
    for (uint32 i = 0; i < remainder; i++)
    {
        SaeUnifiedLiveDoc *document =
            &live_docs[extras[i].live_doc_ord];

        document->semantic_keep_count++;
        document->semantic_extra = true;
    }
    pfree(extras);
}

static uint32
sae_unified_document_term_frequency(
    const SaeEvidenceResidentPayload *resident,
    const Ii42UnifiedDelta *delta,
    const SaeUnifiedLiveDoc *document,
    uint32 atom_id
)
{
    uint32 low = 0;
    uint32 high;

    if (document->base_document)
    {
        uint32 start = sae_resident_lexical_start(
            resident,
            document->source_index
        );
        uint32 end = sae_resident_lexical_start(
            resident,
            document->source_index + 1u
        );

        high = end - start;
        while (low < high)
        {
            uint32 middle = low + (high - low) / 2u;
            uint32 candidate = sae_resident_lexical_atom_id(
                resident,
                start + middle
            );

            if (candidate < atom_id)
            {
                low = middle + 1u;
            }
            else
            {
                high = middle;
            }
        }
        if (low < end - start &&
            sae_resident_lexical_atom_id(resident, start + low) == atom_id)
        {
            return sae_resident_lexical_term_frequency(
                resident,
                start + low
            );
        }
        return 0;
    }
    else
    {
        const Ii42UnifiedDeltaDocument *source =
            &delta->documents[document->source_index];

        high = source->lexical_atom_count;
        while (low < high)
        {
            uint32 middle = low + (high - low) / 2u;
            uint32 candidate = source->lexical_atom_ids[middle];

            if (candidate < atom_id)
            {
                low = middle + 1u;
            }
            else
            {
                high = middle;
            }
        }
        if (low < source->lexical_atom_count &&
            source->lexical_atom_ids[low] == atom_id)
        {
            if (atom_id >= resident->lexical_dims)
            {
                sae_payload_error("unified delta lexical atom is out of range");
            }
            return source->lexical_term_frequencies[low];
        }
        return 0;
    }
}

static float4
sae_unified_document_atom_impact(
    const SaeEvidenceResidentPayload *resident,
    const Ii42UnifiedDelta *delta,
    const SaeUnifiedLiveDoc *document,
    const SaeUnifiedSemanticPair *semantic_pairs,
    uint32 atom_id,
    double average_doc_length,
    double lexical_idf
)
{
    if (atom_id < resident->lexical_dims)
    {
        uint32 term_frequency = sae_unified_document_term_frequency(
            resident,
            delta,
            document,
            atom_id
        );
        double score;

        if (term_frequency == 0)
        {
            return 0.0f;
        }
        score = lexical_idf * ii42_score_tfc(
            (ii42_method) resident->method,
            (double) term_frequency,
            (double) document->doc_length,
            average_doc_length,
            (double) resident->k1,
            (double) resident->b,
            (double) resident->delta
        );
        if (ii42_method_requires_nonoccurrence(
                (ii42_method) resident->method))
        {
            score -= lexical_idf * ii42_score_tfc(
                (ii42_method) resident->method,
                0.0,
                average_doc_length,
                average_doc_length,
                (double) resident->k1,
                (double) resident->b,
                (double) resident->delta
            );
        }
        if (!isfinite(score) || score <= 0.0 || score > FLT_MAX)
        {
            return 0.0f;
        }
        return (float4) score;
    }

    for (uint32 i = 0; i < document->semantic_keep_count; i++)
    {
        const SaeUnifiedSemanticPair *pair =
            &semantic_pairs[document->semantic_start + i];

        if (pair->atom_id == atom_id)
        {
            return pair->impact;
        }
    }
    return 0.0f;
}

static float4
sae_unified_lexical_impact(
    const SaeEvidenceResidentPayload *resident,
    uint32 doc_length,
    uint32 term_frequency,
    double average_doc_length,
    double lexical_idf
)
{
    double score;

    if (term_frequency == 0 || lexical_idf <= 0.0)
    {
        return 0.0f;
    }
    score = lexical_idf * ii42_score_tfc(
        (ii42_method) resident->method,
        (double) term_frequency,
        (double) doc_length,
        average_doc_length,
        (double) resident->k1,
        (double) resident->b,
        (double) resident->delta
    );
    if (ii42_method_requires_nonoccurrence(
            (ii42_method) resident->method))
    {
        score -= lexical_idf * ii42_score_tfc(
            (ii42_method) resident->method,
            0.0,
            average_doc_length,
            average_doc_length,
            (double) resident->k1,
            (double) resident->b,
            (double) resident->delta
        );
    }
    if (!isfinite(score) || score <= 0.0 || score > FLT_MAX)
    {
        return 0.0f;
    }
    return (float4) score;
}

static uint32
sae_base_document_term_frequency(
    const SaeEvidenceResidentPayload *resident,
    uint32 doc_ord,
    uint32 atom_id
)
{
    uint32 start = sae_resident_lexical_start(resident, doc_ord);
    uint32 end = sae_resident_lexical_start(resident, doc_ord + 1u);
    uint32 low = 0;
    uint32 high = end - start;

    while (low < high)
    {
        uint32 middle = low + (high - low) / 2u;
        uint32 candidate = sae_resident_lexical_atom_id(
            resident,
            start + middle
        );

        if (candidate < atom_id)
        {
            low = middle + 1u;
        }
        else
        {
            high = middle;
        }
    }
    if (low < end - start &&
        sae_resident_lexical_atom_id(resident, start + low) == atom_id)
    {
        return sae_resident_lexical_term_frequency(
            resident,
            start + low
        );
    }
    return 0;
}

static bool
sae_unified_posting_candidate_same(
    const SaeUnifiedPostingCandidate *left,
    const SaeUnifiedPostingCandidate *right
)
{
    return sae_compare_item_pointer_data(
               &left->heap_tid,
               &right->heap_tid) == 0 &&
        left->doc_ord == right->doc_ord &&
        left->source_index == right->source_index &&
        left->base_document == right->base_document;
}

static void
sae_unified_lexical_delta_head_add(
    const SaeEvidenceResidentPayload *resident,
    const SaeUnifiedDeltaCache *cache,
    const SaeUnifiedActiveDelta *active,
    uint32 atom_id,
    double average_doc_length,
    double lexical_idf,
    SaeUnifiedPostingCandidate *head,
    uint32 *head_count
)
{
    uint32 delta_start = sae_delta_lexical_lower_bound(cache, atom_id);
    uint32 delta_end = sae_delta_lexical_lower_bound(
        cache,
        atom_id + 1u
    );

    for (uint32 cursor = delta_start; cursor < delta_end; cursor++)
    {
        const SaeUnifiedDeltaLexicalPosting *posting =
            &cache->lexical_postings[cursor];
        const SaeUnifiedDeltaDocumentMeta *document =
            &cache->documents[posting->delta_index];
        SaeUnifiedPostingCandidate candidate;

        if (!active->live_documents[posting->delta_index])
        {
            continue;
        }
        candidate.heap_tid =
            active->live_heap_tids[posting->delta_index];
        candidate.doc_ord = document->doc_ord;
        candidate.source_index = posting->delta_index;
        candidate.base_document = false;
        candidate.impact = sae_unified_lexical_impact(
            resident,
            document->doc_length,
            posting->term_frequency,
            average_doc_length,
            lexical_idf
        );
        if (candidate.impact > 0.0f)
        {
            sae_unified_head_insert(
                head,
                head_count,
                resident->impact_head_size,
                &candidate
            );
        }
    }
}

static void
sae_unified_lexical_head_patches_build(
    const SaeEvidenceResidentPayload *resident,
    Ii42SemanticReader *reader,
    const SaeUnifiedDeltaCache *cache,
    SaeUnifiedDeltaLexicalHeadPatch **patches_out,
    uint32 *patch_count_out,
    SaeUnifiedDeltaLexicalHeadCandidate **candidates_out,
    uint32 *candidate_count_out
)
{
    SaeUnifiedActiveDelta active;
    SaeUnifiedDeltaLexicalHeadPatch *patches;
    SaeUnifiedDeltaLexicalHeadCandidate *candidates = NULL;
    SaeUnifiedPostingCandidate *fast_head;
    SaeUnifiedPostingCandidate *exact_head;
    uint32 *tombstone_df_decrements;
    uint32 patch_count = 0;
    uint32 candidate_count = 0;
    uint32 candidate_capacity = 0;
    double average_doc_length;

    *patches_out = NULL;
    *patch_count_out = 0;
    *candidates_out = NULL;
    *candidate_count_out = 0;
    if (resident == NULL || reader == NULL ||
        resident->lexical_dims == 0)
    {
        return;
    }
    sae_unified_active_delta_build(resident, cache, &active);
    average_doc_length =
        (double) active.total_doc_length / (double) active.live_count;
    if (average_doc_length <= 0.0)
    {
        average_doc_length = 1.0;
    }
    patches = palloc0(
        (Size) resident->lexical_dims * sizeof(*patches)
    );
    fast_head = palloc0(
        (Size) resident->impact_head_size * sizeof(*fast_head)
    );
    exact_head = palloc0(
        (Size) resident->impact_head_size * sizeof(*exact_head)
    );
    tombstone_df_decrements = palloc0(
        (Size) resident->lexical_dims *
            sizeof(*tombstone_df_decrements)
    );
    for (uint32 i = 0; i < active.tombstone_count; i++)
    {
        uint32 doc_ord = active.tombstone_doc_ords[i];
        uint32 start;
        uint32 end;

        if (doc_ord >= resident->doc_count)
        {
            continue;
        }
        start = sae_resident_lexical_start(resident, doc_ord);
        end = sae_resident_lexical_start(resident, doc_ord + 1u);
        for (uint32 cursor = start; cursor < end; cursor++)
        {
            uint32 atom_id = sae_resident_lexical_atom_id(
                resident,
                cursor
            );

            if (atom_id >= resident->lexical_dims ||
                tombstone_df_decrements[atom_id] == UINT32_MAX)
            {
                sae_payload_error(
                    "unified lexical tombstone count overflow"
                );
            }
            tombstone_df_decrements[atom_id]++;
        }
    }

    for (uint32 atom_id = 0;
         atom_id < resident->lexical_dims;
         atom_id++)
    {
        uint32 base_start = sae_resident_lexical_atom_start(
            resident,
            atom_id
        );
        uint32 base_end = sae_resident_lexical_atom_start(
            resident,
            atom_id + 1u
        );
        uint32 base_head_start = sae_resident_head_start(
            resident,
            atom_id
        );
        uint32 base_head_end = sae_resident_head_start(
            resident,
            atom_id + 1u
        );
        uint32 base_posting_count = base_end - base_start;
        uint32 base_head_count = base_head_end - base_head_start;
        uint32 delta_start = sae_delta_lexical_lower_bound(
            cache,
            atom_id
        );
        uint32 delta_end = sae_delta_lexical_lower_bound(
            cache,
            atom_id + 1u
        );
        uint32 document_frequency = base_posting_count;
        uint32 fast_count = 0;
        uint32 exact_count = 0;
        uint32 tombstone_decrement =
            tombstone_df_decrements[atom_id];
        double lexical_idf = 0.0;
        bool directly_affected =
            delta_start < delta_end || tombstone_decrement > 0;
        bool same;

        if (base_posting_count == base_head_count &&
            base_head_count <= resident->impact_head_size &&
            !directly_affected)
        {
            continue;
        }
        memset(
            fast_head,
            0,
            (Size) resident->impact_head_size * sizeof(*fast_head)
        );
        memset(
            exact_head,
            0,
            (Size) resident->impact_head_size * sizeof(*exact_head)
        );
        if (tombstone_decrement > document_frequency)
        {
            sae_payload_error(
                "unified lexical patch DF underflow"
            );
        }
        document_frequency -= tombstone_decrement;
        for (uint32 cursor = delta_start;
             cursor < delta_end;
             cursor++)
        {
            if (active.live_documents[
                    cache->lexical_postings[cursor].delta_index])
            {
                document_frequency++;
            }
        }
        if (document_frequency > 0)
        {
            lexical_idf = ii42_score_idf(
                (ii42_method) resident->idf_method,
                (double) document_frequency,
                (double) active.live_count
            );
        }
        for (uint32 cursor = base_head_start;
             cursor < base_head_end;
             cursor++)
        {
            SaeUnifiedPostingCandidate candidate;
            uint32 doc_ord = sae_resident_head_doc_ord(
                resident,
                cursor
            );
            uint32 term_frequency;

            if (sae_active_tombstone_contains(&active, doc_ord) ||
                !ii42_semantic_reader_read_tid(
                    reader,
                    doc_ord,
                    &candidate.heap_tid))
            {
                continue;
            }
            term_frequency = sae_base_document_term_frequency(
                resident,
                doc_ord,
                atom_id
            );
            if (term_frequency == 0)
            {
                sae_payload_error(
                    "unified lexical patch base head diverged"
                );
            }
            candidate.doc_ord = doc_ord;
            candidate.source_index = doc_ord;
            candidate.base_document = true;
            candidate.impact = sae_unified_lexical_impact(
                resident,
                sae_resident_doc_length(resident, doc_ord),
                term_frequency,
                average_doc_length,
                lexical_idf
            );
            if (candidate.impact > 0.0f)
            {
                sae_unified_head_insert(
                    fast_head,
                    &fast_count,
                    resident->impact_head_size,
                    &candidate
                );
            }
        }
        sae_unified_lexical_delta_head_add(
            resident,
            cache,
            &active,
            atom_id,
            average_doc_length,
            lexical_idf,
            fast_head,
            &fast_count
        );
        for (uint32 cursor = base_start; cursor < base_end; cursor++)
        {
            SaeUnifiedPostingCandidate candidate;
            uint32 doc_ord = sae_resident_lexical_atom_doc_ord(
                resident,
                cursor
            );

            if (sae_active_tombstone_contains(&active, doc_ord) ||
                !ii42_semantic_reader_read_tid(
                    reader,
                    doc_ord,
                    &candidate.heap_tid))
            {
                continue;
            }
            candidate.doc_ord = doc_ord;
            candidate.source_index = doc_ord;
            candidate.base_document = true;
            candidate.impact = sae_unified_lexical_impact(
                resident,
                sae_resident_doc_length(resident, doc_ord),
                sae_resident_lexical_atom_term_frequency(
                    resident,
                    cursor
                ),
                average_doc_length,
                lexical_idf
            );
            if (candidate.impact > 0.0f)
            {
                sae_unified_head_insert(
                    exact_head,
                    &exact_count,
                    resident->impact_head_size,
                    &candidate
                );
            }
        }
        sae_unified_lexical_delta_head_add(
            resident,
            cache,
            &active,
            atom_id,
            average_doc_length,
            lexical_idf,
            exact_head,
            &exact_count
        );
        same = fast_count == exact_count;
        for (uint32 i = 0; same && i < exact_count; i++)
        {
            same = sae_unified_posting_candidate_same(
                &fast_head[i],
                &exact_head[i]
            );
        }
        if (same && !directly_affected)
        {
            continue;
        }
        if (UINT32_MAX - candidate_count < exact_count)
        {
            sae_payload_error(
                "unified lexical head patch count overflow"
            );
        }
        if (candidate_count + exact_count > candidate_capacity)
        {
            uint32 required = candidate_count + exact_count;
            uint32 next_capacity = Max(candidate_capacity, 128u);

            while (next_capacity < required)
            {
                if (next_capacity > UINT32_MAX / 2u)
                {
                    next_capacity = required;
                    break;
                }
                next_capacity *= 2u;
            }
            if ((Size) next_capacity >
                MaxAllocSize / sizeof(*candidates))
            {
                sae_payload_error(
                    "unified lexical head patches are too large"
                );
            }
            candidates = candidates == NULL
                ? palloc(
                    (Size) next_capacity * sizeof(*candidates))
                : repalloc(
                    candidates,
                    (Size) next_capacity * sizeof(*candidates));
            candidate_capacity = next_capacity;
        }
        patches[patch_count].atom_id = atom_id;
        patches[patch_count].candidate_start = candidate_count;
        patches[patch_count].candidate_count = exact_count;
        for (uint32 i = 0; i < exact_count; i++)
        {
            candidates[candidate_count].heap_tid =
                exact_head[i].heap_tid;
            candidates[candidate_count].doc_ord =
                exact_head[i].doc_ord;
            candidates[candidate_count].source_index =
                exact_head[i].source_index;
            candidates[candidate_count].impact =
                exact_head[i].impact;
            candidates[candidate_count].base_document =
                exact_head[i].base_document;
            candidate_count++;
        }
        patch_count++;
    }
    pfree(exact_head);
    pfree(fast_head);
    pfree(tombstone_df_decrements);
    sae_unified_active_delta_free(&active);
    if (patch_count == 0)
    {
        pfree(patches);
        if (candidates != NULL)
        {
            pfree(candidates);
        }
        return;
    }
    *patches_out = patches;
    *patch_count_out = patch_count;
    *candidates_out = candidates;
    *candidate_count_out = candidate_count;
}

static double
sae_score_unified_base_candidate_lexical(
    const SaeEvidenceResidentPayload *resident,
    const SaeUnifiedBaseCandidateMeta *meta,
    const float4 *query_weights,
    const double *lexical_idfs,
    double average_doc_length,
    uint8 *lexical_buffer,
    Size lexical_buffer_bytes,
    SaeCandidateTrace *trace
)
{
    Size lexical_bytes = sae_resident_mul_size(
        (Size) meta->lexical_count,
        8u
    );
    const uint8 *lexical_data;
    double score = 0.0;

    if (meta->lexical_count == 0)
    {
        return 0.0;
    }
    if (lexical_bytes == 0)
    {
        sae_payload_error("unified base lexical byte count is invalid");
    }
    if (resident->read_fn != NULL)
    {
        if (lexical_bytes > lexical_buffer_bytes ||
            (lexical_bytes > 0 && lexical_buffer == NULL))
        {
            sae_payload_error(
                "unified base document buffer is too small"
            );
        }
        if (lexical_bytes > 0)
        {
            sae_resident_copy_bytes(
                resident,
                resident->lexical_pairs_offset +
                    (Size) meta->lexical_start * 8u,
                lexical_buffer,
                lexical_bytes
            );
        }
        lexical_data = lexical_buffer;
    }
    else
    {
        lexical_data = lexical_bytes == 0
            ? NULL
            : sae_resident_read_bytes(
                resident,
                resident->lexical_pairs_offset +
                    (Size) meta->lexical_start * 8u,
                lexical_bytes
            );
    }
    for (uint32 i = 0; i < meta->lexical_count; i++)
    {
        const uint8 *pair = lexical_data + (Size) i * 8u;
        uint32 atom_id = sae_decode_u32(pair);
        uint32 term_frequency = sae_decode_u32(pair + 4u);
        float4 query_weight;

        if (atom_id >= resident->lexical_dims || term_frequency == 0)
        {
            sae_payload_error("unified base lexical pair is invalid");
        }
        query_weight = query_weights[atom_id];
        trace->rerank_doc_terms++;
        if (query_weight != 0.0f)
        {
            float4 impact = sae_unified_lexical_impact(
                resident,
                meta->doc_length,
                term_frequency,
                average_doc_length,
                lexical_idfs[atom_id]
            );

            if (impact > 0.0f)
            {
                score += (double) query_weight * (double) impact;
                trace->rerank_score_terms++;
                trace->rerank_slice_hits++;
            }
        }
    }
    return score;
}

static double
sae_score_unified_base_candidate_semantic(
    const SaeEvidenceResidentPayload *resident,
    const SaeUnifiedSemanticSelection *selection,
    const SaeUnifiedQueryCandidate *candidate,
    const SaeUnifiedBaseCandidateMeta *meta,
    const float4 *query_weights,
    uint32 *semantic_seen,
    uint32 semantic_seen_marker,
    uint8 *semantic_buffer,
    Size semantic_buffer_bytes,
    SaeCandidateTrace *trace
)
{
    Size semantic_bytes = sae_resident_mul_size(
        (Size) meta->semantic_count,
        8u
    );
    const uint8 *semantic_data;
    double score = 0.0;

    if (meta->semantic_count == 0)
    {
        return 0.0;
    }
    if (semantic_bytes == 0)
    {
        sae_payload_error("unified base semantic byte count is invalid");
    }
    if (resident->read_fn != NULL)
    {
        if (semantic_bytes > semantic_buffer_bytes ||
            (semantic_bytes > 0 && semantic_buffer == NULL))
        {
            sae_payload_error(
                "unified base document buffer is too small"
            );
        }
        if (semantic_bytes > 0)
        {
            sae_resident_copy_bytes(
                resident,
                resident->semantic_frontier_pairs_offset +
                    (Size) meta->semantic_start * 8u,
                semantic_buffer,
                semantic_bytes
            );
        }
        semantic_data = semantic_buffer;
    }
    else
    {
        semantic_data = semantic_bytes == 0
            ? NULL
            : sae_resident_read_bytes(
                resident,
                resident->semantic_frontier_pairs_offset +
                    (Size) meta->semantic_start * 8u,
                semantic_bytes
            );
    }
    for (uint32 local_rank = 0;
         local_rank < meta->semantic_count;
         local_rank++)
    {
        const uint8 *pair =
            semantic_data + (Size) local_rank * 8u;
        uint32 atom_id = sae_decode_u32(pair);
        uint32 semantic_slot;
        uint32 impact_bits = sae_decode_u32(pair + 4u);
        float4 impact;
        float4 query_weight;

        if (atom_id < resident->lexical_dims ||
            atom_id >= resident->atom_count)
        {
            sae_payload_error("unified base semantic pair is invalid");
        }
        semantic_slot = atom_id - resident->lexical_dims;
        memcpy(&impact, &impact_bits, sizeof(impact));
        if (!isfinite((double) impact) || impact <= 0.0f)
        {
            sae_payload_error("unified base semantic impact is invalid");
        }
        query_weight = query_weights[atom_id];

        trace->rerank_doc_terms++;
        if (query_weight != 0.0f &&
            semantic_seen[semantic_slot] != semantic_seen_marker)
        {
            semantic_seen[semantic_slot] = semantic_seen_marker;
            if (sae_unified_semantic_candidate_selected(
                    selection,
                    &candidate->heap_tid,
                    candidate->source_index,
                    atom_id,
                    impact,
                    local_rank))
            {
                score += (double) query_weight * (double) impact;
                trace->rerank_score_terms++;
                trace->rerank_slice_hits++;
            }
        }
    }
    return score;
}

static double
sae_score_unified_delta_candidate(
    const SaeEvidenceResidentPayload *resident,
    const SaeUnifiedDeltaCache *cache,
    uint32 delta_index,
    const SaeUnifiedSemanticSelection *selection,
    const ItemPointerData *heap_tid,
    const float4 *query_weights,
    const double *lexical_idfs,
    uint32 *semantic_seen,
    uint32 semantic_seen_marker,
    double average_doc_length,
    SaeCandidateTrace *trace
)
{
    uint32 local_index = 0;
    const SaeUnifiedDeltaCache *segment =
        sae_unified_delta_document_segment(
            cache,
            delta_index,
            &local_index
        );
    const SaeUnifiedDeltaDocumentMeta *document;
    uint32 semantic_limit = selection->base_rank_count +
        (selection->has_cutoff ? 1u : 0u);
    uint32 semantic_count;
    double score = 0.0;

    if (segment == NULL)
    {
        sae_payload_error("unified delta candidate is out of range");
    }
    document = &segment->documents[local_index];
    semantic_count = Min(document->semantic_count, semantic_limit);
    for (uint32 i = 0; i < document->lexical_count; i++)
    {
        const SaeUnifiedDeltaLexicalValue *value =
            &segment->lexical_values[document->lexical_start + i];
        uint32 atom_id = value->atom_id;
        float4 query_weight = query_weights[atom_id];

        trace->rerank_doc_terms++;
        if (query_weight != 0.0f)
        {
            float4 impact = sae_unified_lexical_impact(
                resident,
                document->doc_length,
                value->term_frequency,
                average_doc_length,
                lexical_idfs[atom_id]
            );

            if (impact > 0.0f)
            {
                score += (double) query_weight * (double) impact;
                trace->rerank_score_terms++;
                trace->rerank_slice_hits++;
            }
        }
    }
    for (uint32 local_rank = 0;
         local_rank < semantic_count;
         local_rank++)
    {
        const SaeUnifiedDeltaSemanticValue *value =
            &segment->semantic_values[
                document->semantic_start + local_rank
            ];
        uint32 atom_id = value->atom_id;
        uint32 semantic_slot;
        float4 query_weight = query_weights[atom_id];
        float4 impact = value->impact;

        if (atom_id < resident->lexical_dims ||
            atom_id >= resident->atom_count)
        {
            sae_payload_error("unified delta semantic atom is invalid");
        }
        semantic_slot = atom_id - resident->lexical_dims;
        trace->rerank_doc_terms++;
        if (query_weight != 0.0f &&
            semantic_seen[semantic_slot] != semantic_seen_marker)
        {
            semantic_seen[semantic_slot] = semantic_seen_marker;
            if (sae_unified_semantic_candidate_selected(
                    selection,
                    heap_tid,
                    document->doc_ord,
                    atom_id,
                    impact,
                    local_rank))
            {
                score += (double) query_weight * (double) impact;
                trace->rerank_score_terms++;
                trace->rerank_slice_hits++;
            }
        }
    }
    return score;
}

static void
sae_unified_lexical_head_build(
    const SaeEvidenceResidentPayload *resident,
    const SaeUnifiedDeltaCache *cache,
    const SaeUnifiedActiveDelta *active,
    uint32 atom_id,
    SaeUnifiedPostingCandidate *head,
    uint32 *head_count_out,
    double *lexical_idf_out,
    SaeCandidateTrace *trace
)
{
    uint32 base_start = sae_resident_lexical_atom_start(
        resident,
        atom_id
    );
    uint32 base_end = sae_resident_lexical_atom_start(
        resident,
        atom_id + 1u
    );
    uint32 base_head_start = sae_resident_head_start(
        resident,
        atom_id
    );
    uint32 base_head_end = sae_resident_head_start(
        resident,
        atom_id + 1u
    );
    uint32 base_posting_count = base_end - base_start;
    uint32 document_frequency = base_posting_count;
    uint32 head_count = 0;
    double lexical_idf = 0.0;
    const SaeUnifiedDeltaLexicalHeadPatch *head_patch;

    for (uint32 i = 0; i < active->tombstone_count; i++)
    {
        uint32 doc_ord = active->tombstone_doc_ords[i];

        if (doc_ord < resident->doc_count &&
            sae_base_document_term_frequency(
                resident,
                doc_ord,
                atom_id) > 0)
        {
            if (document_frequency == 0)
            {
                sae_payload_error(
                    "unified lexical document frequency underflow"
                );
            }
            document_frequency--;
        }
    }
    for (const SaeUnifiedDeltaCache *segment = cache;
         segment != NULL;
         segment = segment->parent)
    {
        uint32 segment_start =
            sae_delta_lexical_lower_bound(segment, atom_id);
        uint32 segment_end =
            sae_delta_lexical_lower_bound(segment, atom_id + 1u);

        for (uint32 cursor = segment_start;
             cursor < segment_end;
             cursor++)
        {
            if (active->live_documents[
                    segment->lexical_postings[cursor].delta_index])
            {
                document_frequency++;
            }
        }
    }
    if (document_frequency > 0)
    {
        lexical_idf = ii42_score_idf(
            (ii42_method) resident->idf_method,
            (double) document_frequency,
            (double) active->live_count
        );
    }
    if (cache->header->exact_head_rebuild)
    {
        double average_doc_length =
            (double) active->total_doc_length /
                (double) active->live_count;

        if (average_doc_length <= 0.0)
        {
            average_doc_length = 1.0;
        }
        for (uint32 cursor = base_start;
             cursor < base_end;
             cursor++)
        {
            SaeUnifiedPostingCandidate candidate;
            uint32 doc_ord = sae_resident_lexical_atom_doc_ord(
                resident,
                cursor
            );

            trace->generator_decoded_postings++;
            if (sae_active_tombstone_contains(active, doc_ord))
            {
                continue;
            }
            ItemPointerSetInvalid(&candidate.heap_tid);
            candidate.doc_ord = doc_ord;
            candidate.source_index = doc_ord;
            candidate.base_document = true;
            candidate.impact = sae_unified_lexical_impact(
                resident,
                sae_resident_doc_length(resident, doc_ord),
                sae_resident_lexical_atom_term_frequency(
                    resident,
                    cursor
                ),
                average_doc_length,
                lexical_idf
            );
            if (candidate.impact > 0.0f)
            {
                sae_unified_head_insert(
                    head,
                    &head_count,
                    resident->impact_head_size,
                    &candidate
                );
            }
        }
        for (const SaeUnifiedDeltaCache *segment = cache;
             segment != NULL;
             segment = segment->parent)
        {
            uint32 segment_start =
                sae_delta_lexical_lower_bound(segment, atom_id);
            uint32 segment_end =
                sae_delta_lexical_lower_bound(
                    segment,
                    atom_id + 1u
                );

            for (uint32 cursor = segment_start;
                 cursor < segment_end;
                 cursor++)
            {
                const SaeUnifiedDeltaLexicalPosting *posting =
                    &segment->lexical_postings[cursor];
                const SaeUnifiedDeltaDocumentMeta *document =
                    sae_unified_delta_document_at(
                        cache,
                        posting->delta_index
                    );
                SaeUnifiedPostingCandidate candidate;

                trace->generator_decoded_postings++;
                trace->delta_cache_decoded_postings++;
                if (!active->live_documents[posting->delta_index] ||
                    document == NULL)
                {
                    continue;
                }
                candidate.heap_tid =
                    active->live_heap_tids[posting->delta_index];
                candidate.doc_ord = document->doc_ord;
                candidate.source_index = posting->delta_index;
                candidate.base_document = false;
                candidate.impact = sae_unified_lexical_impact(
                    resident,
                    document->doc_length,
                    posting->term_frequency,
                    average_doc_length,
                    lexical_idf
                );
                if (candidate.impact > 0.0f)
                {
                    sae_unified_head_insert(
                        head,
                        &head_count,
                        resident->impact_head_size,
                        &candidate
                    );
                }
            }
        }
        *head_count_out = head_count;
        *lexical_idf_out = lexical_idf;
        return;
    }
    head_patch = sae_delta_lexical_head_patch(cache, atom_id);
    if (head_patch != NULL)
    {
        uint64 patch_end =
            (uint64) head_patch->candidate_start +
                (uint64) head_patch->candidate_count;

        if (head_patch->candidate_count >
                resident->impact_head_size ||
            patch_end > cache->lexical_head_candidate_count)
        {
            sae_payload_error("unified lexical head patch is invalid");
        }
        for (uint32 i = 0; i < head_patch->candidate_count; i++)
        {
            const SaeUnifiedDeltaLexicalHeadCandidate *source =
                &cache->lexical_head_candidates[
                    head_patch->candidate_start + i];

            head[i].heap_tid = source->heap_tid;
            head[i].doc_ord = source->doc_ord;
            head[i].source_index = source->source_index;
            head[i].impact = source->impact;
            head[i].base_document = source->base_document;
            trace->generator_decoded_postings++;
            trace->delta_cache_decoded_postings++;
        }
        *head_count_out = head_patch->candidate_count;
        *lexical_idf_out = lexical_idf;
        return;
    }

    for (uint32 cursor = base_head_start;
         cursor < base_head_end;
         cursor++)
    {
        SaeUnifiedPostingCandidate candidate;
        uint32 doc_ord = sae_resident_head_doc_ord(
            resident,
            cursor
        );

        trace->generator_decoded_postings++;
        ItemPointerSetInvalid(&candidate.heap_tid);
        candidate.doc_ord = doc_ord;
        candidate.source_index = doc_ord;
        candidate.base_document = true;
        candidate.impact = sae_resident_head_impact(
            resident,
            cursor
        );
        head[head_count++] = candidate;
    }
    *head_count_out = head_count;
    *lexical_idf_out = lexical_idf;
}

static void
sae_unified_delta_semantic_head_add(
    const SaeEvidenceResidentPayload *resident,
    const SaeUnifiedDeltaCache *cache,
    const SaeUnifiedActiveDelta *active,
    const SaeUnifiedSemanticSelection *selection,
    uint32 atom_id,
    SaeUnifiedPostingCandidate *head,
    uint32 *head_count,
    SaeCandidateTrace *trace
)
{
    for (const SaeUnifiedDeltaCache *segment = cache;
         segment != NULL;
         segment = segment->parent)
    {
        uint32 delta_start =
            sae_delta_semantic_lower_bound(segment, atom_id);
        uint32 delta_end =
            sae_delta_semantic_lower_bound(segment, atom_id + 1u);

        for (uint32 cursor = delta_start;
             cursor < delta_end;
             cursor++)
        {
            const SaeUnifiedDeltaSemanticPosting *posting =
                &segment->semantic_postings[cursor];
            const SaeUnifiedDeltaDocumentMeta *document =
                sae_unified_delta_document_at(
                    cache,
                    posting->delta_index
                );
            SaeUnifiedPostingCandidate candidate;

            if (posting->local_rank > selection->base_rank_count ||
                (posting->local_rank ==
                    selection->base_rank_count &&
                 !selection->has_cutoff))
            {
                break;
            }
            trace->generator_decoded_postings++;
            trace->delta_cache_decoded_postings++;
            if (document == NULL ||
                !active->live_documents[posting->delta_index] ||
                !sae_unified_semantic_candidate_selected(
                    selection,
                    &active->live_heap_tids[posting->delta_index],
                    document->doc_ord,
                    atom_id,
                    posting->impact,
                    posting->local_rank))
            {
                continue;
            }
            candidate.heap_tid =
                active->live_heap_tids[posting->delta_index];
            candidate.doc_ord = document->doc_ord;
            candidate.source_index = posting->delta_index;
            candidate.base_document = false;
            candidate.impact = posting->impact;
            sae_unified_head_insert(
                head,
                head_count,
                resident->impact_head_size,
                &candidate
            );
        }
    }
}

static bool
sae_unified_head_contains_doc_ord(
    const SaeUnifiedPostingCandidate *head,
    uint32 head_count,
    uint32 doc_ord
)
{
    for (uint32 i = 0; i < head_count; i++)
    {
        if (head[i].doc_ord == doc_ord)
        {
            return true;
        }
    }
    return false;
}

static void
sae_unified_semantic_head_build(
    const SaeEvidenceResidentPayload *resident,
    const SaeUnifiedDeltaCache *cache,
    const SaeUnifiedActiveDelta *active,
    const SaeTidMap *tid_map,
    const SaeUnifiedSemanticSelection *selection,
    const SaeUnifiedBaseSemanticAddition *additions,
    uint32 addition_count,
    bool semantic_head_monotonic,
    uint32 atom_id,
    SaeUnifiedPostingCandidate *head,
    uint32 *head_count_out,
    SaeCandidateTrace *trace
)
{
    uint32 semantic_atom = atom_id - resident->lexical_dims;
    uint32 base_start = sae_resident_semantic_atom_start(
        resident,
        semantic_atom
    );
    uint32 base_end = sae_resident_semantic_atom_start(
        resident,
        semantic_atom + 1u
    );
    uint32 base_head_start = sae_resident_head_start(
        resident,
        atom_id
    );
    uint32 base_head_end = sae_resident_head_start(
        resident,
        atom_id + 1u
    );
    uint32 head_count = 0;

    if (semantic_head_monotonic)
    {
        for (uint32 cursor = base_head_start;
             cursor < base_head_end;
             cursor++)
        {
            SaeUnifiedPostingCandidate candidate;
            uint32 doc_ord = sae_resident_head_doc_ord(
                resident,
                cursor
            );

            trace->generator_decoded_postings++;
            if (tid_map == NULL || tid_map->read == NULL ||
                !tid_map->read(
                    tid_map->read_context,
                    doc_ord,
                    &candidate.heap_tid))
            {
                sae_payload_error(
                    "unified semantic base head TID is unavailable"
                );
            }
            candidate.doc_ord = doc_ord;
            candidate.source_index = doc_ord;
            candidate.base_document = true;
            candidate.impact = sae_resident_head_impact(
                resident,
                cursor
            );
            head[head_count++] = candidate;
        }
        {
            uint32 cursor = sae_base_semantic_addition_lower_bound(
                additions,
                addition_count,
                atom_id
            );

            while (cursor < addition_count &&
                   additions[cursor].candidate.atom_id == atom_id)
            {
                SaeUnifiedPostingCandidate candidate;
                const SaeUnifiedExtraCandidate *addition =
                    &additions[cursor++].candidate;

                trace->generator_decoded_postings++;
                candidate.heap_tid = addition->heap_tid;
                candidate.doc_ord = addition->live_doc_ord;
                candidate.source_index = addition->live_doc_ord;
                candidate.base_document = true;
                candidate.impact = addition->impact;
                sae_unified_head_insert(
                    head,
                    &head_count,
                    resident->impact_head_size,
                    &candidate
                );
            }
        }
        sae_unified_delta_semantic_head_add(
            resident,
            cache,
            active,
            selection,
            atom_id,
            head,
            &head_count,
            trace
        );
        *head_count_out = head_count;
        return;
    }
    sae_unified_delta_semantic_head_add(
        resident,
        cache,
        active,
        selection,
        atom_id,
        head,
        &head_count,
        trace
    );
    for (uint32 cursor = base_start; cursor < base_end; cursor++)
    {
        SaeUnifiedPostingCandidate candidate;
        uint32 doc_ord = sae_resident_semantic_atom_doc_ord(
            resident,
            cursor
        );
        uint32 local_rank =
            sae_resident_semantic_atom_local_rank(
                resident,
                cursor
            );
        uint32 candidate_atom_id;
        float4 impact;

        trace->generator_decoded_postings++;
        sae_base_semantic_pair_at_rank(
            resident,
            doc_ord,
            local_rank,
            &candidate_atom_id,
            &impact
        );
        /*
         * Semantic atom postings are stored by descending impact.
         * Once the exact base head is full, a strictly smaller impact
         * cannot displace its tail. Equal impacts must still be visited
         * so the stable TID tie-break remains exact.
         */
        if (head_count == resident->impact_head_size &&
            impact < head[head_count - 1u].impact)
        {
            break;
        }
        if (candidate_atom_id != atom_id ||
            sae_unified_head_contains_doc_ord(
                head,
                head_count,
                doc_ord) ||
            sae_active_tombstone_contains(active, doc_ord) ||
            tid_map == NULL || tid_map->read == NULL ||
            !tid_map->read(
                tid_map->read_context,
                doc_ord,
                &candidate.heap_tid) ||
            !sae_unified_semantic_candidate_selected(
                selection,
                &candidate.heap_tid,
                doc_ord,
                atom_id,
                impact,
                local_rank))
        {
            continue;
        }
        candidate.doc_ord = doc_ord;
        candidate.source_index = doc_ord;
        candidate.base_document = true;
        candidate.impact = impact;
        sae_unified_head_insert(
            head,
            &head_count,
            resident->impact_head_size,
            &candidate
        );
    }
    *head_count_out = head_count;
}

static SaeCandidateResult
sae_run_unified_delta_cache_query(
    const SaeEvidenceResidentPayload *resident,
    const SaeQueryRow *query,
    const SaeUnifiedDeltaCache *cache,
    const SaeCandidateTrace *cache_trace,
    const SaeTidMap *structural_tid_map,
    const SaeTidMap *visible_tid_map,
    uint32 top_k
)
{
    SaeCandidateResult result;
    SaeUnifiedActiveDelta active;
    SaeUnifiedSemanticSelection selection;
    SaeUnifiedSemanticSelection base_selection;
    const SaeUnifiedBaseSemanticAddition *semantic_additions;
    uint32 semantic_addition_count;
    bool semantic_head_monotonic;
    SaeQueryDim *query_dims = NULL;
    uint32 query_dim_count = 0;
    float4 *query_weights = NULL;
    double *lexical_idfs = NULL;
    uint8 *base_lexical_buffer = NULL;
    uint8 *base_semantic_buffer = NULL;
    Size base_lexical_buffer_bytes = 0;
    Size base_semantic_buffer_bytes = 0;
    SaeUnifiedBaseCandidateMeta *base_candidate_meta = NULL;
    SaeUnifiedPostingCandidate *head = NULL;
    SaeUnifiedQueryCandidate *candidates = NULL;
    uint32 *candidate_slots = NULL;
    SaeUnifiedFinalScore *scores = NULL;
    SaeSemanticTidContext *tid_context;
    uint32 candidate_capacity;
    uint32 candidate_slot_count = 1u;
    uint32 candidate_count = 0;
    uint32 score_count = 0;
    uint32 *semantic_seen = NULL;
    double average_doc_length;

    memset(&result, 0, sizeof(result));
    if (cache_trace != NULL)
    {
        result.trace = *cache_trace;
    }
    memset(&active, 0, sizeof(active));
    if (top_k == 0)
    {
        result.rows = palloc0(0);
        return result;
    }
    if (visible_tid_map == NULL ||
        visible_tid_map->read_context == NULL ||
        structural_tid_map == NULL ||
        structural_tid_map->read_context !=
            visible_tid_map->read_context)
    {
        sae_payload_error("unified delta TID context is invalid");
    }
    tid_context =
        (SaeSemanticTidContext *) visible_tid_map->read_context;
    tid_context->delta_cache = cache;
    sae_unified_active_delta_build(
        resident,
        cache,
        &active
    );
    query_dims = sae_prepare_query_dims(
        query,
        resident->atom_count,
        &query_dim_count
    );
    result.trace.query_terms = query_dim_count;
    result.trace.selected_terms = query_dim_count;
    if (query_dim_count == 0 || active.live_count == 0)
    {
        result.rows = palloc0(0);
        pfree(query_dims);
        sae_unified_active_delta_free(&active);
        tid_context->delta_cache = NULL;
        return result;
    }
    query_weights = palloc0(
        (Size) resident->atom_count * sizeof(*query_weights)
    );
    for (uint32 i = 0; i < query_dim_count; i++)
    {
        query_weights[query_dims[i].global_dim_id] =
            query_dims[i].query_weight;
    }
    if (cache->header->exact_head_rebuild)
    {
        sae_unified_base_semantic_selection_build(
            resident,
            structural_tid_map,
            &base_selection
        );
        sae_unified_semantic_selection_build(
            resident,
            cache,
            &active,
            structural_tid_map,
            &selection
        );
        semantic_head_monotonic = false;
        semantic_additions = NULL;
        semantic_addition_count = 0;
    }
    else
    {
        selection = cache->header->semantic_selection;
        base_selection = cache->header->base_semantic_selection;
        sae_unified_delta_cache_selections_validate(
            resident,
            cache,
            &selection,
            &base_selection
        );
        semantic_head_monotonic =
            active.tombstone_count == 0 &&
            sae_unified_semantic_selection_extends(
                &base_selection,
                &selection
            );
        if (semantic_head_monotonic !=
            cache->semantic_head_monotonic)
        {
            sae_payload_error(
                "cached unified semantic head metadata is inconsistent"
            );
        }
        semantic_additions = cache->semantic_additions;
        semantic_addition_count = cache->semantic_addition_count;
    }
    average_doc_length =
        (double) active.total_doc_length / (double) active.live_count;
    if (average_doc_length <= 0.0)
    {
        average_doc_length = 1.0;
    }
    if (query_dim_count > UINT32_MAX / resident->impact_head_size)
    {
        sae_payload_error("unified query candidate count overflow");
    }
    candidate_capacity = query_dim_count * resident->impact_head_size;
    if ((Size) candidate_capacity >
        MaxAllocSize / sizeof(*candidates))
    {
        sae_payload_error("unified query candidate set is too large");
    }
    if (candidate_capacity > UINT32_MAX / 2u)
    {
        sae_payload_error("unified query candidate hash is too large");
    }
    while (candidate_slot_count < candidate_capacity * 2u)
    {
        if (candidate_slot_count > UINT32_MAX / 2u)
        {
            sae_payload_error("unified query candidate hash overflow");
        }
        candidate_slot_count *= 2u;
    }
    if ((Size) candidate_slot_count >
        MaxAllocSize / sizeof(*candidate_slots))
    {
        sae_payload_error("unified query candidate hash is too large");
    }
    /*
     * Only lexical atoms present in the query are read below, and each one
     * is initialized while its head is built. Avoid clearing the complete
     * atom namespace on every delta-cache query.
     */
    lexical_idfs = palloc(
        (Size) Max(resident->lexical_dims, 1u) * sizeof(*lexical_idfs)
    );
    head = palloc(
        (Size) resident->impact_head_size * sizeof(*head)
    );
    candidates = palloc(
        (Size) candidate_capacity * sizeof(*candidates)
    );
    candidate_slots = palloc(
        (Size) candidate_slot_count * sizeof(*candidate_slots)
    );
    memset(
        candidate_slots,
        0xff,
        (Size) candidate_slot_count * sizeof(*candidate_slots)
    );

    for (uint32 query_index = 0;
         query_index < query_dim_count;
         query_index++)
    {
        uint32 atom_id = query_dims[query_index].global_dim_id;
        uint32 head_count = 0;

        if (atom_id < resident->lexical_dims)
        {
            sae_unified_lexical_head_build(
                resident,
                cache,
                &active,
                atom_id,
                head,
                &head_count,
                &lexical_idfs[atom_id],
                &result.trace
            );
        }
        else
        {
            sae_unified_semantic_head_build(
                resident,
                cache,
                &active,
                structural_tid_map,
                &selection,
                semantic_additions,
                semantic_addition_count,
                semantic_head_monotonic,
                atom_id,
                head,
                &head_count,
                &result.trace
            );
        }
        result.trace.generator_entry_visits++;
        result.trace.candidate_postings += head_count;
        for (uint32 i = 0; i < head_count; i++)
        {
            sae_unified_query_candidate_add(
                candidates,
                &candidate_count,
                candidate_capacity,
                candidate_slots,
                candidate_slot_count,
                &head[i]
            );
        }
    }
    if (candidate_count > 1)
    {
        qsort(
            candidates,
            candidate_count,
            sizeof(*candidates),
            sae_compare_unified_query_candidate_doc_ord
        );
    }
    for (uint32 i = 0; i < candidate_count; i++)
    {
        if (!candidates[i].base_document ||
            ItemPointerIsValid(&candidates[i].heap_tid))
        {
            continue;
        }
        if (structural_tid_map->read == NULL ||
            !structural_tid_map->read(
                structural_tid_map->read_context,
                candidates[i].source_index,
                &candidates[i].heap_tid))
        {
            sae_payload_error(
                "unified base candidate TID is unavailable"
            );
        }
    }
    result.trace.candidate_docs = candidate_count;
    base_candidate_meta = palloc0(
        (Size) candidate_count * sizeof(*base_candidate_meta)
    );
    {
        uint32 max_lexical_pairs = 0;
        uint32 max_semantic_pairs = 0;
        uint32 semantic_limit = selection.base_rank_count +
            (selection.has_cutoff ? 1u : 0u);

        /*
         * Read each metadata section in candidate order. The relation-backed
         * reader keeps one page pinned, so section-wise passes avoid
         * alternating between distant lexical and semantic pages.
         */
        for (uint32 i = 0; i < candidate_count; i++)
        {
            if (!candidates[i].base_document)
            {
                continue;
            }
            base_candidate_meta[i].doc_length =
                sae_resident_doc_length(
                    resident,
                    candidates[i].source_index
                );
        }
        for (uint32 i = 0; i < candidate_count; i++)
        {
            uint32 start;
            uint32 end;

            if (!candidates[i].base_document)
            {
                continue;
            }
            start = sae_resident_lexical_start(
                resident,
                candidates[i].source_index
            );
            end = sae_resident_lexical_start(
                resident,
                candidates[i].source_index + 1u
            );
            base_candidate_meta[i].lexical_start = start;
            base_candidate_meta[i].lexical_count = end - start;
            max_lexical_pairs = Max(
                max_lexical_pairs,
                base_candidate_meta[i].lexical_count
            );
        }
        for (uint32 i = 0; i < candidate_count; i++)
        {
            uint32 start;
            uint32 end;

            if (!candidates[i].base_document)
            {
                continue;
            }
            start = sae_resident_semantic_frontier_start(
                resident,
                candidates[i].source_index
            );
            end = sae_resident_semantic_frontier_start(
                resident,
                candidates[i].source_index + 1u
            );
            base_candidate_meta[i].semantic_start = start;
            base_candidate_meta[i].semantic_count = Min(
                end - start,
                semantic_limit
            );
            max_semantic_pairs = Max(
                max_semantic_pairs,
                base_candidate_meta[i].semantic_count
            );
        }
        if (resident->read_fn != NULL)
        {
            base_lexical_buffer_bytes = sae_resident_mul_size(
                (Size) max_lexical_pairs,
                8u
            );
            base_semantic_buffer_bytes = sae_resident_mul_size(
                (Size) max_semantic_pairs,
                8u
            );
            if (base_lexical_buffer_bytes > MaxAllocSize ||
                base_semantic_buffer_bytes > MaxAllocSize)
            {
                sae_payload_error(
                    "unified base document buffers are too large"
                );
            }
            if (base_lexical_buffer_bytes > 0)
            {
                base_lexical_buffer = palloc(
                    base_lexical_buffer_bytes
                );
            }
            if (base_semantic_buffer_bytes > 0)
            {
                base_semantic_buffer = palloc(
                    base_semantic_buffer_bytes
                );
            }
        }
    }
    scores = palloc((Size) candidate_count * sizeof(*scores));
    semantic_seen = palloc0(
        (Size) Max(
            resident->atom_count - resident->lexical_dims,
            1u
        ) * sizeof(*semantic_seen)
    );
    for (uint32 candidate_index = 0;
         candidate_index < candidate_count;
         candidate_index++)
    {
        const SaeUnifiedQueryCandidate *candidate =
            &candidates[candidate_index];

        scores[candidate_index].heap_tid = candidate->heap_tid;
        scores[candidate_index].doc_ord = candidate->doc_ord;
        scores[candidate_index].score = 0.0;
        if (!candidate->base_document)
        {
            continue;
        }
        scores[candidate_index].score +=
            sae_score_unified_base_candidate_lexical(
                resident,
                &base_candidate_meta[candidate_index],
                query_weights,
                lexical_idfs,
                average_doc_length,
                base_lexical_buffer,
                base_lexical_buffer_bytes,
                &result.trace
            );
    }
    for (uint32 candidate_index = 0;
         candidate_index < candidate_count;
         candidate_index++)
    {
        const SaeUnifiedQueryCandidate *candidate =
            &candidates[candidate_index];
        double score;

        if (candidate->base_document)
        {
            scores[candidate_index].score +=
                sae_score_unified_base_candidate_semantic(
                    resident,
                    &selection,
                    candidate,
                    &base_candidate_meta[candidate_index],
                    query_weights,
                    semantic_seen,
                    candidate_index + 1u,
                    base_semantic_buffer,
                    base_semantic_buffer_bytes,
                    &result.trace
                );
        }
        else
        {
            scores[candidate_index].score =
                sae_score_unified_delta_candidate(
                    resident,
                    cache,
                    candidate->source_index,
                    &selection,
                    &candidate->heap_tid,
                    query_weights,
                    lexical_idfs,
                    semantic_seen,
                    candidate_index + 1u,
                    average_doc_length,
                    &result.trace
                );
        }
        score = scores[candidate_index].score;

        if (score <= 0.0)
        {
            continue;
        }
        if (score_count != candidate_index)
        {
            scores[score_count] = scores[candidate_index];
        }
        score_count++;
    }
    result.trace.scored_docs = score_count;
    result.rows = palloc0(
        (Size) Min(score_count, top_k) * sizeof(*result.rows)
    );
    result.row_count = sae_select_visible_top_unified_scores(
        scores,
        score_count,
        visible_tid_map,
        top_k,
        result.rows
    );

    pfree(scores);
    pfree(semantic_seen);
    pfree(base_candidate_meta);
    pfree(candidate_slots);
    pfree(candidates);
    pfree(head);
    pfree(lexical_idfs);
    pfree(query_weights);
    pfree(query_dims);
    if (base_lexical_buffer != NULL)
    {
        pfree(base_lexical_buffer);
    }
    if (base_semantic_buffer != NULL)
    {
        pfree(base_semantic_buffer);
    }
    sae_unified_active_delta_free(&active);
    tid_context->delta_cache = NULL;
    return result;
}

static SaeCandidateResult
sae_run_unified_overlay_query(
    const SaeEvidenceResidentPayload *resident,
    const SaeQueryRow *query,
    const Ii42UnifiedDelta *delta,
    const SaeTidMap *structural_tid_map,
    const SaeTidMap *visible_tid_map,
    Snapshot snapshot,
    uint32 top_k
)
{
    SaeCandidateResult result;
    SaeQueryDim *query_dims = NULL;
    uint32 query_dim_count = 0;
    SaeUnifiedLiveDoc *live_docs = NULL;
    uint32 live_count = 0;
    uint64 lexical_pair_count = 0;
    SaeUnifiedSemanticPair *semantic_pairs = NULL;
    uint32 semantic_pair_count = 0;
    double *lexical_idfs = NULL;
    bool *candidate_docs = NULL;
    SaeUnifiedHeadCandidate *head_candidates = NULL;
    SaeUnifiedScoredDoc *scored_docs = NULL;
    uint32 candidate_count = 0;
    uint32 scored_count = 0;
    double total_doc_length = 0.0;
    double average_doc_length;

    memset(&result, 0, sizeof(result));
    if (top_k == 0)
    {
        result.rows = palloc0(0);
        return result;
    }
    result.trace.overlay_full_scan_calls = 1;
    result.trace.overlay_base_docs_scanned = resident->doc_count;
    result.trace.overlay_delta_docs_scanned = delta->document_count;
    result.trace.delta_cache_misses = 1;
    query_dims = sae_prepare_query_dims(
        query,
        resident->atom_count,
        &query_dim_count
    );
    result.trace.query_terms = query_dim_count;
    result.trace.selected_terms = query_dim_count;
    live_docs = sae_load_unified_live_docs(
        resident,
        delta,
        structural_tid_map,
        snapshot,
        &live_count,
        &lexical_pair_count,
        &semantic_pairs,
        &semantic_pair_count
    );
    if (query_dim_count == 0 || live_count == 0)
    {
        result.rows = palloc0(0);
        pfree(semantic_pairs);
        pfree(live_docs);
        pfree(query_dims);
        return result;
    }
    sae_select_unified_semantic_budget(
        resident,
        live_docs,
        live_count,
        lexical_pair_count,
        semantic_pairs,
        semantic_pair_count
    );
    for (uint32 i = 0; i < live_count; i++)
    {
        total_doc_length += (double) live_docs[i].doc_length;
    }
    average_doc_length = total_doc_length / (double) live_count;
    if (average_doc_length <= 0.0)
    {
        average_doc_length = 1.0;
    }

    lexical_idfs = palloc0(
        (Size) query_dim_count * sizeof(*lexical_idfs)
    );
    candidate_docs = palloc0((Size) live_count * sizeof(*candidate_docs));
    head_candidates = palloc0(
        (Size) live_count * sizeof(*head_candidates)
    );
    for (uint32 query_index = 0;
         query_index < query_dim_count;
         query_index++)
    {
        uint32 atom_id = query_dims[query_index].global_dim_id;
        uint32 head_count = 0;

        if (atom_id < resident->lexical_dims)
        {
            uint32 document_frequency = 0;

            for (uint32 doc_index = 0;
                 doc_index < live_count;
                 doc_index++)
            {
                if (sae_unified_document_term_frequency(
                        resident,
                        delta,
                        &live_docs[doc_index],
                        atom_id) > 0)
                {
                    document_frequency++;
                }
            }
            if (document_frequency > 0)
            {
                lexical_idfs[query_index] = ii42_score_idf(
                    (ii42_method) resident->idf_method,
                    (double) document_frequency,
                    (double) live_count
                );
            }
        }
        for (uint32 doc_index = 0;
             doc_index < live_count;
             doc_index++)
        {
            float4 impact = sae_unified_document_atom_impact(
                resident,
                delta,
                &live_docs[doc_index],
                semantic_pairs,
                atom_id,
                average_doc_length,
                lexical_idfs[query_index]
            );

            if (impact <= 0.0f)
            {
                continue;
            }
            head_candidates[head_count].live_doc_ord = doc_index;
            head_candidates[head_count].impact = impact;
            head_count++;
        }
        qsort(
            head_candidates,
            head_count,
            sizeof(*head_candidates),
            sae_compare_unified_head_candidate
        );
        head_count = Min(head_count, resident->impact_head_size);
        result.trace.generator_entry_visits++;
        result.trace.generator_decoded_postings += head_count;
        result.trace.candidate_postings += head_count;
        for (uint32 i = 0; i < head_count; i++)
        {
            candidate_docs[head_candidates[i].live_doc_ord] = true;
        }
    }
    for (uint32 i = 0; i < live_count; i++)
    {
        if (candidate_docs[i])
        {
            candidate_count++;
        }
    }
    result.trace.candidate_docs = candidate_count;
    scored_docs = palloc0((Size) candidate_count * sizeof(*scored_docs));
    for (uint32 doc_index = 0;
         doc_index < live_count;
         doc_index++)
    {
        double score = 0.0;

        if (!candidate_docs[doc_index])
        {
            continue;
        }
        for (uint32 query_index = 0;
             query_index < query_dim_count;
             query_index++)
        {
            float4 impact = sae_unified_document_atom_impact(
                resident,
                delta,
                &live_docs[doc_index],
                semantic_pairs,
                query_dims[query_index].global_dim_id,
                average_doc_length,
                lexical_idfs[query_index]
            );

            result.trace.rerank_doc_terms++;
            if (impact != 0.0f)
            {
                score += (double) query_dims[query_index].query_weight *
                    (double) impact;
                result.trace.rerank_score_terms++;
                result.trace.rerank_slice_hits++;
            }
        }
        if (score <= 0.0)
        {
            continue;
        }
        scored_docs[scored_count].live_doc_ord = doc_index;
        scored_docs[scored_count].source_doc_ord =
            live_docs[doc_index].doc_ord;
        scored_docs[scored_count].score = score;
        scored_count++;
    }
    result.trace.scored_docs = scored_count;
    qsort(
        scored_docs,
        scored_count,
        sizeof(*scored_docs),
        sae_compare_unified_scored_doc
    );
    result.rows = palloc0(
        (Size) Min(scored_count, top_k) * sizeof(*result.rows)
    );
    for (uint32 i = 0;
         i < scored_count && result.row_count < top_k;
         i++)
    {
        if (!sae_doc_visible(
                visible_tid_map,
                scored_docs[i].source_doc_ord))
        {
            continue;
        }
        result.rows[result.row_count].doc_ord =
            scored_docs[i].source_doc_ord;
        result.rows[result.row_count].score = scored_docs[i].score;
        result.row_count++;
    }

    pfree(scored_docs);
    pfree(head_candidates);
    pfree(candidate_docs);
    pfree(lexical_idfs);
    pfree(semantic_pairs);
    pfree(live_docs);
    pfree(query_dims);
    return result;
}

static bool
sae_unified_overlay_oracle_enabled(void)
{
    const char *setting = GetConfigOptionByName(
        "ii42.test_unified_overlay_oracle",
        NULL,
        true
    );
    bool enabled = setting != NULL &&
        (
            strcmp(setting, "1") == 0 ||
            pg_strcasecmp(setting, "on") == 0 ||
            pg_strcasecmp(setting, "true") == 0
        );

    if (enabled && !superuser_arg(GetOuterUserId()))
    {
        ereport(
            ERROR,
            (
                errcode(ERRCODE_INSUFFICIENT_PRIVILEGE),
                errmsg("ii42 full-overlay oracle is superuser-only"),
                errdetail(
                    "The full-overlay path is a differential-test oracle and "
                    "is not a product query fallback."
                )
            )
        );
    }
    return enabled;
}

Datum
ii42_index_semantic_query_internal(PG_FUNCTION_ARGS)
{
    struct
    {
        SaeSemanticTidContext tid_context;
        Ii42UnifiedDelta delta;
        SaeUnifiedDeltaCache delta_cache;
        Ii42SemanticReader *reader;
        Relation heap_relation;
    } *cleanup;
    Oid index_oid;
    Oid heap_oid;
    AclResult acl_result;
    HeapTuple class_tuple;
    Form_pg_class class_form;
    bool row_security_enabled;
    ArrayType *dims_array;
    ArrayType *weights_array;
    char *expected_signature;
    int32 top_k;
    uint32 doc_count;
    SaeQueryRow query;
    SaeCandidateResult result;
    SaeTidMap tid_map;
    SaeTidMap structural_tid_map;
    SaeEvidenceResidentPayload resident_payload;
    Ii42UnifiedDeltaIdentity delta_identity;
    SaeCandidateTrace cache_trace;
    ReturnSetInfo *rsinfo = (ReturnSetInfo *) fcinfo->resultinfo;
    TupleDesc tupdesc;
    Tuplestorestate *tupstore;
    MemoryContext oldcontext;
    uint64 memory_bytes;
    uint64 delta_payload_bytes = 0;
    uint32 delta_document_count = 0;
    bool oracle_enabled;
    bool has_delta_cache = false;
    bool has_delta_surface = false;
    bool local_delta_cache = false;

    if (PG_ARGISNULL(0) || PG_ARGISNULL(1) || PG_ARGISNULL(2) ||
        PG_ARGISNULL(3) || PG_ARGISNULL(4))
    {
        ereport(
            ERROR,
            (
                errmsg(
                    "index, query atoms, query weights, k, and generation "
                    "signature are required"
                )
            )
        );
    }
    if (rsinfo == NULL || !IsA(rsinfo, ReturnSetInfo) ||
        (rsinfo->allowedModes & SFRM_Materialize) == 0)
    {
        ereport(ERROR, (errmsg("materialize mode is required")));
    }
    if (get_call_result_type(fcinfo, NULL, &tupdesc) != TYPEFUNC_COMPOSITE)
    {
        ereport(ERROR, (errmsg("could not resolve result record type")));
    }

    top_k = PG_GETARG_INT32(3);
    if (top_k < 0)
    {
        ereport(ERROR, (errmsg("k must be non-negative")));
    }

    oldcontext = MemoryContextSwitchTo(rsinfo->econtext->ecxt_per_query_memory);
    index_oid = PG_GETARG_OID(0);
    heap_oid = IndexGetRelation(index_oid, false);
    acl_result = pg_class_aclcheck(heap_oid, GetUserId(), ACL_SELECT);
    if (acl_result != ACLCHECK_OK)
    {
        aclcheck_error(acl_result, OBJECT_TABLE, get_rel_name(heap_oid));
    }
    class_tuple = SearchSysCache1(RELOID, ObjectIdGetDatum(heap_oid));
    if (!HeapTupleIsValid(class_tuple))
    {
        ereport(ERROR, (errmsg("ii42 indexed relation does not exist")));
    }
    class_form = (Form_pg_class) GETSTRUCT(class_tuple);
    row_security_enabled = class_form->relrowsecurity;
    ReleaseSysCache(class_tuple);
    if (row_security_enabled)
    {
        ereport(
            ERROR,
            (
                errcode(ERRCODE_FEATURE_NOT_SUPPORTED),
                errmsg(
                    "ii42 search does not support row-level security on "
                    "relation %s",
                    get_rel_name(heap_oid)
                ),
                errdetail(
                    "Filtering an already ranked top-k result cannot preserve "
                    "correct row-level-security ranking semantics."
                ),
                errhint(
                    "Use a non-RLS search table or a security-filtered "
                    "materialized search relation."
                )
            )
        );
    }
    dims_array = PG_GETARG_ARRAYTYPE_P(1);
    weights_array = PG_GETARG_ARRAYTYPE_P(2);
    expected_signature = text_to_cstring(PG_GETARG_TEXT_PP(4));
    query = sae_query_from_arrays(dims_array, weights_array);
    cleanup = palloc0(sizeof(*cleanup));
    memset(&tid_map, 0, sizeof(tid_map));
    memset(&structural_tid_map, 0, sizeof(structural_tid_map));
    memset(&delta_identity, 0, sizeof(delta_identity));
    memset(&cache_trace, 0, sizeof(cache_trace));
    cleanup->delta_cache.shared_lease = -1;

    tupdesc = BlessTupleDesc(CreateTupleDescCopy(tupdesc));
    tupstore = tuplestore_begin_heap(true, false, work_mem);
    rsinfo->returnMode = SFRM_Materialize;
    rsinfo->setResult = tupstore;
    rsinfo->setDesc = tupdesc;

    PG_TRY();
    {
        const void *ignored_payload = NULL;
        Size ignored_payload_size = 0;
        int ignored_lease = -1;

        cleanup->heap_relation = table_open(heap_oid, AccessShareLock);
        cleanup->reader =
            ii42_semantic_reader_open_delta_snapshot_expected(
                index_oid,
                expected_signature
            );
        doc_count = ii42_semantic_reader_doc_count(cleanup->reader);
        memory_bytes = (uint64) ii42_semantic_reader_length(
            cleanup->reader
        );
        if (!sae_evidence_resident_reader_view_init(
                (Size) memory_bytes,
                ii42_semantic_reader_copy,
                cleanup->reader,
                &resident_payload))
        {
            ereport(ERROR, (errmsg("unsupported ii42 semantic payload")));
        }
        oracle_enabled = sae_unified_overlay_oracle_enabled();
        if (oracle_enabled)
        {
            (void) ii42_unified_delta_shared_resolve(
                cleanup->reader,
                &delta_identity,
                &delta_payload_bytes,
                &ignored_payload,
                &ignored_payload_size,
                &ignored_lease
            );
            if (ignored_lease >= 0)
            {
                ii42_unified_delta_shared_release(ignored_lease);
            }
            if (delta_identity.delta_record_count > 0)
            {
                ii42_unified_delta_load_snapshot(
                    cleanup->reader,
                    &cleanup->delta
                );
                delta_document_count = cleanup->delta.document_count;
                has_delta_surface = true;
            }
        }
        else
        {
            local_delta_cache =
                ii42_unified_delta_current_xact_modified(index_oid);
            has_delta_cache = sae_unified_delta_cache_acquire(
                index_oid,
                cleanup->reader,
                &resident_payload,
                &delta_identity,
                &delta_payload_bytes,
                &cleanup->delta_cache,
                &cache_trace,
                false,
                local_delta_cache,
                GetActiveSnapshot(),
                NULL
            );
            if (has_delta_cache &&
                !local_delta_cache &&
                !sae_unified_delta_cache_matches_snapshot(
                    &cleanup->delta_cache,
                    GetActiveSnapshot()))
            {
                bool durable_cache_current =
                    sae_unified_delta_cache_matches_snapshot(
                        &cleanup->delta_cache,
                        NULL
                    );

                /*
                 * Commit, abort, PREPARE resolution, and old transaction
                 * snapshots can change record visibility without changing the
                 * physical append identity. Retire a shared view only when it
                 * no longer matches durable transaction state. An older MVCC
                 * snapshot gets a bounded transaction-local exact view
                 * keyed by its visibility fingerprint without
                 * evicting the current cache used by ordinary readers.
                 */
                sae_unified_delta_cache_free(&cleanup->delta_cache);
                if (!durable_cache_current)
                {
                    ii42_unified_delta_shared_invalidate(index_oid);
                    ii42_unified_delta_request_background(index_oid);
                }
                has_delta_cache = sae_unified_delta_cache_acquire(
                    index_oid,
                    cleanup->reader,
                    &resident_payload,
                    &delta_identity,
                    &delta_payload_bytes,
                    &cleanup->delta_cache,
                    &cache_trace,
                    false,
                    true,
                    GetActiveSnapshot(),
                    NULL
                );
            }
            if (has_delta_cache)
            {
                delta_document_count =
                    cleanup->delta_cache.header->total_document_count;
                has_delta_surface = true;
            }
        }
        ii42_semantic_reader_release_delta_snapshot(cleanup->reader);
        if (doc_count > UINT32_MAX - delta_document_count)
        {
            ereport(ERROR, (errmsg("ii42 unified document count overflow")));
        }
        if (doc_count > 0 || has_delta_surface)
        {
            cleanup->tid_context.reader = cleanup->reader;
            cleanup->tid_context.delta =
                cleanup->delta.record_count > 0
                ? &cleanup->delta
                : NULL;
            cleanup->tid_context.base_doc_count = doc_count;
            cleanup->tid_context.heap_relation = cleanup->heap_relation;
            cleanup->tid_context.fetch = table_index_fetch_begin(
                cleanup->heap_relation
            );
            cleanup->tid_context.slot = MakeSingleTupleTableSlot(
                RelationGetDescr(cleanup->heap_relation),
                &TTSOpsBufferHeapTuple
            );
            cleanup->tid_context.snapshot = GetActiveSnapshot();
            if (doc_count + delta_document_count > (uint32) INT_MAX)
            {
                ereport(ERROR, (errmsg("ii42 unified document count is too large")));
            }
            tid_map.count = (int) (doc_count + delta_document_count);
            tid_map.read = sae_semantic_reader_read_tid;
            tid_map.read_context = &cleanup->tid_context;
            structural_tid_map.count = tid_map.count;
            structural_tid_map.read = sae_semantic_reader_read_raw_tid;
            structural_tid_map.read_context = &cleanup->tid_context;

            if (has_delta_surface)
            {
                if (oracle_enabled)
                {
                    result = sae_run_unified_overlay_query(
                        &resident_payload,
                        &query,
                        &cleanup->delta,
                        &structural_tid_map,
                        &tid_map,
                        GetActiveSnapshot(),
                        (uint32) top_k
                    );
                }
                else
                {
                    result = sae_run_unified_delta_cache_query(
                        &resident_payload,
                        &query,
                        &cleanup->delta_cache,
                        &cache_trace,
                        &structural_tid_map,
                        &tid_map,
                        (uint32) top_k
                    );
                }
            }
            else
            {
                result = sae_run_evidence_atom_query_resident(
                    &resident_payload,
                    &query,
                    &tid_map,
                    (uint32) top_k
                );
            }
            memory_bytes += delta_payload_bytes;
            for (uint32 rank = 0; rank < result.row_count; rank++)
            {
                sae_emit_candidate_row(
                    tupstore,
                    tupdesc,
                    &result,
                    &tid_map,
                    rank,
                    memory_bytes
                );
            }
            pfree(result.rows);
        }
    }
    PG_FINALLY();
    {
        if (cleanup->tid_context.slot != NULL)
        {
            ExecDropSingleTupleTableSlot(cleanup->tid_context.slot);
        }
        if (cleanup->tid_context.fetch != NULL)
        {
            table_index_fetch_end(cleanup->tid_context.fetch);
        }
        if (cleanup->tid_context.visibility_cache != NULL)
        {
            hash_destroy(cleanup->tid_context.visibility_cache);
        }
        ii42_unified_delta_free(&cleanup->delta);
        sae_unified_delta_cache_free(&cleanup->delta_cache);
        if (cleanup->reader != NULL)
        {
            ii42_semantic_reader_close(cleanup->reader);
        }
        if (cleanup->heap_relation != NULL)
        {
            table_close(cleanup->heap_relation, AccessShareLock);
        }
        pfree(cleanup);
    }
    PG_END_TRY();

    MemoryContextSwitchTo(oldcontext);
    return (Datum) 0;
}
