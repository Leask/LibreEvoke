#include "postgres.h"

#include "access/xact.h"
#include <ctype.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "access/htup_details.h"
#include "catalog/namespace.h"
#include "catalog/pg_authid_d.h"
#include "catalog/pg_database_d.h"
#include "catalog/pg_type_d.h"
#include "common/cryptohash.h"
#include "common/sha2.h"
#include "executor/spi.h"
#include "funcapi.h"
#include "lib/stringinfo.h"
#include "miscadmin.h"
#include "postmaster/bgworker.h"
#include "storage/latch.h"
#include "storage/itemptr.h"
#include "storage/proc.h"
#include "utils/array.h"
#include "utils/builtins.h"
#include "utils/jsonb.h"
#include "utils/lsyscache.h"
#include "utils/memutils.h"
#include "utils/snapmgr.h"
#include "utils/timestamp.h"
#include "utils/tuplestore.h"

#include "ii42_runtime_service.h"
#include "ii42_shared_resident.h"

#ifdef II42_ENABLE_ONNXRUNTIME
#include <onnxruntime_c_api.h>
#endif

#define SBMX_MAGIC "SBMXP001"
#define SBMX_MAGIC_LEN 8
#define SBMX_GENERATION_MAGIC "SBMXG001"
#define SBMX_PACKED_GENERATION_MAGIC "SBMXM001"
#define EATM_EVIDENCE_MAGIC "EATMH001"
#define EATM_EVIDENCE_COMPACT_MAGIC "EATMH002"
#define UBMX_UNIFIED_MAGIC "UBMXM001"
#define SBMX_VERSION 1u
#define EATM_EVIDENCE_VERSION 1u
#define UBMX_UNIFIED_VERSION 1u
#define SBMX_PACKED_SUPER_VERSION 2u
#define SBMX_PACKED_DOC_VECTOR_VERSION 3u
#define SBMX_PACKED_IMPACT_HEAD_VERSION 4u
#define UBMX_SOURCE_BM25 1u
#define UBMX_SOURCE_SAE 2u
#define SBMX_RESULT_COLS 14
#define SBMX_GENERATION_RESULT_COLS 12
#define SBMX_CANDIDATE_RESULT_COLS 15
#define SBMX_CANDIDATE_WITH_ID_RESULT_COLS 16
#define UBMX_RESULT_COLS 18
#define SBMX_GENERATION_LIST_COLS 4
#define A150_MODEL_LIST_COLS 6
#define SAE_GENERATION_CACHE_STATE_COLS 14
#define SAE_PLAN_REF_NONE UINT32_MAX
#define A150_MAX_MANIFEST_BYTES (16 * 1024 * 1024)
#define A150_MAX_ARTIFACT_TEXT_BYTES (64 * 1024 * 1024)

extern int ii42_onnxruntime_session_cache_size;
int ii42_onnxruntime_session_cache_size = 1;

/*
 * The workspace path removes full-size per-query zeroing, but epoch marks add
 * branches to the hot candidate loop. Keep small research payloads on the
 * simpler palloc path until doc-count zeroing is large enough to matter.
 */
#define SAE_EVIDENCE_WORKSPACE_MIN_DOCS 8192u

typedef struct SaeDocRow
{
    uint32 doc_ord;
    uint32 block_id;
    uint32 tie_ord;
    char *document_id;
} SaeDocRow;

typedef struct SaeBlockRow
{
    uint32 block_id;
    uint32 first_doc_ord;
    uint32 doc_count;
} SaeBlockRow;

typedef struct SaeDimensionRow
{
    uint32 global_dim_id;
    uint32 source_dim_id;
    uint32 doc_freq;
    uint32 posting_start;
    uint32 posting_count;
    uint32 block_entry_start;
    uint32 block_entry_count;
} SaeDimensionRow;

typedef struct SaeBlockEntry
{
    uint32 global_dim_id;
    uint32 block_id;
    float4 max_impact;
    uint64 posting_start;
    uint32 posting_count;
} SaeBlockEntry;

typedef struct SaePackedEntry
{
    uint16 block_delta;
    uint8 doc_mask;
    uint8 posting_count;
} SaePackedEntry;

typedef struct SaeSuperEntry
{
    uint32 super_block_id;
    uint32 first_block_id;
    uint32 entry_start;
    uint32 entry_count;
    uint32 posting_start;
    float4 max_impact;
} SaeSuperEntry;

typedef struct SaePostingRow
{
    uint32 global_dim_id;
    uint32 block_id;
    uint32 doc_ord;
    float4 impact;
    uint64 posting_ord;
} SaePostingRow;

typedef struct SaeDocVectorPair
{
    uint32 global_dim_id;
    float4 impact;
} SaeDocVectorPair;

typedef struct SaePayload SaePayload;

typedef struct SaeImpactHeadPair
{
    uint32 doc_ord;
    float4 impact;
} SaeImpactHeadPair;

typedef struct SaeFoldNativeDoc
{
    uint32 doc_ord;
    char *doc_key;
    int32 base_doc_ord;
} SaeFoldNativeDoc;

typedef struct SaeFoldHeadCandidate
{
    uint32 atom_id;
    uint32 doc_ord;
    float4 impact;
} SaeFoldHeadCandidate;

typedef struct SaeNativeIngestionDoc
{
    char *doc_key;
    char *heap_tid;
    int32 base_doc_ord;
    bool base_doc_ord_is_null;
    int32 source_row_ordinal;
    bool source_row_ordinal_is_null;
    char *source_operation;
    uint32 input_doc_ord;
    uint32 start;
    uint32 end;
} SaeNativeIngestionDoc;

typedef struct SaeNativeMergeDoc
{
    char *doc_key;
    char *heap_tid;
    int32 base_doc_ord;
    bool base_doc_ord_is_null;
    int32 source_row_ordinal;
    bool source_row_ordinal_is_null;
    char *source_kind;
    uint32 source_priority;
    bool from_payload;
    const SaePayload *payload;
    uint32 source_doc_ord;
    uint32 input_doc_ord;
    uint32 start;
    uint32 end;
} SaeNativeMergeDoc;

typedef struct SaeNativeTombstone
{
    char *doc_key;
    char *heap_tid;
    int32 base_doc_ord;
    bool base_doc_ord_is_null;
    int32 source_row_ordinal;
    bool source_row_ordinal_is_null;
    char *source_kind;
    char *source_operation;
    uint32 source_priority;
} SaeNativeTombstone;

typedef struct SaeQueryDim
{
    uint32 global_dim_id;
    float4 query_weight;
} SaeQueryDim;

typedef struct SaeExpectedRow
{
    uint32 doc_ord;
    float4 score;
} SaeExpectedRow;

typedef const char *(*Ii42OrtGetVersionStringFn)(void);

typedef struct Ii42OrtApiBase
{
    const void *(*GetApi)(uint32 api_version);
    Ii42OrtGetVersionStringFn GetVersionString;
} Ii42OrtApiBase;

typedef const Ii42OrtApiBase *(*Ii42OrtGetApiBaseFn)(void);

typedef struct SaeQueryRow
{
    char *query_id;
    uint32 dim_count;
    uint32 expected_count;
    SaeQueryDim *dims;
    SaeExpectedRow *expected;
} SaeQueryRow;

typedef struct SaeRange
{
    uint32 start;
    uint32 count;
    uint32 posting_start;
} SaeRange;

typedef struct SaePayload
{
    uint32 top_k;
    uint32 doc_count;
    uint32 block_count;
    uint32 dimension_count;
    uint32 block_entry_count;
    uint32 posting_count;
    uint32 query_dim_count;
    uint32 query_count;
    uint32 expected_count;
    uint32 max_global_dim_id;
    uint32 super_block_size;
    uint32 super_block_count;
    uint32 super_entry_count;
    uint32 doc_vector_pair_count;
    uint32 impact_head_pair_count;
    uint32 impact_head_size;
    SaeDocRow *docs;
    SaeBlockRow *blocks;
    SaeDimensionRow *dimensions;
    SaeBlockEntry *block_entries;
    SaePostingRow *postings;
    bool packed_generation;
    uint32 micro_block_size;
    SaePackedEntry *packed_entries;
    SaeSuperEntry *super_entries;
    uint32 *super_entry_starts;
    uint32 *super_entry_counts;
    float4 *packed_entry_max_impacts;
    float4 *packed_impacts;
    uint32 *doc_vector_starts;
    SaeDocVectorPair *doc_vectors;
    uint32 *impact_head_starts;
    SaeImpactHeadPair *impact_heads;
    SaeQueryRow *queries;
    SaeRange *block_entry_ranges;
    SaeRange *super_entry_ranges;
} SaePayload;

typedef struct SaeFoldDoc
{
    char *doc_key;
    const SaePayload *payload;
    uint32 source_doc_ord;
    uint32 source_priority;
    int32 base_doc_ord;
} SaeFoldDoc;

typedef struct SaeCursor
{
    const uint8 *data;
    Size len;
    Size pos;
} SaeCursor;

typedef struct SaeEvidenceResidentPayload
{
    const uint8 *data;
    Size len;
    bool compact_generation;
    uint32 impact_head_size;
    uint32 doc_count;
    uint32 atom_count;
    uint32 doc_pair_count;
    uint32 head_pair_count;
    Size *doc_id_offsets;
    uint32 *doc_id_lengths;
    Size doc_starts_offset;
    Size doc_vectors_offset;
    Size head_starts_offset;
    Size head_pairs_offset;
} SaeEvidenceResidentPayload;

typedef struct SaeBlockBound
{
    uint32 block_id;
    double upper_bound;
} SaeBlockBound;

typedef struct SaeScoreRow
{
    uint32 doc_ord;
    double score;
} SaeScoreRow;

typedef struct SaePostingCandidate
{
    uint32 doc_ord;
    float4 impact;
} SaePostingCandidate;

typedef struct SaeQueryTrace
{
    uint32 query_terms;
    uint32 positive_blocks;
    uint32 opened_blocks;
    uint32 opened_docs;
    uint32 scored_docs;
    uint64 block_entry_visits;
    uint64 block_entry_binary_steps;
    uint64 posting_slice_hits;
    uint64 decoded_postings;
} SaeQueryTrace;

typedef struct SaeQueryResult
{
    SaeScoreRow *rows;
    uint32 row_count;
    SaeQueryTrace trace;
} SaeQueryResult;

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
} SaeCandidateTrace;

typedef struct SaeCandidateResult
{
    SaeScoreRow *rows;
    uint32 row_count;
    SaeCandidateTrace trace;
} SaeCandidateResult;

typedef struct SaeBlockPlanRef
{
    uint32 entry_index;
    uint32 next;
    uint32 posting_start;
    uint8 doc_mask;
    uint8 posting_count;
    double weight;
} SaeBlockPlanRef;

typedef struct SaeSuperPlanRef
{
    uint32 super_entry_index;
    uint32 next;
    double weight;
} SaeSuperPlanRef;

typedef struct SaeTidMap
{
    Datum *datums;
    bool *nulls;
    int count;
} SaeTidMap;

static bool
sae_is_compact_evidence_generation_data(const uint8 *data, Size len);
static bool
sae_is_shareable_block_max_generation_data(const uint8 *data, Size len);

typedef enum SaeGenerationPayloadKind
{
    SAE_GENERATION_PAYLOAD_BLOCK_MAX,
    SAE_GENERATION_PAYLOAD_EVIDENCE_ATOM
} SaeGenerationPayloadKind;

typedef struct SaeGenerationCacheEntry
{
    Oid relation_oid;
    SaeGenerationPayloadKind payload_kind;
    char *generation_id;
    char *revision;
    MemoryContext mcxt;
    SaePayload *payload;
    uint64 memory_bytes;
    uint64 serialized_bytes;
    uint64 query_resident_bytes;
    uint64 metadata_bytes;
    uint64 hits;
    uint64 revision_checks;
    uint64 stale_reloads;
    uint64 loads;
    bool shared_resident;
    struct SaeGenerationCacheEntry *next;
} SaeGenerationCacheEntry;

typedef struct SaeEvidenceQueryWorkspace
{
    MemoryContext mcxt;
    uint32 doc_capacity;
    uint32 dim_capacity;
    uint32 mark_epoch;
    uint32 query_weight_count;
    uint32 *candidate_marks;
    uint32 *query_weight_marks;
    uint32 *candidate_docs;
    uint32 *scored_docs;
    uint32 *query_weight_dims;
    double *scores;
    float4 *query_weights;
} SaeEvidenceQueryWorkspace;

typedef struct UbmxDocRow
{
    uint32 doc_ord;
    uint32 tie_ord;
} UbmxDocRow;

typedef struct UbmxDocVectorPair
{
    uint32 global_dim_id;
    float4 impact;
} UbmxDocVectorPair;

typedef struct UbmxImpactHeadPair
{
    uint32 doc_ord;
    float4 impact;
} UbmxImpactHeadPair;

typedef struct UbmxQueryDim
{
    uint32 global_dim_id;
    float4 query_weight;
} UbmxQueryDim;

typedef struct UbmxExpectedRow
{
    uint32 doc_ord;
    float4 score;
} UbmxExpectedRow;

typedef struct UbmxQueryRow
{
    char *query_id;
    uint32 dim_count;
    uint32 expected_count;
    UbmxQueryDim *dims;
    UbmxExpectedRow *expected;
} UbmxQueryRow;

typedef struct UbmxPayload
{
    uint32 top_k;
    uint32 doc_count;
    uint32 query_count;
    uint32 max_global_dim_id;
    uint32 doc_vector_pair_count;
    uint32 impact_head_pair_count;
    uint32 query_dim_count;
    uint32 expected_count;
    uint32 sae_active_dims;
    uint32 sae_postings_per_dim;
    uint32 bm25_active_terms;
    uint32 bm25_postings_per_term;
    uint32 bm25_candidate_k;
    float4 bm25_weight;
    float4 sae_weight;
    UbmxDocRow *docs;
    uint8 *dim_sources;
    uint32 *doc_vector_starts;
    UbmxDocVectorPair *doc_vectors;
    uint32 *impact_head_starts;
    UbmxImpactHeadPair *impact_heads;
    UbmxQueryRow *queries;
} UbmxPayload;

typedef struct UbmxCandidateScore
{
    uint32 doc_ord;
    double score;
} UbmxCandidateScore;

typedef struct UbmxScorePart
{
    uint32 doc_ord;
    double bm25_score;
    double sae_score;
    double final_score;
} UbmxScorePart;

typedef struct UbmxQueryTrace
{
    uint32 query_terms;
    uint32 selected_sae_terms;
    uint32 bm25_terms;
    uint32 sae_candidate_docs;
    uint32 bm25_candidate_docs;
    uint32 candidate_overlap_docs;
    uint32 candidate_docs;
    uint32 scored_docs;
    uint64 sae_postings;
    uint64 bm25_postings;
    uint64 bm25_docs_touched;
    uint64 rerank_doc_terms;
    uint64 rerank_score_terms;
} UbmxQueryTrace;

typedef struct UbmxQueryResult
{
    UbmxScorePart *rows;
    uint32 row_count;
    UbmxQueryTrace trace;
} UbmxQueryResult;

static const SaePayload *sae_sort_payload = NULL;
static const UbmxPayload *ubmx_sort_payload = NULL;
static MemoryContext sae_generation_cache_context = NULL;
static SaeGenerationCacheEntry *sae_generation_cache_entries = NULL;
static MemoryContext sae_evidence_workspace_context = NULL;
static SaeEvidenceQueryWorkspace *sae_evidence_workspace = NULL;

static bool
sae_doc_visible(const SaeTidMap *map, uint32 doc_ord);

static void
sae_payload_error(const char *message)
{
    ereport(ERROR, (errmsg("invalid SAE block-max payload: %s", message)));
}

static const uint8 *
sae_read_bytes(SaeCursor *cursor, Size size)
{
    const uint8 *ptr;

    if (size > cursor->len || cursor->pos > cursor->len - size)
    {
        sae_payload_error("unexpected end of payload");
    }
    ptr = cursor->data + cursor->pos;
    cursor->pos += size;
    return ptr;
}

static uint32
sae_read_u8(SaeCursor *cursor)
{
    return (uint32) *sae_read_bytes(cursor, sizeof(uint8));
}

static uint32
sae_read_u16(SaeCursor *cursor)
{
    const uint8 *bytes = sae_read_bytes(cursor, sizeof(uint16));

    return ((uint32) bytes[0]) | ((uint32) bytes[1] << 8);
}

static uint32
sae_read_u32(SaeCursor *cursor)
{
    const uint8 *bytes = sae_read_bytes(cursor, sizeof(uint32));

    return ((uint32) bytes[0])
        | ((uint32) bytes[1] << 8)
        | ((uint32) bytes[2] << 16)
        | ((uint32) bytes[3] << 24);
}

static uint64
sae_read_u64(SaeCursor *cursor)
{
    const uint8 *bytes = sae_read_bytes(cursor, sizeof(uint64));

    return ((uint64) bytes[0])
        | ((uint64) bytes[1] << 8)
        | ((uint64) bytes[2] << 16)
        | ((uint64) bytes[3] << 24)
        | ((uint64) bytes[4] << 32)
        | ((uint64) bytes[5] << 40)
        | ((uint64) bytes[6] << 48)
        | ((uint64) bytes[7] << 56);
}

static float4
sae_read_f32(SaeCursor *cursor)
{
    uint32 bits = sae_read_u32(cursor);
    float4 value;

    memcpy(&value, &bits, sizeof(value));
    return value;
}

static const uint8 *
sae_resident_read_bytes(
    const SaeEvidenceResidentPayload *resident,
    Size offset,
    Size size)
{
    if (size > resident->len || offset > resident->len - size)
    {
        sae_payload_error("compact evidence resident offset out of range");
    }
    return resident->data + offset;
}

static uint32
sae_resident_read_u32(
    const SaeEvidenceResidentPayload *resident,
    Size offset)
{
    const uint8 *bytes = sae_resident_read_bytes(
        resident,
        offset,
        sizeof(uint32));

    return ((uint32) bytes[0])
        | ((uint32) bytes[1] << 8)
        | ((uint32) bytes[2] << 16)
        | ((uint32) bytes[3] << 24);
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
        sae_payload_error("compact evidence resident size overflow");
    }
    return left + right;
}

static Size
sae_resident_mul_size(Size left, Size right)
{
    if (left != 0 && right > SIZE_MAX / left)
    {
        sae_payload_error("compact evidence resident size overflow");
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

static uint32
sae_resident_doc_atom_id(
    const SaeEvidenceResidentPayload *resident,
    uint32 pair_index)
{
    return sae_resident_read_u32(
        resident,
        resident->doc_vectors_offset + (Size) pair_index * 8u);
}

static float4
sae_resident_doc_impact(
    const SaeEvidenceResidentPayload *resident,
    uint32 pair_index)
{
    return sae_resident_read_f32(
        resident,
        resident->doc_vectors_offset + (Size) pair_index * 8u + 4u);
}

static bool
sae_resident_doc_id_datum(
    const SaeEvidenceResidentPayload *resident,
    uint32 doc_ord,
    Datum *doc_id_datum)
{
    uint32 length;
    Size offset;

    if (doc_ord >= resident->doc_count)
    {
        sae_payload_error("evidence resident doc_ord out of range");
    }
    if (
        resident->compact_generation ||
        resident->doc_id_offsets == NULL ||
        resident->doc_id_lengths == NULL)
    {
        return false;
    }

    length = resident->doc_id_lengths[doc_ord];
    if (length == 0u)
    {
        return false;
    }
    offset = resident->doc_id_offsets[doc_ord];
    (void) sae_resident_read_bytes(resident, offset, (Size) length);
    *doc_id_datum = PointerGetDatum(cstring_to_text_with_len(
        (const char *) resident->data + offset,
        (int) length));
    return true;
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
    return sae_resident_read_u32(
        resident,
        resident->head_pairs_offset + (Size) pair_index * 8u);
}

static bool
sae_evidence_resident_view_init(
    const uint8 *data,
    Size len,
    SaeEvidenceResidentPayload *resident)
{
    Size offset;
    Size doc_start_bytes;
    Size doc_vector_bytes;
    Size head_start_bytes;
    Size head_pair_bytes;
    Size expected_len;
    uint32 previous_start;
    bool compact_generation;

    memset(resident, 0, sizeof(*resident));
    if (data == NULL || len < SBMX_MAGIC_LEN)
    {
        return false;
    }
    compact_generation =
        memcmp(data, EATM_EVIDENCE_COMPACT_MAGIC, SBMX_MAGIC_LEN) == 0;
    if (
        !compact_generation &&
        memcmp(data, EATM_EVIDENCE_MAGIC, SBMX_MAGIC_LEN) != 0)
    {
        return false;
    }
    resident->data = data;
    resident->len = len;
    resident->compact_generation = compact_generation;
    if (len < SBMX_MAGIC_LEN + 6u * sizeof(uint32))
    {
        sae_payload_error("compact evidence resident header is truncated");
    }
    if (sae_resident_read_u32(resident, SBMX_MAGIC_LEN)
        != EATM_EVIDENCE_VERSION)
    {
        sae_payload_error("unsupported compact evidence resident version");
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
    if (resident->impact_head_size == 0u)
    {
        sae_payload_error("compact evidence resident has empty dimensions");
    }
    if (resident->doc_count == 0u || resident->atom_count == 0u)
    {
        if (resident->doc_count != 0u ||
            resident->atom_count != 0u ||
            resident->doc_pair_count != 0u ||
            resident->head_pair_count != 0u)
        {
            sae_payload_error(
                "compact evidence resident has partial empty dimensions");
        }
    }

    offset = SBMX_MAGIC_LEN + 6u * sizeof(uint32);
    if (!compact_generation)
    {
        resident->doc_id_offsets = palloc0(
            (Size) resident->doc_count * sizeof(*resident->doc_id_offsets));
        resident->doc_id_lengths = palloc0(
            (Size) resident->doc_count * sizeof(*resident->doc_id_lengths));
        for (uint32 i = 0; i < resident->doc_count; i++)
        {
            uint32 length = sae_resident_read_u32(resident, offset);

            offset = sae_resident_add_size(offset, sizeof(uint32));
            if (length > (uint32) PG_INT32_MAX)
            {
                sae_payload_error("evidence resident doc id is too large");
            }
            if ((Size) length > resident->len ||
                offset > resident->len - (Size) length)
            {
                sae_payload_error("evidence resident doc id out of range");
            }
            resident->doc_id_offsets[i] = offset;
            resident->doc_id_lengths[i] = length;
            offset = sae_resident_add_size(offset, (Size) length);
        }
        for (uint32 i = 0; i < resident->atom_count; i++)
        {
            uint32 length;

            (void) sae_resident_read_bytes(resident, offset, sizeof(uint8));
            offset = sae_resident_add_size(offset, sizeof(uint8));
            length = sae_resident_read_u32(resident, offset);
            offset = sae_resident_add_size(offset, sizeof(uint32));
            if ((Size) length > resident->len ||
                offset > resident->len - (Size) length)
            {
                sae_payload_error("evidence resident atom name out of range");
            }
            offset = sae_resident_add_size(offset, (Size) length);
        }
    }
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
    expected_len = sae_resident_add_size(offset, head_pair_bytes);
    if (expected_len != len)
    {
        sae_payload_error("compact evidence resident length mismatch");
    }

    previous_start = 0;
    for (uint32 i = 0; i <= resident->doc_count; i++)
    {
        uint32 start = sae_resident_doc_start(resident, i);

        if (start < previous_start || start > resident->doc_pair_count)
        {
            sae_payload_error("compact evidence doc starts out of bounds");
        }
        previous_start = start;
    }
    if (previous_start != resident->doc_pair_count)
    {
        sae_payload_error("compact evidence doc starts do not cover pairs");
    }
    for (uint32 i = 0; i < resident->doc_pair_count; i++)
    {
        if (sae_resident_doc_atom_id(resident, i) >= resident->atom_count)
        {
            sae_payload_error("compact evidence doc atom out of range");
        }
    }

    previous_start = 0;
    for (uint32 i = 0; i <= resident->atom_count; i++)
    {
        uint32 start = sae_resident_head_start(resident, i);

        if (start < previous_start || start > resident->head_pair_count)
        {
            sae_payload_error("compact evidence head starts out of bounds");
        }
        previous_start = start;
    }
    if (previous_start != resident->head_pair_count)
    {
        sae_payload_error("compact evidence head starts do not cover pairs");
    }
    for (uint32 i = 0; i < resident->head_pair_count; i++)
    {
        if (sae_resident_head_doc_ord(resident, i) >= resident->doc_count)
        {
            sae_payload_error("compact evidence head doc out of range");
        }
    }
    return true;
}

static void
sae_write_u8(StringInfo buf, uint8 value)
{
    appendBinaryStringInfo(buf, (const char *) &value, sizeof(value));
}

static void
sae_write_u32(StringInfo buf, uint32 value)
{
    uint8 bytes[4];

    bytes[0] = (uint8) (value & 0xffu);
    bytes[1] = (uint8) ((value >> 8) & 0xffu);
    bytes[2] = (uint8) ((value >> 16) & 0xffu);
    bytes[3] = (uint8) ((value >> 24) & 0xffu);
    appendBinaryStringInfo(buf, (const char *) bytes, sizeof(bytes));
}

static void
sae_write_f32(StringInfo buf, float4 value)
{
    uint32 bits;

    memcpy(&bits, &value, sizeof(bits));
    sae_write_u32(buf, bits);
}

static void
sae_write_text(StringInfo buf, text *value)
{
    Size len = (Size) VARSIZE_ANY_EXHDR(value);

    if (len > UINT32_MAX)
    {
        ereport(ERROR, (errmsg("evidence atom string is too large")));
    }
    sae_write_u32(buf, (uint32) len);
    appendBinaryStringInfo(buf, VARDATA_ANY(value), len);
}

static void
sae_write_cstring(StringInfo buf, const char *value)
{
    Size len = strlen(value);

    if (len > UINT32_MAX)
    {
        ereport(ERROR, (errmsg("evidence atom string is too large")));
    }
    sae_write_u32(buf, (uint32) len);
    appendBinaryStringInfo(buf, value, len);
}

static char *
sae_read_string(SaeCursor *cursor)
{
    uint32 length = sae_read_u32(cursor);
    char *value;

    if ((Size) length > cursor->len || cursor->pos > cursor->len - length)
    {
        sae_payload_error("string length out of range");
    }
    value = palloc((Size) length + 1u);
    if (length > 0u)
    {
        memcpy(value, sae_read_bytes(cursor, length), length);
    }
    value[length] = '\0';
    return value;
}

static void
sae_skip_string(SaeCursor *cursor)
{
    uint32 length = sae_read_u32(cursor);

    (void) sae_read_bytes(cursor, length);
}

static uint32
sae_count_bits(uint32 value)
{
    uint32 count = 0;

    while (value != 0u)
    {
        count += value & 1u;
        value >>= 1u;
    }
    return count;
}

static void
sae_build_lookup_ranges(SaePayload *payload)
{
    uint32 last_dim = 0;
    uint32 last_block = 0;
    bool have_last = false;

    for (uint32 i = 0; i < payload->dimension_count; i++)
    {
        if (payload->dimensions[i].global_dim_id > payload->max_global_dim_id)
        {
            payload->max_global_dim_id = payload->dimensions[i].global_dim_id;
        }
    }
    if (payload->packed_generation)
    {
        payload->block_entry_ranges = palloc0(
            ((Size) payload->max_global_dim_id + 1u)
            * sizeof(*payload->block_entry_ranges));
        for (uint32 d = 0; d < payload->dimension_count; d++)
        {
            const SaeDimensionRow *dim = &payload->dimensions[d];
            SaeRange *range = &payload->block_entry_ranges[dim->global_dim_id];
            uint32 previous_block = 0;
            uint32 posting_cursor = dim->posting_start;

            if (range->count != 0u)
            {
                sae_payload_error("duplicate packed dimension range");
            }
            if (
                dim->block_entry_start > payload->block_entry_count
                || dim->block_entry_count > payload->block_entry_count
                || dim->block_entry_start + dim->block_entry_count
                    > payload->block_entry_count)
            {
                sae_payload_error("packed dimension entry range out of bounds");
            }
            range->start = dim->block_entry_start;
            range->count = dim->block_entry_count;
            range->posting_start = dim->posting_start;
            if (payload->super_entry_count > 0u)
            {
                SaeRange *super_range;
                uint32 super_entry_start =
                    payload->super_entry_starts[d];
                uint32 super_entry_count =
                    payload->super_entry_counts[d];

                if (payload->super_entry_ranges == NULL)
                {
                    payload->super_entry_ranges = palloc0(
                        ((Size) payload->max_global_dim_id + 1u)
                        * sizeof(*payload->super_entry_ranges));
                }
                if (
                    super_entry_start > payload->super_entry_count
                    || super_entry_count > payload->super_entry_count
                    || super_entry_start + super_entry_count
                        > payload->super_entry_count)
                {
                    sae_payload_error("packed dimension super range out of bounds");
                }
                super_range =
                    &payload->super_entry_ranges[dim->global_dim_id];
                if (super_range->count != 0u)
                {
                    sae_payload_error("duplicate packed super dimension range");
                }
                super_range->start = super_entry_start;
                super_range->count = super_entry_count;
            }
            for (uint32 i = 0; i < dim->block_entry_count; i++)
            {
                uint32 entry_index = dim->block_entry_start + i;
                SaePackedEntry *entry =
                    &payload->packed_entries[entry_index];
                uint32 block_id = i == 0u
                    ? (uint32) entry->block_delta
                    : previous_block + (uint32) entry->block_delta;

                if (block_id >= payload->block_count)
                {
                    sae_payload_error("packed block entry block_id out of range");
                }
                if (
                    posting_cursor > payload->posting_count
                    || entry->posting_count > payload->posting_count
                    || posting_cursor + entry->posting_count
                        > payload->posting_count)
                {
                    sae_payload_error("packed block entry posting slice out of range");
                }
                posting_cursor += entry->posting_count;
                previous_block = block_id;
            }
            if (posting_cursor - dim->posting_start != dim->posting_count)
            {
                sae_payload_error("packed dimension posting count mismatch");
            }
            for (
                uint32 i = 0;
                payload->super_entry_count > 0u
                    && i < payload->super_entry_counts[d];
                i++)
            {
                uint32 super_index = payload->super_entry_starts[d] + i;
                const SaeSuperEntry *super =
                    &payload->super_entries[super_index];

                if (super->super_block_id >= payload->super_block_count)
                {
                    sae_payload_error("packed super entry id out of range");
                }
                if (
                    super->entry_start < dim->block_entry_start
                    || super->entry_count > dim->block_entry_count
                    || super->entry_start + super->entry_count
                        > dim->block_entry_start + dim->block_entry_count)
                {
                    sae_payload_error("packed super entry range out of bounds");
                }
                if (
                    super->posting_start < dim->posting_start
                    || super->posting_start > payload->posting_count)
                {
                    sae_payload_error("packed super posting start out of bounds");
                }
            }
        }
        return;
    }
    for (uint32 i = 0; i < payload->block_entry_count; i++)
    {
        if (payload->block_entries[i].global_dim_id > payload->max_global_dim_id)
        {
            payload->max_global_dim_id = payload->block_entries[i].global_dim_id;
        }
    }
    for (uint32 i = 0; payload->postings != NULL && i < payload->posting_count; i++)
    {
        if (payload->postings[i].global_dim_id > payload->max_global_dim_id)
        {
            payload->max_global_dim_id = payload->postings[i].global_dim_id;
        }
    }
    for (uint32 i = 0; i < payload->query_count; i++)
    {
        SaeQueryRow *query = &payload->queries[i];

        for (uint32 j = 0; j < query->dim_count; j++)
        {
            if (query->dims[j].global_dim_id > payload->max_global_dim_id)
            {
                payload->max_global_dim_id = query->dims[j].global_dim_id;
            }
        }
    }

    payload->block_entry_ranges = palloc0(
        ((Size) payload->max_global_dim_id + 1u)
        * sizeof(*payload->block_entry_ranges));
    for (uint32 i = 0; i < payload->block_entry_count; i++)
    {
        SaeBlockEntry *entry = &payload->block_entries[i];
        SaeRange *range;

        if (entry->block_id >= payload->block_count)
        {
            sae_payload_error("block entry block_id out of range");
        }
        if (
            have_last
            && (
                entry->global_dim_id < last_dim
                || (
                    entry->global_dim_id == last_dim
                    && entry->block_id < last_block)))
        {
            sae_payload_error("block entries must be sorted by dimension and block");
        }
        if (
            entry->posting_start > payload->posting_count
            || entry->posting_count > payload->posting_count
            || entry->posting_start + entry->posting_count
                > payload->posting_count)
        {
            sae_payload_error("block entry posting slice out of range");
        }
        range = &payload->block_entry_ranges[entry->global_dim_id];
        if (range->count == 0u)
        {
            range->start = i;
        }
        range->count++;
        last_dim = entry->global_dim_id;
        last_block = entry->block_id;
        have_last = true;
    }
}

static uint64
sae_payload_metadata_bytes(const SaePayload *payload)
{
    uint64 total = 0;

    for (uint32 i = 0; i < payload->doc_count; i++)
    {
        if (payload->docs[i].document_id != NULL)
        {
            total += strlen(payload->docs[i].document_id) + 1u;
        }
    }
    for (uint32 i = 0; i < payload->query_count; i++)
    {
        const SaeQueryRow *query = &payload->queries[i];

        total += strlen(query->query_id) + 1u;
        total += (uint64) query->dim_count * sizeof(*query->dims);
        total += (uint64) query->expected_count * sizeof(*query->expected);
    }
    return total;
}

static uint64
sae_payload_memory_bytes(const SaePayload *payload)
{
    uint64 total = 0;

    total += (uint64) payload->doc_count * sizeof(*payload->docs);
    total += (uint64) payload->block_count * sizeof(*payload->blocks);
    total += (uint64) payload->dimension_count * sizeof(*payload->dimensions);
    if (payload->packed_entries != NULL)
    {
        total += (uint64) payload->block_entry_count
            * sizeof(*payload->packed_entries);
        total += (uint64) payload->block_entry_count
            * sizeof(*payload->packed_entry_max_impacts);
    }
    else
    {
        total += (uint64) payload->block_entry_count
            * sizeof(*payload->block_entries);
    }
    if (payload->super_entries != NULL)
    {
        total += (uint64) payload->super_entry_count
            * sizeof(*payload->super_entries);
    }
    if (payload->super_entry_starts != NULL)
    {
        total += (uint64) payload->dimension_count
            * sizeof(*payload->super_entry_starts);
        total += (uint64) payload->dimension_count
            * sizeof(*payload->super_entry_counts);
    }
    if (payload->postings != NULL)
    {
        total += (uint64) payload->posting_count * sizeof(*payload->postings);
    }
    if (payload->packed_impacts != NULL)
    {
        total += (uint64) payload->posting_count
            * sizeof(*payload->packed_impacts);
    }
    if (payload->doc_vector_starts != NULL)
    {
        total += ((uint64) payload->doc_count + 1u)
            * sizeof(*payload->doc_vector_starts);
        total += (uint64) payload->doc_vector_pair_count
            * sizeof(*payload->doc_vectors);
    }
    if (payload->impact_head_starts != NULL)
    {
        total += ((uint64) payload->max_global_dim_id + 2u)
            * sizeof(*payload->impact_head_starts);
        total += (uint64) payload->impact_head_pair_count
            * sizeof(*payload->impact_heads);
    }
    total += (uint64) payload->query_count * sizeof(*payload->queries);
    total += ((uint64) payload->max_global_dim_id + 1u)
        * sizeof(*payload->block_entry_ranges);
    if (payload->super_entry_ranges != NULL)
    {
        total += ((uint64) payload->max_global_dim_id + 1u)
            * sizeof(*payload->super_entry_ranges);
    }
    total += sae_payload_metadata_bytes(payload);
    return total;
}

static int
sae_compare_block_bound(const void *left_ptr, const void *right_ptr)
{
    const SaeBlockBound *left = (const SaeBlockBound *) left_ptr;
    const SaeBlockBound *right = (const SaeBlockBound *) right_ptr;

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

static int
sae_compare_score_row_with_docs(
    const SaeScoreRow *left,
    const SaeScoreRow *right,
    const SaePayload *payload)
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
    if (left_id != NULL && right_id != NULL)
    {
        return strcmp(left_id, right_id);
    }
    if (payload->docs[left->doc_ord].tie_ord < payload->docs[right->doc_ord].tie_ord)
    {
        return -1;
    }
    if (payload->docs[left->doc_ord].tie_ord > payload->docs[right->doc_ord].tie_ord)
    {
        return 1;
    }
    return 0;
}

static int
sae_compare_score_row(const void *left_ptr, const void *right_ptr)
{
    const SaeScoreRow *left = (const SaeScoreRow *) left_ptr;
    const SaeScoreRow *right = (const SaeScoreRow *) right_ptr;

    return sae_compare_score_row_with_docs(left, right, sae_sort_payload);
}

static int
sae_compare_score_row_doc_ord(const void *left_ptr, const void *right_ptr)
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
sae_compare_cstring_ptr(const void *left_ptr, const void *right_ptr)
{
    const char *const *left = (const char *const *) left_ptr;
    const char *const *right = (const char *const *) right_ptr;

    return strcmp(*left, *right);
}

static int
sae_compare_int32(const void *left_ptr, const void *right_ptr)
{
    int32 left = *((const int32 *) left_ptr);
    int32 right = *((const int32 *) right_ptr);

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
sae_compare_fold_doc_key_priority(
    const void *left_ptr,
    const void *right_ptr)
{
    const SaeFoldDoc *left = (const SaeFoldDoc *) left_ptr;
    const SaeFoldDoc *right = (const SaeFoldDoc *) right_ptr;
    int key_cmp = strcmp(left->doc_key, right->doc_key);

    if (key_cmp != 0)
    {
        return key_cmp;
    }
    if (left->source_priority > right->source_priority)
    {
        return -1;
    }
    if (left->source_priority < right->source_priority)
    {
        return 1;
    }
    if (left->source_doc_ord < right->source_doc_ord)
    {
        return -1;
    }
    if (left->source_doc_ord > right->source_doc_ord)
    {
        return 1;
    }
    return 0;
}

static int
sae_compare_fold_doc_key(const void *left_ptr, const void *right_ptr)
{
    const SaeFoldDoc *left = (const SaeFoldDoc *) left_ptr;
    const SaeFoldDoc *right = (const SaeFoldDoc *) right_ptr;

    return strcmp(left->doc_key, right->doc_key);
}

static int
sae_compare_fold_head_candidate(const void *left_ptr, const void *right_ptr)
{
    const SaeFoldHeadCandidate *left =
        (const SaeFoldHeadCandidate *) left_ptr;
    const SaeFoldHeadCandidate *right =
        (const SaeFoldHeadCandidate *) right_ptr;

    if (left->atom_id < right->atom_id)
    {
        return -1;
    }
    if (left->atom_id > right->atom_id)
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
sae_compare_native_ingestion_doc_key_row(
    const void *left_ptr,
    const void *right_ptr)
{
    const SaeNativeIngestionDoc *left =
        (const SaeNativeIngestionDoc *) left_ptr;
    const SaeNativeIngestionDoc *right =
        (const SaeNativeIngestionDoc *) right_ptr;
    int key_cmp = strcmp(left->doc_key, right->doc_key);

    if (key_cmp != 0)
    {
        return key_cmp;
    }
    if (
        !left->source_row_ordinal_is_null &&
        !right->source_row_ordinal_is_null &&
        left->source_row_ordinal != right->source_row_ordinal)
    {
        return left->source_row_ordinal > right->source_row_ordinal ? -1 : 1;
    }
    if (left->source_row_ordinal_is_null != right->source_row_ordinal_is_null)
    {
        return left->source_row_ordinal_is_null ? 1 : -1;
    }
    if (left->input_doc_ord < right->input_doc_ord)
    {
        return -1;
    }
    if (left->input_doc_ord > right->input_doc_ord)
    {
        return 1;
    }
    return 0;
}

static int
sae_compare_native_ingestion_doc_key(
    const void *left_ptr,
    const void *right_ptr)
{
    const SaeNativeIngestionDoc *left =
        (const SaeNativeIngestionDoc *) left_ptr;
    const SaeNativeIngestionDoc *right =
        (const SaeNativeIngestionDoc *) right_ptr;

    return strcmp(left->doc_key, right->doc_key);
}

static int
sae_compare_native_merge_doc_key_priority(
    const void *left_ptr,
    const void *right_ptr)
{
    const SaeNativeMergeDoc *left = (const SaeNativeMergeDoc *) left_ptr;
    const SaeNativeMergeDoc *right = (const SaeNativeMergeDoc *) right_ptr;
    int key_cmp = strcmp(left->doc_key, right->doc_key);

    if (key_cmp != 0)
    {
        return key_cmp;
    }
    if (left->source_priority != right->source_priority)
    {
        return left->source_priority > right->source_priority ? -1 : 1;
    }
    if (
        !left->source_row_ordinal_is_null &&
        !right->source_row_ordinal_is_null &&
        left->source_row_ordinal != right->source_row_ordinal)
    {
        return left->source_row_ordinal > right->source_row_ordinal ? -1 : 1;
    }
    if (left->source_row_ordinal_is_null != right->source_row_ordinal_is_null)
    {
        return left->source_row_ordinal_is_null ? 1 : -1;
    }
    if (left->input_doc_ord < right->input_doc_ord)
    {
        return -1;
    }
    if (left->input_doc_ord > right->input_doc_ord)
    {
        return 1;
    }
    return 0;
}

static int
sae_compare_native_merge_doc_key(const void *left_ptr, const void *right_ptr)
{
    const SaeNativeMergeDoc *left = (const SaeNativeMergeDoc *) left_ptr;
    const SaeNativeMergeDoc *right = (const SaeNativeMergeDoc *) right_ptr;

    return strcmp(left->doc_key, right->doc_key);
}

static int
sae_compare_native_tombstone_key_priority(
    const void *left_ptr,
    const void *right_ptr)
{
    const SaeNativeTombstone *left = (const SaeNativeTombstone *) left_ptr;
    const SaeNativeTombstone *right = (const SaeNativeTombstone *) right_ptr;
    int key_cmp = strcmp(left->doc_key, right->doc_key);

    if (key_cmp != 0)
    {
        return key_cmp;
    }
    if (left->source_priority != right->source_priority)
    {
        return left->source_priority > right->source_priority ? -1 : 1;
    }
    if (
        !left->source_row_ordinal_is_null &&
        !right->source_row_ordinal_is_null &&
        left->source_row_ordinal != right->source_row_ordinal)
    {
        return left->source_row_ordinal > right->source_row_ordinal ? -1 : 1;
    }
    if (left->source_row_ordinal_is_null != right->source_row_ordinal_is_null)
    {
        return left->source_row_ordinal_is_null ? 1 : -1;
    }
    return 0;
}

static int
sae_compare_native_tombstone_key(
    const void *left_ptr,
    const void *right_ptr)
{
    const SaeNativeTombstone *left = (const SaeNativeTombstone *) left_ptr;
    const SaeNativeTombstone *right = (const SaeNativeTombstone *) right_ptr;

    return strcmp(left->doc_key, right->doc_key);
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

static int
sae_compare_query_dim_weight(const void *left_ptr, const void *right_ptr)
{
    const SaeQueryDim *left = (const SaeQueryDim *) left_ptr;
    const SaeQueryDim *right = (const SaeQueryDim *) right_ptr;
    double left_abs = fabs((double) left->query_weight);
    double right_abs = fabs((double) right->query_weight);

    if (left_abs > right_abs)
    {
        return -1;
    }
    if (left_abs < right_abs)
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

static SaePayload *
sae_load_payload(bytea *raw_payload)
{
    SaeCursor cursor;
    SaePayload *payload = palloc0(sizeof(*payload));
    const uint8 *magic;
    uint32 version;

    cursor.data = (const uint8 *) VARDATA_ANY(raw_payload);
    cursor.len = VARSIZE_ANY_EXHDR(raw_payload);
    cursor.pos = 0;
    magic = sae_read_bytes(&cursor, SBMX_MAGIC_LEN);
    if (memcmp(magic, SBMX_MAGIC, SBMX_MAGIC_LEN) != 0)
    {
        sae_payload_error("bad magic");
    }
    version = sae_read_u32(&cursor);
    if (version != SBMX_VERSION)
    {
        sae_payload_error("unsupported version");
    }

    payload->top_k = sae_read_u32(&cursor);
    payload->doc_count = sae_read_u32(&cursor);
    payload->block_count = sae_read_u32(&cursor);
    payload->dimension_count = sae_read_u32(&cursor);
    payload->block_entry_count = sae_read_u32(&cursor);
    payload->posting_count = sae_read_u32(&cursor);
    payload->query_dim_count = sae_read_u32(&cursor);
    payload->query_count = sae_read_u32(&cursor);
    payload->expected_count = sae_read_u32(&cursor);

    payload->docs = palloc0((Size) payload->doc_count * sizeof(*payload->docs));
    for (uint32 i = 0; i < payload->doc_count; i++)
    {
        uint32 doc_ord = sae_read_u32(&cursor);

        if (doc_ord >= payload->doc_count)
        {
            sae_payload_error("doc_ord out of range");
        }
        payload->docs[doc_ord].doc_ord = doc_ord;
        payload->docs[doc_ord].block_id = sae_read_u32(&cursor);
        payload->docs[doc_ord].tie_ord = doc_ord;
        payload->docs[doc_ord].document_id = sae_read_string(&cursor);
        if (payload->docs[doc_ord].block_id >= payload->block_count)
        {
            sae_payload_error("document block_id out of range");
        }
    }

    payload->blocks = palloc0(
        (Size) payload->block_count * sizeof(*payload->blocks));
    for (uint32 i = 0; i < payload->block_count; i++)
    {
        uint32 block_id = sae_read_u32(&cursor);

        if (block_id >= payload->block_count)
        {
            sae_payload_error("block_id out of range");
        }
        payload->blocks[block_id].block_id = block_id;
        payload->blocks[block_id].first_doc_ord = sae_read_u32(&cursor);
        payload->blocks[block_id].doc_count = sae_read_u32(&cursor);
        if (
            payload->blocks[block_id].first_doc_ord > payload->doc_count
            || payload->blocks[block_id].doc_count > payload->doc_count
            || payload->blocks[block_id].first_doc_ord
                + payload->blocks[block_id].doc_count > payload->doc_count)
        {
            sae_payload_error("block document range out of bounds");
        }
    }

    payload->dimensions = palloc0(
        (Size) payload->dimension_count * sizeof(*payload->dimensions));
    for (uint32 i = 0; i < payload->dimension_count; i++)
    {
        SaeDimensionRow *row = &payload->dimensions[i];

        row->global_dim_id = sae_read_u32(&cursor);
        row->source_dim_id = sae_read_u32(&cursor);
        row->doc_freq = sae_read_u32(&cursor);
        row->posting_count = sae_read_u32(&cursor);
        row->block_entry_count = sae_read_u32(&cursor);
    }

    payload->block_entries = palloc0(
        (Size) payload->block_entry_count * sizeof(*payload->block_entries));
    for (uint32 i = 0; i < payload->block_entry_count; i++)
    {
        SaeBlockEntry *row = &payload->block_entries[i];

        row->global_dim_id = sae_read_u32(&cursor);
        row->block_id = sae_read_u32(&cursor);
        row->max_impact = sae_read_f32(&cursor);
        row->posting_start = sae_read_u64(&cursor);
        row->posting_count = sae_read_u32(&cursor);
    }

    payload->postings = palloc0(
        (Size) payload->posting_count * sizeof(*payload->postings));
    for (uint32 i = 0; i < payload->posting_count; i++)
    {
        SaePostingRow *row = &payload->postings[i];

        row->global_dim_id = sae_read_u32(&cursor);
        row->block_id = sae_read_u32(&cursor);
        row->doc_ord = sae_read_u32(&cursor);
        row->impact = sae_read_f32(&cursor);
        row->posting_ord = sae_read_u64(&cursor);
        if (row->block_id >= payload->block_count)
        {
            sae_payload_error("posting block_id out of range");
        }
        if (row->doc_ord >= payload->doc_count)
        {
            sae_payload_error("posting doc_ord out of range");
        }
    }

    payload->queries = palloc0(
        (Size) payload->query_count * sizeof(*payload->queries));
    for (uint32 i = 0; i < payload->query_count; i++)
    {
        SaeQueryRow *query = &payload->queries[i];

        query->query_id = sae_read_string(&cursor);
        query->dim_count = sae_read_u32(&cursor);
        query->expected_count = sae_read_u32(&cursor);
        query->dims = palloc0((Size) query->dim_count * sizeof(*query->dims));
        query->expected = palloc0(
            (Size) query->expected_count * sizeof(*query->expected));
        for (uint32 j = 0; j < query->dim_count; j++)
        {
            query->dims[j].global_dim_id = sae_read_u32(&cursor);
            query->dims[j].query_weight = sae_read_f32(&cursor);
        }
        for (uint32 j = 0; j < query->expected_count; j++)
        {
            query->expected[j].doc_ord = sae_read_u32(&cursor);
            query->expected[j].score = sae_read_f32(&cursor);
            if (query->expected[j].doc_ord >= payload->doc_count)
            {
                sae_payload_error("expected doc_ord out of range");
            }
        }
    }
    if (cursor.pos != cursor.len)
    {
        sae_payload_error("payload has trailing bytes");
    }
    sae_build_lookup_ranges(payload);
    return payload;
}

static SaePayload *
sae_load_packed_generation_after_magic(SaeCursor *cursor)
{
    SaePayload *payload = palloc0(sizeof(*payload));
    uint32 version = sae_read_u32(cursor);
    uint32 micro_block_size;
    uint32 query_count;
    uint32 *entry_starts;
    uint32 *entry_counts;
    uint32 *posting_starts;
    uint32 impact_cursor = 0;

    if (
        version != SBMX_VERSION
        && version != SBMX_PACKED_SUPER_VERSION
        && version != SBMX_PACKED_DOC_VECTOR_VERSION
        && version != SBMX_PACKED_IMPACT_HEAD_VERSION)
    {
        sae_payload_error("unsupported packed generation version");
    }
    payload->top_k = sae_read_u32(cursor);
    micro_block_size = sae_read_u32(cursor);
    payload->doc_count = sae_read_u32(cursor);
    payload->block_count = sae_read_u32(cursor);
    payload->dimension_count = sae_read_u32(cursor);
    payload->block_entry_count = sae_read_u32(cursor);
    payload->posting_count = sae_read_u32(cursor);
    payload->query_dim_count = sae_read_u32(cursor);
    query_count = sae_read_u32(cursor);
    payload->expected_count = sae_read_u32(cursor);
    payload->max_global_dim_id = sae_read_u32(cursor);
    if (version == SBMX_PACKED_SUPER_VERSION)
    {
        payload->super_block_size = sae_read_u32(cursor);
        payload->super_block_count = sae_read_u32(cursor);
        payload->super_entry_count = sae_read_u32(cursor);
        if (
            payload->super_block_size == 0u
            || payload->super_block_count == 0u)
        {
            sae_payload_error("packed super-block metadata is empty");
        }
    }
    if (
        version == SBMX_PACKED_DOC_VECTOR_VERSION
        || version == SBMX_PACKED_IMPACT_HEAD_VERSION)
    {
        payload->doc_vector_pair_count = sae_read_u32(cursor);
    }
    if (version == SBMX_PACKED_IMPACT_HEAD_VERSION)
    {
        payload->impact_head_pair_count = sae_read_u32(cursor);
        payload->impact_head_size = sae_read_u32(cursor);
    }
    if (micro_block_size == 0u || micro_block_size > 8u)
    {
        sae_payload_error("unsupported packed micro-block size");
    }
    payload->packed_generation = true;
    payload->micro_block_size = micro_block_size;

    payload->docs = palloc0((Size) payload->doc_count * sizeof(*payload->docs));
    for (uint32 i = 0; i < payload->doc_count; i++)
    {
        uint32 doc_ord = sae_read_u32(cursor);

        if (doc_ord >= payload->doc_count)
        {
            sae_payload_error("packed generation doc_ord out of range");
        }
        payload->docs[doc_ord].doc_ord = doc_ord;
        payload->docs[doc_ord].block_id = sae_read_u32(cursor);
        payload->docs[doc_ord].tie_ord = sae_read_u32(cursor);
        if (payload->docs[doc_ord].block_id >= payload->block_count)
        {
            sae_payload_error("packed generation doc block_id out of range");
        }
    }

    payload->blocks = palloc0(
        (Size) payload->block_count * sizeof(*payload->blocks));
    for (uint32 block_id = 0; block_id < payload->block_count; block_id++)
    {
        uint32 first_doc_ord = block_id * micro_block_size;
        uint32 doc_count = 0;

        if (first_doc_ord < payload->doc_count)
        {
            uint32 remaining = payload->doc_count - first_doc_ord;

            doc_count = remaining < micro_block_size
                ? remaining
                : micro_block_size;
        }
        payload->blocks[block_id].block_id = block_id;
        payload->blocks[block_id].first_doc_ord = first_doc_ord;
        payload->blocks[block_id].doc_count = doc_count;
    }

    payload->dimensions = palloc0(
        (Size) payload->dimension_count * sizeof(*payload->dimensions));
    if (payload->super_entry_count > 0u)
    {
        payload->super_entry_starts = palloc0(
            (Size) payload->dimension_count
            * sizeof(*payload->super_entry_starts));
        payload->super_entry_counts = palloc0(
            (Size) payload->dimension_count
            * sizeof(*payload->super_entry_counts));
    }
    entry_starts = palloc0((Size) payload->dimension_count * sizeof(uint32));
    entry_counts = palloc0((Size) payload->dimension_count * sizeof(uint32));
    posting_starts = palloc0((Size) payload->dimension_count * sizeof(uint32));
    for (uint32 i = 0; i < payload->dimension_count; i++)
    {
        SaeDimensionRow *row = &payload->dimensions[i];

        row->global_dim_id = sae_read_u32(cursor);
        entry_starts[i] = sae_read_u32(cursor);
        entry_counts[i] = sae_read_u32(cursor);
        posting_starts[i] = sae_read_u32(cursor);
        row->posting_start = posting_starts[i];
        row->block_entry_start = entry_starts[i];
        row->block_entry_count = entry_counts[i];
        if (version == SBMX_PACKED_SUPER_VERSION)
        {
            payload->super_entry_starts[i] = sae_read_u32(cursor);
            payload->super_entry_counts[i] = sae_read_u32(cursor);
        }
        if (row->global_dim_id > payload->max_global_dim_id)
        {
            sae_payload_error("packed dimension id out of range");
        }
        if (entry_starts[i] + entry_counts[i] > payload->block_entry_count)
        {
            sae_payload_error("packed dimension entry range out of bounds");
        }
    }

    if (payload->super_entry_count > 0u)
    {
        payload->super_entries = palloc0(
            (Size) payload->super_entry_count
            * sizeof(*payload->super_entries));
        for (uint32 i = 0; i < payload->super_entry_count; i++)
        {
            SaeSuperEntry *entry = &payload->super_entries[i];

            entry->super_block_id = sae_read_u32(cursor);
            entry->first_block_id = sae_read_u32(cursor);
            entry->entry_start = sae_read_u32(cursor);
            entry->entry_count = sae_read_u32(cursor);
            entry->posting_start = sae_read_u32(cursor);
            entry->max_impact = sae_read_f32(cursor);
            if (entry->super_block_id >= payload->super_block_count)
            {
                sae_payload_error("packed super entry id out of range");
            }
            if (
                entry->entry_start > payload->block_entry_count
                || entry->entry_count > payload->block_entry_count
                || entry->entry_start + entry->entry_count
                    > payload->block_entry_count)
            {
                sae_payload_error("packed super entry range out of bounds");
            }
            if (entry->first_block_id >= payload->block_count)
            {
                sae_payload_error("packed super first block out of range");
            }
            if (entry->posting_start > payload->posting_count)
            {
                sae_payload_error("packed super posting start out of range");
            }
        }
    }

    payload->packed_entries = palloc0(
        (Size) payload->block_entry_count
        * sizeof(*payload->packed_entries));
    for (uint32 d = 0; d < payload->dimension_count; d++)
    {
        uint32 previous_block = 0;
        uint32 dimension_posting_start = impact_cursor;

        if (posting_starts[d] != impact_cursor)
        {
            sae_payload_error("packed posting_start does not match stream");
        }
        for (uint32 i = 0; i < entry_counts[d]; i++)
        {
            uint32 entry_index = entry_starts[d] + i;
            uint32 block_delta = sae_read_u16(cursor);
            uint32 doc_mask = sae_read_u8(cursor);
            uint32 posting_count = sae_read_u8(cursor);
            SaePackedEntry *entry = &payload->packed_entries[entry_index];
            uint32 block_id = i == 0u
                ? block_delta
                : previous_block + block_delta;

            if (block_delta > 0xffffu)
            {
                sae_payload_error("packed entry block delta out of range");
            }
            entry->block_delta = (uint16) block_delta;
            entry->posting_count = (uint8) posting_count;
            entry->doc_mask = (uint8) doc_mask;
            if (block_id >= payload->block_count)
            {
                sae_payload_error("packed entry block_id out of range");
            }
            if (sae_count_bits(doc_mask) != posting_count)
            {
                sae_payload_error("packed doc mask count mismatch");
            }
            if (impact_cursor + posting_count > payload->posting_count)
            {
                sae_payload_error("packed entry impact slice out of range");
            }
            impact_cursor += posting_count;
            previous_block = block_id;
        }
        payload->dimensions[d].posting_count =
            impact_cursor - dimension_posting_start;
    }
    if (impact_cursor != payload->posting_count)
    {
        sae_payload_error("packed entry stream does not cover all postings");
    }

    payload->packed_impacts = palloc0(
        (Size) payload->posting_count * sizeof(*payload->packed_impacts));
    for (uint32 i = 0; i < payload->posting_count; i++)
    {
        payload->packed_impacts[i] = sae_read_f32(cursor);
    }
    payload->packed_entry_max_impacts = palloc0(
        (Size) payload->block_entry_count
        * sizeof(*payload->packed_entry_max_impacts));
    for (uint32 d = 0; d < payload->dimension_count; d++)
    {
        SaeDimensionRow *dim = &payload->dimensions[d];
        uint32 block_id = 0;
        uint32 posting_cursor = dim->posting_start;

        for (uint32 i = 0; i < dim->block_entry_count; i++)
        {
            uint32 entry_index = dim->block_entry_start + i;
            SaePackedEntry *entry = &payload->packed_entries[entry_index];
            uint32 impact_offset = 0;
            float4 max_impact = 0.0f;

            block_id = i == 0u
                ? (uint32) entry->block_delta
                : block_id + (uint32) entry->block_delta;
            for (uint32 local = 0; local < micro_block_size; local++)
            {
                uint32 bit = 1u << local;
                float4 impact;
                uint32 doc_ord;

                if ((entry->doc_mask & bit) == 0u)
                {
                    continue;
                }
                if (impact_offset >= entry->posting_count)
                {
                    sae_payload_error("packed impact stream overrun");
                }
                doc_ord = block_id * micro_block_size + local;
                if (doc_ord >= payload->doc_count)
                {
                    sae_payload_error("packed posting doc_ord out of range");
                }
                impact = payload->packed_impacts[posting_cursor + impact_offset];
                if (impact > max_impact)
                {
                    max_impact = impact;
                }
                impact_offset++;
            }
            if (impact_offset != entry->posting_count)
            {
                sae_payload_error("packed impact stream underrun");
            }
            payload->packed_entry_max_impacts[entry_index] = max_impact;
            posting_cursor += entry->posting_count;
        }
    }

    if (
        version == SBMX_PACKED_DOC_VECTOR_VERSION
        || version == SBMX_PACKED_IMPACT_HEAD_VERSION)
    {
        uint32 previous_start = 0;

        payload->doc_vector_starts = palloc0(
            ((Size) payload->doc_count + 1u)
            * sizeof(*payload->doc_vector_starts));
        if (payload->doc_vector_pair_count > 0u)
        {
            payload->doc_vectors = palloc0(
                (Size) payload->doc_vector_pair_count
                * sizeof(*payload->doc_vectors));
        }
        for (uint32 i = 0; i <= payload->doc_count; i++)
        {
            uint32 start = sae_read_u32(cursor);

            if (
                start < previous_start
                || start > payload->doc_vector_pair_count)
            {
                sae_payload_error("doc vector start offset out of bounds");
            }
            payload->doc_vector_starts[i] = start;
            previous_start = start;
        }
        if (
            payload->doc_vector_starts[payload->doc_count]
            != payload->doc_vector_pair_count)
        {
            sae_payload_error("doc vector starts do not account for all pairs");
        }
        for (uint32 i = 0; i < payload->doc_vector_pair_count; i++)
        {
            payload->doc_vectors[i].global_dim_id = sae_read_u32(cursor);
            payload->doc_vectors[i].impact = sae_read_f32(cursor);
            if (
                payload->doc_vectors[i].global_dim_id
                > payload->max_global_dim_id)
            {
                sae_payload_error("doc vector dimension id out of range");
            }
        }
    }

    if (version == SBMX_PACKED_IMPACT_HEAD_VERSION)
    {
        uint32 previous_start = 0;

        payload->impact_head_starts = palloc0(
            ((Size) payload->max_global_dim_id + 2u)
            * sizeof(*payload->impact_head_starts));
        if (payload->impact_head_pair_count > 0u)
        {
            payload->impact_heads = palloc0(
                (Size) payload->impact_head_pair_count
                * sizeof(*payload->impact_heads));
        }
        for (uint32 i = 0; i <= payload->max_global_dim_id + 1u; i++)
        {
            uint32 start = sae_read_u32(cursor);

            if (
                start < previous_start
                || start > payload->impact_head_pair_count)
            {
                sae_payload_error("impact head start offset out of bounds");
            }
            payload->impact_head_starts[i] = start;
            previous_start = start;
        }
        if (
            payload->impact_head_starts[payload->max_global_dim_id + 1u]
            != payload->impact_head_pair_count)
        {
            sae_payload_error("impact head starts do not account for all pairs");
        }
        for (uint32 i = 0; i < payload->impact_head_pair_count; i++)
        {
            payload->impact_heads[i].doc_ord = sae_read_u32(cursor);
            payload->impact_heads[i].impact = sae_read_f32(cursor);
            if (payload->impact_heads[i].doc_ord >= payload->doc_count)
            {
                sae_payload_error("impact head doc_ord out of range");
            }
        }
    }

    /*
     * Research SBMXM001 payloads may append query/expected rows for the
     * standalone C parity harness. The PostgreSQL generation path ignores that
     * section because query dimensions are supplied at runtime.
     */
    for (uint32 i = 0; i < query_count; i++)
    {
        uint32 dim_count;
        uint32 expected_count;

        sae_skip_string(cursor);
        dim_count = sae_read_u32(cursor);
        expected_count = sae_read_u32(cursor);
        for (uint32 j = 0; j < dim_count; j++)
        {
            (void) sae_read_u32(cursor);
            (void) sae_read_u32(cursor);
        }
        for (uint32 j = 0; j < expected_count; j++)
        {
            (void) sae_read_u32(cursor);
            (void) sae_read_u32(cursor);
        }
    }
    if (cursor->pos != cursor->len)
    {
        sae_payload_error("packed generation has trailing bytes");
    }

    pfree(posting_starts);
    pfree(entry_counts);
    pfree(entry_starts);
    sae_build_lookup_ranges(payload);
    return payload;
}

static SaePayload *
sae_load_generation_data(const uint8 *data, Size len)
{
    SaeCursor cursor;
    SaePayload *payload;
    const uint8 *magic;
    uint32 version;

    cursor.data = data;
    cursor.len = len;
    cursor.pos = 0;
    magic = sae_read_bytes(&cursor, SBMX_MAGIC_LEN);
    if (memcmp(magic, SBMX_PACKED_GENERATION_MAGIC, SBMX_MAGIC_LEN) == 0)
    {
        return sae_load_packed_generation_after_magic(&cursor);
    }
    if (memcmp(magic, SBMX_GENERATION_MAGIC, SBMX_MAGIC_LEN) != 0)
    {
        sae_payload_error("bad generation magic");
    }
    version = sae_read_u32(&cursor);
    if (version != SBMX_VERSION)
    {
        sae_payload_error("unsupported generation version");
    }

    payload = palloc0(sizeof(*payload));
    payload->doc_count = sae_read_u32(&cursor);
    payload->block_count = sae_read_u32(&cursor);
    payload->block_entry_count = sae_read_u32(&cursor);
    payload->posting_count = sae_read_u32(&cursor);
    payload->max_global_dim_id = sae_read_u32(&cursor);

    payload->docs = palloc0((Size) payload->doc_count * sizeof(*payload->docs));
    for (uint32 i = 0; i < payload->doc_count; i++)
    {
        uint32 doc_ord = sae_read_u32(&cursor);

        if (doc_ord >= payload->doc_count)
        {
            sae_payload_error("generation doc_ord out of range");
        }
        payload->docs[doc_ord].doc_ord = doc_ord;
        payload->docs[doc_ord].block_id = sae_read_u32(&cursor);
        payload->docs[doc_ord].tie_ord = sae_read_u32(&cursor);
        if (payload->docs[doc_ord].block_id >= payload->block_count)
        {
            sae_payload_error("generation document block_id out of range");
        }
    }

    payload->blocks = palloc0(
        (Size) payload->block_count * sizeof(*payload->blocks));
    for (uint32 i = 0; i < payload->block_count; i++)
    {
        uint32 block_id = sae_read_u32(&cursor);

        if (block_id >= payload->block_count)
        {
            sae_payload_error("generation block_id out of range");
        }
        payload->blocks[block_id].block_id = block_id;
        payload->blocks[block_id].first_doc_ord = sae_read_u32(&cursor);
        payload->blocks[block_id].doc_count = sae_read_u32(&cursor);
        if (
            payload->blocks[block_id].first_doc_ord > payload->doc_count
            || payload->blocks[block_id].doc_count > payload->doc_count
            || payload->blocks[block_id].first_doc_ord
                + payload->blocks[block_id].doc_count > payload->doc_count)
        {
            sae_payload_error("generation block document range out of bounds");
        }
    }

    payload->block_entries = palloc0(
        (Size) payload->block_entry_count * sizeof(*payload->block_entries));
    for (uint32 i = 0; i < payload->block_entry_count; i++)
    {
        SaeBlockEntry *row = &payload->block_entries[i];

        row->global_dim_id = sae_read_u32(&cursor);
        row->block_id = sae_read_u32(&cursor);
        row->max_impact = sae_read_f32(&cursor);
        row->posting_start = sae_read_u64(&cursor);
        row->posting_count = sae_read_u32(&cursor);
        if (row->global_dim_id > payload->max_global_dim_id)
        {
            sae_payload_error("generation block-entry dim out of range");
        }
    }

    payload->postings = palloc0(
        (Size) payload->posting_count * sizeof(*payload->postings));
    for (uint32 i = 0; i < payload->posting_count; i++)
    {
        SaePostingRow *row = &payload->postings[i];

        row->global_dim_id = sae_read_u32(&cursor);
        row->block_id = sae_read_u32(&cursor);
        row->doc_ord = sae_read_u32(&cursor);
        row->impact = sae_read_f32(&cursor);
        row->posting_ord = sae_read_u64(&cursor);
        if (row->global_dim_id > payload->max_global_dim_id)
        {
            sae_payload_error("generation posting dim out of range");
        }
        if (row->block_id >= payload->block_count)
        {
            sae_payload_error("generation posting block_id out of range");
        }
        if (row->doc_ord >= payload->doc_count)
        {
            sae_payload_error("generation posting doc_ord out of range");
        }
    }
    if (cursor.pos != cursor.len)
    {
        sae_payload_error("generation has trailing bytes");
    }
    sae_build_lookup_ranges(payload);
    return payload;
}

static SaePayload *
sae_load_generation(bytea *raw_generation)
{
    return sae_load_generation_data(
        (const uint8 *) VARDATA_ANY(raw_generation),
        VARSIZE_ANY_EXHDR(raw_generation));
}

static bool
sae_is_compact_evidence_generation_data(const uint8 *data, Size len)
{
    return data != NULL &&
        len >= SBMX_MAGIC_LEN &&
        memcmp(data, EATM_EVIDENCE_COMPACT_MAGIC, SBMX_MAGIC_LEN) == 0;
}

static bool
sae_is_evidence_generation_data(const uint8 *data, Size len)
{
    return data != NULL &&
        len >= SBMX_MAGIC_LEN &&
        (
            memcmp(data, EATM_EVIDENCE_MAGIC, SBMX_MAGIC_LEN) == 0 ||
            memcmp(data, EATM_EVIDENCE_COMPACT_MAGIC, SBMX_MAGIC_LEN) == 0);
}

static bool
sae_is_compact_evidence_generation(bytea *raw_generation)
{
    return raw_generation != NULL &&
        sae_is_compact_evidence_generation_data(
            (const uint8 *) VARDATA_ANY(raw_generation),
            VARSIZE_ANY_EXHDR(raw_generation));
}

static bool
sae_is_shareable_block_max_generation_data(const uint8 *data, Size len)
{
    if (data == NULL || len < SBMX_MAGIC_LEN)
    {
        return false;
    }

    return memcmp(data, SBMX_GENERATION_MAGIC, SBMX_MAGIC_LEN) == 0 ||
        memcmp(data, SBMX_PACKED_GENERATION_MAGIC, SBMX_MAGIC_LEN) == 0 ||
        memcmp(data, UBMX_UNIFIED_MAGIC, SBMX_MAGIC_LEN) == 0;
}

static SaePayload *
sae_load_evidence_generation_data(const uint8 *data, Size len)
{
    SaeCursor cursor;
    SaePayload *payload = palloc0(sizeof(*payload));
    const uint8 *magic;
    bool compact_generation = false;
    uint32 version;
    uint32 atom_count;
    uint32 doc_pair_count;
    uint32 head_pair_count;
    uint32 previous_start;

    cursor.data = data;
    cursor.len = len;
    cursor.pos = 0;
    magic = sae_read_bytes(&cursor, SBMX_MAGIC_LEN);
    if (memcmp(magic, EATM_EVIDENCE_COMPACT_MAGIC, SBMX_MAGIC_LEN) == 0)
    {
        compact_generation = true;
    }
    else if (memcmp(magic, EATM_EVIDENCE_MAGIC, SBMX_MAGIC_LEN) != 0)
    {
        sae_payload_error("bad evidence-atom generation magic");
    }
    version = sae_read_u32(&cursor);
    if (version != EATM_EVIDENCE_VERSION)
    {
        sae_payload_error("unsupported evidence-atom generation version");
    }

    payload->impact_head_size = sae_read_u32(&cursor);
    payload->doc_count = sae_read_u32(&cursor);
    atom_count = sae_read_u32(&cursor);
    doc_pair_count = sae_read_u32(&cursor);
    head_pair_count = sae_read_u32(&cursor);
    if (atom_count == 0u)
    {
        if (!compact_generation ||
            payload->doc_count != 0u ||
            doc_pair_count != 0u ||
            head_pair_count != 0u)
        {
            sae_payload_error("evidence-atom generation must contain atoms");
        }
    }
    payload->dimension_count = atom_count;
    payload->max_global_dim_id = atom_count == 0u ? 0u : atom_count - 1u;
    payload->doc_vector_pair_count = doc_pair_count;
    payload->impact_head_pair_count = head_pair_count;

    payload->docs = palloc0((Size) payload->doc_count * sizeof(*payload->docs));
    for (uint32 i = 0; i < payload->doc_count; i++)
    {
        payload->docs[i].doc_ord = i;
        payload->docs[i].tie_ord = i;
    }
    if (!compact_generation)
    {
        for (uint32 i = 0; i < payload->doc_count; i++)
        {
            payload->docs[i].document_id = sae_read_string(&cursor);
        }
        for (uint32 i = 0; i < atom_count; i++)
        {
            (void) sae_read_u8(&cursor);
            sae_skip_string(&cursor);
        }
    }

    payload->doc_vector_starts = palloc0(
        ((Size) payload->doc_count + 1u)
        * sizeof(*payload->doc_vector_starts));
    previous_start = 0;
    for (uint32 i = 0; i <= payload->doc_count; i++)
    {
        uint32 start = sae_read_u32(&cursor);

        if (start < previous_start || start > doc_pair_count)
        {
            sae_payload_error("evidence doc-vector start out of bounds");
        }
        payload->doc_vector_starts[i] = start;
        previous_start = start;
    }
    if (payload->doc_vector_starts[payload->doc_count] != doc_pair_count)
    {
        sae_payload_error("evidence doc vectors do not cover all pairs");
    }
    payload->doc_vectors = palloc0(
        (Size) doc_pair_count * sizeof(*payload->doc_vectors));
    for (uint32 i = 0; i < doc_pair_count; i++)
    {
        payload->doc_vectors[i].global_dim_id = sae_read_u32(&cursor);
        payload->doc_vectors[i].impact = sae_read_f32(&cursor);
        if (payload->doc_vectors[i].global_dim_id >= atom_count)
        {
            sae_payload_error("evidence doc-vector atom out of range");
        }
    }

    payload->impact_head_starts = palloc0(
        ((Size) atom_count + 1u) * sizeof(*payload->impact_head_starts));
    previous_start = 0;
    for (uint32 i = 0; i <= atom_count; i++)
    {
        uint32 start = sae_read_u32(&cursor);

        if (start < previous_start || start > head_pair_count)
        {
            sae_payload_error("evidence impact-head start out of bounds");
        }
        payload->impact_head_starts[i] = start;
        previous_start = start;
    }
    if (payload->impact_head_starts[atom_count] != head_pair_count)
    {
        sae_payload_error("evidence impact heads do not cover all pairs");
    }
    payload->impact_heads = palloc0(
        (Size) head_pair_count * sizeof(*payload->impact_heads));
    for (uint32 i = 0; i < head_pair_count; i++)
    {
        payload->impact_heads[i].doc_ord = sae_read_u32(&cursor);
        payload->impact_heads[i].impact = sae_read_f32(&cursor);
        if (payload->impact_heads[i].doc_ord >= payload->doc_count)
        {
            sae_payload_error("evidence impact-head doc_ord out of range");
        }
    }
    if (cursor.pos != cursor.len)
    {
        sae_payload_error("evidence generation has trailing bytes");
    }
    return payload;
}

static SaePayload *
sae_load_evidence_generation(bytea *raw_generation)
{
    return sae_load_evidence_generation_data(
        (const uint8 *) VARDATA_ANY(raw_generation),
        VARSIZE_ANY_EXHDR(raw_generation));
}

static uint32
sae_count_query_plan_refs(
    const SaePayload *payload,
    const SaeQueryRow *query)
{
    uint32 count = 0;

    for (uint32 q = 0; q < query->dim_count; q++)
    {
        uint32 dim = query->dims[q].global_dim_id;

        if (dim <= payload->max_global_dim_id)
        {
            count += payload->block_entry_ranges[dim].count;
        }
    }
    return count;
}

static uint32
sae_count_query_super_refs(
    const SaePayload *payload,
    const SaeQueryRow *query)
{
    uint32 count = 0;

    if (payload->super_entry_ranges == NULL)
    {
        return 0;
    }
    for (uint32 q = 0; q < query->dim_count; q++)
    {
        uint32 dim = query->dims[q].global_dim_id;

        if (dim <= payload->max_global_dim_id)
        {
            count += payload->super_entry_ranges[dim].count;
        }
    }
    return count;
}

static void
sae_init_block_plan_heads(uint32 *block_plan_heads, uint32 block_count)
{
    for (uint32 i = 0; i < block_count; i++)
    {
        block_plan_heads[i] = SAE_PLAN_REF_NONE;
    }
}

static void
sae_append_block_plan_ref(
    SaeBlockPlanRef *plan_refs,
    uint32 *block_plan_heads,
    uint32 *plan_ref_count,
    uint32 block_id,
    uint32 entry_index,
    double weight,
    uint32 posting_start,
    uint8 doc_mask,
    uint8 posting_count)
{
    SaeBlockPlanRef *ref;

    if (plan_refs == NULL || block_plan_heads == NULL)
    {
        (*plan_ref_count)++;
        return;
    }

    ref = &plan_refs[*plan_ref_count];

    ref->entry_index = entry_index;
    ref->posting_start = posting_start;
    ref->doc_mask = doc_mask;
    ref->posting_count = posting_count;
    ref->weight = weight;
    ref->next = block_plan_heads[block_id];
    block_plan_heads[block_id] = *plan_ref_count;
    (*plan_ref_count)++;
}

static void
sae_append_super_plan_ref(
    SaeSuperPlanRef *plan_refs,
    uint32 *super_plan_heads,
    uint32 *plan_ref_count,
    uint32 super_block_id,
    uint32 super_entry_index,
    double weight)
{
    SaeSuperPlanRef *ref;

    ref = &plan_refs[*plan_ref_count];
    ref->super_entry_index = super_entry_index;
    ref->weight = weight;
    ref->next = super_plan_heads[super_block_id];
    super_plan_heads[super_block_id] = *plan_ref_count;
    (*plan_ref_count)++;
}

static uint32
sae_build_super_bounds(
    const SaePayload *payload,
    const SaeQueryRow *query,
    SaeBlockBound *bounds,
    SaeSuperPlanRef *plan_refs,
    uint32 *super_plan_heads,
    uint32 *plan_ref_count,
    SaeQueryTrace *trace)
{
    double *upper_by_super = palloc0(
        (Size) payload->super_block_count * sizeof(*upper_by_super));
    bool *seen_super = palloc0(
        (Size) payload->super_block_count * sizeof(*seen_super));
    uint32 bound_count = 0;

    for (uint32 q = 0; q < query->dim_count; q++)
    {
        uint32 dim = query->dims[q].global_dim_id;
        double weight = (double) query->dims[q].query_weight;
        const SaeRange *range;

        if (dim > payload->max_global_dim_id)
        {
            continue;
        }
        range = &payload->super_entry_ranges[dim];
        trace->block_entry_binary_steps += range->count;
        for (uint32 i = 0; i < range->count; i++)
        {
            uint32 entry_index = range->start + i;
            const SaeSuperEntry *entry = &payload->super_entries[entry_index];
            uint32 super_block_id = entry->super_block_id;

            if (!seen_super[super_block_id])
            {
                seen_super[super_block_id] = true;
                bounds[bound_count].block_id = super_block_id;
                bounds[bound_count].upper_bound = 0.0;
                bound_count++;
            }
            sae_append_super_plan_ref(
                plan_refs,
                super_plan_heads,
                plan_ref_count,
                super_block_id,
                entry_index,
                weight);
            upper_by_super[super_block_id] +=
                weight * (double) entry->max_impact;
        }
    }

    for (uint32 i = 0; i < bound_count; i++)
    {
        bounds[i].upper_bound = upper_by_super[bounds[i].block_id];
    }
    pfree(seen_super);
    pfree(upper_by_super);
    return bound_count;
}

static uint32
sae_build_block_bounds(
    const SaePayload *payload,
    const SaeQueryRow *query,
    SaeBlockBound *bounds,
    SaeBlockPlanRef *plan_refs,
    uint32 *block_plan_heads,
    uint32 *plan_ref_count,
    SaeQueryTrace *trace)
{
    double *upper_by_block = palloc0(
        (Size) payload->block_count * sizeof(*upper_by_block));
    bool *seen_block = palloc0(
        (Size) payload->block_count * sizeof(*seen_block));
    uint32 bound_count = 0;

    for (uint32 q = 0; q < query->dim_count; q++)
    {
        uint32 dim = query->dims[q].global_dim_id;
        double weight = (double) query->dims[q].query_weight;
        const SaeRange *range;

        if (dim > payload->max_global_dim_id)
        {
            continue;
        }
        range = &payload->block_entry_ranges[dim];
        trace->block_entry_visits += range->count;
        if (payload->packed_generation)
        {
            uint32 block_id = 0;
            uint32 posting_start = range->posting_start;

            for (uint32 i = 0; i < range->count; i++)
            {
                uint32 entry_index = range->start + i;
                const SaePackedEntry *entry =
                    &payload->packed_entries[entry_index];

                block_id = i == 0u
                    ? (uint32) entry->block_delta
                    : block_id + (uint32) entry->block_delta;
                if (!seen_block[block_id])
                {
                    seen_block[block_id] = true;
                    bounds[bound_count].block_id = block_id;
                    bounds[bound_count].upper_bound = 0.0;
                    bound_count++;
                }
                sae_append_block_plan_ref(
                    plan_refs,
                    block_plan_heads,
                    plan_ref_count,
                    block_id,
                    entry_index,
                    weight,
                    posting_start,
                    entry->doc_mask,
                    entry->posting_count);
                upper_by_block[block_id] +=
                    weight
                    * (double) payload->packed_entry_max_impacts[entry_index];
                posting_start += entry->posting_count;
            }
        }
        else
        {
            for (uint32 i = 0; i < range->count; i++)
            {
                uint32 entry_index = range->start + i;
                const SaeBlockEntry *entry =
                    &payload->block_entries[entry_index];
                uint32 block_id = entry->block_id;

                if (!seen_block[block_id])
                {
                    seen_block[block_id] = true;
                    bounds[bound_count].block_id = block_id;
                    bounds[bound_count].upper_bound = 0.0;
                    bound_count++;
                }
                sae_append_block_plan_ref(
                    plan_refs,
                    block_plan_heads,
                    plan_ref_count,
                    block_id,
                    entry_index,
                    weight,
                    0u,
                    0u,
                    0u);
                upper_by_block[block_id] +=
                    weight * (double) entry->max_impact;
            }
        }
    }

    for (uint32 i = 0; i < bound_count; i++)
    {
        bounds[i].upper_bound = upper_by_block[bounds[i].block_id];
    }
    pfree(seen_block);
    pfree(upper_by_block);
    return bound_count;
}

static void
sae_score_packed_entry(
    const SaePayload *payload,
    uint32 block_id,
    uint32 posting_start,
    uint8 doc_mask,
    uint8 posting_count,
    double weight,
    double *scores,
    bool *seen,
    uint32 *seen_count,
    SaeQueryTrace *trace)
{
    uint32 impact_offset = 0;

    for (uint32 local = 0; local < payload->micro_block_size; local++)
    {
        uint32 bit = 1u << local;
        uint32 doc_ord;
        float4 impact;

        if ((doc_mask & bit) == 0u)
        {
            continue;
        }
        if (impact_offset >= posting_count)
        {
            sae_payload_error("packed scoring overran impact slice");
        }
        doc_ord = block_id * payload->micro_block_size + local;
        if (doc_ord >= payload->doc_count)
        {
            sae_payload_error("packed scoring doc_ord out of range");
        }
        impact = payload->packed_impacts[posting_start + impact_offset];
        trace->decoded_postings++;
        scores[doc_ord] += weight * (double) impact;
        if (!seen[doc_ord] && scores[doc_ord] > 0.0)
        {
            seen[doc_ord] = true;
            (*seen_count)++;
        }
        impact_offset++;
    }
    if (impact_offset != posting_count)
    {
        sae_payload_error("packed scoring underrran impact slice");
    }
}

static void
sae_score_full_entry(
    const SaePayload *payload,
    const SaeBlockEntry *entry,
    double weight,
    double *scores,
    bool *seen,
    uint32 *seen_count,
    SaeQueryTrace *trace)
{
    for (uint32 i = 0; i < entry->posting_count; i++)
    {
        uint64 posting_index = entry->posting_start + i;
        const SaePostingRow *posting = &payload->postings[posting_index];

        if (
            posting->global_dim_id != entry->global_dim_id
            || posting->block_id != entry->block_id)
        {
            sae_payload_error("posting slice does not match block entry");
        }
        trace->decoded_postings++;
        scores[posting->doc_ord] += weight * (double) posting->impact;
        if (!seen[posting->doc_ord] && scores[posting->doc_ord] > 0.0)
        {
            seen[posting->doc_ord] = true;
            (*seen_count)++;
        }
    }
}

static void
sae_score_block_plan(
    const SaePayload *payload,
    uint32 block_id,
    const SaeBlockPlanRef *plan_refs,
    const uint32 *block_plan_heads,
    double *scores,
    bool *seen,
    uint32 *seen_count,
    SaeQueryTrace *trace)
{
    for (
        uint32 ref_index = block_plan_heads[block_id];
        ref_index != SAE_PLAN_REF_NONE;
        ref_index = plan_refs[ref_index].next)
    {
        const SaeBlockPlanRef *ref = &plan_refs[ref_index];

        trace->posting_slice_hits++;
        if (payload->packed_generation)
        {
            sae_score_packed_entry(
                payload,
                block_id,
                ref->posting_start,
                ref->doc_mask,
                ref->posting_count,
                ref->weight,
                scores,
                seen,
                seen_count,
                trace);
        }
        else
        {
            const SaeBlockEntry *entry =
                &payload->block_entries[ref->entry_index];

            sae_score_full_entry(
                payload,
                entry,
                ref->weight,
                scores,
                seen,
                seen_count,
                trace);
        }
    }
}

static uint32
sae_find_worst_topk_index(
    const SaePayload *payload,
    const SaeScoreRow *top_rows,
    uint32 top_count)
{
    uint32 worst = 0;

    for (uint32 i = 1; i < top_count; i++)
    {
        if (
            sae_compare_score_row_with_docs(
                &top_rows[i],
                &top_rows[worst],
                payload) > 0)
        {
            worst = i;
        }
    }
    return worst;
}

static double
sae_current_threshold(
    const SaePayload *payload,
    const SaeScoreRow *top_rows,
    uint32 top_count,
    uint32 top_k)
{
    if (top_k == 0u || top_count < top_k)
    {
        return -INFINITY;
    }
    return top_rows[
        sae_find_worst_topk_index(payload, top_rows, top_count)
    ].score;
}

static void
sae_consider_topk_row(
    const SaePayload *payload,
    const SaeTidMap *visible_map,
    SaeScoreRow *top_rows,
    uint32 *top_count,
    uint32 top_k,
    uint32 doc_ord,
    double score)
{
    SaeScoreRow candidate;
    uint32 worst;

    if (top_k == 0u || score <= 0.0)
    {
        return;
    }
    if (!sae_doc_visible(visible_map, doc_ord))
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
    worst = sae_find_worst_topk_index(payload, top_rows, *top_count);
    if (
        sae_compare_score_row_with_docs(
            &candidate,
            &top_rows[worst],
            payload) < 0)
    {
        top_rows[worst] = candidate;
    }
}

static void
sae_update_topk_from_block(
    const SaePayload *payload,
    const SaeTidMap *visible_map,
    uint32 block_id,
    const double *scores,
    const bool *seen,
    SaeScoreRow *top_rows,
    uint32 *top_count,
    uint32 top_k)
{
    const SaeBlockRow *block = &payload->blocks[block_id];
    uint32 end = block->first_doc_ord + block->doc_count;

    if (end > payload->doc_count)
    {
        sae_payload_error("block document range out of bounds");
    }
    for (uint32 doc_ord = block->first_doc_ord; doc_ord < end; doc_ord++)
    {
        if (seen[doc_ord])
        {
            sae_consider_topk_row(
                payload,
                visible_map,
                top_rows,
                top_count,
                top_k,
                doc_ord,
                scores[doc_ord]);
        }
    }
}

static bool
sae_posting_better(
    const SaePayload *payload,
    const SaePostingCandidate *left,
    const SaePostingCandidate *right)
{
    if (left->impact > right->impact)
    {
        return true;
    }
    if (left->impact < right->impact)
    {
        return false;
    }
    return payload->docs[left->doc_ord].tie_ord
        < payload->docs[right->doc_ord].tie_ord;
}

static uint32
sae_find_worst_posting_index(
    const SaePayload *payload,
    const SaePostingCandidate *rows,
    uint32 count)
{
    uint32 worst = 0;

    for (uint32 i = 1; i < count; i++)
    {
        if (!sae_posting_better(payload, &rows[i], &rows[worst]))
        {
            worst = i;
        }
    }
    return worst;
}

static void
sae_consider_top_posting(
    const SaePayload *payload,
    SaePostingCandidate *rows,
    uint32 *count,
    uint32 max_count,
    uint32 doc_ord,
    float4 impact)
{
    SaePostingCandidate candidate;
    uint32 worst;

    if (max_count == 0u)
    {
        return;
    }
    candidate.doc_ord = doc_ord;
    candidate.impact = impact;
    if (*count < max_count)
    {
        rows[*count] = candidate;
        (*count)++;
        return;
    }
    worst = sae_find_worst_posting_index(payload, rows, *count);
    if (sae_posting_better(payload, &candidate, &rows[worst]))
    {
        rows[worst] = candidate;
    }
}

static void
sae_add_candidate_doc(
    uint32 doc_ord,
    bool *candidate_seen,
    uint32 *candidate_docs,
    uint32 *candidate_count)
{
    if (!candidate_seen[doc_ord])
    {
        candidate_seen[doc_ord] = true;
        candidate_docs[*candidate_count] = doc_ord;
        (*candidate_count)++;
    }
}

static void
sae_collect_candidates_for_dim(
    const SaePayload *payload,
    uint32 dim,
    uint32 postings_per_dim,
    bool *candidate_seen,
    uint32 *candidate_docs,
    uint32 *candidate_count,
    SaeCandidateTrace *trace)
{
    SaePostingCandidate *top_postings = NULL;
    uint32 top_count = 0;
    const SaeRange *range;

    if (dim > payload->max_global_dim_id)
    {
        return;
    }
    if (payload->impact_head_starts != NULL && postings_per_dim > 0u)
    {
        uint32 start = payload->impact_head_starts[dim];
        uint32 end = payload->impact_head_starts[dim + 1u];
        uint32 count = end - start;

        if (count > postings_per_dim)
        {
            count = postings_per_dim;
        }
        trace->generator_entry_visits++;
        for (uint32 i = 0; i < count; i++)
        {
            const SaeImpactHeadPair *pair =
                &payload->impact_heads[start + i];

            trace->generator_decoded_postings++;
            trace->candidate_postings++;
            sae_add_candidate_doc(
                pair->doc_ord,
                candidate_seen,
                candidate_docs,
                candidate_count);
        }
        return;
    }

    range = &payload->block_entry_ranges[dim];
    if (postings_per_dim > 0u)
    {
        top_postings = palloc0((Size) postings_per_dim * sizeof(*top_postings));
    }

    trace->generator_entry_visits += range->count;
    {
        uint32 block_id = 0;
        uint32 posting_cursor = range->posting_start;

        for (uint32 i = 0; i < range->count; i++)
        {
            uint32 entry_index = range->start + i;
            const SaePackedEntry *entry = &payload->packed_entries[entry_index];
            uint32 impact_offset = 0;

            block_id = i == 0u
                ? (uint32) entry->block_delta
                : block_id + (uint32) entry->block_delta;

            for (uint32 local = 0; local < payload->micro_block_size; local++)
            {
                uint32 bit = 1u << local;
                uint32 doc_ord;
                float4 impact;

                if ((entry->doc_mask & bit) == 0u)
                {
                    continue;
                }
                if (impact_offset >= entry->posting_count)
                {
                    sae_payload_error("candidate generation overran impact slice");
                }
                doc_ord = block_id * payload->micro_block_size + local;
                if (doc_ord >= payload->doc_count)
                {
                    sae_payload_error("candidate generation doc_ord out of range");
                }
                impact = payload->packed_impacts[posting_cursor + impact_offset];
                trace->generator_decoded_postings++;
                if (postings_per_dim == 0u)
                {
                    trace->candidate_postings++;
                    sae_add_candidate_doc(
                        doc_ord,
                        candidate_seen,
                        candidate_docs,
                        candidate_count);
                }
                else
                {
                    sae_consider_top_posting(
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
                sae_payload_error("candidate generation underrran impact slice");
            }
            posting_cursor += entry->posting_count;
        }
    }

    for (uint32 i = 0; i < top_count; i++)
    {
        trace->candidate_postings++;
        sae_add_candidate_doc(
            top_postings[i].doc_ord,
            candidate_seen,
            candidate_docs,
            candidate_count);
    }
    if (top_postings != NULL)
    {
        pfree(top_postings);
    }
}

static double
sae_score_doc_vector(
    const SaePayload *payload,
    const SaeQueryRow *query,
    uint32 doc_ord,
    SaeCandidateTrace *trace)
{
    uint32 doc_index;
    uint32 query_index = 0;
    uint32 start;
    uint32 end;
    double score = 0.0;

    if (payload->doc_vector_starts == NULL)
    {
        sae_payload_error("candidate rerank requires doc vectors");
    }
    if (doc_ord >= payload->doc_count)
    {
        sae_payload_error("doc vector scoring doc_ord out of range");
    }
    start = payload->doc_vector_starts[doc_ord];
    end = payload->doc_vector_starts[doc_ord + 1u];
    doc_index = start;
    while (doc_index < end && query_index < query->dim_count)
    {
        const SaeDocVectorPair *pair = &payload->doc_vectors[doc_index];
        const SaeQueryDim *dim = &query->dims[query_index];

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
            score += (double) dim->query_weight * (double) pair->impact;
            trace->rerank_score_terms++;
            doc_index++;
            query_index++;
        }
    }
    return score;
}

static SaeScoreRow *
sae_collect_ranked_rows(
    const SaePayload *payload,
    const double *scores,
    const bool *seen,
    uint32 seen_count)
{
    SaeScoreRow *rows = palloc0((Size) seen_count * sizeof(*rows));
    uint32 out = 0;

    for (uint32 doc_ord = 0; doc_ord < payload->doc_count; doc_ord++)
    {
        if (seen[doc_ord] && scores[doc_ord] > 0.0)
        {
            rows[out].doc_ord = doc_ord;
            rows[out].score = scores[doc_ord];
            out++;
        }
    }
    sae_sort_payload = payload;
    qsort(rows, out, sizeof(*rows), sae_compare_score_row);
    return rows;
}

static SaeScoreRow *
sae_collect_ranked_rows_from_docs(
    const SaePayload *payload,
    const double *scores,
    const uint32 *doc_ords,
    uint32 doc_count)
{
    SaeScoreRow *rows = palloc0((Size) doc_count * sizeof(*rows));
    uint32 out = 0;

    for (uint32 i = 0; i < doc_count; i++)
    {
        uint32 doc_ord = doc_ords[i];

        if (doc_ord >= payload->doc_count)
        {
            sae_payload_error("ranked evidence doc_ord out of range");
        }
        if (scores[doc_ord] > 0.0)
        {
            rows[out].doc_ord = doc_ord;
            rows[out].score = scores[doc_ord];
            out++;
        }
    }
    sae_sort_payload = payload;
    qsort(rows, out, sizeof(*rows), sae_compare_score_row);
    return rows;
}

static SaeScoreRow *
sae_collect_resident_ranked_rows_from_docs(
    const SaeEvidenceResidentPayload *resident,
    const double *scores,
    const uint32 *doc_ords,
    uint32 doc_count)
{
    SaeScoreRow *rows = palloc0((Size) doc_count * sizeof(*rows));
    uint32 out = 0;

    for (uint32 i = 0; i < doc_count; i++)
    {
        uint32 doc_ord = doc_ords[i];

        if (doc_ord >= resident->doc_count)
        {
            sae_payload_error("ranked compact evidence doc_ord out of range");
        }
        if (scores[doc_ord] > 0.0)
        {
            rows[out].doc_ord = doc_ord;
            rows[out].score = scores[doc_ord];
            out++;
        }
    }
    qsort(rows, out, sizeof(*rows), sae_compare_score_row_doc_ord);
    return rows;
}

static void
sae_evidence_workspace_reset_query_weights(
    SaeEvidenceQueryWorkspace *workspace)
{
    for (uint32 i = 0; i < workspace->query_weight_count; i++)
    {
        uint32 dim = workspace->query_weight_dims[i];

        workspace->query_weights[dim] = 0.0f;
        workspace->query_weight_marks[dim] = 0u;
    }
    workspace->query_weight_count = 0;
}

static void
sae_evidence_workspace_next_epoch(
    SaeEvidenceQueryWorkspace *workspace)
{
    workspace->mark_epoch++;
    if (workspace->mark_epoch == 0u)
    {
        memset(
            workspace->candidate_marks,
            0,
            (Size) workspace->doc_capacity
                * sizeof(*workspace->candidate_marks));
        memset(
            workspace->query_weight_marks,
            0,
            (Size) workspace->dim_capacity
                * sizeof(*workspace->query_weight_marks));
        workspace->mark_epoch = 1u;
    }
}

static SaeEvidenceQueryWorkspace *
sae_get_evidence_workspace(const SaePayload *payload)
{
    uint32 dim_count;
    MemoryContext oldcontext;

    if (payload->max_global_dim_id == UINT32_MAX)
    {
        sae_payload_error("evidence atom dimension id overflow");
    }
    dim_count = payload->max_global_dim_id + 1u;
    if (sae_evidence_workspace == NULL
        || sae_evidence_workspace->doc_capacity < payload->doc_count
        || sae_evidence_workspace->dim_capacity < dim_count)
    {
        if (sae_evidence_workspace_context != NULL)
        {
            MemoryContextDelete(sae_evidence_workspace_context);
        }
        sae_evidence_workspace_context = AllocSetContextCreate(
            TopMemoryContext,
            "ii42 SAE evidence query workspace",
            ALLOCSET_DEFAULT_SIZES);
        oldcontext = MemoryContextSwitchTo(sae_evidence_workspace_context);
        sae_evidence_workspace = palloc0(sizeof(*sae_evidence_workspace));
        sae_evidence_workspace->mcxt = sae_evidence_workspace_context;
        sae_evidence_workspace->doc_capacity = payload->doc_count;
        sae_evidence_workspace->dim_capacity = dim_count;
        sae_evidence_workspace->candidate_marks = palloc0(
            (Size) payload->doc_count
            * sizeof(*sae_evidence_workspace->candidate_marks));
        sae_evidence_workspace->query_weight_marks = palloc0(
            (Size) dim_count
            * sizeof(*sae_evidence_workspace->query_weight_marks));
        sae_evidence_workspace->candidate_docs = palloc0(
            (Size) payload->doc_count
            * sizeof(*sae_evidence_workspace->candidate_docs));
        sae_evidence_workspace->scored_docs = palloc0(
            (Size) payload->doc_count
            * sizeof(*sae_evidence_workspace->scored_docs));
        sae_evidence_workspace->query_weight_dims = palloc0(
            (Size) dim_count
            * sizeof(*sae_evidence_workspace->query_weight_dims));
        sae_evidence_workspace->scores = palloc0(
            (Size) payload->doc_count
            * sizeof(*sae_evidence_workspace->scores));
        sae_evidence_workspace->query_weights = palloc0(
            (Size) dim_count
            * sizeof(*sae_evidence_workspace->query_weights));
        MemoryContextSwitchTo(oldcontext);
    }
    else
    {
        /*
         * Errors can abort a previous call before its epilogue. Reset only
         * touched query weights here so a reused workspace never carries stale
         * query state into the next read-only call.
         */
        sae_evidence_workspace_reset_query_weights(sae_evidence_workspace);
    }
    sae_evidence_workspace_next_epoch(sae_evidence_workspace);
    return sae_evidence_workspace;
}

static void
sae_evidence_add_query_weight(
    SaeEvidenceQueryWorkspace *workspace,
    uint32 dim,
    float4 weight)
{
    if (workspace->query_weight_marks[dim] != workspace->mark_epoch)
    {
        if (workspace->query_weight_count >= workspace->dim_capacity)
        {
            sae_payload_error("evidence query weight workspace overflow");
        }
        workspace->query_weight_marks[dim] = workspace->mark_epoch;
        workspace->query_weight_dims[workspace->query_weight_count] = dim;
        workspace->query_weight_count++;
    }
    workspace->query_weights[dim] += weight;
}

static void
sae_evidence_add_candidate_doc(
    uint32 doc_ord,
    SaeEvidenceQueryWorkspace *workspace,
    uint32 *candidate_count)
{
    if (workspace->candidate_marks[doc_ord] != workspace->mark_epoch)
    {
        workspace->candidate_marks[doc_ord] = workspace->mark_epoch;
        workspace->candidate_docs[*candidate_count] = doc_ord;
        (*candidate_count)++;
    }
}

static void
sae_collect_evidence_candidates_for_dim(
    const SaePayload *payload,
    uint32 dim,
    SaeEvidenceQueryWorkspace *workspace,
    uint32 *candidate_count,
    SaeCandidateTrace *trace)
{
    uint32 start;
    uint32 end;
    uint32 count;

    if (dim > payload->max_global_dim_id)
    {
        return;
    }
    if (payload->impact_head_starts == NULL || payload->impact_head_size == 0u)
    {
        sae_payload_error("evidence candidate collection requires impact heads");
    }

    start = payload->impact_head_starts[dim];
    end = payload->impact_head_starts[dim + 1u];
    count = end - start;
    if (count > payload->impact_head_size)
    {
        count = payload->impact_head_size;
    }

    trace->generator_entry_visits++;
    for (uint32 i = 0; i < count; i++)
    {
        const SaeImpactHeadPair *pair = &payload->impact_heads[start + i];

        if (pair->doc_ord >= payload->doc_count)
        {
            sae_payload_error("evidence candidate doc_ord out of range");
        }
        trace->generator_decoded_postings++;
        trace->candidate_postings++;
        sae_evidence_add_candidate_doc(
            pair->doc_ord,
            workspace,
            candidate_count);
    }
}

static SaeCandidateResult
sae_run_candidate_query(
    const SaePayload *payload,
    const SaeQueryRow *query,
    const SaeTidMap *visible_map,
    uint32 active_dims,
    uint32 postings_per_dim)
{
    SaeQueryDim *selected = palloc0((Size) query->dim_count * sizeof(*selected));
    bool *candidate_seen = palloc0((Size) payload->doc_count * sizeof(*candidate_seen));
    uint32 *candidate_docs = palloc0((Size) payload->doc_count * sizeof(*candidate_docs));
    double *scores = palloc0((Size) payload->doc_count * sizeof(*scores));
    bool *scored_seen = palloc0((Size) payload->doc_count * sizeof(*scored_seen));
    SaeCandidateResult result;
    uint32 selected_count;
    uint32 candidate_count = 0;
    uint32 scored_count = 0;

    memset(&result, 0, sizeof(result));
    if (payload->top_k == 0u)
    {
        result.rows = palloc0(0);
        pfree(scored_seen);
        pfree(scores);
        pfree(candidate_docs);
        pfree(candidate_seen);
        pfree(selected);
        return result;
    }
    if (payload->doc_vector_starts == NULL)
    {
        sae_payload_error("candidate rerank requires a v3/v4 doc-vector payload");
    }
    if (postings_per_dim > 0u && payload->impact_head_starts == NULL)
    {
        sae_payload_error("bounded candidate rerank requires v4 impact heads");
    }

    memcpy(selected, query->dims, (Size) query->dim_count * sizeof(*selected));
    qsort(
        selected,
        query->dim_count,
        sizeof(*selected),
        sae_compare_query_dim_weight);
    selected_count = query->dim_count;
    if (active_dims > 0u && active_dims < selected_count)
    {
        selected_count = active_dims;
    }
    result.trace.query_terms = query->dim_count;
    result.trace.selected_terms = selected_count;

    for (uint32 i = 0; i < selected_count; i++)
    {
        sae_collect_candidates_for_dim(
            payload,
            selected[i].global_dim_id,
            postings_per_dim,
            candidate_seen,
            candidate_docs,
            &candidate_count,
            &result.trace);
    }
    result.trace.candidate_docs = candidate_count;

    for (uint32 i = 0; i < candidate_count; i++)
    {
        uint32 doc_ord = candidate_docs[i];
        double score;

        if (!sae_doc_visible(visible_map, doc_ord))
        {
            continue;
        }
        score = sae_score_doc_vector(payload, query, doc_ord, &result.trace);
        if (score > 0.0)
        {
            scores[doc_ord] = score;
            scored_seen[doc_ord] = true;
            scored_count++;
        }
    }
    result.trace.scored_docs = scored_count;
    result.rows = sae_collect_ranked_rows(
        payload,
        scores,
        scored_seen,
        scored_count);
    result.row_count = scored_count < payload->top_k
        ? scored_count
        : payload->top_k;

    pfree(scored_seen);
    pfree(scores);
    pfree(candidate_docs);
    pfree(candidate_seen);
    pfree(selected);
    return result;
}

static double
sae_score_doc_vector_scan(
    const SaePayload *payload,
    const float4 *query_weights,
    uint32 doc_ord,
    SaeCandidateTrace *trace)
{
    uint32 start;
    uint32 end;
    double score = 0.0;

    if (doc_ord >= payload->doc_count)
    {
        sae_payload_error("evidence scoring doc_ord out of range");
    }
    start = payload->doc_vector_starts[doc_ord];
    end = payload->doc_vector_starts[doc_ord + 1u];
    for (uint32 i = start; i < end; i++)
    {
        const SaeDocVectorPair *pair = &payload->doc_vectors[i];
        float4 weight;

        trace->rerank_doc_terms++;
        if (pair->global_dim_id > payload->max_global_dim_id)
        {
            sae_payload_error("evidence doc-vector atom out of range");
        }
        weight = query_weights[pair->global_dim_id];
        if (weight != 0.0f)
        {
            score += (double) weight * (double) pair->impact;
            trace->rerank_score_terms++;
        }
    }
    return score;
}

static void
sae_collect_resident_evidence_candidates_for_dim(
    const SaeEvidenceResidentPayload *resident,
    uint32 dim,
    bool *candidate_seen,
    uint32 *candidate_docs,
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
    count = end - start;
    if (count > resident->impact_head_size)
    {
        count = resident->impact_head_size;
    }

    trace->generator_entry_visits++;
    for (uint32 i = 0; i < count; i++)
    {
        uint32 doc_ord = sae_resident_head_doc_ord(resident, start + i);

        trace->generator_decoded_postings++;
        trace->candidate_postings++;
        if (!candidate_seen[doc_ord])
        {
            candidate_seen[doc_ord] = true;
            candidate_docs[*candidate_count] = doc_ord;
            (*candidate_count)++;
        }
    }
}

static double
sae_score_resident_doc_vector_scan(
    const SaeEvidenceResidentPayload *resident,
    const float4 *query_weights,
    uint32 doc_ord,
    SaeCandidateTrace *trace)
{
    uint32 start;
    uint32 end;
    double score = 0.0;

    if (doc_ord >= resident->doc_count)
    {
        sae_payload_error("compact evidence scoring doc_ord out of range");
    }
    start = sae_resident_doc_start(resident, doc_ord);
    end = sae_resident_doc_start(resident, doc_ord + 1u);
    for (uint32 i = start; i < end; i++)
    {
        uint32 atom_id = sae_resident_doc_atom_id(resident, i);
        float4 weight;

        trace->rerank_doc_terms++;
        weight = query_weights[atom_id];
        if (weight != 0.0f)
        {
            score += (double) weight
                * (double) sae_resident_doc_impact(resident, i);
            trace->rerank_score_terms++;
        }
    }
    return score;
}

static SaeCandidateResult
sae_run_evidence_atom_query_resident(
    const SaeEvidenceResidentPayload *resident,
    const SaeQueryRow *query,
    const SaeTidMap *visible_map,
    uint32 top_k)
{
    bool *candidate_seen;
    uint32 *candidate_docs;
    double *scores;
    uint32 *scored_docs;
    float4 *query_weights;
    SaeCandidateResult result;
    uint32 candidate_count = 0;
    uint32 scored_count = 0;

    memset(&result, 0, sizeof(result));
    if (top_k == 0u ||
        resident->impact_head_size == 0u ||
        resident->doc_count == 0u ||
        resident->atom_count == 0u)
    {
        result.rows = palloc0(0);
        return result;
    }

    candidate_seen = palloc0((Size) resident->doc_count * sizeof(bool));
    candidate_docs = palloc0((Size) resident->doc_count * sizeof(uint32));
    scores = palloc0((Size) resident->doc_count * sizeof(double));
    scored_docs = palloc0((Size) resident->doc_count * sizeof(uint32));
    query_weights = palloc0((Size) resident->atom_count * sizeof(float4));

    result.trace.query_terms = query->dim_count;
    result.trace.selected_terms = query->dim_count;
    for (uint32 i = 0; i < query->dim_count; i++)
    {
        uint32 dim = query->dims[i].global_dim_id;

        if (dim >= resident->atom_count)
        {
            continue;
        }
        query_weights[dim] += query->dims[i].query_weight;
        sae_collect_resident_evidence_candidates_for_dim(
            resident,
            dim,
            candidate_seen,
            candidate_docs,
            &candidate_count,
            &result.trace);
    }
    result.trace.candidate_docs = candidate_count;

    for (uint32 i = 0; i < candidate_count; i++)
    {
        uint32 doc_ord = candidate_docs[i];
        double score;

        if (!sae_doc_visible(visible_map, doc_ord))
        {
            continue;
        }
        score = sae_score_resident_doc_vector_scan(
            resident,
            query_weights,
            doc_ord,
            &result.trace);
        if (score > 0.0)
        {
            scores[doc_ord] = score;
            scored_docs[scored_count] = doc_ord;
            scored_count++;
        }
    }
    result.trace.scored_docs = scored_count;
    result.rows = sae_collect_resident_ranked_rows_from_docs(
        resident,
        scores,
        scored_docs,
        scored_count);
    result.row_count = scored_count < top_k ? scored_count : top_k;

    pfree(query_weights);
    pfree(scored_docs);
    pfree(scores);
    pfree(candidate_docs);
    pfree(candidate_seen);
    return result;
}

static SaeCandidateResult
sae_run_evidence_atom_query_palloc(
    const SaePayload *payload,
    const SaeQueryRow *query,
    const SaeTidMap *visible_map)
{
    bool *candidate_seen;
    uint32 *candidate_docs;
    double *scores;
    bool *scored_seen;
    float4 *query_weights;
    SaeCandidateResult result;
    uint32 candidate_count = 0;
    uint32 scored_count = 0;

    memset(&result, 0, sizeof(result));
    if (payload->top_k == 0u ||
        payload->impact_head_size == 0u ||
        payload->doc_count == 0u ||
        payload->dimension_count == 0u)
    {
        result.rows = palloc0(0);
        return result;
    }
    if (payload->doc_vector_starts == NULL || payload->impact_head_starts == NULL)
    {
        sae_payload_error("evidence query requires doc vectors and impact heads");
    }

    candidate_seen = palloc0((Size) payload->doc_count * sizeof(bool));
    candidate_docs = palloc0((Size) payload->doc_count * sizeof(uint32));
    scores = palloc0((Size) payload->doc_count * sizeof(double));
    scored_seen = palloc0((Size) payload->doc_count * sizeof(bool));
    query_weights = palloc0(
        ((Size) payload->dimension_count) * sizeof(float4));

    result.trace.query_terms = query->dim_count;
    result.trace.selected_terms = query->dim_count;
    for (uint32 i = 0; i < query->dim_count; i++)
    {
        uint32 dim = query->dims[i].global_dim_id;

        if (dim >= payload->dimension_count)
        {
            continue;
        }
        query_weights[dim] += query->dims[i].query_weight;
        sae_collect_candidates_for_dim(
            payload,
            dim,
            payload->impact_head_size,
            candidate_seen,
            candidate_docs,
            &candidate_count,
            &result.trace);
    }
    result.trace.candidate_docs = candidate_count;

    for (uint32 i = 0; i < candidate_count; i++)
    {
        uint32 doc_ord = candidate_docs[i];
        double score;

        if (!sae_doc_visible(visible_map, doc_ord))
        {
            continue;
        }
        score = sae_score_doc_vector_scan(
            payload,
            query_weights,
            doc_ord,
            &result.trace);
        if (score > 0.0)
        {
            scores[doc_ord] = score;
            scored_seen[doc_ord] = true;
            scored_count++;
        }
    }
    result.trace.scored_docs = scored_count;
    result.rows = sae_collect_ranked_rows(
        payload,
        scores,
        scored_seen,
        scored_count);
    result.row_count = scored_count < payload->top_k
        ? scored_count
        : payload->top_k;

    pfree(query_weights);
    pfree(scored_seen);
    pfree(scores);
    pfree(candidate_docs);
    pfree(candidate_seen);
    return result;
}

static SaeCandidateResult
sae_run_evidence_atom_query(
    const SaePayload *payload,
    const SaeQueryRow *query,
    const SaeTidMap *visible_map)
{
    SaeEvidenceQueryWorkspace *workspace = NULL;
    SaeCandidateResult result;
    uint32 candidate_count = 0;
    uint32 scored_count = 0;

    memset(&result, 0, sizeof(result));
    if (payload->doc_count < SAE_EVIDENCE_WORKSPACE_MIN_DOCS)
    {
        return sae_run_evidence_atom_query_palloc(payload, query, visible_map);
    }
    if (payload->top_k == 0u ||
        payload->impact_head_size == 0u ||
        payload->doc_count == 0u ||
        payload->dimension_count == 0u)
    {
        result.rows = palloc0(0);
        return result;
    }
    if (payload->doc_vector_starts == NULL || payload->impact_head_starts == NULL)
    {
        sae_payload_error("evidence query requires doc vectors and impact heads");
    }
    workspace = sae_get_evidence_workspace(payload);

    result.trace.query_terms = query->dim_count;
    result.trace.selected_terms = query->dim_count;
    for (uint32 i = 0; i < query->dim_count; i++)
    {
        uint32 dim = query->dims[i].global_dim_id;

        if (dim >= payload->dimension_count)
        {
            continue;
        }
        sae_evidence_add_query_weight(
            workspace,
            dim,
            query->dims[i].query_weight);
        sae_collect_evidence_candidates_for_dim(
            payload,
            dim,
            workspace,
            &candidate_count,
            &result.trace);
    }
    result.trace.candidate_docs = candidate_count;

    for (uint32 i = 0; i < candidate_count; i++)
    {
        uint32 doc_ord = workspace->candidate_docs[i];
        double score;

        if (!sae_doc_visible(visible_map, doc_ord))
        {
            continue;
        }
        score = sae_score_doc_vector_scan(
            payload,
            workspace->query_weights,
            doc_ord,
            &result.trace);
        if (score > 0.0)
        {
            workspace->scores[doc_ord] = score;
            workspace->scored_docs[scored_count] = doc_ord;
            scored_count++;
        }
    }
    result.trace.scored_docs = scored_count;
    result.rows = sae_collect_ranked_rows_from_docs(
        payload,
        workspace->scores,
        workspace->scored_docs,
        scored_count);
    result.row_count = scored_count < payload->top_k
        ? scored_count
        : payload->top_k;

    sae_evidence_workspace_reset_query_weights(workspace);
    return result;
}

static void
sae_score_doc_bound_super_plan(
    const SaePayload *payload,
    uint32 super_block_id,
    const SaeSuperPlanRef *plan_refs,
    const uint32 *super_plan_heads,
    double *scores,
    bool *seen,
    uint32 *seen_count,
    SaeQueryTrace *trace)
{
    for (
        uint32 ref_index = super_plan_heads[super_block_id];
        ref_index != SAE_PLAN_REF_NONE;
        ref_index = plan_refs[ref_index].next)
    {
        const SaeSuperPlanRef *ref = &plan_refs[ref_index];
        const SaeSuperEntry *super =
            &payload->super_entries[ref->super_entry_index];
        uint32 block_id = super->first_block_id;

        trace->posting_slice_hits++;
        for (uint32 i = 0; i < super->entry_count; i++)
        {
            uint32 entry_index = super->entry_start + i;
            const SaePackedEntry *entry = &payload->packed_entries[entry_index];
            uint32 doc_ord;
            double score;

            if (i > 0)
            {
                block_id += (uint32) entry->block_delta;
            }
            if (block_id >= payload->block_count)
            {
                sae_payload_error("super entry block_id out of range");
            }
            if (entry->posting_count == 0u)
            {
                continue;
            }
            doc_ord = block_id;
            if (doc_ord >= payload->doc_count)
            {
                sae_payload_error("super entry doc_ord out of range");
            }
            trace->block_entry_visits++;
            score =
                ref->weight
                * (double) payload->packed_entry_max_impacts[entry_index];
            scores[doc_ord] += score;
            if (!seen[doc_ord] && scores[doc_ord] > 0.0)
            {
                seen[doc_ord] = true;
                (*seen_count)++;
            }
        }
    }
}

static SaeQueryResult
sae_run_doc_bound_super_query(
    const SaePayload *payload,
    const SaeQueryRow *query,
    const SaeTidMap *visible_map)
{
    SaeBlockBound *bounds = palloc0(
        (Size) payload->super_block_count * sizeof(*bounds));
    SaeScoreRow *top_rows = palloc0((Size) payload->top_k * sizeof(*top_rows));
    double *scores = palloc0((Size) payload->doc_count * sizeof(*scores));
    bool *seen = palloc0((Size) payload->doc_count * sizeof(*seen));
    uint32 plan_ref_capacity = sae_count_query_super_refs(payload, query);
    SaeSuperPlanRef *plan_refs = palloc0(
        (Size) plan_ref_capacity * sizeof(*plan_refs));
    uint32 *super_plan_heads = palloc0(
        (Size) payload->super_block_count * sizeof(*super_plan_heads));
    SaeQueryResult result;
    uint32 bound_count;
    uint32 plan_ref_count = 0;
    uint32 seen_count = 0;
    uint32 top_count = 0;

    memset(&result, 0, sizeof(result));
    sae_init_block_plan_heads(super_plan_heads, payload->super_block_count);
    if (payload->top_k == 0u)
    {
        pfree(super_plan_heads);
        pfree(plan_refs);
        pfree(seen);
        pfree(scores);
        pfree(bounds);
        result.rows = top_rows;
        return result;
    }

    result.trace.query_terms = query->dim_count;
    bound_count = sae_build_super_bounds(
        payload,
        query,
        bounds,
        plan_refs,
        super_plan_heads,
        &plan_ref_count,
        &result.trace);
    if (plan_ref_count != plan_ref_capacity)
    {
        sae_payload_error("super query plan ref count changed during build");
    }
    qsort(bounds, bound_count, sizeof(*bounds), sae_compare_block_bound);
    result.trace.positive_blocks = bound_count;

    for (uint32 i = 0; i < bound_count; i++)
    {
        double threshold = sae_current_threshold(
            payload,
            top_rows,
            top_count,
            payload->top_k);
        uint32 super_block_id = bounds[i].block_id;
        uint32 first_doc;
        uint32 last_doc;

        if (top_count >= payload->top_k && bounds[i].upper_bound < threshold)
        {
            break;
        }
        if (super_block_id >= payload->super_block_count)
        {
            sae_payload_error("bound super_block_id out of range");
        }
        first_doc = super_block_id * payload->super_block_size;
        last_doc = first_doc + payload->super_block_size;
        if (last_doc > payload->doc_count)
        {
            last_doc = payload->doc_count;
        }
        result.trace.opened_blocks++;
        sae_score_doc_bound_super_plan(
            payload,
            super_block_id,
            plan_refs,
            super_plan_heads,
            scores,
            seen,
            &seen_count,
            &result.trace);
        for (uint32 doc_ord = first_doc; doc_ord < last_doc; doc_ord++)
        {
            if (!seen[doc_ord])
            {
                continue;
            }
            result.trace.opened_docs++;
            if (sae_doc_visible(visible_map, doc_ord))
            {
                result.trace.scored_docs++;
            }
            sae_consider_topk_row(
                payload,
                visible_map,
                top_rows,
                &top_count,
                payload->top_k,
                doc_ord,
                scores[doc_ord]);
        }
    }

    sae_sort_payload = payload;
    qsort(top_rows, top_count, sizeof(*top_rows), sae_compare_score_row);
    result.rows = top_rows;
    result.row_count = top_count;
    pfree(super_plan_heads);
    pfree(plan_refs);
    pfree(seen);
    pfree(scores);
    pfree(bounds);
    (void) seen_count;
    return result;
}

static SaeQueryResult
sae_run_doc_bound_query(
    const SaePayload *payload,
    const SaeQueryRow *query,
    const SaeTidMap *visible_map)
{
    SaeBlockBound *bounds = palloc0(
        (Size) payload->block_count * sizeof(*bounds));
    SaeScoreRow *top_rows = palloc0((Size) payload->top_k * sizeof(*top_rows));
    SaeQueryResult result;
    uint32 bound_count;
    uint32 plan_ref_count = 0;
    uint32 top_count = 0;

    memset(&result, 0, sizeof(result));
    if (payload->top_k == 0u)
    {
        pfree(bounds);
        result.rows = top_rows;
        return result;
    }

    result.trace.query_terms = query->dim_count;
    bound_count = sae_build_block_bounds(
        payload,
        query,
        bounds,
        NULL,
        NULL,
        &plan_ref_count,
        &result.trace);
    qsort(bounds, bound_count, sizeof(*bounds), sae_compare_block_bound);
    result.trace.positive_blocks = bound_count;

    for (uint32 i = 0; i < bound_count; i++)
    {
        double threshold = sae_current_threshold(
            payload,
            top_rows,
            top_count,
            payload->top_k);
        const SaeBlockRow *block;
        uint32 doc_ord;

        /*
         * With one document per micro-block, the block upper bound is the
         * exact document score. We can rank directly from bounds and avoid
         * reopening postings for a second scoring pass.
         */
        if (top_count >= payload->top_k && bounds[i].upper_bound < threshold)
        {
            break;
        }
        if (bounds[i].block_id >= payload->block_count)
        {
            sae_payload_error("bound block_id out of range");
        }
        block = &payload->blocks[bounds[i].block_id];
        if (block->doc_count == 0u)
        {
            continue;
        }
        if (block->doc_count != 1u)
        {
            sae_payload_error("doc-bound fast path requires single-doc blocks");
        }
        doc_ord = block->first_doc_ord;
        if (doc_ord >= payload->doc_count)
        {
            sae_payload_error("doc-bound doc_ord out of range");
        }
        result.trace.opened_blocks++;
        result.trace.opened_docs++;
        if (sae_doc_visible(visible_map, doc_ord))
        {
            result.trace.scored_docs++;
        }
        sae_consider_topk_row(
            payload,
            visible_map,
            top_rows,
            &top_count,
            payload->top_k,
            doc_ord,
            bounds[i].upper_bound);
    }

    sae_sort_payload = payload;
    qsort(top_rows, top_count, sizeof(*top_rows), sae_compare_score_row);
    result.rows = top_rows;
    result.row_count = top_count;
    pfree(bounds);
    return result;
}

static SaeQueryResult
sae_run_query(
    const SaePayload *payload,
    const SaeQueryRow *query,
    const SaeTidMap *visible_map)
{
    SaeBlockBound *bounds;
    SaeScoreRow *top_rows;
    double *scores;
    bool *seen;
    uint32 plan_ref_capacity;
    SaeBlockPlanRef *plan_refs;
    uint32 *block_plan_heads;
    SaeQueryResult result;
    uint32 bound_count;
    uint32 plan_ref_count = 0;
    uint32 seen_count = 0;
    uint32 top_count = 0;

    if (
        payload->packed_generation
        && payload->micro_block_size == 1u
        && payload->super_entry_count > 0u)
    {
        return sae_run_doc_bound_super_query(payload, query, visible_map);
    }
    if (payload->packed_generation && payload->micro_block_size == 1u)
    {
        return sae_run_doc_bound_query(payload, query, visible_map);
    }

    bounds = palloc0((Size) payload->block_count * sizeof(*bounds));
    top_rows = palloc0((Size) payload->top_k * sizeof(*top_rows));
    scores = palloc0((Size) payload->doc_count * sizeof(*scores));
    seen = palloc0((Size) payload->doc_count * sizeof(*seen));
    plan_ref_capacity = sae_count_query_plan_refs(payload, query);
    plan_refs = palloc0((Size) plan_ref_capacity * sizeof(*plan_refs));
    block_plan_heads = palloc0(
        (Size) payload->block_count * sizeof(*block_plan_heads));

    memset(&result, 0, sizeof(result));
    sae_init_block_plan_heads(block_plan_heads, payload->block_count);
    if (payload->top_k == 0u)
    {
        pfree(block_plan_heads);
        pfree(plan_refs);
        pfree(seen);
        pfree(scores);
        pfree(bounds);
        result.rows = top_rows;
        return result;
    }
    result.trace.query_terms = query->dim_count;
    bound_count = sae_build_block_bounds(
        payload,
        query,
        bounds,
        plan_refs,
        block_plan_heads,
        &plan_ref_count,
        &result.trace);
    if (plan_ref_count != plan_ref_capacity)
    {
        sae_payload_error("query plan ref count changed during build");
    }
    qsort(bounds, bound_count, sizeof(*bounds), sae_compare_block_bound);
    result.trace.positive_blocks = bound_count;

    for (uint32 i = 0; i < bound_count; i++)
    {
        double threshold = sae_current_threshold(
            payload,
            top_rows,
            top_count,
            payload->top_k);

        if (top_count >= payload->top_k && bounds[i].upper_bound < threshold)
        {
            break;
        }
        result.trace.opened_blocks++;
        if (bounds[i].block_id >= payload->block_count)
        {
            sae_payload_error("bound block_id out of range");
        }
        result.trace.opened_docs += payload->blocks[bounds[i].block_id].doc_count;
        sae_score_block_plan(
            payload,
            bounds[i].block_id,
            plan_refs,
            block_plan_heads,
            scores,
            seen,
            &seen_count,
            &result.trace);
        sae_update_topk_from_block(
            payload,
            visible_map,
            bounds[i].block_id,
            scores,
            seen,
            top_rows,
            &top_count,
            payload->top_k);
    }
    result.trace.scored_docs = seen_count;
    sae_sort_payload = payload;
    qsort(top_rows, top_count, sizeof(*top_rows), sae_compare_score_row);
    result.rows = top_rows;
    result.row_count = top_count;
    pfree(block_plan_heads);
    pfree(plan_refs);
    pfree(seen);
    pfree(scores);
    pfree(bounds);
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
    query.query_id = "";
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

static ArrayType *
sae_int4_array_from_doc_pairs(
    const SaeDocVectorPair *pairs,
    uint32 start,
    uint32 end)
{
    Datum *values;
    uint32 len;
    ArrayType *array;

    len = end - start;
    if (len == 0)
    {
        return construct_empty_array(INT4OID);
    }
    if (len > (uint32) PG_INT32_MAX)
    {
        ereport(ERROR, (errmsg("doc vector is too large for SQL array")));
    }

    values = palloc(sizeof(*values) * (Size) len);
    for (uint32 i = 0; i < len; i++)
    {
        uint32 atom_id = pairs[start + i].global_dim_id;

        if (atom_id > (uint32) PG_INT32_MAX)
        {
            ereport(ERROR, (errmsg("atom id is too large for int4[]")));
        }
        values[i] = Int32GetDatum((int32) atom_id);
    }
    array = construct_array(
        values,
        (int) len,
        INT4OID,
        4,
        true,
        TYPALIGN_INT);
    pfree(values);
    return array;
}

static ArrayType *
sae_float4_array_from_doc_pairs(
    const SaeDocVectorPair *pairs,
    uint32 start,
    uint32 end)
{
    Datum *values;
    uint32 len;
    ArrayType *array;

    len = end - start;
    if (len == 0)
    {
        return construct_empty_array(FLOAT4OID);
    }
    if (len > (uint32) PG_INT32_MAX)
    {
        ereport(ERROR, (errmsg("doc vector is too large for SQL array")));
    }

    values = palloc(sizeof(*values) * (Size) len);
    for (uint32 i = 0; i < len; i++)
    {
        values[i] = Float4GetDatum(pairs[start + i].impact);
    }
    array = construct_array(
        values,
        (int) len,
        FLOAT4OID,
        4,
        true,
        TYPALIGN_INT);
    pfree(values);
    return array;
}

static void
sae_deconstruct_tid_map(ArrayType *tid_array, SaeTidMap *map)
{
    int16 typlen;
    bool typbyval;
    char typalign;

    memset(map, 0, sizeof(*map));
    if (tid_array == NULL)
    {
        return;
    }
    get_typlenbyvalalign(TIDOID, &typlen, &typbyval, &typalign);
    deconstruct_array(
        tid_array,
        TIDOID,
        typlen,
        typbyval,
        typalign,
        &map->datums,
        &map->nulls,
        &map->count);
}

static char *
sae_quote_identifier(const char *identifier)
{
    StringInfoData buffer;

    initStringInfo(&buffer);
    appendStringInfoChar(&buffer, '"');
    for (const char *ptr = identifier; *ptr != '\0'; ptr++)
    {
        if (*ptr == '"')
        {
            appendStringInfoChar(&buffer, '"');
        }
        appendStringInfoChar(&buffer, *ptr);
    }
    appendStringInfoChar(&buffer, '"');
    return buffer.data;
}

static char *
sae_relation_name(Oid relation_oid)
{
    char *namespace_name;
    char *relation_name;
    char *quoted_namespace;
    char *quoted_relation;

    namespace_name = get_namespace_name(get_rel_namespace(relation_oid));
    relation_name = get_rel_name(relation_oid);
    if (namespace_name == NULL || relation_name == NULL)
    {
        ereport(ERROR, (errmsg("could not resolve SAE generation relation")));
    }
    quoted_namespace = sae_quote_identifier(namespace_name);
    quoted_relation = sae_quote_identifier(relation_name);
    return psprintf("%s.%s", quoted_namespace, quoted_relation);
}

static void
a150_require_superuser(void)
{
    if (!superuser())
    {
        ereport(
            ERROR,
            (
                errcode(ERRCODE_INSUFFICIENT_PRIVILEGE),
                errmsg("A150 model checkout access requires superuser"),
                errhint(
                    "The model path is a server-local filesystem path. "
                    "Register models as a superuser, then expose SQL search "
                    "interfaces to ordinary users.")
            )
        );
    }
}

static void
a150_validate_model_path(const char *model_path)
{
    if (model_path == NULL || model_path[0] == '\0')
    {
        ereport(ERROR, (errmsg("A150 model path must not be empty")));
    }
    if (model_path[0] != '/')
    {
        ereport(ERROR, (errmsg("A150 model path must be absolute")));
    }
    if (strchr(model_path, '\n') != NULL ||
        strchr(model_path, '\r') != NULL)
    {
        ereport(ERROR, (errmsg("A150 model path must not contain newlines")));
    }
}

static char *
a150_manifest_path(const char *model_path)
{
    int written;
    char path[MAXPGPATH];

    a150_validate_model_path(model_path);
    written = snprintf(path, sizeof(path), "%s/manifest.json", model_path);
    if (written <= 0 || (size_t) written >= sizeof(path))
    {
        ereport(ERROR, (errmsg("A150 manifest path is too long")));
    }
    return pstrdup(path);
}

static char *a150_artifact_path(
    const char *model_path,
    const char *artifact_key,
    const char *relpath);

static char *
a150_read_manifest_text(const char *model_path, Size *len_out)
{
    char *path = a150_manifest_path(model_path);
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
                errmsg("could not stat A150 manifest \"%s\": %m", path)
            )
        );
    }
    if (!S_ISREG(st.st_mode))
    {
        ereport(ERROR, (errmsg("A150 manifest must be a regular file")));
    }
    if (st.st_size <= 0 || st.st_size > A150_MAX_ARTIFACT_TEXT_BYTES)
    {
        ereport(
            ERROR,
            (errmsg("A150 manifest size must be between 1 byte and 16 MiB"))
        );
    }

    fd = open(path, O_RDONLY);
    if (fd < 0)
    {
        ereport(
            ERROR,
            (
                errcode_for_file_access(),
                errmsg("could not open A150 manifest \"%s\": %m", path)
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
                    errmsg("could not read A150 manifest \"%s\": %m", path)
                )
            );
        }
        if (nread == 0)
        {
            close(fd);
            ereport(ERROR, (errmsg("short read from A150 manifest")));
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

static char *
a150_read_artifact_text(
    const char *model_path,
    const char *artifact_key,
    const char *relpath,
    Size *len_out)
{
    char *path = a150_artifact_path(model_path, artifact_key, relpath);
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
                errmsg("could not stat A170 model artifact \"%s\": %m", path)
            )
        );
    }
    if (!S_ISREG(st.st_mode))
    {
        ereport(
            ERROR,
            (
                errmsg("invalid A170 model artifact"),
                errdetail("artifact \"%s\" must be a regular file.",
                          artifact_key)
            )
        );
    }
    if (st.st_size <= 0 || st.st_size > A150_MAX_MANIFEST_BYTES)
    {
        ereport(
            ERROR,
            (
                errmsg("invalid A170 model artifact"),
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
                errmsg("could not open A170 model artifact \"%s\": %m", path)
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
                    errmsg("could not read A170 model artifact \"%s\": %m",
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
                    errmsg("short read from A170 model artifact \"%s\"", path)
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

static Datum
a150_manifest_jsonb_from_text(const char *manifest_text)
{
    return DirectFunctionCall1(jsonb_in, CStringGetDatum(manifest_text));
}

static char *
a150_manifest_fingerprint(const char *manifest_text, Size manifest_len)
{
    uint64 hash = UINT64CONST(1469598103934665603);

    for (Size i = 0; i < manifest_len; i++)
    {
        hash ^= (unsigned char) manifest_text[i];
        hash *= UINT64CONST(1099511628211);
    }
    return psprintf(
        "fnv1a64:%016llx:%zu",
        (unsigned long long) hash,
        (size_t) manifest_len);
}

static bool
a150_is_hex_sha256(const char *value)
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
a150_validate_artifact_relpath(const char *artifact_key, const char *relpath)
{
    const char *segment = relpath;

    if (relpath == NULL || relpath[0] == '\0')
    {
        ereport(
            ERROR,
            (
                errmsg("invalid A170 model artifact"),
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
                errmsg("invalid A170 model artifact"),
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
                errmsg("invalid A170 model artifact"),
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
                    errmsg("invalid A170 model artifact"),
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
a150_artifact_path(
    const char *model_path,
    const char *artifact_key,
    const char *relpath)
{
    int written;
    char path[MAXPGPATH];

    a150_validate_artifact_relpath(artifact_key, relpath);
    written = snprintf(path, sizeof(path), "%s/%s", model_path, relpath);
    if (written <= 0 || (size_t) written >= sizeof(path))
    {
        ereport(
            ERROR,
            (
                errmsg("invalid A170 model artifact"),
                errdetail("artifact \"%s\" path is too long.", artifact_key)
            )
        );
    }
    return pstrdup(path);
}

static char *
a150_sha256_file(const char *path)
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
                errmsg("could not open A170 model artifact \"%s\": %m", path)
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
                    errmsg("could not read A170 model artifact \"%s\": %m",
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

static void
a150_validate_artifact_file(
    const char *model_path,
    const char *artifact_key,
    const char *relpath,
    const char *expected_sha256)
{
    char *path;
    struct stat st;
    char *actual_sha256;

    if (!a150_is_hex_sha256(expected_sha256))
    {
        ereport(
            ERROR,
            (
                errmsg("invalid A170 model artifact"),
                errdetail("artifact \"%s\" sha256 must be 64 hex chars.",
                          artifact_key)
            )
        );
    }

    path = a150_artifact_path(model_path, artifact_key, relpath);
    if (stat(path, &st) != 0)
    {
        ereport(
            ERROR,
            (
                errcode_for_file_access(),
                errmsg("could not stat A170 model artifact \"%s\": %m", path)
            )
        );
    }
    if (!S_ISREG(st.st_mode))
    {
        ereport(
            ERROR,
            (
                errmsg("invalid A170 model artifact"),
                errdetail("artifact \"%s\" must be a regular file.",
                          artifact_key)
            )
        );
    }

    actual_sha256 = a150_sha256_file(path);
    if (pg_strcasecmp(actual_sha256, expected_sha256) != 0)
    {
        ereport(
            ERROR,
            (
                errmsg("invalid A170 model artifact"),
                errdetail(
                    "artifact \"%s\" sha256 mismatch: expected %s got %s.",
                    artifact_key,
                    expected_sha256,
                    actual_sha256)
            )
        );
    }
}

static void
a150_validate_manifest_artifacts(Datum manifest, const char *model_path)
{
    Oid argtypes[1] = {JSONBOID};
    Datum values[1] = {manifest};
    char nulls[1] = {' '};
    int spi_result;
    const char *query =
        "SELECT key, value->>'path', value->>'sha256' "
        "FROM jsonb_each(COALESCE($1->'artifacts', '{}'::jsonb)) "
        "ORDER BY key";

    if (model_path == NULL)
    {
        return;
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
        ereport(ERROR, (errmsg("could not validate A170 model artifacts")));
    }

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
            ereport(ERROR, (errmsg("A170 artifact key must not be null")));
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
                    errmsg("invalid A170 model artifact"),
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
                    errmsg("invalid A170 model artifact"),
                    errdetail("artifact \"%s\" sha256 is required.",
                              artifact_key)
                )
            );
        }
        expected_sha256 = TextDatumGetCString(sha_datum);
        a150_validate_artifact_file(
            model_path,
            artifact_key,
            relpath,
            expected_sha256);
    }
    SPI_finish();
}

static char *
a150_manifest_artifact_relpath(Datum manifest, const char *artifact_key)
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
        ereport(ERROR, (errmsg("could not inspect A170 model artifact")));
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
                errmsg("invalid A170 model artifact"),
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

#ifdef II42_ENABLE_ONNXRUNTIME
typedef struct Ii42OnnxTokenizedInput
{
    int64 *input_ids;
    int64 shape[2];
    int32 max_length;
    int32 token_count;
    int32 pad_token_id;
    int32 hash_modulo;
    char *tokenizer_type;
    char *normalization;
} Ii42OnnxTokenizedInput;

static char *
a150_manifest_text_path(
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
        ereport(ERROR, (errmsg("could not inspect A170 model manifest")));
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
                errmsg("invalid A170 model manifest"),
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
                errmsg("invalid A170 model manifest"),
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

static char *
a150_jsonb_text_key(Datum jsonb_value, const char *key, const char *fallback)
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
        ereport(ERROR, (errmsg("could not inspect A170 JSON artifact")));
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

static char *
a150_jsonb_text_path(
    Datum jsonb_value,
    const char *path0,
    const char *path1,
    const char *fallback)
{
    return a150_manifest_text_path(jsonb_value, path0, path1, fallback);
}

static int32
a150_parse_int32_setting(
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
                errmsg("invalid A170 runtime setting"),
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

static int32
a150_jsonb_int_key(
    Datum jsonb_value,
    const char *key,
    int32 fallback,
    int32 min_value,
    int32 max_value)
{
    char *value = a150_jsonb_text_key(jsonb_value, key, NULL);

    return a150_parse_int32_setting(
        value,
        key,
        fallback,
        min_value,
        max_value);
}

static int32
a150_jsonb_int_path(
    Datum jsonb_value,
    const char *path0,
    const char *path1,
    int32 fallback,
    int32 min_value,
    int32 max_value)
{
    char *value = a150_jsonb_text_path(jsonb_value, path0, path1, NULL);
    char setting[128];

    snprintf(setting, sizeof(setting), "%s.%s", path0, path1);
    return a150_parse_int32_setting(
        value,
        setting,
        fallback,
        min_value,
        max_value);
}

static Datum
a150_model_artifact_jsonb(
    Datum manifest,
    const char *model_path,
    const char *artifact_key)
{
    char *relpath = a150_manifest_artifact_relpath(manifest, artifact_key);
    char *artifact_text = a150_read_artifact_text(
        model_path,
        artifact_key,
        relpath,
        NULL);

    return a150_manifest_jsonb_from_text(artifact_text);
}

static uint64
ii42_hash_token_bytes(const char *token, Size len)
{
    uint64 hash = UINT64CONST(1469598103934665603);

    for (Size i = 0; i < len; i++)
    {
        hash ^= (unsigned char) token[i];
        hash *= UINT64CONST(1099511628211);
    }
    return hash;
}

static bool
ii42_tokenizer_lowercase(const char *normalization)
{
    return normalization != NULL
        && strstr(normalization, "lowercase") != NULL;
}

static Ii42OnnxTokenizedInput
ii42_tokenize_query_text(Datum manifest, const char *model_path, char *query)
{
    Datum tokenizer_json;
    Ii42OnnxTokenizedInput result;
    char *normalized;
    char *cursor;
    int32 emitted = 0;

    tokenizer_json = a150_model_artifact_jsonb(
        manifest,
        model_path,
        "tokenizer");
    result.tokenizer_type = a150_jsonb_text_key(
        tokenizer_json,
        "type",
        "ii42_token_hash_v1");
    result.normalization = a150_jsonb_text_key(
        tokenizer_json,
        "normalization",
        "utf8-lowercase-whitespace");
    result.max_length = a150_jsonb_int_key(
        tokenizer_json,
        "max_length",
        1,
        1,
        4096);
    result.pad_token_id = a150_jsonb_int_key(
        tokenizer_json,
        "pad_token_id",
        0,
        0,
        PG_INT32_MAX);
    result.hash_modulo = a150_jsonb_int_key(
        tokenizer_json,
        "hash_modulo",
        65536,
        2,
        PG_INT32_MAX);

    if (strcmp(result.tokenizer_type, "ii42_token_hash_v1") != 0
        && strcmp(result.tokenizer_type, "ii42_fixture_tokenizer") != 0)
    {
        ereport(
            ERROR,
            (
                errmsg("unsupported A170 tokenizer"),
                errdetail(
                    "tokenizer type \"%s\" is not supported by this build.",
                    result.tokenizer_type)
            )
        );
    }

    result.input_ids = palloc0(sizeof(int64) * result.max_length);
    for (int32 i = 0; i < result.max_length; i++)
    {
        result.input_ids[i] = (int64) result.pad_token_id;
    }
    result.shape[0] = 1;
    result.shape[1] = result.max_length;

    normalized = pstrdup(query);
    if (ii42_tokenizer_lowercase(result.normalization))
    {
        for (char *ptr = normalized; *ptr != '\0'; ptr++)
        {
            *ptr = (char) tolower((unsigned char) *ptr);
        }
    }

    cursor = normalized;
    while (*cursor != '\0' && emitted < result.max_length)
    {
        char *start;
        Size len;
        uint64 hash;

        while (*cursor != '\0' && isspace((unsigned char) *cursor))
        {
            cursor++;
        }
        if (*cursor == '\0')
        {
            break;
        }

        start = cursor;
        while (*cursor != '\0' && !isspace((unsigned char) *cursor))
        {
            cursor++;
        }
        len = (Size) (cursor - start);
        hash = ii42_hash_token_bytes(start, len);
        result.input_ids[emitted] =
            1 + (int64) (hash % (uint64) (result.hash_modulo - 1));
        emitted++;
    }

    if (emitted == 0)
    {
        ereport(ERROR, (errmsg("query text produced no tokenizer input")));
    }
    result.token_count = emitted;
    return result;
}
#endif

static void
a150_validate_manifest(Datum manifest, text *model_id, const char *model_path)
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
        "AND jsonb_typeof($1->'schema_version') = 'number' "
        "AND NULLIF($1->>'model_id', '') IS NOT NULL "
        "AND ($2 IS NULL OR $1->>'model_id' = $2) "
        "AND NULLIF($1->>'api_version', '') IS NOT NULL "
        "AND NULLIF($1->>'encoder_type', '') IS NOT NULL "
        "AND NULLIF($1->>'runtime', '') IS NOT NULL "
        "AND jsonb_typeof($1->'latent_dims') = 'number' "
        "AND jsonb_typeof($1->'index_compatibility') = 'object' "
        "AND (NOT ($1 ? 'artifacts') "
        "OR (jsonb_typeof($1->'artifacts') = 'object' "
        "AND NOT EXISTS ("
        "SELECT 1 FROM jsonb_each($1->'artifacts') AS artifact(key, value) "
        "WHERE jsonb_typeof(value) <> 'object' "
        "OR NULLIF(value->>'path', '') IS NULL "
        "OR NULLIF(value->>'sha256', '') IS NULL))) "
        "AND ($1->>'api_version' <> 'A170' "
        "OR (NULLIF($1->>'runtime_abi', '') IS NOT NULL "
        "AND NULLIF($1->>'model_format', '') IS NOT NULL "
        "AND $1->>'runtime' = 'onnxruntime' "
        "AND $1->>'runtime_abi' = 'ii42_onnx_text_atoms_v1' "
        "AND $1->>'model_format' = 'onnx' "
        "AND jsonb_typeof($1->'runtime_io') = 'object' "
        "AND NULLIF($1#>>'{runtime_io,input_ids}', '') IS NOT NULL "
        "AND NULLIF($1#>>'{runtime_io,atom_ids}', '') IS NOT NULL "
        "AND NULLIF($1#>>'{runtime_io,atom_weights}', '') IS NOT NULL "
        "AND jsonb_typeof($1->'runtime_output') = 'object' "
        "AND $1#>>'{runtime_output,atom_id_dtype}' = 'int64' "
        "AND $1#>>'{runtime_output,atom_weight_dtype}' = 'float32' "
        "AND NULLIF($1#>>'{runtime_output,max_atoms}', '') IS NOT NULL "
        "AND jsonb_typeof($1->'artifacts') = 'object' "
        "AND jsonb_typeof($1#>'{artifacts,encoder}') = 'object' "
        "AND jsonb_typeof($1#>'{artifacts,tokenizer}') = 'object' "
        "AND jsonb_typeof($1#>'{artifacts,scoring_profile}') = 'object')) "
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
        ereport(ERROR, (errmsg("could not validate A150 model manifest")));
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
                errmsg("invalid A150 model manifest"),
                errdetail(
                    "manifest.json must contain schema_version, model_id, "
                    "api_version, encoder_type, runtime, latent_dims, and "
                    "index_compatibility.atom_space/scoring. A170 manifests "
                    "must use runtime=onnxruntime, "
                    "runtime_abi=ii42_onnx_text_atoms_v1, "
                    "model_format=onnx, provide runtime_io.input_ids/"
                    "atom_ids/atom_weights, runtime_output int64/float32 "
                    "decoder metadata, and provide encoder, tokenizer, "
                    "and scoring_profile artifacts. Registered model_id "
                    "must match manifest model_id.")
            )
        );
    }
    a150_validate_manifest_artifacts(manifest, model_path);
}

static const char *
sae_generation_payload_kind_name(SaeGenerationPayloadKind payload_kind)
{
    if (payload_kind == SAE_GENERATION_PAYLOAD_EVIDENCE_ATOM)
    {
        return "evidence_atom";
    }
    return "block_max";
}

static SaeGenerationPayloadKind
sae_generation_payload_kind_from_text(text *payload_kind_text)
{
    char *payload_kind = text_to_cstring(payload_kind_text);

    if (strcmp(payload_kind, "evidence_atom") == 0)
    {
        return SAE_GENERATION_PAYLOAD_EVIDENCE_ATOM;
    }
    if (strcmp(payload_kind, "block_max") == 0)
    {
        return SAE_GENERATION_PAYLOAD_BLOCK_MAX;
    }
    ereport(
        ERROR,
        (errmsg(
            "unsupported SAE generation payload kind \"%s\"",
            payload_kind))
    );
    pg_unreachable();
}

static void
sae_generation_cache_init(void)
{
    if (sae_generation_cache_context != NULL)
    {
        return;
    }
    sae_generation_cache_context = AllocSetContextCreate(
        TopMemoryContext,
        "ii42 SAE generation cache",
        ALLOCSET_DEFAULT_SIZES);
}

static bool
sae_generation_cache_key_matches(
    const SaeGenerationCacheEntry *entry,
    Oid relation_oid,
    const char *generation_id,
    SaeGenerationPayloadKind payload_kind,
    bool all_payload_kinds)
{
    return entry->relation_oid == relation_oid
        && strcmp(entry->generation_id, generation_id) == 0
        && (all_payload_kinds || entry->payload_kind == payload_kind);
}

static void
sae_generation_cache_invalidate_cstring(
    Oid relation_oid,
    const char *generation_id,
    SaeGenerationPayloadKind payload_kind,
    bool all_payload_kinds)
{
    SaeGenerationCacheEntry **link = &sae_generation_cache_entries;

    while (*link != NULL)
    {
        SaeGenerationCacheEntry *entry = *link;

        if (
            sae_generation_cache_key_matches(
                entry,
                relation_oid,
                generation_id,
                payload_kind,
                all_payload_kinds))
        {
            *link = entry->next;
            MemoryContextDelete(entry->mcxt);
            continue;
        }
        link = &entry->next;
    }
}

static void
sae_generation_cache_invalidate(
    Oid relation_oid,
    text *generation_id,
    bool all_payload_kinds)
{
    char *generation_id_cstr = text_to_cstring(generation_id);

    sae_generation_cache_invalidate_cstring(
        relation_oid,
        generation_id_cstr,
        SAE_GENERATION_PAYLOAD_BLOCK_MAX,
        all_payload_kinds);
}

static void
sae_generation_cache_clear_all(void)
{
    if (sae_generation_cache_context != NULL)
    {
        MemoryContextDelete(sae_generation_cache_context);
    }
    sae_generation_cache_context = NULL;
    sae_generation_cache_entries = NULL;
}

static char *
sae_fetch_generation_revision_internal(
    Oid relation_oid,
    text *generation_id,
    bool missing_ok)
{
    char *relation_name = sae_relation_name(relation_oid);
    char *query = psprintf(
        "SELECT xmin::text FROM %s WHERE generation_id = $1",
        relation_name);
    Oid argtypes[1] = {TEXTOID};
    Datum values[1] = {PointerGetDatum(generation_id)};
    char nulls[1] = {' '};
    int spi_result;
    bool isnull = false;
    Datum revision_datum;
    char *revision;
    MemoryContext caller_context = CurrentMemoryContext;
    MemoryContext oldcontext;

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
        2);
    if (spi_result < 0)
    {
        SPI_finish();
        ereport(ERROR, (errmsg("could not read SAE generation revision")));
    }
    if (SPI_processed != 1)
    {
        uint64 processed = SPI_processed;

        SPI_finish();
        if (missing_ok && processed == 0)
        {
            return NULL;
        }
        ereport(
            ERROR,
            (errmsg(
                "expected exactly one SAE generation row, found %llu",
                (unsigned long long) processed))
        );
    }
    revision_datum = SPI_getbinval(
        SPI_tuptable->vals[0],
        SPI_tuptable->tupdesc,
        1,
        &isnull);
    if (isnull)
    {
        SPI_finish();
        ereport(ERROR, (errmsg("SAE generation revision must not be null")));
    }
    oldcontext = MemoryContextSwitchTo(caller_context);
    revision = TextDatumGetCString(revision_datum);
    MemoryContextSwitchTo(oldcontext);
    SPI_finish();
    return revision;
}

static char *
sae_fetch_generation_revision(Oid relation_oid, text *generation_id)
{
    return sae_fetch_generation_revision_internal(
        relation_oid,
        generation_id,
        false);
}

static bytea *
sae_fetch_generation_by_id_with_revision(
    Oid relation_oid,
    text *generation_id,
    char **revision_out)
{
    char *relation_name = sae_relation_name(relation_oid);
    char *query = psprintf(
        "SELECT generation, xmin::text FROM %s WHERE generation_id = $1",
        relation_name);
    Oid argtypes[1] = {TEXTOID};
    Datum values[1] = {PointerGetDatum(generation_id)};
    char nulls[1] = {' '};
    int spi_result;
    bool isnull = false;
    Datum generation_datum;
    Datum revision_datum;
    bytea *generation;
    char *revision;
    MemoryContext caller_context = CurrentMemoryContext;
    MemoryContext oldcontext;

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
        2);
    if (spi_result < 0)
    {
        SPI_finish();
        ereport(ERROR, (errmsg("could not read SAE generation table")));
    }
    if (SPI_processed != 1)
    {
        uint64 processed = SPI_processed;

        SPI_finish();
        ereport(
            ERROR,
            (errmsg(
                "expected exactly one SAE generation row, found %llu",
                (unsigned long long) processed))
        );
    }
    generation_datum = SPI_getbinval(
        SPI_tuptable->vals[0],
        SPI_tuptable->tupdesc,
        1,
        &isnull);
    if (isnull)
    {
        SPI_finish();
        ereport(ERROR, (errmsg("SAE generation payload must not be null")));
    }
    oldcontext = MemoryContextSwitchTo(caller_context);
    generation = DatumGetByteaPCopy(generation_datum);
    MemoryContextSwitchTo(oldcontext);

    revision_datum = SPI_getbinval(
        SPI_tuptable->vals[0],
        SPI_tuptable->tupdesc,
        2,
        &isnull);
    if (isnull)
    {
        SPI_finish();
        ereport(ERROR, (errmsg("SAE generation revision must not be null")));
    }
    oldcontext = MemoryContextSwitchTo(caller_context);
    revision = TextDatumGetCString(revision_datum);
    MemoryContextSwitchTo(oldcontext);
    SPI_finish();
    *revision_out = revision;
    return generation;
}

static SaeGenerationCacheEntry *
sae_generation_cache_find(
    Oid relation_oid,
    const char *generation_id,
    SaeGenerationPayloadKind payload_kind)
{
    for (
        SaeGenerationCacheEntry *entry = sae_generation_cache_entries;
        entry != NULL;
        entry = entry->next)
    {
        if (
            sae_generation_cache_key_matches(
                entry,
                relation_oid,
                generation_id,
                payload_kind,
                false))
        {
            return entry;
        }
    }
    return NULL;
}

static SaePayload *
sae_generation_cache_get_payload(
    Oid relation_oid,
    text *generation_id,
    SaeGenerationPayloadKind payload_kind,
    uint64 *memory_bytes_out)
{
    char *generation_id_cstr = text_to_cstring(generation_id);
    SaeGenerationCacheEntry *entry;
    char *revision = NULL;
    bytea *raw_generation;
    MemoryContext entry_context;
    MemoryContext oldcontext;
    uint64 stale_reloads = 0;
    Ii42SharedResidentView shared_view;
    bool attached_shared_resident = false;
    uint64 shared_serialized_bytes = 0;

    memset(&shared_view, 0, sizeof(shared_view));
    shared_view.slot = -1;

    entry = sae_generation_cache_find(
        relation_oid,
        generation_id_cstr,
        payload_kind);
    if (entry != NULL)
    {
        revision = sae_fetch_generation_revision(relation_oid, generation_id);
        entry->revision_checks++;
        if (strcmp(entry->revision, revision) == 0)
        {
            entry->hits++;
            *memory_bytes_out = entry->memory_bytes;
            return entry->payload;
        }
        stale_reloads = entry->stale_reloads + 1;
        sae_generation_cache_invalidate_cstring(
            relation_oid,
            generation_id_cstr,
            payload_kind,
            false);
    }

    if (revision == NULL)
    {
        revision = sae_fetch_generation_revision(relation_oid, generation_id);
    }
    if (ii42_shared_resident_attach_generation(
            relation_oid,
            generation_id_cstr,
            revision,
            (uint8) payload_kind,
            &shared_view))
    {
        attached_shared_resident = true;
        raw_generation = NULL;
    }
    else
    {
        if (revision != NULL)
        {
            pfree(revision);
            revision = NULL;
        }
        raw_generation = sae_fetch_generation_by_id_with_revision(
            relation_oid,
            generation_id,
            &revision);
    }
    sae_generation_cache_init();
    entry_context = AllocSetContextCreate(
        sae_generation_cache_context,
        "ii42 SAE parsed generation",
        ALLOCSET_DEFAULT_SIZES);
    oldcontext = MemoryContextSwitchTo(entry_context);
    entry = palloc0(sizeof(*entry));
    entry->relation_oid = relation_oid;
    entry->payload_kind = payload_kind;
    entry->generation_id = pstrdup(generation_id_cstr);
    entry->revision = pstrdup(revision);
    entry->mcxt = entry_context;
    entry->loads = 1;
    entry->stale_reloads = stale_reloads;
    entry->shared_resident = attached_shared_resident;
    if (attached_shared_resident)
    {
        shared_serialized_bytes = (uint64) shared_view.len;
        PG_TRY();
        {
            if (payload_kind == SAE_GENERATION_PAYLOAD_EVIDENCE_ATOM)
            {
                entry->payload = sae_load_evidence_generation_data(
                    (const uint8 *) shared_view.data,
                    shared_view.len);
            }
            else
            {
                entry->payload = sae_load_generation_data(
                    (const uint8 *) shared_view.data,
                    shared_view.len);
            }
        }
        PG_CATCH();
        {
            ii42_shared_resident_release(&shared_view);
            PG_RE_THROW();
        }
        PG_END_TRY();
        ii42_shared_resident_release(&shared_view);
    }
    else if (payload_kind == SAE_GENERATION_PAYLOAD_EVIDENCE_ATOM)
    {
        entry->payload = sae_load_evidence_generation(raw_generation);
        if (sae_is_compact_evidence_generation(raw_generation))
        {
            entry->shared_resident = ii42_shared_resident_publish_generation(
                relation_oid,
                generation_id_cstr,
                revision,
                (uint8) payload_kind,
                VARDATA_ANY(raw_generation),
                VARSIZE_ANY_EXHDR(raw_generation));
        }
    }
    else
    {
        entry->payload = sae_load_generation(raw_generation);
        entry->shared_resident = ii42_shared_resident_publish_generation(
            relation_oid,
            generation_id_cstr,
            revision,
            (uint8) payload_kind,
            VARDATA_ANY(raw_generation),
            VARSIZE_ANY_EXHDR(raw_generation));
    }
    entry->memory_bytes = sae_payload_memory_bytes(entry->payload);
    entry->serialized_bytes = attached_shared_resident
        ? shared_serialized_bytes
        : (uint64) VARSIZE_ANY_EXHDR(raw_generation);
    entry->metadata_bytes = sae_payload_metadata_bytes(entry->payload);
    entry->query_resident_bytes = entry->memory_bytes > entry->metadata_bytes
        ? entry->memory_bytes - entry->metadata_bytes
        : 0;
    entry->next = sae_generation_cache_entries;
    sae_generation_cache_entries = entry;
    MemoryContextSwitchTo(oldcontext);

    *memory_bytes_out = entry->memory_bytes;
    return entry->payload;
}

PG_FUNCTION_INFO_V1(ii42_sae_generation_cache_clear);
Datum
ii42_sae_generation_cache_clear(PG_FUNCTION_ARGS)
{
    sae_generation_cache_clear_all();
    PG_RETURN_VOID();
}

PG_FUNCTION_INFO_V1(ii42_sae_generation_cache_state);
Datum
ii42_sae_generation_cache_state(PG_FUNCTION_ARGS)
{
    ReturnSetInfo *rsinfo = (ReturnSetInfo *) fcinfo->resultinfo;
    TupleDesc tupdesc;
    Tuplestorestate *tupstore;
    MemoryContext oldcontext;

    if (rsinfo == NULL || !IsA(rsinfo, ReturnSetInfo))
    {
        ereport(ERROR, (errmsg("set-valued function called in context "
                               "that cannot accept a set")));
    }
    if ((rsinfo->allowedModes & SFRM_Materialize) == 0)
    {
        ereport(ERROR, (errmsg("materialize mode is required")));
    }
    if (get_call_result_type(fcinfo, NULL, &tupdesc) != TYPEFUNC_COMPOSITE)
    {
        ereport(ERROR, (errmsg("could not resolve result record type")));
    }

    oldcontext = MemoryContextSwitchTo(rsinfo->econtext->ecxt_per_query_memory);
    tupdesc = BlessTupleDesc(CreateTupleDescCopy(tupdesc));
    tupstore = tuplestore_begin_heap(true, false, work_mem);
    rsinfo->returnMode = SFRM_Materialize;
    rsinfo->setResult = tupstore;
    rsinfo->setDesc = tupdesc;

    for (
        SaeGenerationCacheEntry *entry = sae_generation_cache_entries;
        entry != NULL;
        entry = entry->next)
    {
        Datum values[SAE_GENERATION_CACHE_STATE_COLS];
        bool nulls[SAE_GENERATION_CACHE_STATE_COLS] = {false};

        values[0] = ObjectIdGetDatum(entry->relation_oid);
        values[1] = CStringGetTextDatum(entry->generation_id);
        values[2] = CStringGetTextDatum(
            sae_generation_payload_kind_name(entry->payload_kind));
        values[3] = CStringGetTextDatum(entry->revision);
        values[4] = Int64GetDatum((int64) entry->memory_bytes);
        values[5] = Int64GetDatum((int64) entry->hits);
        values[6] = Int32GetDatum(
            entry->payload == NULL
                ? 0
                : (int32) entry->payload->doc_count);
        values[7] = Int64GetDatum((int64) entry->loads);
        values[8] = Int64GetDatum((int64) entry->revision_checks);
        values[9] = Int64GetDatum((int64) entry->stale_reloads);
        values[10] = BoolGetDatum(entry->shared_resident);
        values[11] = Int64GetDatum((int64) entry->serialized_bytes);
        values[12] = Int64GetDatum((int64) entry->query_resident_bytes);
        values[13] = Int64GetDatum((int64) entry->metadata_bytes);
        tuplestore_putvalues(tupstore, tupdesc, values, nulls);
    }
    MemoryContextSwitchTo(oldcontext);
    return (Datum) 0;
}

PG_FUNCTION_INFO_V1(ii42_sae_generation_create_table);
Datum
ii42_sae_generation_create_table(PG_FUNCTION_ARGS)
{
    char *schema_name;
    char *table_name;
    char *quoted_schema;
    char *quoted_table;
    char *query;
    int spi_result;

    if (PG_ARGISNULL(0) || PG_ARGISNULL(1))
    {
        ereport(ERROR, (errmsg("schema name and table name are required")));
    }

    schema_name = text_to_cstring(PG_GETARG_TEXT_PP(0));
    table_name = text_to_cstring(PG_GETARG_TEXT_PP(1));
    if (schema_name[0] == '\0' || table_name[0] == '\0')
    {
        ereport(ERROR, (errmsg("schema name and table name must not be empty")));
    }

    quoted_schema = sae_quote_identifier(schema_name);
    quoted_table = sae_quote_identifier(table_name);
    query = psprintf(
        "CREATE TABLE IF NOT EXISTS %s.%s ("
        "generation_id text PRIMARY KEY, "
        "generation bytea NOT NULL, "
        "metadata jsonb NOT NULL DEFAULT '{}'::jsonb, "
        "created_at timestamptz NOT NULL DEFAULT now())",
        quoted_schema,
        quoted_table);

    spi_result = SPI_connect();
    if (spi_result != SPI_OK_CONNECT)
    {
        ereport(ERROR, (errmsg("could not connect to SPI")));
    }
    spi_result = SPI_execute(query, false, 0);
    if (spi_result < 0)
    {
        SPI_finish();
        ereport(ERROR, (errmsg("could not create SAE generation table")));
    }
    SPI_finish();
    PG_RETURN_VOID();
}

PG_FUNCTION_INFO_V1(ii42_sae_generation_upsert);
Datum
ii42_sae_generation_upsert(PG_FUNCTION_ARGS)
{
    Oid generation_relation;
    text *generation_id;
    bytea *generation;
    Datum metadata = (Datum) 0;
    char *relation_name;
    char *query;
    Oid argtypes[3] = {TEXTOID, BYTEAOID, JSONBOID};
    Datum values[3];
    char nulls[3] = {' ', ' ', 'n'};
    int spi_result;

    if (PG_ARGISNULL(0) || PG_ARGISNULL(1) || PG_ARGISNULL(2))
    {
        ereport(
            ERROR,
            (errmsg("generation table, generation id, and generation are "
                    "required"))
        );
    }

    generation_relation = PG_GETARG_OID(0);
    generation_id = PG_GETARG_TEXT_PP(1);
    generation = PG_GETARG_BYTEA_PP(2);
    if (!PG_ARGISNULL(3))
    {
        metadata = PG_GETARG_DATUM(3);
        nulls[2] = ' ';
    }

    relation_name = sae_relation_name(generation_relation);
    query = psprintf(
        "INSERT INTO %s(generation_id, generation, metadata) "
        "VALUES ("
        "$1, $2, "
        "COALESCE($3, '{}'::jsonb) "
        "|| jsonb_build_object('generation_bytes', octet_length($2))"
        ") "
        "ON CONFLICT (generation_id) DO UPDATE SET "
        "generation = EXCLUDED.generation, "
        "metadata = EXCLUDED.metadata, "
        "created_at = now()",
        relation_name);
    values[0] = PointerGetDatum(generation_id);
    values[1] = PointerGetDatum(generation);
    values[2] = metadata;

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
        false,
        0);
    if (spi_result < 0)
    {
        SPI_finish();
        ereport(ERROR, (errmsg("could not upsert SAE generation")));
    }
    SPI_finish();
    sae_generation_cache_invalidate(generation_relation, generation_id, true);
    ii42_shared_resident_retire_generation(
        generation_relation,
        text_to_cstring(generation_id),
        0,
        true);
    PG_RETURN_VOID();
}

PG_FUNCTION_INFO_V1(ii42_sae_generation_publish_shared);
Datum
ii42_sae_generation_publish_shared(PG_FUNCTION_ARGS)
{
    Oid generation_relation;
    text *generation_id;
    text *payload_kind_text;
    SaeGenerationPayloadKind payload_kind;
    bytea *raw_generation;
    char *revision = NULL;
    bool published;

    if (PG_ARGISNULL(0) || PG_ARGISNULL(1) || PG_ARGISNULL(2))
    {
        ereport(
            ERROR,
            (errmsg(
                "generation table, generation id, and payload kind are "
                "required"))
        );
    }

    generation_relation = PG_GETARG_OID(0);
    generation_id = PG_GETARG_TEXT_PP(1);
    payload_kind_text = PG_GETARG_TEXT_PP(2);
    payload_kind = sae_generation_payload_kind_from_text(payload_kind_text);
    if (!ii42_shared_resident_available())
    {
        PG_RETURN_BOOL(false);
    }

    raw_generation = sae_fetch_generation_by_id_with_revision(
        generation_relation,
        generation_id,
        &revision);
    if (
        payload_kind == SAE_GENERATION_PAYLOAD_EVIDENCE_ATOM &&
        !sae_is_evidence_generation_data(
            (const uint8 *) VARDATA_ANY(raw_generation),
            VARSIZE_ANY_EXHDR(raw_generation)))
    {
        pfree(raw_generation);
        pfree(revision);
        PG_RETURN_BOOL(false);
    }
    if (
        payload_kind == SAE_GENERATION_PAYLOAD_BLOCK_MAX &&
        !sae_is_shareable_block_max_generation_data(
            (const uint8 *) VARDATA_ANY(raw_generation),
            VARSIZE_ANY_EXHDR(raw_generation)))
    {
        pfree(raw_generation);
        pfree(revision);
        PG_RETURN_BOOL(false);
    }

    published = ii42_shared_resident_publish_generation(
        generation_relation,
        text_to_cstring(generation_id),
        revision,
        (uint8) payload_kind,
        VARDATA_ANY(raw_generation),
        VARSIZE_ANY_EXHDR(raw_generation));
    if (published)
    {
        sae_generation_cache_invalidate(
            generation_relation,
            generation_id,
            true);
    }
    pfree(raw_generation);
    pfree(revision);
    PG_RETURN_BOOL(published);
}

PG_FUNCTION_INFO_V1(ii42_sae_shared_resident_available);
Datum
ii42_sae_shared_resident_available(PG_FUNCTION_ARGS)
{
    PG_RETURN_BOOL(ii42_shared_resident_available());
}

PG_FUNCTION_INFO_V1(ii42_sae_generation_shared_resident);
Datum
ii42_sae_generation_shared_resident(PG_FUNCTION_ARGS)
{
    Oid generation_relation;
    text *generation_id;
    text *payload_kind_text;
    SaeGenerationPayloadKind payload_kind;
    char *generation_id_cstr;
    char *revision;
    Ii42SharedResidentView shared_view;
    bool attached;

    if (PG_ARGISNULL(0) || PG_ARGISNULL(1) || PG_ARGISNULL(2))
    {
        ereport(
            ERROR,
            (errmsg(
                "generation table, generation id, and payload kind are "
                "required"))
        );
    }
    if (!ii42_shared_resident_available())
    {
        PG_RETURN_BOOL(false);
    }

    generation_relation = PG_GETARG_OID(0);
    generation_id = PG_GETARG_TEXT_PP(1);
    payload_kind_text = PG_GETARG_TEXT_PP(2);
    payload_kind = sae_generation_payload_kind_from_text(payload_kind_text);
    generation_id_cstr = text_to_cstring(generation_id);
    revision = sae_fetch_generation_revision_internal(
        generation_relation,
        generation_id,
        true);
    if (revision == NULL)
    {
        PG_RETURN_BOOL(false);
    }
    memset(&shared_view, 0, sizeof(shared_view));
    shared_view.slot = -1;
    attached = ii42_shared_resident_attach_generation(
        generation_relation,
        generation_id_cstr,
        revision,
        (uint8) payload_kind,
        &shared_view);
    if (attached)
    {
        ii42_shared_resident_release(&shared_view);
    }
    PG_RETURN_BOOL(attached);
}

PG_FUNCTION_INFO_V1(ii42_sae_generation_delete);
Datum
ii42_sae_generation_delete(PG_FUNCTION_ARGS)
{
    Oid generation_relation;
    text *generation_id;
    char *relation_name;
    char *query;
    Oid argtypes[1] = {TEXTOID};
    Datum values[1];
    char nulls[1] = {' '};
    int spi_result;
    bool deleted;

    if (PG_ARGISNULL(0) || PG_ARGISNULL(1))
    {
        ereport(ERROR, (errmsg("generation table and generation id are "
                               "required")));
    }

    generation_relation = PG_GETARG_OID(0);
    generation_id = PG_GETARG_TEXT_PP(1);
    relation_name = sae_relation_name(generation_relation);
    query = psprintf("DELETE FROM %s WHERE generation_id = $1", relation_name);
    values[0] = PointerGetDatum(generation_id);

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
        false,
        0);
    if (spi_result < 0)
    {
        SPI_finish();
        ereport(ERROR, (errmsg("could not delete SAE generation")));
    }
    deleted = SPI_processed > 0;
    SPI_finish();
    if (deleted)
    {
        sae_generation_cache_invalidate(generation_relation, generation_id, true);
        ii42_shared_resident_retire_generation(
            generation_relation,
            text_to_cstring(generation_id),
            0,
            true);
    }
    PG_RETURN_BOOL(deleted);
}

PG_FUNCTION_INFO_V1(ii42_sae_generation_list);
Datum
ii42_sae_generation_list(PG_FUNCTION_ARGS)
{
    Oid generation_relation;
    char *relation_name;
    char *query;
    int spi_result;
    ReturnSetInfo *rsinfo = (ReturnSetInfo *) fcinfo->resultinfo;
    TupleDesc tupdesc;
    Tuplestorestate *tupstore;
    MemoryContext oldcontext;

    if (PG_ARGISNULL(0))
    {
        ereport(ERROR, (errmsg("generation table is required")));
    }
    if (rsinfo == NULL || !IsA(rsinfo, ReturnSetInfo))
    {
        ereport(ERROR, (errmsg("set-valued function called in context "
                               "that cannot accept a set")));
    }
    if ((rsinfo->allowedModes & SFRM_Materialize) == 0)
    {
        ereport(ERROR, (errmsg("materialize mode is required")));
    }
    if (get_call_result_type(fcinfo, NULL, &tupdesc) != TYPEFUNC_COMPOSITE)
    {
        ereport(ERROR, (errmsg("could not resolve result record type")));
    }

    oldcontext = MemoryContextSwitchTo(rsinfo->econtext->ecxt_per_query_memory);
    tupdesc = BlessTupleDesc(CreateTupleDescCopy(tupdesc));
    tupstore = tuplestore_begin_heap(true, false, work_mem);
    rsinfo->returnMode = SFRM_Materialize;
    rsinfo->setResult = tupstore;
    rsinfo->setDesc = tupdesc;
    MemoryContextSwitchTo(oldcontext);

    generation_relation = PG_GETARG_OID(0);
    relation_name = sae_relation_name(generation_relation);
    query = psprintf(
        "SELECT generation_id, "
        "CASE "
        "WHEN metadata->>'generation_bytes' ~ '^[0-9]+$' "
        "THEN (metadata->>'generation_bytes')::int8 "
        "ELSE 0::int8 "
        "END, "
        "metadata, created_at FROM %s ORDER BY generation_id",
        relation_name);

    spi_result = SPI_connect();
    if (spi_result != SPI_OK_CONNECT)
    {
        ereport(ERROR, (errmsg("could not connect to SPI")));
    }
    spi_result = SPI_execute(query, true, 0);
    if (spi_result < 0)
    {
        SPI_finish();
        ereport(ERROR, (errmsg("could not list SAE generations")));
    }

    for (uint64 i = 0; i < SPI_processed; i++)
    {
        Datum values[SBMX_GENERATION_LIST_COLS];
        bool nulls[SBMX_GENERATION_LIST_COLS] = {false};
        bool isnull = false;

        for (int col = 0; col < SBMX_GENERATION_LIST_COLS; col++)
        {
            values[col] = SPI_getbinval(
                SPI_tuptable->vals[i],
                SPI_tuptable->tupdesc,
                col + 1,
                &isnull);
            nulls[col] = isnull;
        }
        tuplestore_putvalues(tupstore, tupdesc, values, nulls);
    }
    SPI_finish();
    return (Datum) 0;
}

static void
sae_deconstruct_pg_array(
    ArrayType *array,
    Oid element_type,
    Datum **datums_out,
    bool **nulls_out,
    int *count_out)
{
    int16 typlen;
    bool typbyval;
    char typalign;

    if (ARR_NDIM(array) > 1)
    {
        ereport(ERROR, (errmsg("evidence atom builder arrays must be 1-D")));
    }
    get_typlenbyvalalign(element_type, &typlen, &typbyval, &typalign);
    deconstruct_array(
        array,
        element_type,
        typlen,
        typbyval,
        typalign,
        datums_out,
        nulls_out,
        count_out);
}

static int32
sae_builder_int4(Datum *datums, bool *nulls, int index, const char *name)
{
    if (nulls != NULL && nulls[index])
    {
        ereport(ERROR, (errmsg("%s must not contain nulls", name)));
    }
    return DatumGetInt32(datums[index]);
}

static float4
sae_builder_float4(Datum *datums, bool *nulls, int index, const char *name)
{
    float4 value;

    if (nulls != NULL && nulls[index])
    {
        ereport(ERROR, (errmsg("%s must not contain nulls", name)));
    }
    value = DatumGetFloat4(datums[index]);
    if (!isfinite((double) value) || value < 0.0f)
    {
        ereport(
            ERROR,
            (errmsg("%s must contain finite non-negative values", name))
        );
    }
    return value;
}

static uint32
sae_builder_start(
    Datum *datums,
    bool *nulls,
    int index,
    uint32 previous,
    uint32 max_value,
    const char *name)
{
    int32 value = sae_builder_int4(datums, nulls, index, name);

    if (value < 0 || (uint32) value < previous || (uint32) value > max_value)
    {
        ereport(ERROR, (errmsg("%s is not monotonic or is out of bounds", name)));
    }
    return (uint32) value;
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

static bytea *
sae_build_empty_compact_evidence_generation(uint32 impact_head_size)
{
    StringInfoData buf;
    bytea *result;

    initStringInfo(&buf);
    appendBinaryStringInfo(
        &buf,
        EATM_EVIDENCE_COMPACT_MAGIC,
        SBMX_MAGIC_LEN);
    sae_write_u32(&buf, EATM_EVIDENCE_VERSION);
    sae_write_u32(&buf, impact_head_size);
    sae_write_u32(&buf, 0u);
    sae_write_u32(&buf, 0u);
    sae_write_u32(&buf, 0u);
    sae_write_u32(&buf, 0u);
    sae_write_u32(&buf, 0u);
    sae_write_u32(&buf, 0u);
    result = sae_stringinfo_to_bytea(&buf);
    pfree(buf.data);
    return result;
}

static void
sae_append_json_string(StringInfo out, const char *value)
{
    const unsigned char *ptr = (const unsigned char *) value;

    appendStringInfoChar(out, '"');
    while (ptr != NULL && *ptr != '\0')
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
        else if (*ptr < 0x20)
        {
            appendStringInfo(out, "\\u%04x", (unsigned int) *ptr);
        }
        else
        {
            appendStringInfoChar(out, (char) *ptr);
        }
        ptr++;
    }
    appendStringInfoChar(out, '"');
}

PG_FUNCTION_INFO_V1(ii42_evidence_atom_build_generation);
Datum
ii42_evidence_atom_build_generation(PG_FUNCTION_ARGS)
{
    int32 impact_head_size;
    ArrayType *doc_ids_array;
    ArrayType *atom_names_array;
    ArrayType *atom_sources_array;
    ArrayType *doc_starts_array;
    ArrayType *doc_atom_ids_array;
    ArrayType *doc_impacts_array;
    ArrayType *head_starts_array;
    ArrayType *head_doc_ords_array;
    ArrayType *head_impacts_array;
    Datum *doc_id_datums;
    Datum *atom_name_datums;
    Datum *atom_source_datums;
    Datum *doc_start_datums;
    Datum *doc_atom_id_datums;
    Datum *doc_impact_datums;
    Datum *head_start_datums;
    Datum *head_doc_ord_datums;
    Datum *head_impact_datums;
    bool *doc_id_nulls;
    bool *atom_name_nulls;
    bool *atom_source_nulls;
    bool *doc_start_nulls;
    bool *doc_atom_id_nulls;
    bool *doc_impact_nulls;
    bool *head_start_nulls;
    bool *head_doc_ord_nulls;
    bool *head_impact_nulls;
    int doc_count;
    int atom_count;
    int atom_source_count;
    int doc_start_count;
    int doc_pair_count;
    int doc_impact_count;
    int head_start_count;
    int head_pair_count;
    int head_impact_count;
    uint32 previous_start = 0;
    StringInfoData buf;
    bytea *result;

    for (int i = 0; i < 10; i++)
    {
        if (PG_ARGISNULL(i))
        {
            ereport(ERROR, (errmsg("evidence atom builder arguments are required")));
        }
    }

    impact_head_size = PG_GETARG_INT32(0);
    if (impact_head_size <= 0)
    {
        ereport(ERROR, (errmsg("impact_head_size must be positive")));
    }

    doc_ids_array = PG_GETARG_ARRAYTYPE_P(1);
    atom_names_array = PG_GETARG_ARRAYTYPE_P(2);
    atom_sources_array = PG_GETARG_ARRAYTYPE_P(3);
    doc_starts_array = PG_GETARG_ARRAYTYPE_P(4);
    doc_atom_ids_array = PG_GETARG_ARRAYTYPE_P(5);
    doc_impacts_array = PG_GETARG_ARRAYTYPE_P(6);
    head_starts_array = PG_GETARG_ARRAYTYPE_P(7);
    head_doc_ords_array = PG_GETARG_ARRAYTYPE_P(8);
    head_impacts_array = PG_GETARG_ARRAYTYPE_P(9);

    sae_deconstruct_pg_array(
        doc_ids_array,
        TEXTOID,
        &doc_id_datums,
        &doc_id_nulls,
        &doc_count);
    sae_deconstruct_pg_array(
        atom_names_array,
        TEXTOID,
        &atom_name_datums,
        &atom_name_nulls,
        &atom_count);
    sae_deconstruct_pg_array(
        atom_sources_array,
        INT2OID,
        &atom_source_datums,
        &atom_source_nulls,
        &atom_source_count);
    sae_deconstruct_pg_array(
        doc_starts_array,
        INT4OID,
        &doc_start_datums,
        &doc_start_nulls,
        &doc_start_count);
    sae_deconstruct_pg_array(
        doc_atom_ids_array,
        INT4OID,
        &doc_atom_id_datums,
        &doc_atom_id_nulls,
        &doc_pair_count);
    sae_deconstruct_pg_array(
        doc_impacts_array,
        FLOAT4OID,
        &doc_impact_datums,
        &doc_impact_nulls,
        &doc_impact_count);
    sae_deconstruct_pg_array(
        head_starts_array,
        INT4OID,
        &head_start_datums,
        &head_start_nulls,
        &head_start_count);
    sae_deconstruct_pg_array(
        head_doc_ords_array,
        INT4OID,
        &head_doc_ord_datums,
        &head_doc_ord_nulls,
        &head_pair_count);
    sae_deconstruct_pg_array(
        head_impacts_array,
        FLOAT4OID,
        &head_impact_datums,
        &head_impact_nulls,
        &head_impact_count);

    if (doc_count <= 0 || atom_count <= 0)
    {
        ereport(ERROR, (errmsg("doc_ids and atom_names must not be empty")));
    }
    if (atom_source_count != atom_count)
    {
        ereport(ERROR, (errmsg("atom_names and atom_sources length mismatch")));
    }
    if (doc_start_count != doc_count + 1)
    {
        ereport(ERROR, (errmsg("doc_starts length must be doc_count + 1")));
    }
    if (doc_pair_count != doc_impact_count)
    {
        ereport(ERROR, (errmsg("doc_atom_ids and doc_impacts length mismatch")));
    }
    if (head_start_count != atom_count + 1)
    {
        ereport(ERROR, (errmsg("head_starts length must be atom_count + 1")));
    }
    if (head_pair_count != head_impact_count)
    {
        ereport(ERROR, (errmsg("head_doc_ords and head_impacts length mismatch")));
    }

    initStringInfo(&buf);
    appendBinaryStringInfo(&buf, EATM_EVIDENCE_MAGIC, SBMX_MAGIC_LEN);
    sae_write_u32(&buf, EATM_EVIDENCE_VERSION);
    sae_write_u32(&buf, (uint32) impact_head_size);
    sae_write_u32(&buf, (uint32) doc_count);
    sae_write_u32(&buf, (uint32) atom_count);
    sae_write_u32(&buf, (uint32) doc_pair_count);
    sae_write_u32(&buf, (uint32) head_pair_count);

    for (int i = 0; i < doc_count; i++)
    {
        if (doc_id_nulls != NULL && doc_id_nulls[i])
        {
            ereport(ERROR, (errmsg("doc_ids must not contain nulls")));
        }
        sae_write_text(&buf, DatumGetTextPP(doc_id_datums[i]));
    }

    for (int i = 0; i < atom_count; i++)
    {
        int16 source;

        if (atom_name_nulls != NULL && atom_name_nulls[i])
        {
            ereport(ERROR, (errmsg("atom_names must not contain nulls")));
        }
        if (atom_source_nulls != NULL && atom_source_nulls[i])
        {
            ereport(ERROR, (errmsg("atom_sources must not contain nulls")));
        }
        source = DatumGetInt16(atom_source_datums[i]);
        if (source < 0 || source > 255)
        {
            ereport(ERROR, (errmsg("atom_sources must fit in uint8")));
        }
        sae_write_u8(&buf, (uint8) source);
        sae_write_text(&buf, DatumGetTextPP(atom_name_datums[i]));
    }

    previous_start = 0;
    for (int i = 0; i < doc_start_count; i++)
    {
        previous_start = sae_builder_start(
            doc_start_datums,
            doc_start_nulls,
            i,
            previous_start,
            (uint32) doc_pair_count,
            "doc_starts");
        sae_write_u32(&buf, previous_start);
    }
    if (previous_start != (uint32) doc_pair_count)
    {
        ereport(ERROR, (errmsg("doc_starts must end at doc pair count")));
    }

    for (int i = 0; i < doc_pair_count; i++)
    {
        int32 atom_id = sae_builder_int4(
            doc_atom_id_datums,
            doc_atom_id_nulls,
            i,
            "doc_atom_ids");
        float4 impact = sae_builder_float4(
            doc_impact_datums,
            doc_impact_nulls,
            i,
            "doc_impacts");

        if (atom_id < 0 || atom_id >= atom_count)
        {
            ereport(ERROR, (errmsg("doc_atom_ids value out of range")));
        }
        sae_write_u32(&buf, (uint32) atom_id);
        sae_write_f32(&buf, impact);
    }

    previous_start = 0;
    for (int i = 0; i < head_start_count; i++)
    {
        previous_start = sae_builder_start(
            head_start_datums,
            head_start_nulls,
            i,
            previous_start,
            (uint32) head_pair_count,
            "head_starts");
        sae_write_u32(&buf, previous_start);
    }
    if (previous_start != (uint32) head_pair_count)
    {
        ereport(ERROR, (errmsg("head_starts must end at head pair count")));
    }

    for (int i = 0; i < head_pair_count; i++)
    {
        int32 doc_ord = sae_builder_int4(
            head_doc_ord_datums,
            head_doc_ord_nulls,
            i,
            "head_doc_ords");
        float4 impact = sae_builder_float4(
            head_impact_datums,
            head_impact_nulls,
            i,
            "head_impacts");

        if (doc_ord < 0 || doc_ord >= doc_count)
        {
            ereport(ERROR, (errmsg("head_doc_ords value out of range")));
        }
        sae_write_u32(&buf, (uint32) doc_ord);
        sae_write_f32(&buf, impact);
    }

    result = sae_stringinfo_to_bytea(&buf);
    pfree(buf.data);
    PG_RETURN_BYTEA_P(result);
}

PG_FUNCTION_INFO_V1(ii42_evidence_atom_build_compact_generation);
Datum
ii42_evidence_atom_build_compact_generation(PG_FUNCTION_ARGS)
{
    int32 impact_head_size;
    int32 doc_count_arg;
    int32 atom_count_arg;
    ArrayType *doc_starts_array;
    ArrayType *doc_atom_ids_array;
    ArrayType *doc_impacts_array;
    ArrayType *head_starts_array;
    ArrayType *head_doc_ords_array;
    ArrayType *head_impacts_array;
    Datum *doc_start_datums;
    Datum *doc_atom_id_datums;
    Datum *doc_impact_datums;
    Datum *head_start_datums;
    Datum *head_doc_ord_datums;
    Datum *head_impact_datums;
    bool *doc_start_nulls;
    bool *doc_atom_id_nulls;
    bool *doc_impact_nulls;
    bool *head_start_nulls;
    bool *head_doc_ord_nulls;
    bool *head_impact_nulls;
    int doc_start_count;
    int doc_pair_count;
    int doc_impact_count;
    int head_start_count;
    int head_pair_count;
    int head_impact_count;
    uint32 previous_start = 0;
    StringInfoData buf;
    bytea *result;

    for (int i = 0; i < 9; i++)
    {
        if (PG_ARGISNULL(i))
        {
            ereport(ERROR, (errmsg(
                "compact evidence atom builder arguments are required")));
        }
    }

    impact_head_size = PG_GETARG_INT32(0);
    doc_count_arg = PG_GETARG_INT32(1);
    atom_count_arg = PG_GETARG_INT32(2);
    if (impact_head_size <= 0)
    {
        ereport(ERROR, (errmsg("impact_head_size must be positive")));
    }
    if (doc_count_arg < 0 || atom_count_arg < 0)
    {
        ereport(ERROR, (errmsg(
            "doc_count and atom_count must be non-negative")));
    }
    if ((doc_count_arg == 0 || atom_count_arg == 0)
        && doc_count_arg != atom_count_arg)
    {
        ereport(ERROR, (errmsg(
            "empty compact generations require zero docs and zero atoms")));
    }

    doc_starts_array = PG_GETARG_ARRAYTYPE_P(3);
    doc_atom_ids_array = PG_GETARG_ARRAYTYPE_P(4);
    doc_impacts_array = PG_GETARG_ARRAYTYPE_P(5);
    head_starts_array = PG_GETARG_ARRAYTYPE_P(6);
    head_doc_ords_array = PG_GETARG_ARRAYTYPE_P(7);
    head_impacts_array = PG_GETARG_ARRAYTYPE_P(8);

    sae_deconstruct_pg_array(
        doc_starts_array,
        INT4OID,
        &doc_start_datums,
        &doc_start_nulls,
        &doc_start_count);
    sae_deconstruct_pg_array(
        doc_atom_ids_array,
        INT4OID,
        &doc_atom_id_datums,
        &doc_atom_id_nulls,
        &doc_pair_count);
    sae_deconstruct_pg_array(
        doc_impacts_array,
        FLOAT4OID,
        &doc_impact_datums,
        &doc_impact_nulls,
        &doc_impact_count);
    sae_deconstruct_pg_array(
        head_starts_array,
        INT4OID,
        &head_start_datums,
        &head_start_nulls,
        &head_start_count);
    sae_deconstruct_pg_array(
        head_doc_ords_array,
        INT4OID,
        &head_doc_ord_datums,
        &head_doc_ord_nulls,
        &head_pair_count);
    sae_deconstruct_pg_array(
        head_impacts_array,
        FLOAT4OID,
        &head_impact_datums,
        &head_impact_nulls,
        &head_impact_count);

    if (doc_start_count != doc_count_arg + 1)
    {
        ereport(ERROR, (errmsg(
            "doc_starts length must be doc_count + 1")));
    }
    if (doc_pair_count != doc_impact_count)
    {
        ereport(ERROR, (errmsg(
            "doc_atom_ids and doc_impacts length mismatch")));
    }
    if (head_start_count != atom_count_arg + 1)
    {
        ereport(ERROR, (errmsg(
            "head_starts length must be atom_count + 1")));
    }
    if (head_pair_count != head_impact_count)
    {
        ereport(ERROR, (errmsg(
            "head_doc_ords and head_impacts length mismatch")));
    }

    initStringInfo(&buf);
    appendBinaryStringInfo(&buf, EATM_EVIDENCE_COMPACT_MAGIC, SBMX_MAGIC_LEN);
    sae_write_u32(&buf, EATM_EVIDENCE_VERSION);
    sae_write_u32(&buf, (uint32) impact_head_size);
    sae_write_u32(&buf, (uint32) doc_count_arg);
    sae_write_u32(&buf, (uint32) atom_count_arg);
    sae_write_u32(&buf, (uint32) doc_pair_count);
    sae_write_u32(&buf, (uint32) head_pair_count);

    previous_start = 0;
    for (int i = 0; i < doc_start_count; i++)
    {
        previous_start = sae_builder_start(
            doc_start_datums,
            doc_start_nulls,
            i,
            previous_start,
            (uint32) doc_pair_count,
            "doc_starts");
        sae_write_u32(&buf, previous_start);
    }
    if (previous_start != (uint32) doc_pair_count)
    {
        ereport(ERROR, (errmsg("doc_starts must end at doc pair count")));
    }

    for (int i = 0; i < doc_pair_count; i++)
    {
        int32 atom_id = sae_builder_int4(
            doc_atom_id_datums,
            doc_atom_id_nulls,
            i,
            "doc_atom_ids");
        float4 impact = sae_builder_float4(
            doc_impact_datums,
            doc_impact_nulls,
            i,
            "doc_impacts");

        if (atom_id < 0 || atom_id >= atom_count_arg)
        {
            ereport(ERROR, (errmsg("doc_atom_ids value out of range")));
        }
        sae_write_u32(&buf, (uint32) atom_id);
        sae_write_f32(&buf, impact);
    }

    previous_start = 0;
    for (int i = 0; i < head_start_count; i++)
    {
        previous_start = sae_builder_start(
            head_start_datums,
            head_start_nulls,
            i,
            previous_start,
            (uint32) head_pair_count,
            "head_starts");
        sae_write_u32(&buf, previous_start);
    }
    if (previous_start != (uint32) head_pair_count)
    {
        ereport(ERROR, (errmsg("head_starts must end at head pair count")));
    }

    for (int i = 0; i < head_pair_count; i++)
    {
        int32 doc_ord = sae_builder_int4(
            head_doc_ord_datums,
            head_doc_ord_nulls,
            i,
            "head_doc_ords");
        float4 impact = sae_builder_float4(
            head_impact_datums,
            head_impact_nulls,
            i,
            "head_impacts");

        if (doc_ord < 0 || doc_ord >= doc_count_arg)
        {
            ereport(ERROR, (errmsg("head_doc_ords value out of range")));
        }
        sae_write_u32(&buf, (uint32) doc_ord);
        sae_write_f32(&buf, impact);
    }

    result = sae_stringinfo_to_bytea(&buf);
    pfree(buf.data);
    PG_RETURN_BYTEA_P(result);
}

PG_FUNCTION_INFO_V1(ii42_evidence_atom_build_compact_generation_from_docs);
Datum
ii42_evidence_atom_build_compact_generation_from_docs(PG_FUNCTION_ARGS)
{
    int32 impact_head_size;
    ArrayType *doc_keys_array;
    ArrayType *heap_tids_array;
    ArrayType *base_doc_ords_array;
    ArrayType *source_row_ordinals_array;
    ArrayType *source_operations_array;
    ArrayType *doc_starts_array;
    ArrayType *doc_atom_ids_array;
    ArrayType *doc_impacts_array;
    Datum *doc_key_datums;
    Datum *heap_tid_datums;
    Datum *base_doc_ord_datums;
    Datum *source_row_ordinal_datums;
    Datum *source_operation_datums;
    Datum *doc_start_datums;
    Datum *doc_atom_id_datums;
    Datum *doc_impact_datums;
    bool *doc_key_nulls;
    bool *heap_tid_nulls;
    bool *base_doc_ord_nulls;
    bool *source_row_ordinal_nulls;
    bool *source_operation_nulls;
    bool *doc_start_nulls;
    bool *doc_atom_id_nulls;
    bool *doc_impact_nulls;
    int doc_count;
    int heap_tid_count;
    int base_doc_ord_count;
    int source_row_ordinal_count;
    int source_operation_count;
    int doc_start_count;
    int doc_pair_count;
    int doc_impact_count;
    uint32 previous_start = 0;
    uint32 candidate_count = 0;
    uint32 selected_count = 0;
    uint32 duplicate_doc_keys = 0;
    uint32 doc_pair_total = 0;
    uint32 max_atom_id = 0;
    uint32 atom_count = 0;
    uint32 head_candidate_count = 0;
    uint32 head_pair_count = 0;
    SaeNativeIngestionDoc *candidates;
    SaeNativeIngestionDoc *selected_docs;
    SaeFoldHeadCandidate *head_candidates = NULL;
    uint32 *head_counts = NULL;
    uint32 *head_seen = NULL;
    StringInfoData payload_buf;
    StringInfoData map_buf;
    bytea *generation = NULL;
    Datum map_jsonb;
    ReturnSetInfo *rsinfo = (ReturnSetInfo *) fcinfo->resultinfo;
    TupleDesc tupdesc;
    Tuplestorestate *tupstore;
    MemoryContext oldcontext;
    Datum values[5];
    bool nulls[5] = {false};

    for (int i = 0; i < 9; i++)
    {
        if (PG_ARGISNULL(i))
        {
            ereport(ERROR, (errmsg(
                "compact native ingestion builder arguments are required")));
        }
    }
    if (rsinfo == NULL || !IsA(rsinfo, ReturnSetInfo))
    {
        ereport(ERROR, (errmsg("set-valued function called in context "
                               "that cannot accept a set")));
    }
    if ((rsinfo->allowedModes & SFRM_Materialize) == 0)
    {
        ereport(ERROR, (errmsg("materialize mode is required")));
    }
    if (get_call_result_type(fcinfo, NULL, &tupdesc) != TYPEFUNC_COMPOSITE)
    {
        ereport(ERROR, (errmsg("could not resolve result record type")));
    }

    impact_head_size = PG_GETARG_INT32(0);
    if (impact_head_size <= 0)
    {
        ereport(ERROR, (errmsg("impact_head_size must be positive")));
    }

    doc_keys_array = PG_GETARG_ARRAYTYPE_P(1);
    heap_tids_array = PG_GETARG_ARRAYTYPE_P(2);
    base_doc_ords_array = PG_GETARG_ARRAYTYPE_P(3);
    source_row_ordinals_array = PG_GETARG_ARRAYTYPE_P(4);
    source_operations_array = PG_GETARG_ARRAYTYPE_P(5);
    doc_starts_array = PG_GETARG_ARRAYTYPE_P(6);
    doc_atom_ids_array = PG_GETARG_ARRAYTYPE_P(7);
    doc_impacts_array = PG_GETARG_ARRAYTYPE_P(8);

    oldcontext = MemoryContextSwitchTo(rsinfo->econtext->ecxt_per_query_memory);
    sae_deconstruct_pg_array(
        doc_keys_array,
        TEXTOID,
        &doc_key_datums,
        &doc_key_nulls,
        &doc_count);
    sae_deconstruct_pg_array(
        heap_tids_array,
        TEXTOID,
        &heap_tid_datums,
        &heap_tid_nulls,
        &heap_tid_count);
    sae_deconstruct_pg_array(
        base_doc_ords_array,
        INT4OID,
        &base_doc_ord_datums,
        &base_doc_ord_nulls,
        &base_doc_ord_count);
    sae_deconstruct_pg_array(
        source_row_ordinals_array,
        INT4OID,
        &source_row_ordinal_datums,
        &source_row_ordinal_nulls,
        &source_row_ordinal_count);
    sae_deconstruct_pg_array(
        source_operations_array,
        TEXTOID,
        &source_operation_datums,
        &source_operation_nulls,
        &source_operation_count);
    sae_deconstruct_pg_array(
        doc_starts_array,
        INT4OID,
        &doc_start_datums,
        &doc_start_nulls,
        &doc_start_count);
    sae_deconstruct_pg_array(
        doc_atom_ids_array,
        INT4OID,
        &doc_atom_id_datums,
        &doc_atom_id_nulls,
        &doc_pair_count);
    sae_deconstruct_pg_array(
        doc_impacts_array,
        FLOAT4OID,
        &doc_impact_datums,
        &doc_impact_nulls,
        &doc_impact_count);

    if (
        heap_tid_count != doc_count ||
        base_doc_ord_count != doc_count ||
        source_row_ordinal_count != doc_count ||
        source_operation_count != doc_count)
    {
        ereport(ERROR, (errmsg(
            "native ingestion document metadata array length mismatch")));
    }
    if (doc_start_count != doc_count + 1)
    {
        ereport(ERROR, (errmsg(
            "native ingestion doc_starts length must be doc_count + 1")));
    }
    if (doc_pair_count != doc_impact_count)
    {
        ereport(ERROR, (errmsg(
            "native ingestion doc_atom_ids and doc_impacts length mismatch")));
    }
    for (int i = 0; i < doc_start_count; i++)
    {
        previous_start = sae_builder_start(
            doc_start_datums,
            doc_start_nulls,
            i,
            previous_start,
            (uint32) doc_pair_count,
            "native_ingestion_doc_starts");
    }
    if (previous_start != (uint32) doc_pair_count)
    {
        ereport(ERROR, (errmsg(
            "native ingestion doc_starts must end at doc pair count")));
    }

    candidates = palloc0((Size) doc_count * sizeof(*candidates));
    selected_docs = palloc0((Size) doc_count * sizeof(*selected_docs));
    for (int i = 0; i < doc_count; i++)
    {
        char *doc_key;
        int32 start;
        int32 end;

        if (doc_key_nulls != NULL && doc_key_nulls[i])
        {
            continue;
        }
        doc_key = text_to_cstring(DatumGetTextPP(doc_key_datums[i]));
        if (doc_key[0] == '\0')
        {
            continue;
        }
        start = sae_builder_int4(
            doc_start_datums,
            doc_start_nulls,
            i,
            "native_ingestion_doc_starts");
        end = sae_builder_int4(
            doc_start_datums,
            doc_start_nulls,
            i + 1,
            "native_ingestion_doc_starts");
        if (end <= start)
        {
            continue;
        }
        candidates[candidate_count].doc_key = doc_key;
        if (heap_tid_nulls == NULL || !heap_tid_nulls[i])
        {
            candidates[candidate_count].heap_tid =
                text_to_cstring(DatumGetTextPP(heap_tid_datums[i]));
        }
        candidates[candidate_count].base_doc_ord_is_null =
            base_doc_ord_nulls != NULL && base_doc_ord_nulls[i];
        if (!candidates[candidate_count].base_doc_ord_is_null)
        {
            candidates[candidate_count].base_doc_ord =
                DatumGetInt32(base_doc_ord_datums[i]);
        }
        candidates[candidate_count].source_row_ordinal_is_null =
            source_row_ordinal_nulls != NULL && source_row_ordinal_nulls[i];
        if (!candidates[candidate_count].source_row_ordinal_is_null)
        {
            candidates[candidate_count].source_row_ordinal =
                DatumGetInt32(source_row_ordinal_datums[i]);
        }
        if (source_operation_nulls == NULL || !source_operation_nulls[i])
        {
            candidates[candidate_count].source_operation =
                text_to_cstring(DatumGetTextPP(source_operation_datums[i]));
        }
        candidates[candidate_count].input_doc_ord = (uint32) i;
        candidates[candidate_count].start = (uint32) start;
        candidates[candidate_count].end = (uint32) end;
        candidate_count++;
    }
    if (candidate_count > 1u)
    {
        qsort(
            candidates,
            candidate_count,
            sizeof(*candidates),
            sae_compare_native_ingestion_doc_key_row);
    }
    for (uint32 i = 0; i < candidate_count; i++)
    {
        if (
            i > 0u &&
            strcmp(candidates[i - 1u].doc_key, candidates[i].doc_key) == 0)
        {
            duplicate_doc_keys++;
            continue;
        }
        selected_docs[selected_count++] = candidates[i];
    }
    if (selected_count > 1u)
    {
        qsort(
            selected_docs,
            selected_count,
            sizeof(*selected_docs),
            sae_compare_native_ingestion_doc_key);
    }

    for (uint32 doc_ord = 0; doc_ord < selected_count; doc_ord++)
    {
        const SaeNativeIngestionDoc *doc = &selected_docs[doc_ord];

        if (doc->end - doc->start > UINT32_MAX - doc_pair_total)
        {
            ereport(ERROR, (errmsg(
                "native ingestion doc pairs exceed uint32")));
        }
        doc_pair_total += doc->end - doc->start;
        for (uint32 p = doc->start; p < doc->end; p++)
        {
            int32 atom_id = sae_builder_int4(
                doc_atom_id_datums,
                doc_atom_id_nulls,
                (int) p,
                "native_ingestion_doc_atom_ids");

            if (atom_id < 0)
            {
                ereport(ERROR, (errmsg(
                    "native ingestion atom ids must be non-negative")));
            }
            if ((uint32) atom_id > max_atom_id)
            {
                max_atom_id = (uint32) atom_id;
            }
            (void) sae_builder_float4(
                doc_impact_datums,
                doc_impact_nulls,
                (int) p,
                "native_ingestion_doc_impacts");
        }
    }

    initStringInfo(&map_buf);
    appendStringInfoChar(&map_buf, '[');
    for (uint32 doc_ord = 0; doc_ord < selected_count; doc_ord++)
    {
        const SaeNativeIngestionDoc *doc = &selected_docs[doc_ord];

        if (doc_ord > 0u)
        {
            appendStringInfoChar(&map_buf, ',');
        }
        appendStringInfo(&map_buf, "{\"doc_ord\":%u,\"doc_key\":", doc_ord);
        sae_append_json_string(&map_buf, doc->doc_key);
        appendStringInfoString(&map_buf, ",\"heap_tid\":");
        if (doc->heap_tid == NULL || doc->heap_tid[0] == '\0')
        {
            appendStringInfoString(&map_buf, "null");
        }
        else
        {
            sae_append_json_string(&map_buf, doc->heap_tid);
        }
        appendStringInfoString(&map_buf, ",\"base_doc_ord\":");
        if (doc->base_doc_ord_is_null)
        {
            appendStringInfoString(&map_buf, "null");
        }
        else
        {
            appendStringInfo(&map_buf, "%d", doc->base_doc_ord);
        }
        appendStringInfoString(&map_buf, ",\"source_row_ordinal\":");
        if (doc->source_row_ordinal_is_null)
        {
            appendStringInfoString(&map_buf, "null");
        }
        else
        {
            appendStringInfo(&map_buf, "%d", doc->source_row_ordinal);
        }
        appendStringInfoString(&map_buf, ",\"source_operation\":");
        if (doc->source_operation == NULL || doc->source_operation[0] == '\0')
        {
            appendStringInfoString(&map_buf, "null");
        }
        else
        {
            sae_append_json_string(&map_buf, doc->source_operation);
        }
        appendStringInfoString(&map_buf, ",\"source_kind\":");
        if (doc->source_operation == NULL || doc->source_operation[0] == '\0')
        {
            appendStringInfoString(&map_buf, "null");
        }
        else
        {
            sae_append_json_string(&map_buf, doc->source_operation);
        }
        appendStringInfoChar(&map_buf, '}');
    }
    appendStringInfoChar(&map_buf, ']');
    map_jsonb = DirectFunctionCall1(jsonb_in, CStringGetDatum(map_buf.data));

    if (selected_count > 0u && doc_pair_total > 0u)
    {
        atom_count = max_atom_id + 1u;
        head_candidates = palloc0(
            (Size) doc_pair_total * sizeof(*head_candidates));
        head_counts = palloc0(((Size) atom_count + 1u) * sizeof(*head_counts));

        initStringInfo(&payload_buf);
        appendBinaryStringInfo(
            &payload_buf,
            EATM_EVIDENCE_COMPACT_MAGIC,
            SBMX_MAGIC_LEN);
        sae_write_u32(&payload_buf, EATM_EVIDENCE_VERSION);
        sae_write_u32(&payload_buf, (uint32) impact_head_size);
        sae_write_u32(&payload_buf, selected_count);
        sae_write_u32(&payload_buf, atom_count);
        sae_write_u32(&payload_buf, doc_pair_total);

        for (uint32 doc_ord = 0; doc_ord < selected_count; doc_ord++)
        {
            const SaeNativeIngestionDoc *doc = &selected_docs[doc_ord];

            for (uint32 p = doc->start; p < doc->end; p++)
            {
                head_candidates[head_candidate_count].atom_id =
                    (uint32) sae_builder_int4(
                        doc_atom_id_datums,
                        doc_atom_id_nulls,
                        (int) p,
                        "native_ingestion_doc_atom_ids");
                head_candidates[head_candidate_count].doc_ord = doc_ord;
                head_candidates[head_candidate_count].impact =
                    sae_builder_float4(
                        doc_impact_datums,
                        doc_impact_nulls,
                        (int) p,
                        "native_ingestion_doc_impacts");
                head_candidate_count++;
            }
        }
        qsort(
            head_candidates,
            head_candidate_count,
            sizeof(*head_candidates),
            sae_compare_fold_head_candidate);
        for (uint32 i = 0; i < head_candidate_count; i++)
        {
            uint32 atom_id = head_candidates[i].atom_id;

            if (head_counts[atom_id + 1u] < (uint32) impact_head_size)
            {
                head_counts[atom_id + 1u]++;
                head_pair_count++;
            }
        }
        for (uint32 atom_id = 0; atom_id < atom_count; atom_id++)
        {
            head_counts[atom_id + 1u] += head_counts[atom_id];
        }
        sae_write_u32(&payload_buf, head_pair_count);

        previous_start = 0;
        sae_write_u32(&payload_buf, 0u);
        for (uint32 doc_ord = 0; doc_ord < selected_count; doc_ord++)
        {
            const SaeNativeIngestionDoc *doc = &selected_docs[doc_ord];

            previous_start += doc->end - doc->start;
            sae_write_u32(&payload_buf, previous_start);
        }
        for (uint32 doc_ord = 0; doc_ord < selected_count; doc_ord++)
        {
            const SaeNativeIngestionDoc *doc = &selected_docs[doc_ord];

            for (uint32 p = doc->start; p < doc->end; p++)
            {
                sae_write_u32(
                    &payload_buf,
                    (uint32) sae_builder_int4(
                        doc_atom_id_datums,
                        doc_atom_id_nulls,
                        (int) p,
                        "native_ingestion_doc_atom_ids"));
                sae_write_f32(
                    &payload_buf,
                    sae_builder_float4(
                        doc_impact_datums,
                        doc_impact_nulls,
                        (int) p,
                        "native_ingestion_doc_impacts"));
            }
        }
        for (uint32 atom_id = 0; atom_id <= atom_count; atom_id++)
        {
            sae_write_u32(&payload_buf, head_counts[atom_id]);
        }
        head_seen = palloc0((Size) atom_count * sizeof(*head_seen));
        for (uint32 i = 0; i < head_candidate_count; i++)
        {
            uint32 atom_id = head_candidates[i].atom_id;

            if (head_seen[atom_id] >= (uint32) impact_head_size)
            {
                continue;
            }
            head_seen[atom_id]++;
            sae_write_u32(&payload_buf, head_candidates[i].doc_ord);
            sae_write_f32(&payload_buf, head_candidates[i].impact);
        }
        generation = sae_stringinfo_to_bytea(&payload_buf);
        pfree(payload_buf.data);
    }

    tupdesc = BlessTupleDesc(CreateTupleDescCopy(tupdesc));
    tupstore = tuplestore_begin_heap(true, false, work_mem);
    rsinfo->returnMode = SFRM_Materialize;
    rsinfo->setResult = tupstore;
    rsinfo->setDesc = tupdesc;

    if (generation == NULL)
    {
        nulls[0] = true;
        values[0] = (Datum) 0;
    }
    else
    {
        values[0] = PointerGetDatum(generation);
    }
    values[1] = Int32GetDatum((int32) selected_count);
    values[2] = map_jsonb;
    values[3] = Int32GetDatum((int32) selected_count);
    values[4] = Int32GetDatum((int32) duplicate_doc_keys);
    tuplestore_putvalues(tupstore, tupdesc, values, nulls);

    pfree(map_buf.data);
    MemoryContextSwitchTo(oldcontext);
    return (Datum) 0;
}

static bool
sae_sorted_cstrings_contains(char **values, uint32 count, const char *key)
{
    uint32 left = 0;
    uint32 right = count;

    if (key == NULL || key[0] == '\0')
    {
        return false;
    }
    while (left < right)
    {
        uint32 mid = left + (right - left) / 2u;
        int cmp = strcmp(values[mid], key);

        if (cmp == 0)
        {
            return true;
        }
        if (cmp < 0)
        {
            left = mid + 1u;
        }
        else
        {
            right = mid;
        }
    }
    return false;
}

static bool
sae_sorted_int32_contains(int32 *values, uint32 count, int32 key)
{
    uint32 left = 0;
    uint32 right = count;

    if (key < 0)
    {
        return false;
    }
    while (left < right)
    {
        uint32 mid = left + (right - left) / 2u;

        if (values[mid] == key)
        {
            return true;
        }
        if (values[mid] < key)
        {
            left = mid + 1u;
        }
        else
        {
            right = mid;
        }
    }
    return false;
}

static uint32
sae_unique_sorted_cstrings(char **values, uint32 count)
{
    uint32 out = 0;

    if (count == 0u)
    {
        return 0;
    }
    qsort(values, count, sizeof(*values), sae_compare_cstring_ptr);
    for (uint32 i = 0; i < count; i++)
    {
        if (i == 0u || strcmp(values[i - 1u], values[i]) != 0)
        {
            values[out++] = values[i];
        }
    }
    return out;
}

static uint32
sae_unique_sorted_int32(int32 *values, uint32 count)
{
    uint32 out = 0;

    if (count == 0u)
    {
        return 0;
    }
    qsort(values, count, sizeof(*values), sae_compare_int32);
    for (uint32 i = 0; i < count; i++)
    {
        if (i == 0u || values[i - 1u] != values[i])
        {
            values[out++] = values[i];
        }
    }
    return out;
}


static bool
sae_native_tombstone_matches(
    char **doc_keys,
    uint32 doc_key_count,
    int32 *base_doc_ords,
    uint32 base_doc_ord_count,
    const char *doc_key,
    int32 base_doc_ord,
    bool base_doc_ord_is_null)
{
    if (sae_sorted_cstrings_contains(doc_keys, doc_key_count, doc_key))
    {
        return true;
    }
    if (!base_doc_ord_is_null &&
        sae_sorted_int32_contains(base_doc_ords, base_doc_ord_count, base_doc_ord))
    {
        return true;
    }
    return false;
}

static void
sae_append_native_merge_doc_json(
    StringInfo out,
    uint32 doc_ord,
    const SaeNativeMergeDoc *doc)
{
    appendStringInfo(out, "{\"doc_ord\":%u,\"doc_key\":", doc_ord);
    sae_append_json_string(out, doc->doc_key);
    appendStringInfoString(out, ",\"heap_tid\":");
    if (doc->heap_tid == NULL || doc->heap_tid[0] == '\0')
    {
        appendStringInfoString(out, "null");
    }
    else
    {
        sae_append_json_string(out, doc->heap_tid);
    }
    appendStringInfoString(out, ",\"base_doc_ord\":");
    if (doc->base_doc_ord_is_null)
    {
        appendStringInfoString(out, "null");
    }
    else
    {
        appendStringInfo(out, "%d", doc->base_doc_ord);
    }
    appendStringInfoString(out, ",\"source_kind\":");
    if (doc->source_kind == NULL || doc->source_kind[0] == '\0')
    {
        appendStringInfoString(out, "null");
    }
    else
    {
        sae_append_json_string(out, doc->source_kind);
    }
    appendStringInfoString(out, ",\"source_row_ordinal\":");
    if (doc->source_row_ordinal_is_null)
    {
        appendStringInfoString(out, "null");
    }
    else
    {
        appendStringInfo(out, "%d", doc->source_row_ordinal);
    }
    appendStringInfoString(out, ",\"source_operation\":");
    if (doc->source_kind == NULL || doc->source_kind[0] == '\0')
    {
        appendStringInfoString(out, "null");
    }
    else
    {
        sae_append_json_string(out, doc->source_kind);
    }
    appendStringInfoChar(out, '}');
}

static void
sae_append_native_tombstone_json(
    StringInfo out,
    const SaeNativeTombstone *tombstone)
{
    appendStringInfoString(out, "{\"doc_key\":");
    sae_append_json_string(out, tombstone->doc_key);
    appendStringInfoString(out, ",\"heap_tid\":");
    if (tombstone->heap_tid == NULL || tombstone->heap_tid[0] == '\0')
    {
        appendStringInfoString(out, "null");
    }
    else
    {
        sae_append_json_string(out, tombstone->heap_tid);
    }
    appendStringInfoString(out, ",\"base_doc_ord\":");
    if (tombstone->base_doc_ord_is_null)
    {
        appendStringInfoString(out, "null");
    }
    else
    {
        appendStringInfo(out, "%d", tombstone->base_doc_ord);
    }
    appendStringInfoString(out, ",\"source_kind\":");
    sae_append_json_string(
        out,
        tombstone->source_kind == NULL ? "native_tombstone" : tombstone->source_kind);
    appendStringInfoString(out, ",\"source_row_ordinal\":");
    if (tombstone->source_row_ordinal_is_null)
    {
        appendStringInfoString(out, "null");
    }
    else
    {
        appendStringInfo(out, "%d", tombstone->source_row_ordinal);
    }
    appendStringInfoString(out, ",\"source_operation\":");
    sae_append_json_string(
        out,
        tombstone->source_operation == NULL ?
            "tombstone" : tombstone->source_operation);
    appendStringInfoChar(out, '}');
}

PG_FUNCTION_INFO_V1(ii42_evidence_atom_merge_compact_generation);
Datum
ii42_evidence_atom_merge_compact_generation(PG_FUNCTION_ARGS)
{
    int32 impact_head_size;
    bytea *source_raw;
    SaePayload *source_payload;
    ArrayType *existing_doc_ord_array;
    ArrayType *existing_doc_key_array;
    ArrayType *existing_heap_tid_array;
    ArrayType *existing_base_doc_ord_array;
    ArrayType *tombstone_doc_key_array;
    ArrayType *tombstone_heap_tid_array;
    ArrayType *tombstone_base_doc_ord_array;
    ArrayType *tombstone_source_kind_array;
    ArrayType *tombstone_row_ordinal_array;
    ArrayType *tombstone_operation_array;
    ArrayType *mutation_doc_key_array;
    ArrayType *mutation_heap_tid_array;
    ArrayType *mutation_base_doc_ord_array;
    ArrayType *mutation_row_ordinal_array;
    ArrayType *mutation_operation_array;
    ArrayType *encoded_doc_key_array;
    ArrayType *encoded_heap_tid_array;
    ArrayType *encoded_base_doc_ord_array;
    ArrayType *encoded_row_ordinal_array;
    ArrayType *encoded_source_kind_array;
    ArrayType *encoded_doc_start_array;
    ArrayType *encoded_atom_id_array;
    ArrayType *encoded_impact_array;
    Datum *existing_doc_ord_datums;
    Datum *existing_doc_key_datums;
    Datum *existing_heap_tid_datums;
    Datum *existing_base_doc_ord_datums;
    Datum *tombstone_doc_key_datums;
    Datum *tombstone_heap_tid_datums;
    Datum *tombstone_base_doc_ord_datums;
    Datum *tombstone_source_kind_datums;
    Datum *tombstone_row_ordinal_datums;
    Datum *tombstone_operation_datums;
    Datum *mutation_doc_key_datums;
    Datum *mutation_heap_tid_datums;
    Datum *mutation_base_doc_ord_datums;
    Datum *mutation_row_ordinal_datums;
    Datum *mutation_operation_datums;
    Datum *encoded_doc_key_datums;
    Datum *encoded_heap_tid_datums;
    Datum *encoded_base_doc_ord_datums;
    Datum *encoded_row_ordinal_datums;
    Datum *encoded_source_kind_datums;
    Datum *encoded_doc_start_datums;
    Datum *encoded_atom_id_datums;
    Datum *encoded_impact_datums;
    bool *existing_doc_ord_nulls;
    bool *existing_doc_key_nulls;
    bool *existing_heap_tid_nulls;
    bool *existing_base_doc_ord_nulls;
    bool *tombstone_doc_key_nulls;
    bool *tombstone_heap_tid_nulls;
    bool *tombstone_base_doc_ord_nulls;
    bool *tombstone_source_kind_nulls;
    bool *tombstone_row_ordinal_nulls;
    bool *tombstone_operation_nulls;
    bool *mutation_doc_key_nulls;
    bool *mutation_heap_tid_nulls;
    bool *mutation_base_doc_ord_nulls;
    bool *mutation_row_ordinal_nulls;
    bool *mutation_operation_nulls;
    bool *encoded_doc_key_nulls;
    bool *encoded_heap_tid_nulls;
    bool *encoded_base_doc_ord_nulls;
    bool *encoded_row_ordinal_nulls;
    bool *encoded_source_kind_nulls;
    bool *encoded_doc_start_nulls;
    bool *encoded_atom_id_nulls;
    bool *encoded_impact_nulls;
    int existing_doc_ord_count;
    int existing_doc_key_count;
    int existing_heap_tid_count;
    int existing_base_doc_ord_count;
    int tombstone_doc_key_count;
    int tombstone_heap_tid_count;
    int tombstone_base_doc_ord_count;
    int tombstone_source_kind_count;
    int tombstone_row_ordinal_count;
    int tombstone_operation_count;
    int mutation_doc_key_count;
    int mutation_heap_tid_count;
    int mutation_base_doc_ord_count;
    int mutation_row_ordinal_count;
    int mutation_operation_count;
    int encoded_doc_key_count;
    int encoded_heap_tid_count;
    int encoded_base_doc_ord_count;
    int encoded_row_ordinal_count;
    int encoded_source_kind_count;
    int encoded_doc_start_count;
    int encoded_pair_count;
    int encoded_impact_count;
    SaeNativeTombstone *tombstones;
    SaeNativeMergeDoc *candidates;
    SaeNativeMergeDoc *merged_docs;
    SaeFoldHeadCandidate *head_candidates = NULL;
    uint32 *head_counts = NULL;
    uint32 *head_seen = NULL;
    char **existing_tombstone_keys;
    int32 *existing_tombstone_base_ords;
    char **all_tombstone_keys;
    int32 *all_tombstone_base_ords;
    uint32 tombstone_count = 0;
    uint32 existing_tombstone_key_count = 0;
    uint32 existing_tombstone_base_ord_count = 0;
    uint32 all_tombstone_key_count = 0;
    uint32 all_tombstone_base_ord_count = 0;
    uint32 candidate_count = 0;
    uint32 merged_doc_count = 0;
    uint32 existing_rows_before_batch = 0;
    uint32 doc_pair_total = 0;
    uint32 max_atom_id = 0;
    uint32 atom_count = 0;
    uint32 head_candidate_count = 0;
    uint32 head_pair_count = 0;
    uint32 running_pairs = 0;
    bytea *generation = NULL;
    StringInfoData payload_buf;
    StringInfoData map_buf;
    StringInfoData tombstone_buf;
    Datum map_jsonb;
    Datum tombstone_jsonb;
    ReturnSetInfo *rsinfo = (ReturnSetInfo *) fcinfo->resultinfo;
    TupleDesc tupdesc;
    Tuplestorestate *tupstore;
    MemoryContext oldcontext;
    Datum values[7];
    bool nulls[7] = {false};

    for (int i = 0; i < 25; i++)
    {
        if (PG_ARGISNULL(i))
        {
            ereport(ERROR, (errmsg(
                "compact native merge builder arguments are required")));
        }
    }
    if (rsinfo == NULL || !IsA(rsinfo, ReturnSetInfo))
    {
        ereport(ERROR, (errmsg("set-valued function called in context "
                               "that cannot accept a set")));
    }
    if ((rsinfo->allowedModes & SFRM_Materialize) == 0)
    {
        ereport(ERROR, (errmsg("materialize mode is required")));
    }
    if (get_call_result_type(fcinfo, NULL, &tupdesc) != TYPEFUNC_COMPOSITE)
    {
        ereport(ERROR, (errmsg("could not resolve result record type")));
    }

    impact_head_size = PG_GETARG_INT32(0);
    if (impact_head_size <= 0)
    {
        ereport(ERROR, (errmsg("impact_head_size must be positive")));
    }
    source_raw = PG_GETARG_BYTEA_PP(1);
    existing_doc_ord_array = PG_GETARG_ARRAYTYPE_P(2);
    existing_doc_key_array = PG_GETARG_ARRAYTYPE_P(3);
    existing_heap_tid_array = PG_GETARG_ARRAYTYPE_P(4);
    existing_base_doc_ord_array = PG_GETARG_ARRAYTYPE_P(5);
    tombstone_doc_key_array = PG_GETARG_ARRAYTYPE_P(6);
    tombstone_heap_tid_array = PG_GETARG_ARRAYTYPE_P(7);
    tombstone_base_doc_ord_array = PG_GETARG_ARRAYTYPE_P(8);
    tombstone_source_kind_array = PG_GETARG_ARRAYTYPE_P(9);
    tombstone_row_ordinal_array = PG_GETARG_ARRAYTYPE_P(10);
    tombstone_operation_array = PG_GETARG_ARRAYTYPE_P(11);
    mutation_doc_key_array = PG_GETARG_ARRAYTYPE_P(12);
    mutation_heap_tid_array = PG_GETARG_ARRAYTYPE_P(13);
    mutation_base_doc_ord_array = PG_GETARG_ARRAYTYPE_P(14);
    mutation_row_ordinal_array = PG_GETARG_ARRAYTYPE_P(15);
    mutation_operation_array = PG_GETARG_ARRAYTYPE_P(16);
    encoded_doc_key_array = PG_GETARG_ARRAYTYPE_P(17);
    encoded_heap_tid_array = PG_GETARG_ARRAYTYPE_P(18);
    encoded_base_doc_ord_array = PG_GETARG_ARRAYTYPE_P(19);
    encoded_row_ordinal_array = PG_GETARG_ARRAYTYPE_P(20);
    encoded_source_kind_array = PG_GETARG_ARRAYTYPE_P(21);
    encoded_doc_start_array = PG_GETARG_ARRAYTYPE_P(22);
    encoded_atom_id_array = PG_GETARG_ARRAYTYPE_P(23);
    encoded_impact_array = PG_GETARG_ARRAYTYPE_P(24);

    oldcontext = MemoryContextSwitchTo(rsinfo->econtext->ecxt_per_query_memory);
    source_payload = sae_load_evidence_generation(source_raw);
    sae_deconstruct_pg_array(existing_doc_ord_array, INT4OID,
        &existing_doc_ord_datums, &existing_doc_ord_nulls, &existing_doc_ord_count);
    sae_deconstruct_pg_array(existing_doc_key_array, TEXTOID,
        &existing_doc_key_datums, &existing_doc_key_nulls, &existing_doc_key_count);
    sae_deconstruct_pg_array(existing_heap_tid_array, TEXTOID,
        &existing_heap_tid_datums, &existing_heap_tid_nulls, &existing_heap_tid_count);
    sae_deconstruct_pg_array(existing_base_doc_ord_array, INT4OID,
        &existing_base_doc_ord_datums, &existing_base_doc_ord_nulls,
        &existing_base_doc_ord_count);
    sae_deconstruct_pg_array(tombstone_doc_key_array, TEXTOID,
        &tombstone_doc_key_datums, &tombstone_doc_key_nulls,
        &tombstone_doc_key_count);
    sae_deconstruct_pg_array(tombstone_heap_tid_array, TEXTOID,
        &tombstone_heap_tid_datums, &tombstone_heap_tid_nulls,
        &tombstone_heap_tid_count);
    sae_deconstruct_pg_array(tombstone_base_doc_ord_array, INT4OID,
        &tombstone_base_doc_ord_datums, &tombstone_base_doc_ord_nulls,
        &tombstone_base_doc_ord_count);
    sae_deconstruct_pg_array(tombstone_source_kind_array, TEXTOID,
        &tombstone_source_kind_datums, &tombstone_source_kind_nulls,
        &tombstone_source_kind_count);
    sae_deconstruct_pg_array(tombstone_row_ordinal_array, INT4OID,
        &tombstone_row_ordinal_datums, &tombstone_row_ordinal_nulls,
        &tombstone_row_ordinal_count);
    sae_deconstruct_pg_array(tombstone_operation_array, TEXTOID,
        &tombstone_operation_datums, &tombstone_operation_nulls,
        &tombstone_operation_count);
    sae_deconstruct_pg_array(mutation_doc_key_array, TEXTOID,
        &mutation_doc_key_datums, &mutation_doc_key_nulls, &mutation_doc_key_count);
    sae_deconstruct_pg_array(mutation_heap_tid_array, TEXTOID,
        &mutation_heap_tid_datums, &mutation_heap_tid_nulls,
        &mutation_heap_tid_count);
    sae_deconstruct_pg_array(mutation_base_doc_ord_array, INT4OID,
        &mutation_base_doc_ord_datums, &mutation_base_doc_ord_nulls,
        &mutation_base_doc_ord_count);
    sae_deconstruct_pg_array(mutation_row_ordinal_array, INT4OID,
        &mutation_row_ordinal_datums, &mutation_row_ordinal_nulls,
        &mutation_row_ordinal_count);
    sae_deconstruct_pg_array(mutation_operation_array, TEXTOID,
        &mutation_operation_datums, &mutation_operation_nulls,
        &mutation_operation_count);
    sae_deconstruct_pg_array(encoded_doc_key_array, TEXTOID,
        &encoded_doc_key_datums, &encoded_doc_key_nulls, &encoded_doc_key_count);
    sae_deconstruct_pg_array(encoded_heap_tid_array, TEXTOID,
        &encoded_heap_tid_datums, &encoded_heap_tid_nulls, &encoded_heap_tid_count);
    sae_deconstruct_pg_array(encoded_base_doc_ord_array, INT4OID,
        &encoded_base_doc_ord_datums, &encoded_base_doc_ord_nulls,
        &encoded_base_doc_ord_count);
    sae_deconstruct_pg_array(encoded_row_ordinal_array, INT4OID,
        &encoded_row_ordinal_datums, &encoded_row_ordinal_nulls,
        &encoded_row_ordinal_count);
    sae_deconstruct_pg_array(encoded_source_kind_array, TEXTOID,
        &encoded_source_kind_datums, &encoded_source_kind_nulls,
        &encoded_source_kind_count);
    sae_deconstruct_pg_array(encoded_doc_start_array, INT4OID,
        &encoded_doc_start_datums, &encoded_doc_start_nulls,
        &encoded_doc_start_count);
    sae_deconstruct_pg_array(encoded_atom_id_array, INT4OID,
        &encoded_atom_id_datums, &encoded_atom_id_nulls, &encoded_pair_count);
    sae_deconstruct_pg_array(encoded_impact_array, FLOAT4OID,
        &encoded_impact_datums, &encoded_impact_nulls, &encoded_impact_count);

    if (existing_doc_key_count != existing_doc_ord_count ||
        existing_heap_tid_count != existing_doc_ord_count ||
        existing_base_doc_ord_count != existing_doc_ord_count)
    {
        ereport(ERROR, (errmsg("existing native doc map array length mismatch")));
    }
    if (tombstone_heap_tid_count != tombstone_doc_key_count ||
        tombstone_base_doc_ord_count != tombstone_doc_key_count ||
        tombstone_source_kind_count != tombstone_doc_key_count ||
        tombstone_row_ordinal_count != tombstone_doc_key_count ||
        tombstone_operation_count != tombstone_doc_key_count)
    {
        ereport(ERROR, (errmsg("native tombstone array length mismatch")));
    }
    if (mutation_heap_tid_count != mutation_doc_key_count ||
        mutation_base_doc_ord_count != mutation_doc_key_count ||
        mutation_row_ordinal_count != mutation_doc_key_count ||
        mutation_operation_count != mutation_doc_key_count)
    {
        ereport(ERROR, (errmsg("native mutation array length mismatch")));
    }
    if (encoded_heap_tid_count != encoded_doc_key_count ||
        encoded_base_doc_ord_count != encoded_doc_key_count ||
        encoded_row_ordinal_count != encoded_doc_key_count ||
        encoded_source_kind_count != encoded_doc_key_count)
    {
        ereport(ERROR, (errmsg("encoded native doc array length mismatch")));
    }
    if (encoded_doc_start_count != encoded_doc_key_count + 1)
    {
        ereport(ERROR, (errmsg("encoded doc_starts length must be doc count + 1")));
    }
    if (encoded_pair_count != encoded_impact_count)
    {
        ereport(ERROR, (errmsg("encoded atom ids and impacts length mismatch")));
    }

    tombstones = palloc0(
        (Size) (tombstone_doc_key_count + mutation_doc_key_count * 2 + 1)
        * sizeof(*tombstones));
    existing_tombstone_keys = palloc0(
        (Size) (tombstone_doc_key_count + 1) * sizeof(*existing_tombstone_keys));
    existing_tombstone_base_ords = palloc0(
        (Size) (tombstone_doc_key_count + 1) * sizeof(*existing_tombstone_base_ords));

    for (int i = 0; i < tombstone_doc_key_count; i++)
    {
        char *doc_key;

        if (tombstone_doc_key_nulls != NULL && tombstone_doc_key_nulls[i])
        {
            continue;
        }
        doc_key = text_to_cstring(DatumGetTextPP(tombstone_doc_key_datums[i]));
        if (doc_key[0] == '\0')
        {
            continue;
        }
        tombstones[tombstone_count].doc_key = doc_key;
        if (tombstone_heap_tid_nulls == NULL || !tombstone_heap_tid_nulls[i])
        {
            tombstones[tombstone_count].heap_tid =
                text_to_cstring(DatumGetTextPP(tombstone_heap_tid_datums[i]));
        }
        tombstones[tombstone_count].base_doc_ord_is_null =
            tombstone_base_doc_ord_nulls != NULL && tombstone_base_doc_ord_nulls[i];
        if (!tombstones[tombstone_count].base_doc_ord_is_null)
        {
            tombstones[tombstone_count].base_doc_ord =
                DatumGetInt32(tombstone_base_doc_ord_datums[i]);
            existing_tombstone_base_ords[existing_tombstone_base_ord_count++] =
                tombstones[tombstone_count].base_doc_ord;
        }
        if (tombstone_source_kind_nulls == NULL || !tombstone_source_kind_nulls[i])
        {
            tombstones[tombstone_count].source_kind =
                text_to_cstring(DatumGetTextPP(tombstone_source_kind_datums[i]));
        }
        if (tombstone_row_ordinal_nulls == NULL || !tombstone_row_ordinal_nulls[i])
        {
            tombstones[tombstone_count].source_row_ordinal =
                DatumGetInt32(tombstone_row_ordinal_datums[i]);
        }
        else
        {
            tombstones[tombstone_count].source_row_ordinal_is_null = true;
        }
        if (tombstone_operation_nulls == NULL || !tombstone_operation_nulls[i])
        {
            tombstones[tombstone_count].source_operation =
                text_to_cstring(DatumGetTextPP(tombstone_operation_datums[i]));
        }
        tombstones[tombstone_count].source_priority = 0;
        existing_tombstone_keys[existing_tombstone_key_count++] = doc_key;
        tombstone_count++;
    }
    existing_tombstone_key_count = sae_unique_sorted_cstrings(
        existing_tombstone_keys,
        existing_tombstone_key_count);
    existing_tombstone_base_ord_count = sae_unique_sorted_int32(
        existing_tombstone_base_ords,
        existing_tombstone_base_ord_count);

    for (int i = 0; i < mutation_doc_key_count; i++)
    {
        char *doc_key = NULL;
        char *operation = NULL;
        char *heap_tid = NULL;
        int32 base_doc_ord = 0;
        bool base_doc_ord_is_null;
        int32 row_ordinal = 0;
        bool row_ordinal_is_null;

        if (mutation_doc_key_nulls == NULL || !mutation_doc_key_nulls[i])
        {
            doc_key = text_to_cstring(DatumGetTextPP(mutation_doc_key_datums[i]));
        }
        if (mutation_operation_nulls == NULL || !mutation_operation_nulls[i])
        {
            operation = text_to_cstring(DatumGetTextPP(mutation_operation_datums[i]));
        }
        if (doc_key == NULL || doc_key[0] == '\0' || operation == NULL)
        {
            continue;
        }
        if (mutation_heap_tid_nulls == NULL || !mutation_heap_tid_nulls[i])
        {
            heap_tid = text_to_cstring(DatumGetTextPP(mutation_heap_tid_datums[i]));
        }
        base_doc_ord_is_null =
            mutation_base_doc_ord_nulls != NULL && mutation_base_doc_ord_nulls[i];
        if (!base_doc_ord_is_null)
        {
            base_doc_ord = DatumGetInt32(mutation_base_doc_ord_datums[i]);
        }
        row_ordinal_is_null =
            mutation_row_ordinal_nulls != NULL && mutation_row_ordinal_nulls[i];
        if (!row_ordinal_is_null)
        {
            row_ordinal = DatumGetInt32(mutation_row_ordinal_datums[i]);
        }
        if (strcmp(operation, "delete") == 0)
        {
            tombstones[tombstone_count].doc_key = doc_key;
            tombstones[tombstone_count].heap_tid = heap_tid;
            tombstones[tombstone_count].base_doc_ord = base_doc_ord;
            tombstones[tombstone_count].base_doc_ord_is_null = base_doc_ord_is_null;
            tombstones[tombstone_count].source_row_ordinal = row_ordinal;
            tombstones[tombstone_count].source_row_ordinal_is_null = row_ordinal_is_null;
            tombstones[tombstone_count].source_kind = "delete_batch";
            tombstones[tombstone_count].source_operation = "delete";
            tombstones[tombstone_count].source_priority = 1;
            tombstone_count++;
        }
        else if (strcmp(operation, "replace") == 0 && !base_doc_ord_is_null)
        {
            char *base_key = psprintf("base_doc_ord:%d", base_doc_ord);

            if (strcmp(doc_key, base_key) != 0)
            {
                tombstones[tombstone_count].doc_key = base_key;
                tombstones[tombstone_count].heap_tid = heap_tid;
                tombstones[tombstone_count].base_doc_ord = base_doc_ord;
                tombstones[tombstone_count].base_doc_ord_is_null = false;
                tombstones[tombstone_count].source_row_ordinal = row_ordinal;
                tombstones[tombstone_count].source_row_ordinal_is_null = row_ordinal_is_null;
                tombstones[tombstone_count].source_kind = "replace_base_tombstone";
                tombstones[tombstone_count].source_operation = "replace";
                tombstones[tombstone_count].source_priority = 1;
                tombstone_count++;
            }
        }
    }

    if (tombstone_count > 1u)
    {
        qsort(
            tombstones,
            tombstone_count,
            sizeof(*tombstones),
            sae_compare_native_tombstone_key_priority);
    }
    {
        uint32 out = 0;

        for (uint32 i = 0; i < tombstone_count; i++)
        {
            if (i == 0u || strcmp(tombstones[i - 1u].doc_key, tombstones[i].doc_key) != 0)
            {
                tombstones[out++] = tombstones[i];
            }
        }
        tombstone_count = out;
    }
    if (tombstone_count > 1u)
    {
        qsort(
            tombstones,
            tombstone_count,
            sizeof(*tombstones),
            sae_compare_native_tombstone_key);
    }
    all_tombstone_keys = palloc0((Size) (tombstone_count + 1) * sizeof(*all_tombstone_keys));
    all_tombstone_base_ords = palloc0((Size) (tombstone_count + 1) * sizeof(*all_tombstone_base_ords));
    for (uint32 i = 0; i < tombstone_count; i++)
    {
        all_tombstone_keys[all_tombstone_key_count++] = tombstones[i].doc_key;
        if (!tombstones[i].base_doc_ord_is_null)
        {
            all_tombstone_base_ords[all_tombstone_base_ord_count++] =
                tombstones[i].base_doc_ord;
        }
    }
    all_tombstone_key_count = sae_unique_sorted_cstrings(
        all_tombstone_keys,
        all_tombstone_key_count);
    all_tombstone_base_ord_count = sae_unique_sorted_int32(
        all_tombstone_base_ords,
        all_tombstone_base_ord_count);

    candidates = palloc0(
        (Size) (existing_doc_ord_count + encoded_doc_key_count + 1)
        * sizeof(*candidates));
    merged_docs = palloc0(
        (Size) (existing_doc_ord_count + encoded_doc_key_count + 1)
        * sizeof(*merged_docs));

    for (int i = 0; i < existing_doc_ord_count; i++)
    {
        int32 doc_ord;
        char *doc_key;
        char *heap_tid = NULL;
        int32 base_doc_ord = 0;
        bool base_doc_ord_is_null;

        if (existing_doc_ord_nulls != NULL && existing_doc_ord_nulls[i])
        {
            continue;
        }
        if (existing_doc_key_nulls != NULL && existing_doc_key_nulls[i])
        {
            continue;
        }
        doc_ord = DatumGetInt32(existing_doc_ord_datums[i]);
        if (doc_ord < 0 || (uint32) doc_ord >= source_payload->doc_count)
        {
            ereport(ERROR, (errmsg("native doc map doc_ord out of range")));
        }
        doc_key = text_to_cstring(DatumGetTextPP(existing_doc_key_datums[i]));
        if (doc_key[0] == '\0')
        {
            continue;
        }
        if (existing_heap_tid_nulls == NULL || !existing_heap_tid_nulls[i])
        {
            heap_tid = text_to_cstring(DatumGetTextPP(existing_heap_tid_datums[i]));
        }
        base_doc_ord_is_null =
            existing_base_doc_ord_nulls != NULL && existing_base_doc_ord_nulls[i];
        if (!base_doc_ord_is_null)
        {
            base_doc_ord = DatumGetInt32(existing_base_doc_ord_datums[i]);
        }
        if (!sae_native_tombstone_matches(
                existing_tombstone_keys,
                existing_tombstone_key_count,
                existing_tombstone_base_ords,
                existing_tombstone_base_ord_count,
                doc_key,
                base_doc_ord,
                base_doc_ord_is_null))
        {
            existing_rows_before_batch++;
        }
        if (sae_native_tombstone_matches(
                all_tombstone_keys,
                all_tombstone_key_count,
                all_tombstone_base_ords,
                all_tombstone_base_ord_count,
                doc_key,
                base_doc_ord,
                base_doc_ord_is_null))
        {
            continue;
        }
        candidates[candidate_count].doc_key = doc_key;
        candidates[candidate_count].heap_tid = heap_tid;
        candidates[candidate_count].base_doc_ord = base_doc_ord;
        candidates[candidate_count].base_doc_ord_is_null = base_doc_ord_is_null;
        candidates[candidate_count].source_kind = "existing_native_tail";
        candidates[candidate_count].source_row_ordinal_is_null = true;
        candidates[candidate_count].source_priority = 0;
        candidates[candidate_count].from_payload = true;
        candidates[candidate_count].payload = source_payload;
        candidates[candidate_count].source_doc_ord = (uint32) doc_ord;
        candidates[candidate_count].input_doc_ord = (uint32) i;
        candidate_count++;
    }

    {
        uint32 previous_start = 0;

        for (int i = 0; i < encoded_doc_start_count; i++)
        {
            previous_start = sae_builder_start(
                encoded_doc_start_datums,
                encoded_doc_start_nulls,
                i,
                previous_start,
                (uint32) encoded_pair_count,
                "encoded_doc_starts");
        }
        if (previous_start != (uint32) encoded_pair_count)
        {
            ereport(ERROR, (errmsg("encoded doc_starts must end at pair count")));
        }
    }
    for (int i = 0; i < encoded_doc_key_count; i++)
    {
        char *doc_key;
        int32 start;
        int32 end;

        if (encoded_doc_key_nulls != NULL && encoded_doc_key_nulls[i])
        {
            continue;
        }
        doc_key = text_to_cstring(DatumGetTextPP(encoded_doc_key_datums[i]));
        if (doc_key[0] == '\0')
        {
            continue;
        }
        start = sae_builder_int4(
            encoded_doc_start_datums,
            encoded_doc_start_nulls,
            i,
            "encoded_doc_starts");
        end = sae_builder_int4(
            encoded_doc_start_datums,
            encoded_doc_start_nulls,
            i + 1,
            "encoded_doc_starts");
        if (end <= start)
        {
            continue;
        }
        candidates[candidate_count].doc_key = doc_key;
        if (encoded_heap_tid_nulls == NULL || !encoded_heap_tid_nulls[i])
        {
            candidates[candidate_count].heap_tid =
                text_to_cstring(DatumGetTextPP(encoded_heap_tid_datums[i]));
        }
        candidates[candidate_count].base_doc_ord_is_null =
            encoded_base_doc_ord_nulls != NULL && encoded_base_doc_ord_nulls[i];
        if (!candidates[candidate_count].base_doc_ord_is_null)
        {
            candidates[candidate_count].base_doc_ord =
                DatumGetInt32(encoded_base_doc_ord_datums[i]);
        }
        candidates[candidate_count].source_row_ordinal_is_null =
            encoded_row_ordinal_nulls != NULL && encoded_row_ordinal_nulls[i];
        if (!candidates[candidate_count].source_row_ordinal_is_null)
        {
            candidates[candidate_count].source_row_ordinal =
                DatumGetInt32(encoded_row_ordinal_datums[i]);
        }
        if (encoded_source_kind_nulls == NULL || !encoded_source_kind_nulls[i])
        {
            candidates[candidate_count].source_kind =
                text_to_cstring(DatumGetTextPP(encoded_source_kind_datums[i]));
        }
        else
        {
            candidates[candidate_count].source_kind = "new_encode_batch";
        }
        candidates[candidate_count].source_priority = 1;
        candidates[candidate_count].from_payload = false;
        candidates[candidate_count].start = (uint32) start;
        candidates[candidate_count].end = (uint32) end;
        candidates[candidate_count].input_doc_ord = (uint32) i;
        candidate_count++;
    }

    if (candidate_count > 1u)
    {
        qsort(
            candidates,
            candidate_count,
            sizeof(*candidates),
            sae_compare_native_merge_doc_key_priority);
    }
    for (uint32 i = 0; i < candidate_count; i++)
    {
        if (i > 0u && strcmp(candidates[i - 1u].doc_key, candidates[i].doc_key) == 0)
        {
            continue;
        }
        merged_docs[merged_doc_count++] = candidates[i];
    }
    if (merged_doc_count > 1u)
    {
        qsort(
            merged_docs,
            merged_doc_count,
            sizeof(*merged_docs),
            sae_compare_native_merge_doc_key);
    }

    for (uint32 doc_ord = 0; doc_ord < merged_doc_count; doc_ord++)
    {
        SaeNativeMergeDoc *doc = &merged_docs[doc_ord];

        if (doc->from_payload)
        {
            uint32 start = source_payload->doc_vector_starts[doc->source_doc_ord];
            uint32 end = source_payload->doc_vector_starts[doc->source_doc_ord + 1u];

            if (end - start > UINT32_MAX - doc_pair_total)
            {
                ereport(ERROR, (errmsg("native merge doc pairs exceed uint32")));
            }
            doc_pair_total += end - start;
            for (uint32 p = start; p < end; p++)
            {
                uint32 atom_id = source_payload->doc_vectors[p].global_dim_id;

                if (atom_id > max_atom_id)
                {
                    max_atom_id = atom_id;
                }
            }
        }
        else
        {
            if (doc->end - doc->start > UINT32_MAX - doc_pair_total)
            {
                ereport(ERROR, (errmsg("native merge encoded pairs exceed uint32")));
            }
            doc_pair_total += doc->end - doc->start;
            for (uint32 p = doc->start; p < doc->end; p++)
            {
                int32 atom_id = sae_builder_int4(
                    encoded_atom_id_datums,
                    encoded_atom_id_nulls,
                    (int) p,
                    "encoded_atom_ids");

                if (atom_id < 0)
                {
                    ereport(ERROR, (errmsg("encoded atom ids must be non-negative")));
                }
                if ((uint32) atom_id > max_atom_id)
                {
                    max_atom_id = (uint32) atom_id;
                }
                (void) sae_builder_float4(
                    encoded_impact_datums,
                    encoded_impact_nulls,
                    (int) p,
                    "encoded_impacts");
            }
        }
    }

    initStringInfo(&map_buf);
    appendStringInfoChar(&map_buf, '[');
    for (uint32 doc_ord = 0; doc_ord < merged_doc_count; doc_ord++)
    {
        if (doc_ord > 0u)
        {
            appendStringInfoChar(&map_buf, ',');
        }
        sae_append_native_merge_doc_json(&map_buf, doc_ord, &merged_docs[doc_ord]);
    }
    appendStringInfoChar(&map_buf, ']');
    map_jsonb = DirectFunctionCall1(jsonb_in, CStringGetDatum(map_buf.data));

    initStringInfo(&tombstone_buf);
    appendStringInfoChar(&tombstone_buf, '[');
    for (uint32 i = 0; i < tombstone_count; i++)
    {
        if (i > 0u)
        {
            appendStringInfoChar(&tombstone_buf, ',');
        }
        sae_append_native_tombstone_json(&tombstone_buf, &tombstones[i]);
    }
    appendStringInfoChar(&tombstone_buf, ']');
    tombstone_jsonb = DirectFunctionCall1(
        jsonb_in,
        CStringGetDatum(tombstone_buf.data));

    if (merged_doc_count == 0u && tombstone_count > 0u)
    {
        generation = sae_build_empty_compact_evidence_generation(
            (uint32) impact_head_size);
    }
    else if (merged_doc_count > 0u && doc_pair_total > 0u)
    {
        atom_count = max_atom_id + 1u;
        head_candidates = palloc0(
            (Size) doc_pair_total * sizeof(*head_candidates));
        head_counts = palloc0(((Size) atom_count + 1u) * sizeof(*head_counts));

        initStringInfo(&payload_buf);
        appendBinaryStringInfo(
            &payload_buf,
            EATM_EVIDENCE_COMPACT_MAGIC,
            SBMX_MAGIC_LEN);
        sae_write_u32(&payload_buf, EATM_EVIDENCE_VERSION);
        sae_write_u32(&payload_buf, (uint32) impact_head_size);
        sae_write_u32(&payload_buf, merged_doc_count);
        sae_write_u32(&payload_buf, atom_count);
        sae_write_u32(&payload_buf, doc_pair_total);

        for (uint32 doc_ord = 0; doc_ord < merged_doc_count; doc_ord++)
        {
            SaeNativeMergeDoc *doc = &merged_docs[doc_ord];

            if (doc->from_payload)
            {
                uint32 start = source_payload->doc_vector_starts[doc->source_doc_ord];
                uint32 end = source_payload->doc_vector_starts[doc->source_doc_ord + 1u];

                for (uint32 p = start; p < end; p++)
                {
                    head_candidates[head_candidate_count].atom_id =
                        source_payload->doc_vectors[p].global_dim_id;
                    head_candidates[head_candidate_count].doc_ord = doc_ord;
                    head_candidates[head_candidate_count].impact =
                        source_payload->doc_vectors[p].impact;
                    head_candidate_count++;
                }
            }
            else
            {
                for (uint32 p = doc->start; p < doc->end; p++)
                {
                    head_candidates[head_candidate_count].atom_id =
                        (uint32) sae_builder_int4(
                            encoded_atom_id_datums,
                            encoded_atom_id_nulls,
                            (int) p,
                            "encoded_atom_ids");
                    head_candidates[head_candidate_count].doc_ord = doc_ord;
                    head_candidates[head_candidate_count].impact =
                        sae_builder_float4(
                            encoded_impact_datums,
                            encoded_impact_nulls,
                            (int) p,
                            "encoded_impacts");
                    head_candidate_count++;
                }
            }
        }
        qsort(
            head_candidates,
            head_candidate_count,
            sizeof(*head_candidates),
            sae_compare_fold_head_candidate);
        for (uint32 i = 0; i < head_candidate_count; i++)
        {
            uint32 atom_id = head_candidates[i].atom_id;

            if (head_counts[atom_id + 1u] < (uint32) impact_head_size)
            {
                head_counts[atom_id + 1u]++;
                head_pair_count++;
            }
        }
        for (uint32 atom_id = 0; atom_id < atom_count; atom_id++)
        {
            head_counts[atom_id + 1u] += head_counts[atom_id];
        }
        sae_write_u32(&payload_buf, head_pair_count);
        sae_write_u32(&payload_buf, 0u);
        for (uint32 doc_ord = 0; doc_ord < merged_doc_count; doc_ord++)
        {
            SaeNativeMergeDoc *doc = &merged_docs[doc_ord];

            if (doc->from_payload)
            {
                uint32 start = source_payload->doc_vector_starts[doc->source_doc_ord];
                uint32 end = source_payload->doc_vector_starts[doc->source_doc_ord + 1u];

                running_pairs += end - start;
            }
            else
            {
                running_pairs += doc->end - doc->start;
            }
            sae_write_u32(&payload_buf, running_pairs);
        }
        for (uint32 doc_ord = 0; doc_ord < merged_doc_count; doc_ord++)
        {
            SaeNativeMergeDoc *doc = &merged_docs[doc_ord];

            if (doc->from_payload)
            {
                uint32 start = source_payload->doc_vector_starts[doc->source_doc_ord];
                uint32 end = source_payload->doc_vector_starts[doc->source_doc_ord + 1u];

                for (uint32 p = start; p < end; p++)
                {
                    sae_write_u32(
                        &payload_buf,
                        source_payload->doc_vectors[p].global_dim_id);
                    sae_write_f32(
                        &payload_buf,
                        source_payload->doc_vectors[p].impact);
                }
            }
            else
            {
                for (uint32 p = doc->start; p < doc->end; p++)
                {
                    sae_write_u32(
                        &payload_buf,
                        (uint32) sae_builder_int4(
                            encoded_atom_id_datums,
                            encoded_atom_id_nulls,
                            (int) p,
                            "encoded_atom_ids"));
                    sae_write_f32(
                        &payload_buf,
                        sae_builder_float4(
                            encoded_impact_datums,
                            encoded_impact_nulls,
                            (int) p,
                            "encoded_impacts"));
                }
            }
        }
        for (uint32 atom_id = 0; atom_id <= atom_count; atom_id++)
        {
            sae_write_u32(&payload_buf, head_counts[atom_id]);
        }
        head_seen = palloc0((Size) atom_count * sizeof(*head_seen));
        for (uint32 i = 0; i < head_candidate_count; i++)
        {
            uint32 atom_id = head_candidates[i].atom_id;

            if (head_seen[atom_id] >= (uint32) impact_head_size)
            {
                continue;
            }
            head_seen[atom_id]++;
            sae_write_u32(&payload_buf, head_candidates[i].doc_ord);
            sae_write_f32(&payload_buf, head_candidates[i].impact);
        }
        generation = sae_stringinfo_to_bytea(&payload_buf);
        pfree(payload_buf.data);
    }

    tupdesc = BlessTupleDesc(CreateTupleDescCopy(tupdesc));
    tupstore = tuplestore_begin_heap(true, false, work_mem);
    rsinfo->returnMode = SFRM_Materialize;
    rsinfo->setResult = tupstore;
    rsinfo->setDesc = tupdesc;

    if (generation == NULL)
    {
        nulls[0] = true;
        values[0] = (Datum) 0;
    }
    else
    {
        values[0] = PointerGetDatum(generation);
    }
    values[1] = Int32GetDatum((int32) existing_rows_before_batch);
    values[2] = Int32GetDatum((int32) merged_doc_count);
    values[3] = map_jsonb;
    values[4] = Int32GetDatum((int32) merged_doc_count);
    values[5] = tombstone_jsonb;
    values[6] = Int32GetDatum((int32) tombstone_count);
    tuplestore_putvalues(tupstore, tupdesc, values, nulls);

    PG_FREE_IF_COPY(source_raw, 1);
    pfree(map_buf.data);
    pfree(tombstone_buf.data);
    MemoryContextSwitchTo(oldcontext);
    return (Datum) 0;
}

static void
sae_append_fold_doc_pairs(
    StringInfo buf,
    const SaeFoldDoc *doc,
    uint32 *doc_pair_total,
    uint32 *max_atom_id)
{
    const SaePayload *payload = doc->payload;
    uint32 start = payload->doc_vector_starts[doc->source_doc_ord];
    uint32 end = payload->doc_vector_starts[doc->source_doc_ord + 1u];

    for (uint32 i = start; i < end; i++)
    {
        uint32 atom_id = payload->doc_vectors[i].global_dim_id;

        sae_write_u32(buf, atom_id);
        sae_write_f32(buf, payload->doc_vectors[i].impact);
        if (atom_id > *max_atom_id)
        {
            *max_atom_id = atom_id;
        }
    }
    if (end - start > UINT32_MAX - *doc_pair_total)
    {
        ereport(ERROR, (errmsg("folded evidence doc pairs exceed uint32")));
    }
    *doc_pair_total += end - start;
}

PG_FUNCTION_INFO_V1(ii42_evidence_atom_fold_generation);
Datum
ii42_evidence_atom_fold_generation(PG_FUNCTION_ARGS)
{
    int32 impact_head_size;
    bytea *base_raw;
    bytea *native_raw;
    ArrayType *native_doc_ord_array;
    ArrayType *native_doc_key_array;
    ArrayType *native_base_doc_ord_array;
    ArrayType *tombstone_doc_key_array;
    ArrayType *tombstone_base_doc_ord_array;
    Datum *native_doc_ord_datums;
    Datum *native_doc_key_datums;
    Datum *native_base_doc_ord_datums;
    Datum *tombstone_doc_key_datums;
    Datum *tombstone_base_doc_ord_datums;
    bool *native_doc_ord_nulls;
    bool *native_doc_key_nulls;
    bool *native_base_doc_ord_nulls;
    bool *tombstone_doc_key_nulls;
    bool *tombstone_base_doc_ord_nulls;
    int native_doc_ord_count;
    int native_doc_key_count;
    int native_base_doc_ord_count;
    int tombstone_doc_key_count;
    int tombstone_base_doc_ord_count;
    SaePayload *base_payload;
    SaePayload *native_payload;
    SaeFoldNativeDoc *native_docs;
    SaeFoldDoc *candidates;
    SaeFoldDoc *fold_docs;
    SaeFoldHeadCandidate *head_candidates;
    char **base_doc_ids;
    char **tombstone_keys;
    int32 *tombstone_base_ords;
    uint32 base_present_doc_ids = 0;
    uint32 base_missing_doc_ids = 0;
    uint32 base_duplicate_doc_ids = 0;
    uint32 base_rows_kept = 0;
    uint32 native_rows = 0;
    uint32 tombstone_rows = 0;
    uint32 tombstone_key_count = 0;
    uint32 tombstone_base_ord_count = 0;
    uint32 candidate_count = 0;
    uint32 fold_doc_count = 0;
    uint32 doc_pair_total = 0;
    uint32 max_atom_id = 0;
    uint32 atom_count = 0;
    uint32 head_pair_count = 0;
    uint32 head_candidate_count = 0;
    uint32 running_pairs = 0;
    uint32 *head_counts;
    uint32 *head_seen;
    StringInfoData buf;
    bytea *generation = NULL;
    ReturnSetInfo *rsinfo = (ReturnSetInfo *) fcinfo->resultinfo;
    TupleDesc tupdesc;
    Tuplestorestate *tupstore;
    MemoryContext oldcontext;
    Datum values[8];
    bool nulls[8] = {false};

    for (int i = 0; i < 8; i++)
    {
        if (PG_ARGISNULL(i))
        {
            ereport(ERROR, (errmsg(
                "evidence atom fold generation arguments are required")));
        }
    }
    if (rsinfo == NULL || !IsA(rsinfo, ReturnSetInfo))
    {
        ereport(ERROR, (errmsg("set-valued function called in context "
                               "that cannot accept a set")));
    }
    if ((rsinfo->allowedModes & SFRM_Materialize) == 0)
    {
        ereport(ERROR, (errmsg("materialize mode is required")));
    }
    if (get_call_result_type(fcinfo, NULL, &tupdesc) != TYPEFUNC_COMPOSITE)
    {
        ereport(ERROR, (errmsg("could not resolve result record type")));
    }

    impact_head_size = PG_GETARG_INT32(0);
    if (impact_head_size <= 0)
    {
        ereport(ERROR, (errmsg("impact_head_size must be positive")));
    }
    base_raw = PG_GETARG_BYTEA_PP(1);
    native_raw = PG_GETARG_BYTEA_PP(2);
    native_doc_ord_array = PG_GETARG_ARRAYTYPE_P(3);
    native_doc_key_array = PG_GETARG_ARRAYTYPE_P(4);
    native_base_doc_ord_array = PG_GETARG_ARRAYTYPE_P(5);
    tombstone_doc_key_array = PG_GETARG_ARRAYTYPE_P(6);
    tombstone_base_doc_ord_array = PG_GETARG_ARRAYTYPE_P(7);

    oldcontext = MemoryContextSwitchTo(rsinfo->econtext->ecxt_per_query_memory);
    base_payload = sae_load_evidence_generation(base_raw);
    native_payload = sae_load_evidence_generation(native_raw);
    sae_deconstruct_pg_array(
        native_doc_ord_array,
        INT4OID,
        &native_doc_ord_datums,
        &native_doc_ord_nulls,
        &native_doc_ord_count);
    sae_deconstruct_pg_array(
        native_doc_key_array,
        TEXTOID,
        &native_doc_key_datums,
        &native_doc_key_nulls,
        &native_doc_key_count);
    sae_deconstruct_pg_array(
        native_base_doc_ord_array,
        INT4OID,
        &native_base_doc_ord_datums,
        &native_base_doc_ord_nulls,
        &native_base_doc_ord_count);
    sae_deconstruct_pg_array(
        tombstone_doc_key_array,
        TEXTOID,
        &tombstone_doc_key_datums,
        &tombstone_doc_key_nulls,
        &tombstone_doc_key_count);
    sae_deconstruct_pg_array(
        tombstone_base_doc_ord_array,
        INT4OID,
        &tombstone_base_doc_ord_datums,
        &tombstone_base_doc_ord_nulls,
        &tombstone_base_doc_ord_count);

    if (native_doc_ord_count != native_doc_key_count ||
        native_doc_ord_count != native_base_doc_ord_count)
    {
        ereport(ERROR, (errmsg(
            "native doc ords, keys, and base ords length mismatch")));
    }
    if (tombstone_doc_key_count != tombstone_base_doc_ord_count)
    {
        ereport(ERROR, (errmsg(
            "tombstone doc keys and base ords length mismatch")));
    }
    if (base_payload->doc_count > (uint32) PG_INT32_MAX ||
        native_payload->doc_count > (uint32) PG_INT32_MAX)
    {
        ereport(ERROR, (errmsg("fold generation doc count exceeds int4")));
    }

    base_doc_ids = palloc0((Size) base_payload->doc_count * sizeof(*base_doc_ids));
    for (uint32 i = 0; i < base_payload->doc_count; i++)
    {
        const char *doc_id = base_payload->docs[i].document_id;

        if (doc_id == NULL || doc_id[0] == '\0')
        {
            base_missing_doc_ids++;
        }
        else
        {
            base_doc_ids[base_present_doc_ids++] = pstrdup(doc_id);
        }
    }
    if (base_present_doc_ids > 1u)
    {
        qsort(
            base_doc_ids,
            base_present_doc_ids,
            sizeof(*base_doc_ids),
            sae_compare_cstring_ptr);
        for (uint32 i = 1; i < base_present_doc_ids; i++)
        {
            if (strcmp(base_doc_ids[i - 1u], base_doc_ids[i]) == 0)
            {
                base_duplicate_doc_ids++;
            }
        }
    }

    native_docs = palloc0(
        (Size) native_doc_ord_count * sizeof(*native_docs));
    tombstone_keys = palloc0(
        (Size) (tombstone_doc_key_count + native_doc_ord_count)
        * sizeof(*tombstone_keys));
    tombstone_base_ords = palloc0(
        (Size) (tombstone_base_doc_ord_count + native_doc_ord_count)
        * sizeof(*tombstone_base_ords));

    for (int i = 0; i < native_doc_ord_count; i++)
    {
        int32 doc_ord = sae_builder_int4(
            native_doc_ord_datums,
            native_doc_ord_nulls,
            i,
            "native_doc_ords");
        int32 base_doc_ord = sae_builder_int4(
            native_base_doc_ord_datums,
            native_base_doc_ord_nulls,
            i,
            "native_base_doc_ords");
        char *doc_key;

        if (native_doc_key_nulls != NULL && native_doc_key_nulls[i])
        {
            ereport(ERROR, (errmsg("native_doc_keys must not contain nulls")));
        }
        if (doc_ord < 0 || (uint32) doc_ord >= native_payload->doc_count)
        {
            ereport(ERROR, (errmsg("native_doc_ords value out of range")));
        }
        if (base_doc_ord >= (int32) base_payload->doc_count)
        {
            ereport(ERROR, (errmsg("native_base_doc_ords value out of range")));
        }
        doc_key = text_to_cstring(DatumGetTextPP(native_doc_key_datums[i]));
        if (doc_key[0] == '\0')
        {
            continue;
        }
        native_docs[native_rows].doc_ord = (uint32) doc_ord;
        native_docs[native_rows].doc_key = doc_key;
        native_docs[native_rows].base_doc_ord = base_doc_ord;
        native_rows++;
        if (base_doc_ord >= 0)
        {
            tombstone_keys[tombstone_key_count++] = doc_key;
            tombstone_base_ords[tombstone_base_ord_count++] = base_doc_ord;
        }
    }

    for (int i = 0; i < tombstone_doc_key_count; i++)
    {
        int32 base_doc_ord = sae_builder_int4(
            tombstone_base_doc_ord_datums,
            tombstone_base_doc_ord_nulls,
            i,
            "tombstone_base_doc_ords");
        char *doc_key;

        if (tombstone_doc_key_nulls != NULL && tombstone_doc_key_nulls[i])
        {
            ereport(ERROR, (errmsg(
                "tombstone_doc_keys must not contain nulls")));
        }
        if (base_doc_ord >= (int32) base_payload->doc_count)
        {
            ereport(ERROR, (errmsg(
                "tombstone_base_doc_ords value out of range")));
        }
        doc_key = text_to_cstring(DatumGetTextPP(tombstone_doc_key_datums[i]));
        if (doc_key[0] == '\0')
        {
            continue;
        }
        tombstone_keys[tombstone_key_count++] = doc_key;
        if (base_doc_ord >= 0)
        {
            tombstone_base_ords[tombstone_base_ord_count++] = base_doc_ord;
        }
    }
    tombstone_rows = sae_unique_sorted_cstrings(
        tombstone_keys,
        tombstone_key_count);
    tombstone_base_ord_count = sae_unique_sorted_int32(
        tombstone_base_ords,
        tombstone_base_ord_count);

    candidates = palloc0(
        ((Size) base_payload->doc_count + native_rows) * sizeof(*candidates));
    for (uint32 i = 0; i < base_payload->doc_count; i++)
    {
        const char *doc_id = base_payload->docs[i].document_id;

        if (doc_id == NULL || doc_id[0] == '\0')
        {
            continue;
        }
        if (sae_sorted_cstrings_contains(tombstone_keys, tombstone_rows, doc_id) ||
            sae_sorted_int32_contains(tombstone_base_ords, tombstone_base_ord_count, (int32) i))
        {
            continue;
        }
        candidates[candidate_count].doc_key = base_payload->docs[i].document_id;
        candidates[candidate_count].payload = base_payload;
        candidates[candidate_count].source_doc_ord = i;
        candidates[candidate_count].source_priority = 0;
        candidates[candidate_count].base_doc_ord = (int32) i;
        candidate_count++;
        base_rows_kept++;
    }
    for (uint32 i = 0; i < native_rows; i++)
    {
        candidates[candidate_count].doc_key = native_docs[i].doc_key;
        candidates[candidate_count].payload = native_payload;
        candidates[candidate_count].source_doc_ord = native_docs[i].doc_ord;
        candidates[candidate_count].source_priority = 1;
        candidates[candidate_count].base_doc_ord = native_docs[i].base_doc_ord;
        candidate_count++;
    }

    if (candidate_count > 0u)
    {
        qsort(
            candidates,
            candidate_count,
            sizeof(*candidates),
            sae_compare_fold_doc_key_priority);
    }
    fold_docs = palloc0((Size) candidate_count * sizeof(*fold_docs));
    for (uint32 i = 0; i < candidate_count; i++)
    {
        if (i > 0u && strcmp(candidates[i - 1u].doc_key, candidates[i].doc_key) == 0)
        {
            continue;
        }
        fold_docs[fold_doc_count++] = candidates[i];
    }
    if (fold_doc_count > 1u)
    {
        qsort(
            fold_docs,
            fold_doc_count,
            sizeof(*fold_docs),
            sae_compare_fold_doc_key);
    }
    if (fold_doc_count > (uint32) PG_INT32_MAX)
    {
        ereport(ERROR, (errmsg("folded evidence doc count exceeds int4")));
    }

    if (native_rows > 0u && fold_doc_count > 0u)
    {
        for (uint32 i = 0; i < fold_doc_count; i++)
        {
            uint32 start = fold_docs[i].payload->doc_vector_starts[
                fold_docs[i].source_doc_ord];
            uint32 end = fold_docs[i].payload->doc_vector_starts[
                fold_docs[i].source_doc_ord + 1u];

            if (end - start > UINT32_MAX - doc_pair_total)
            {
                ereport(
                    ERROR,
                    (errmsg("folded evidence doc pairs exceed uint32"))
                );
            }
            doc_pair_total += end - start;
            for (uint32 p = start; p < end; p++)
            {
                uint32 atom_id =
                    fold_docs[i].payload->doc_vectors[p].global_dim_id;

                if (atom_id > max_atom_id)
                {
                    max_atom_id = atom_id;
                }
            }
        }
    }

    if (native_rows > 0u && fold_doc_count > 0u && doc_pair_total > 0u)
    {
        atom_count = max_atom_id + 1u;
        head_candidates = palloc0(
            (Size) doc_pair_total * sizeof(*head_candidates));
        head_counts = palloc0(((Size) atom_count + 1u) * sizeof(*head_counts));

        initStringInfo(&buf);
        appendBinaryStringInfo(&buf, EATM_EVIDENCE_MAGIC, SBMX_MAGIC_LEN);
        sae_write_u32(&buf, EATM_EVIDENCE_VERSION);
        sae_write_u32(&buf, (uint32) impact_head_size);
        sae_write_u32(&buf, fold_doc_count);
        sae_write_u32(&buf, atom_count);
        sae_write_u32(&buf, doc_pair_total);

        for (uint32 doc_ord = 0; doc_ord < fold_doc_count; doc_ord++)
        {
            const SaePayload *payload = fold_docs[doc_ord].payload;
            uint32 source_doc_ord = fold_docs[doc_ord].source_doc_ord;
            uint32 start = payload->doc_vector_starts[source_doc_ord];
            uint32 end = payload->doc_vector_starts[source_doc_ord + 1u];

            for (uint32 p = start; p < end; p++)
            {
                head_candidates[head_candidate_count].atom_id =
                    payload->doc_vectors[p].global_dim_id;
                head_candidates[head_candidate_count].doc_ord = doc_ord;
                head_candidates[head_candidate_count].impact =
                    payload->doc_vectors[p].impact;
                head_candidate_count++;
            }
        }
        qsort(
            head_candidates,
            head_candidate_count,
            sizeof(*head_candidates),
            sae_compare_fold_head_candidate);
        for (uint32 i = 0; i < head_candidate_count; i++)
        {
            uint32 atom_id = head_candidates[i].atom_id;
            uint32 kept_for_atom = head_counts[atom_id + 1u];

            if (kept_for_atom < (uint32) impact_head_size)
            {
                head_counts[atom_id + 1u]++;
                head_pair_count++;
            }
        }
        for (uint32 atom_id = 0; atom_id < atom_count; atom_id++)
        {
            head_counts[atom_id + 1u] += head_counts[atom_id];
        }
        sae_write_u32(&buf, head_pair_count);

        for (uint32 i = 0; i < fold_doc_count; i++)
        {
            sae_write_cstring(&buf, fold_docs[i].doc_key);
        }
        for (uint32 atom_id = 0; atom_id < atom_count; atom_id++)
        {
            char atom_name[64];

            pg_snprintf(atom_name, sizeof(atom_name), "atom:%u", atom_id);
            sae_write_u8(&buf, 1u);
            sae_write_cstring(&buf, atom_name);
        }

        sae_write_u32(&buf, 0u);
        for (uint32 i = 0; i < fold_doc_count; i++)
        {
            uint32 start = fold_docs[i].payload->doc_vector_starts[
                fold_docs[i].source_doc_ord];
            uint32 end = fold_docs[i].payload->doc_vector_starts[
                fold_docs[i].source_doc_ord + 1u];

            running_pairs += end - start;
            sae_write_u32(&buf, running_pairs);
        }
        running_pairs = 0;
        for (uint32 i = 0; i < fold_doc_count; i++)
        {
            uint32 ignored_max = max_atom_id;

            sae_append_fold_doc_pairs(
                &buf,
                &fold_docs[i],
                &running_pairs,
                &ignored_max);
        }

        for (uint32 atom_id = 0; atom_id <= atom_count; atom_id++)
        {
            sae_write_u32(&buf, head_counts[atom_id]);
        }
        head_seen = palloc0((Size) atom_count * sizeof(*head_seen));
        for (uint32 i = 0; i < head_candidate_count; i++)
        {
            uint32 atom_id = head_candidates[i].atom_id;

            if (head_seen[atom_id] >= (uint32) impact_head_size)
            {
                continue;
            }
            head_seen[atom_id]++;
            sae_write_u32(&buf, head_candidates[i].doc_ord);
            sae_write_f32(&buf, head_candidates[i].impact);
        }
        generation = sae_stringinfo_to_bytea(&buf);
        pfree(buf.data);
    }

    tupdesc = BlessTupleDesc(CreateTupleDescCopy(tupdesc));
    tupstore = tuplestore_begin_heap(true, false, work_mem);
    rsinfo->returnMode = SFRM_Materialize;
    rsinfo->setResult = tupstore;
    rsinfo->setDesc = tupdesc;

    if (generation == NULL)
    {
        nulls[0] = true;
        values[0] = (Datum) 0;
    }
    else
    {
        values[0] = PointerGetDatum(generation);
    }
    values[1] = Int32GetDatum((int32) base_payload->doc_count);
    values[2] = Int32GetDatum((int32) base_rows_kept);
    values[3] = Int32GetDatum((int32) base_missing_doc_ids);
    values[4] = Int32GetDatum((int32) base_duplicate_doc_ids);
    values[5] = Int32GetDatum((int32) native_rows);
    values[6] = Int32GetDatum((int32) tombstone_rows);
    values[7] = Int32GetDatum((int32) fold_doc_count);
    tuplestore_putvalues(tupstore, tupdesc, values, nulls);

    PG_FREE_IF_COPY(base_raw, 1);
    PG_FREE_IF_COPY(native_raw, 2);
    MemoryContextSwitchTo(oldcontext);
    return (Datum) 0;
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

#ifdef II42_ENABLE_ONNXRUNTIME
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

#define II42_ORT_SESSION_CACHE_LIMIT 16

typedef struct Ii42OrtSessionCacheEntry
{
    char *model_path;
    char *encoder_path;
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
} Ii42OrtSessionCache;

static Ii42OrtSessionCache ii42_ort_session_cache = {0};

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

static void
ii42_ort_cache_release_all(const OrtApi *ort)
{
    while (ii42_ort_session_cache.entry_count > 0)
    {
        ii42_ort_cache_remove_entry(ort, ii42_ort_session_cache.entry_count - 1);
    }
    ii42_ort_session_cache.last_load_ms = 0.0;
    ii42_ort_session_cache.last_run_ms = 0.0;
    ii42_ort_session_cache.last_atom_count = 0;
    ii42_ort_session_cache.loaded_at = 0;
    ii42_ort_session_cache.last_used_at = 0;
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

static OrtSession *
ii42_ort_cache_session(
    const OrtApi *ort,
    const char *model_path,
    const char *encoder_path,
    OrtEnv **transient_env,
    OrtSessionOptions **transient_session_options,
    bool *cache_hit,
    double *load_ms)
{
    OrtEnv *env = NULL;
    OrtSessionOptions *session_options = NULL;
    OrtSession *session = NULL;
    Ii42OrtSessionCacheEntry *entry;
    MemoryContext old_context;
    double started_ms;
    int max_sessions;

    *transient_env = NULL;
    *transient_session_options = NULL;

    max_sessions = ii42_ort_effective_cache_size();
    ii42_ort_cache_apply_size_limit(ort, max_sessions);

    if (max_sessions <= 0)
    {
        ii42_ort_session_cache.misses++;
        started_ms = ii42_monotonic_ms();
        ii42_ort_check(
            ort,
            ort->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "ii42", &env),
            "CreateEnv");
        ii42_ort_check(
            ort,
            ort->CreateSessionOptions(&session_options),
            "CreateSessionOptions");
        ii42_ort_check(
            ort,
            ort->CreateSession(env, encoder_path, session_options, &session),
            "CreateSession");

        ii42_ort_session_cache.loads++;
        ii42_ort_session_cache.last_load_ms =
            ii42_monotonic_ms() - started_ms;
        ii42_ort_session_cache.loaded_at = GetCurrentTimestamp();
        ii42_ort_session_cache.last_used_at =
            ii42_ort_session_cache.loaded_at;
        *transient_env = env;
        *transient_session_options = session_options;
        *cache_hit = false;
        *load_ms = ii42_ort_session_cache.last_load_ms;
        return session;
    }

    for (int i = 0; i < ii42_ort_session_cache.entry_count; i++)
    {
        entry = &ii42_ort_session_cache.entries[i];
        if (strcmp(entry->model_path, model_path) == 0
            && strcmp(entry->encoder_path, encoder_path) == 0)
        {
            ii42_ort_session_cache.hits++;
            ii42_ort_session_cache.access_seq++;
            ii42_ort_session_cache.last_used_at = GetCurrentTimestamp();
            entry->last_used_at = ii42_ort_session_cache.last_used_at;
            entry->access_seq = ii42_ort_session_cache.access_seq;
            *cache_hit = true;
            *load_ms = 0.0;
            return entry->session;
        }
    }

    ii42_ort_session_cache.misses++;
    if (ii42_ort_session_cache.entry_count >= max_sessions)
    {
        ii42_ort_session_cache.evictions++;
        ii42_ort_cache_remove_entry(ort, ii42_ort_cache_lru_index());
    }
    Assert(ii42_ort_session_cache.entry_count < max_sessions);
    entry = &ii42_ort_session_cache.entries[ii42_ort_session_cache.entry_count];
    ii42_ort_session_cache.entry_count++;

    started_ms = ii42_monotonic_ms();
    ii42_ort_check(
        ort,
        ort->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "ii42", &env),
        "CreateEnv");
    ii42_ort_check(
        ort,
        ort->CreateSessionOptions(&session_options),
        "CreateSessionOptions");
    ii42_ort_check(
        ort,
        ort->CreateSession(env, encoder_path, session_options, &session),
        "CreateSession");

    old_context = MemoryContextSwitchTo(TopMemoryContext);
    entry->model_path = pstrdup(model_path);
    entry->encoder_path = pstrdup(encoder_path);
    MemoryContextSwitchTo(old_context);
    entry->env = env;
    entry->session_options = session_options;
    entry->session = session;
    ii42_ort_session_cache.loads++;
    ii42_ort_session_cache.loaded_at = GetCurrentTimestamp();
    ii42_ort_session_cache.last_used_at = ii42_ort_session_cache.loaded_at;
    ii42_ort_session_cache.last_load_ms = ii42_monotonic_ms() - started_ms;
    ii42_ort_session_cache.access_seq++;
    entry->loaded_at = ii42_ort_session_cache.loaded_at;
    entry->last_used_at = entry->loaded_at;
    entry->last_load_ms = ii42_ort_session_cache.last_load_ms;
    entry->access_seq = ii42_ort_session_cache.access_seq;

    *cache_hit = false;
    *load_ms = ii42_ort_session_cache.last_load_ms;
    return session;
}
#endif

#ifdef II42_ENABLE_ONNXRUNTIME
static char *
ii42_onnxruntime_query_atoms_json(
    const char *model_path,
    char *query_text
)
{
    char *manifest_text;
    Datum manifest;
    char *encoder_relpath;
    char *encoder_path;
    const OrtApi *ort;
    OrtEnv *transient_env = NULL;
    OrtSessionOptions *transient_session_options = NULL;
    OrtSession *session = NULL;
    OrtMemoryInfo *memory_info = NULL;
    OrtValue *input_tensor = NULL;
    OrtValue *outputs[2] = {NULL, NULL};
    Ii42OnnxTokenizedInput tokenized;
    char *input_name;
    char *atom_ids_name;
    char *atom_weights_name;
    const char *input_names[1];
    const char *output_names[2];
    OrtTensorTypeAndShapeInfo *atom_shape = NULL;
    OrtTensorTypeAndShapeInfo *weight_shape = NULL;
    enum ONNXTensorElementDataType atom_element_type;
    enum ONNXTensorElementDataType weight_element_type;
    size_t atom_count = 0;
    size_t weight_count = 0;
    int32 max_output_atoms;
    int64 *atom_data = NULL;
    float *weight_data = NULL;
    StringInfoData json;
    double started_ms;
    double elapsed_ms;
    double load_ms;
    bool cache_hit;

    if (model_path == NULL || model_path[0] == '\0')
    {
        ereport(ERROR, (errmsg("model path is required")));
    }
    if (query_text == NULL || query_text[0] == '\0')
    {
        ereport(ERROR, (errmsg("query text must not be empty")));
    }

    manifest_text = a150_read_manifest_text(model_path, NULL);
    manifest = a150_manifest_jsonb_from_text(manifest_text);
    a150_validate_manifest(manifest, NULL, model_path);
    encoder_relpath = a150_manifest_artifact_relpath(manifest, "encoder");
    encoder_path = a150_artifact_path(model_path, "encoder", encoder_relpath);
    input_name = a150_manifest_text_path(
        manifest,
        "runtime_io",
        "input_ids",
        "input_ids");
    atom_ids_name = a150_manifest_text_path(
        manifest,
        "runtime_io",
        "atom_ids",
        "atom_ids");
    atom_weights_name = a150_manifest_text_path(
        manifest,
        "runtime_io",
        "atom_weights",
        "atom_weights");
    input_names[0] = input_name;
    output_names[0] = atom_ids_name;
    output_names[1] = atom_weights_name;
    max_output_atoms = a150_jsonb_int_path(
        manifest,
        "runtime_output",
        "max_atoms",
        4096,
        1,
        65536);

    ort = ii42_ort_api();
    session = ii42_ort_cache_session(
        ort,
        model_path,
        encoder_path,
        &transient_env,
        &transient_session_options,
        &cache_hit,
        &load_ms);

    started_ms = ii42_monotonic_ms();
    tokenized = ii42_tokenize_query_text(manifest, model_path, query_text);
    ii42_ort_check(
        ort,
        ort->CreateCpuMemoryInfo(
            OrtArenaAllocator,
            OrtMemTypeDefault,
            &memory_info),
        "CreateCpuMemoryInfo");
    ii42_ort_check(
        ort,
        ort->CreateTensorWithDataAsOrtValue(
            memory_info,
            tokenized.input_ids,
            sizeof(int64) * (size_t) tokenized.max_length,
            tokenized.shape,
            2,
            ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
            &input_tensor),
        "CreateTensorWithDataAsOrtValue");
    ii42_ort_check(
        ort,
        ort->Run(
            session,
            NULL,
            input_names,
            (const OrtValue *const *) &input_tensor,
            1,
            output_names,
            2,
            outputs),
        "Run");

    ii42_ort_check(
        ort,
        ort->GetTensorTypeAndShape(outputs[0], &atom_shape),
        "GetTensorTypeAndShape(atom_ids)");
    ii42_ort_check(
        ort,
        ort->GetTensorShapeElementCount(atom_shape, &atom_count),
        "GetTensorShapeElementCount(atom_ids)");
    ii42_ort_check(
        ort,
        ort->GetTensorElementType(atom_shape, &atom_element_type),
        "GetTensorElementType(atom_ids)");
    ii42_ort_check(
        ort,
        ort->GetTensorTypeAndShape(outputs[1], &weight_shape),
        "GetTensorTypeAndShape(atom_weights)");
    ii42_ort_check(
        ort,
        ort->GetTensorShapeElementCount(weight_shape, &weight_count),
        "GetTensorShapeElementCount(atom_weights)");
    ii42_ort_check(
        ort,
        ort->GetTensorElementType(weight_shape, &weight_element_type),
        "GetTensorElementType(atom_weights)");
    if (atom_element_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
        || weight_element_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
    {
        ereport(
            ERROR,
            (
                errmsg("invalid ONNX text-to-atoms output"),
                errdetail(
                    "atom ids must be int64 and atom weights must be float32.")
            )
        );
    }
    if (atom_count == 0
        || atom_count != weight_count
        || atom_count > (size_t) max_output_atoms)
    {
        ereport(
            ERROR,
            (
                errmsg("invalid ONNX text-to-atoms output"),
                errdetail(
                    "atom_count=%zu weight_count=%zu; expected matching "
                    "non-empty arrays no longer than %d.",
                    atom_count,
                    weight_count,
                    max_output_atoms)
            )
        );
    }

    ii42_ort_check(
        ort,
        ort->GetTensorMutableData(outputs[0], (void **) &atom_data),
        "GetTensorMutableData(atom_ids)");
    ii42_ort_check(
        ort,
        ort->GetTensorMutableData(outputs[1], (void **) &weight_data),
        "GetTensorMutableData(atom_weights)");
    elapsed_ms = ii42_monotonic_ms() - started_ms;
    ii42_ort_session_cache.last_run_ms = elapsed_ms < 0.0 ? 0.0 : elapsed_ms;
    ii42_ort_session_cache.last_atom_count = atom_count;
    ii42_ort_session_cache.last_used_at = GetCurrentTimestamp();
    for (int i = 0; i < ii42_ort_session_cache.entry_count; i++)
    {
        if (ii42_ort_session_cache.entries[i].session == session)
        {
            ii42_ort_session_cache.entries[i].last_run_ms =
                ii42_ort_session_cache.last_run_ms;
            ii42_ort_session_cache.entries[i].last_atom_count = atom_count;
            ii42_ort_session_cache.entries[i].last_used_at =
                ii42_ort_session_cache.last_used_at;
            break;
        }
    }

    initStringInfo(&json);
    appendStringInfoString(&json, "{\"atoms\":[");
    for (size_t i = 0; i < atom_count; i++)
    {
        if (atom_data[i] < 0 || atom_data[i] > PG_INT32_MAX)
        {
            ereport(ERROR, (errmsg("ONNX atom id is outside int4 range")));
        }
        if (i > 0)
        {
            appendStringInfoChar(&json, ',');
        }
        appendStringInfo(&json, "%d", (int) atom_data[i]);
    }
    appendStringInfoString(&json, "],\"weights\":[");
    for (size_t i = 0; i < weight_count; i++)
    {
        if (!isfinite(weight_data[i]) || weight_data[i] < 0.0f)
        {
            ereport(
                ERROR,
                (errmsg("ONNX atom weight must be finite and non-negative"))
            );
        }
        if (i > 0)
        {
            appendStringInfoChar(&json, ',');
        }
        appendStringInfo(&json, "%.9g", (double) weight_data[i]);
    }
    appendStringInfoString(
        &json,
        "],\"runtime\":\"onnxruntime\",\"runtime_io\":{");
    appendStringInfoString(&json, "\"input_ids\":");
    ii42_append_json_string(&json, input_name);
    appendStringInfoString(&json, ",\"atom_ids\":");
    ii42_append_json_string(&json, atom_ids_name);
    appendStringInfoString(&json, ",\"atom_weights\":");
    ii42_append_json_string(&json, atom_weights_name);
    appendStringInfoString(&json, "},\"tokenizer\":{\"type\":");
    ii42_append_json_string(&json, tokenized.tokenizer_type);
    appendStringInfoString(&json, ",\"normalization\":");
    ii42_append_json_string(&json, tokenized.normalization);
    appendStringInfo(
        &json,
        ",\"max_length\":%d,\"token_count\":%d,"
        "\"pad_token_id\":%d,\"hash_modulo\":%d},"
        "\"output_decoder\":{\"atom_id_dtype\":\"int64\","
        "\"atom_weight_dtype\":\"float32\",\"max_atoms\":%d},"
        "\"atom_count\":%zu,"
        "\"latency_ms\":%.3f,\"session_cache_hit\":%s,"
        "\"session_load_ms\":%.3f}",
        tokenized.max_length,
        tokenized.token_count,
        tokenized.pad_token_id,
        tokenized.hash_modulo,
        max_output_atoms,
        atom_count,
        elapsed_ms < 0.0 ? 0.0 : elapsed_ms,
        cache_hit ? "true" : "false",
        load_ms < 0.0 ? 0.0 : load_ms);

    ort->ReleaseTensorTypeAndShapeInfo(atom_shape);
    ort->ReleaseTensorTypeAndShapeInfo(weight_shape);
    ort->ReleaseValue(outputs[0]);
    ort->ReleaseValue(outputs[1]);
    ort->ReleaseValue(input_tensor);
    ort->ReleaseMemoryInfo(memory_info);
    if (transient_env != NULL)
    {
        ort->ReleaseSession(session);
        ort->ReleaseSessionOptions(transient_session_options);
        ort->ReleaseEnv(transient_env);
    }

    return json.data;
}
#endif

PG_FUNCTION_INFO_V1(ii42_onnxruntime_query_atoms);
Datum
ii42_onnxruntime_query_atoms(PG_FUNCTION_ARGS)
{
#ifndef II42_ENABLE_ONNXRUNTIME
    ereport(
        ERROR,
        (
            errmsg("A172 ONNX Runtime execution is not enabled"),
            errdetail(
                "Rebuild ii42 with II42_ENABLE_ONNXRUNTIME=1 to execute "
                "ONNX text-to-atoms fixtures.")
        )
    );
    PG_RETURN_NULL();
#else
    char *model_path;
    char *query_text;
    char *json;

    if (PG_ARGISNULL(0) || PG_ARGISNULL(1))
    {
        ereport(ERROR, (errmsg("model path and query text are required")));
    }

    a150_require_superuser();
    model_path = text_to_cstring(PG_GETARG_TEXT_PP(0));
    query_text = text_to_cstring(PG_GETARG_TEXT_PP(1));
    json = ii42_onnxruntime_query_atoms_json(model_path, query_text);

    PG_RETURN_DATUM(DirectFunctionCall1(jsonb_in, CStringGetDatum(json)));
#endif
}

static bool
ii42_runtime_service_available(void)
{
    return ii42_runtime_service != NULL &&
        ii42_runtime_service->magic == II42_RUNTIME_SERVICE_MAGIC &&
        ii42_runtime_service->version == II42_RUNTIME_SERVICE_VERSION;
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
    uint64 request_id = 0;
    uint64 completed_request_id = 0;
    uint64 requests = 0;
    uint64 successes = 0;
    uint64 failures = 0;
    uint64 busy_rejections = 0;
    uint64 queue_waits = 0;
    uint64 queue_timeouts = 0;
    uint64 queue_total_wait_ms = 0;
    uint64 queue_max_wait_ms = 0;
    TimestampTz worker_started_at = 0;
    TimestampTz last_request_at = 0;
    TimestampTz last_response_at = 0;
    char provider[II42_RUNTIME_SERVICE_PROVIDER_MAX_BYTES];
    char active_provider[II42_RUNTIME_SERVICE_PROVIDER_MAX_BYTES];

    provider[0] = '\0';
    active_provider[0] = '\0';
    available = ii42_runtime_service_available();
    if (available)
    {
        SpinLockAcquire(&ii42_runtime_service->mutex);
        worker_started = ii42_runtime_service->worker_started;
        worker_ready = ii42_runtime_service->worker_ready;
        request_pending = ii42_runtime_service->request_pending;
        request_processing = ii42_runtime_service->request_processing;
        response_ready = ii42_runtime_service->response_ready;
        worker_pid = ii42_runtime_service->worker_pid;
        request_id = ii42_runtime_service->request_id;
        completed_request_id = ii42_runtime_service->completed_request_id;
        requests = ii42_runtime_service->requests;
        successes = ii42_runtime_service->successes;
        failures = ii42_runtime_service->failures;
        busy_rejections = ii42_runtime_service->busy_rejections;
        queue_waits = ii42_runtime_service->queue_waits;
        queue_timeouts = ii42_runtime_service->queue_timeouts;
        queue_total_wait_ms = ii42_runtime_service->queue_total_wait_ms;
        queue_max_wait_ms = ii42_runtime_service->queue_max_wait_ms;
        worker_started_at = ii42_runtime_service->worker_started_at;
        last_request_at = ii42_runtime_service->last_request_at;
        last_response_at = ii42_runtime_service->last_response_at;
        strlcpy(provider, ii42_runtime_service->provider, sizeof(provider));
        strlcpy(
            active_provider,
            ii42_runtime_service->active_provider,
            sizeof(active_provider)
        );
        SpinLockRelease(&ii42_runtime_service->mutex);
    }

    initStringInfo(json);
    appendStringInfoString(json, "{\"api_version\":\"A173\",");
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
    appendStringInfo(json, "\"request_id\":%llu,",
        (unsigned long long) request_id);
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
    appendStringInfo(json, "\"queue_waits\":%llu,",
        (unsigned long long) queue_waits);
    appendStringInfo(json, "\"queue_timeouts\":%llu,",
        (unsigned long long) queue_timeouts);
    appendStringInfo(json, "\"queue_total_wait_ms\":%llu,",
        (unsigned long long) queue_total_wait_ms);
    appendStringInfo(json, "\"queue_max_wait_ms\":%llu,",
        (unsigned long long) queue_max_wait_ms);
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
    appendStringInfoString(json, ",\"model_owner\":\"runtime_worker\",");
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
ii42_runtime_service_store_response(
    uint64 request_id,
    const char *result_json,
    const char *error_message
)
{
    SpinLockAcquire(&ii42_runtime_service->mutex);
    ii42_runtime_service->request_processing = false;
    ii42_runtime_service->response_ready = true;
    ii42_runtime_service->response_error = error_message != NULL;
    ii42_runtime_service->completed_request_id = request_id;
    ii42_runtime_service->last_response_at = GetCurrentTimestamp();
    if (error_message == NULL)
    {
        ii42_runtime_service->successes++;
        ii42_runtime_service->error[0] = '\0';
        ii42_runtime_service->result_len = strlen(result_json);
        if (ii42_runtime_service->result_len >=
            II42_RUNTIME_SERVICE_RESULT_MAX_BYTES)
        {
            ii42_runtime_service->result_len =
                II42_RUNTIME_SERVICE_RESULT_MAX_BYTES - 1;
        }
        memcpy(
            ii42_runtime_service->result_json,
            result_json,
            ii42_runtime_service->result_len
        );
        ii42_runtime_service->result_json[
            ii42_runtime_service->result_len] = '\0';
    }
    else
    {
        ii42_runtime_service->failures++;
        ii42_runtime_service->result_len = 0;
        ii42_runtime_service->result_json[0] = '\0';
        strlcpy(
            ii42_runtime_service->error,
            error_message,
            sizeof(ii42_runtime_service->error)
        );
    }
    SpinLockRelease(&ii42_runtime_service->mutex);
}

PG_FUNCTION_INFO_V1(ii42_runtime_service_query_atoms);
Datum
ii42_runtime_service_query_atoms(PG_FUNCTION_ARGS)
{
    char *model_path;
    char *query_text;
    Size query_len;
    uint64 request_id;
    double started_ms;
    double wait_started_ms;
    bool queued_wait_recorded = false;
    char *result_json = NULL;
    char *error_message = NULL;

    if (PG_ARGISNULL(0) || PG_ARGISNULL(1))
    {
        ereport(ERROR, (errmsg("model path and query text are required")));
    }

    a150_require_superuser();
    model_path = text_to_cstring(PG_GETARG_TEXT_PP(0));
    query_text = text_to_cstring(PG_GETARG_TEXT_PP(1));
    query_len = strlen(query_text);
    if (model_path[0] == '\0' || query_len == 0)
    {
        ereport(ERROR, (errmsg("model path and query text must not be empty")));
    }
    if (strlen(model_path) >= MAXPGPATH)
    {
        ereport(ERROR, (errmsg("model path is too long for ii42 runtime service")));
    }
    if (query_len >= II42_RUNTIME_SERVICE_TEXT_MAX_BYTES)
    {
        ereport(ERROR, (errmsg("query text is too long for ii42 runtime service")));
    }
    if (!ii42_runtime_service_available())
    {
        ereport(
            ERROR,
            (
                errmsg("ii42 SAE runtime service is not available"),
                errdetail(
                    "Load ii42 through shared_preload_libraries so the "
                    "shared runtime worker owns model sessions.")
            )
        );
    }

    wait_started_ms = ii42_monotonic_ms();
    for (;;)
    {
        bool slot_busy;

        CHECK_FOR_INTERRUPTS();
        SpinLockAcquire(&ii42_runtime_service->mutex);
        if (!ii42_runtime_service->worker_ready)
        {
            SpinLockRelease(&ii42_runtime_service->mutex);
            ereport(ERROR, (errmsg("ii42 SAE runtime worker is not ready")));
        }

        slot_busy = ii42_runtime_service->request_pending ||
            ii42_runtime_service->request_processing ||
            ii42_runtime_service->response_ready;
        if (!slot_busy)
        {
            if (queued_wait_recorded)
            {
                uint64 wait_ms;

                wait_ms = (uint64) Max(
                    ii42_monotonic_ms() - wait_started_ms,
                    0.0
                );
                ii42_runtime_service->queue_total_wait_ms += wait_ms;
                if (wait_ms > ii42_runtime_service->queue_max_wait_ms)
                {
                    ii42_runtime_service->queue_max_wait_ms = wait_ms;
                }
            }

            ii42_runtime_service->request_id++;
            request_id = ii42_runtime_service->request_id;
            ii42_runtime_service->requests++;
            ii42_runtime_service->last_request_at = GetCurrentTimestamp();
            ii42_runtime_service->response_error = false;
            ii42_runtime_service->completed_request_id = 0;
            ii42_runtime_service->result_len = 0;
            ii42_runtime_service->result_json[0] = '\0';
            ii42_runtime_service->error[0] = '\0';
            strlcpy(
                ii42_runtime_service->model_path,
                model_path,
                sizeof(ii42_runtime_service->model_path)
            );
            memcpy(ii42_runtime_service->query_text, query_text, query_len);
            ii42_runtime_service->query_text[query_len] = '\0';
            ii42_runtime_service->query_len = query_len;
            ii42_runtime_service->request_pending = true;
            SpinLockRelease(&ii42_runtime_service->mutex);
            break;
        }

        if (!queued_wait_recorded)
        {
            ii42_runtime_service->queue_waits++;
            queued_wait_recorded = true;
        }
        SpinLockRelease(&ii42_runtime_service->mutex);

        if (
            ii42_monotonic_ms() - wait_started_ms >
            II42_RUNTIME_SERVICE_QUEUE_TIMEOUT_MS
        )
        {
            SpinLockAcquire(&ii42_runtime_service->mutex);
            ii42_runtime_service->queue_timeouts++;
            SpinLockRelease(&ii42_runtime_service->mutex);
            ereport(
                ERROR,
                (errmsg("timed out waiting for ii42 SAE runtime service"))
            );
        }
        pg_usleep(1000L);
    }

    started_ms = ii42_monotonic_ms();
    for (;;)
    {
        bool ready;
        bool is_error;
        Size result_len;

        CHECK_FOR_INTERRUPTS();
        SpinLockAcquire(&ii42_runtime_service->mutex);
        ready = ii42_runtime_service->response_ready &&
            ii42_runtime_service->completed_request_id == request_id;
        if (ready)
        {
            is_error = ii42_runtime_service->response_error;
            if (is_error)
            {
                error_message = pstrdup(ii42_runtime_service->error);
            }
            else
            {
                result_len = ii42_runtime_service->result_len;
                result_json = palloc(result_len + 1);
                memcpy(
                    result_json,
                    ii42_runtime_service->result_json,
                    result_len
                );
                result_json[result_len] = '\0';
            }
            ii42_runtime_service->response_ready = false;
            ii42_runtime_service->response_error = false;
            SpinLockRelease(&ii42_runtime_service->mutex);
            break;
        }
        SpinLockRelease(&ii42_runtime_service->mutex);

        if (
            ii42_monotonic_ms() - started_ms >
            II42_RUNTIME_SERVICE_RESPONSE_TIMEOUT_MS
        )
        {
            ereport(ERROR, (errmsg("ii42 SAE runtime service timed out")));
        }
        pg_usleep(1000L);
    }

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

    PG_RETURN_DATUM(DirectFunctionCall1(
        jsonb_in,
        CStringGetDatum(result_json)
    ));
}

PGDLLEXPORT void
ii42_runtime_worker_main(Datum main_arg)
{
    BackgroundWorkerUnblockSignals();
    BackgroundWorkerInitializeConnectionByOid(
        Template1DbOid,
        BOOTSTRAP_SUPERUSERID,
        BGWORKER_BYPASS_ALLOWCONN | BGWORKER_BYPASS_ROLELOGINCHECK
    );

    if (ii42_runtime_service_available())
    {
        SpinLockAcquire(&ii42_runtime_service->mutex);
        ii42_runtime_service->worker_started = true;
        ii42_runtime_service->worker_ready = true;
        ii42_runtime_service->worker_pid = MyProcPid;
        ii42_runtime_service->worker_started_at = GetCurrentTimestamp();
        snprintf(
            ii42_runtime_service->provider,
            sizeof(ii42_runtime_service->provider),
            "auto"
        );
        snprintf(
            ii42_runtime_service->active_provider,
            sizeof(ii42_runtime_service->active_provider),
            "cpu"
        );
        SpinLockRelease(&ii42_runtime_service->mutex);
    }

    for (;;)
    {
        bool has_request = false;
        uint64 request_id = 0;
        char model_path[MAXPGPATH];
        char *query_text = NULL;
        char *result_json = NULL;
        char error_message[II42_RUNTIME_SERVICE_ERROR_MAX_BYTES];
        bool started_xact = false;
        bool pushed_snapshot = false;

        CHECK_FOR_INTERRUPTS();
        if (!ii42_runtime_service_available())
        {
            pg_usleep(10000L);
            continue;
        }

        error_message[0] = '\0';
        SpinLockAcquire(&ii42_runtime_service->mutex);
        if (ii42_runtime_service->request_pending &&
            !ii42_runtime_service->request_processing)
        {
            Size query_len = ii42_runtime_service->query_len;

            has_request = true;
            request_id = ii42_runtime_service->request_id;
            strlcpy(model_path, ii42_runtime_service->model_path,
                sizeof(model_path));
            query_text = palloc(query_len + 1);
            memcpy(query_text, ii42_runtime_service->query_text, query_len);
            query_text[query_len] = '\0';
            ii42_runtime_service->request_pending = false;
            ii42_runtime_service->request_processing = true;
        }
        SpinLockRelease(&ii42_runtime_service->mutex);

        if (!has_request)
        {
            pg_usleep(1000L);
            continue;
        }

#ifdef II42_ENABLE_ONNXRUNTIME
        StartTransactionCommand();
        started_xact = true;
        PushActiveSnapshot(GetTransactionSnapshot());
        pushed_snapshot = true;
        PG_TRY();
        {
            result_json = ii42_onnxruntime_query_atoms_json(
                model_path,
                query_text
            );
            if (strlen(result_json) >= II42_RUNTIME_SERVICE_RESULT_MAX_BYTES)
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
                MemoryContext old_context;

                /*
                 * The ONNX helper runs inside the worker transaction and its
                 * StringInfo is allocated in the current transaction context.
                 * Copy it before CommitTransactionCommand() resets that
                 * context; otherwise the shared response copy can read freed
                 * memory and crash the runtime background worker.
                 */
                old_context = MemoryContextSwitchTo(TopMemoryContext);
                result_json = pstrdup(result_json);
                MemoryContextSwitchTo(old_context);
            }
            PopActiveSnapshot();
            pushed_snapshot = false;
            CommitTransactionCommand();
            started_xact = false;
        }
        PG_CATCH();
        {
            ErrorData *edata;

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
            snprintf(
                error_message,
                sizeof(error_message),
                "%s",
                edata->message ? edata->message : "unknown runtime error"
            );
            FreeErrorData(edata);
            result_json = NULL;
        }
        PG_END_TRY();
#else
        snprintf(
            error_message,
            sizeof(error_message),
            "ii42 was built without ONNX Runtime CPU support"
        );
#endif

        ii42_runtime_service_store_response(
            request_id,
            result_json,
            error_message[0] == '\0' ? NULL : error_message
        );
        if (query_text != NULL)
        {
            pfree(query_text);
        }
        if (result_json != NULL)
        {
            pfree(result_json);
        }
    }
}

PG_FUNCTION_INFO_V1(ii42_onnxruntime_cache_clear);
Datum
ii42_onnxruntime_cache_clear(PG_FUNCTION_ARGS)
{
#ifndef II42_ENABLE_ONNXRUNTIME
    PG_RETURN_BOOL(false);
#else
    const OrtApi *ort;

    ort = ii42_ort_api();
    ii42_ort_cache_release_all(ort);
    PG_RETURN_BOOL(true);
#endif
}

PG_FUNCTION_INFO_V1(ii42_onnxruntime_cache_state);
Datum
ii42_onnxruntime_cache_state(PG_FUNCTION_ARGS)
{
#ifndef II42_ENABLE_ONNXRUNTIME
    PG_RETURN_DATUM(DirectFunctionCall1(jsonb_in, CStringGetDatum(psprintf(
        "{\"enabled\":false,\"has_session\":false,"
        "\"configured_max_sessions\":%d}",
        ii42_onnxruntime_session_cache_size))));
#else
    StringInfoData json;
    int recent_index = -1;

    for (int i = 0; i < ii42_ort_session_cache.entry_count; i++)
    {
        if (recent_index < 0
            || ii42_ort_session_cache.entries[i].access_seq
                > ii42_ort_session_cache.entries[recent_index].access_seq)
        {
            recent_index = i;
        }
    }

    initStringInfo(&json);
    appendStringInfo(
        &json,
        "{\"enabled\":true,\"has_session\":%s,"
        "\"configured_max_sessions\":%d,\"cached_sessions\":%d,"
        "\"hits\":%llu,\"misses\":%llu,\"loads\":%llu,"
        "\"evictions\":%llu,\"errors\":%llu,"
        "\"last_load_ms\":%.3f,\"last_run_ms\":%.3f,"
        "\"last_atom_count\":%zu,\"loaded_at\":%lld,"
        "\"last_used_at\":%lld",
        ii42_ort_session_cache.entry_count > 0 ? "true" : "false",
        ii42_ort_effective_cache_size(),
        ii42_ort_session_cache.entry_count,
        (unsigned long long) ii42_ort_session_cache.hits,
        (unsigned long long) ii42_ort_session_cache.misses,
        (unsigned long long) ii42_ort_session_cache.loads,
        (unsigned long long) ii42_ort_session_cache.evictions,
        (unsigned long long) ii42_ort_error_count,
        ii42_ort_session_cache.last_load_ms,
        ii42_ort_session_cache.last_run_ms,
        ii42_ort_session_cache.last_atom_count,
        (long long) ii42_ort_session_cache.loaded_at,
        (long long) ii42_ort_session_cache.last_used_at);
    appendStringInfoString(&json, ",\"model_path\":");
    if (recent_index < 0)
    {
        appendStringInfoString(&json, "null");
    }
    else
    {
        ii42_append_json_string(
            &json,
            ii42_ort_session_cache.entries[recent_index].model_path);
    }
    appendStringInfoString(&json, ",\"encoder_path\":");
    if (recent_index < 0)
    {
        appendStringInfoString(&json, "null");
    }
    else
    {
        ii42_append_json_string(
            &json,
            ii42_ort_session_cache.entries[recent_index].encoder_path);
    }
    appendStringInfoString(&json, ",\"entries\":[");
    for (int i = 0; i < ii42_ort_session_cache.entry_count; i++)
    {
        Ii42OrtSessionCacheEntry *entry = &ii42_ort_session_cache.entries[i];

        if (i > 0)
        {
            appendStringInfoChar(&json, ',');
        }
        appendStringInfoString(&json, "{\"model_path\":");
        ii42_append_json_string(&json, entry->model_path);
        appendStringInfoString(&json, ",\"encoder_path\":");
        ii42_append_json_string(&json, entry->encoder_path);
        appendStringInfo(
            &json,
            ",\"last_load_ms\":%.3f,\"last_run_ms\":%.3f,"
            "\"last_atom_count\":%zu,\"loaded_at\":%lld,"
            "\"last_used_at\":%lld,\"access_seq\":%llu}",
            entry->last_load_ms,
            entry->last_run_ms,
            entry->last_atom_count,
            (long long) entry->loaded_at,
            (long long) entry->last_used_at,
            (unsigned long long) entry->access_seq);
    }
    appendStringInfoChar(&json, ']');
    appendStringInfoChar(&json, '}');

    PG_RETURN_DATUM(DirectFunctionCall1(jsonb_in, CStringGetDatum(json.data)));
#endif
}

PG_FUNCTION_INFO_V1(ii42_a150_model_manifest);
Datum
ii42_a150_model_manifest(PG_FUNCTION_ARGS)
{
    char *model_path;
    char *manifest_text;
    Datum manifest;

    if (PG_ARGISNULL(0))
    {
        ereport(ERROR, (errmsg("A150 model path is required")));
    }

    a150_require_superuser();
    model_path = text_to_cstring(PG_GETARG_TEXT_PP(0));
    manifest_text = a150_read_manifest_text(model_path, NULL);
    manifest = a150_manifest_jsonb_from_text(manifest_text);
    a150_validate_manifest(manifest, NULL, model_path);
    PG_RETURN_DATUM(manifest);
}

PG_FUNCTION_INFO_V1(ii42_model_artifact_json);
Datum
ii42_model_artifact_json(PG_FUNCTION_ARGS)
{
    char *model_path;
    char *artifact_key;
    char *manifest_text;
    Datum manifest;
    char *artifact_relpath;
    char *artifact_text;
    Datum artifact_json;

    if (PG_ARGISNULL(0) || PG_ARGISNULL(1))
    {
        ereport(ERROR, (errmsg("model path and artifact key are required")));
    }

    a150_require_superuser();
    model_path = text_to_cstring(PG_GETARG_TEXT_PP(0));
    artifact_key = text_to_cstring(PG_GETARG_TEXT_PP(1));
    if (artifact_key[0] == '\0')
    {
        ereport(ERROR, (errmsg("artifact key must not be empty")));
    }

    manifest_text = a150_read_manifest_text(model_path, NULL);
    manifest = a150_manifest_jsonb_from_text(manifest_text);
    a150_validate_manifest(manifest, NULL, model_path);
    artifact_relpath = a150_manifest_artifact_relpath(manifest, artifact_key);
    artifact_text = a150_read_artifact_text(
        model_path,
        artifact_key,
        artifact_relpath,
        NULL);
    artifact_json = a150_manifest_jsonb_from_text(artifact_text);
    PG_RETURN_DATUM(artifact_json);
}

PG_FUNCTION_INFO_V1(ii42_a150_model_create_table);
Datum
ii42_a150_model_create_table(PG_FUNCTION_ARGS)
{
    char *schema_name;
    char *table_name;
    char *quoted_schema;
    char *quoted_table;
    char *query;
    int spi_result;

    if (PG_ARGISNULL(0) || PG_ARGISNULL(1))
    {
        ereport(ERROR, (errmsg("schema name and table name are required")));
    }

    schema_name = text_to_cstring(PG_GETARG_TEXT_PP(0));
    table_name = text_to_cstring(PG_GETARG_TEXT_PP(1));
    if (schema_name[0] == '\0' || table_name[0] == '\0')
    {
        ereport(ERROR, (errmsg("schema name and table name must not be empty")));
    }

    quoted_schema = sae_quote_identifier(schema_name);
    quoted_table = sae_quote_identifier(table_name);
    query = psprintf(
        "CREATE TABLE IF NOT EXISTS %s.%s ("
        "model_id text PRIMARY KEY, "
        "model_path text NOT NULL, "
        "manifest jsonb NOT NULL, "
        "metadata jsonb NOT NULL DEFAULT '{}'::jsonb, "
        "manifest_fingerprint text NOT NULL, "
        "created_at timestamptz NOT NULL DEFAULT now())",
        quoted_schema,
        quoted_table);

    spi_result = SPI_connect();
    if (spi_result != SPI_OK_CONNECT)
    {
        ereport(ERROR, (errmsg("could not connect to SPI")));
    }
    spi_result = SPI_execute(query, false, 0);
    if (spi_result < 0)
    {
        SPI_finish();
        ereport(ERROR, (errmsg("could not create A150 model table")));
    }
    SPI_finish();
    PG_RETURN_VOID();
}

PG_FUNCTION_INFO_V1(ii42_a150_model_register);
Datum
ii42_a150_model_register(PG_FUNCTION_ARGS)
{
    Oid model_relation;
    text *model_id;
    char *model_path;
    char *relation_name;
    char *query;
    char *manifest_text;
    char *fingerprint;
    Size manifest_len;
    Datum manifest;
    Datum metadata = (Datum) 0;
    Oid argtypes[5] = {TEXTOID, TEXTOID, JSONBOID, JSONBOID, TEXTOID};
    Datum values[5];
    char nulls[5] = {' ', ' ', ' ', 'n', ' '};
    int spi_result;

    if (PG_ARGISNULL(0) || PG_ARGISNULL(1) || PG_ARGISNULL(2))
    {
        ereport(
            ERROR,
            (
                errmsg(
                    "model table, model id, and model path are required")
            )
        );
    }

    a150_require_superuser();
    model_relation = PG_GETARG_OID(0);
    model_id = PG_GETARG_TEXT_PP(1);
    model_path = text_to_cstring(PG_GETARG_TEXT_PP(2));
    if (VARSIZE_ANY_EXHDR(model_id) == 0)
    {
        ereport(ERROR, (errmsg("A150 model id must not be empty")));
    }
    if (!PG_ARGISNULL(3))
    {
        metadata = PG_GETARG_DATUM(3);
        nulls[3] = ' ';
    }

    manifest_text = a150_read_manifest_text(model_path, &manifest_len);
    manifest = a150_manifest_jsonb_from_text(manifest_text);
    a150_validate_manifest(manifest, model_id, model_path);
    fingerprint = a150_manifest_fingerprint(manifest_text, manifest_len);

    relation_name = sae_relation_name(model_relation);
    query = psprintf(
        "INSERT INTO %s("
        "model_id, model_path, manifest, metadata, manifest_fingerprint"
        ") VALUES ($1, $2, $3, COALESCE($4, '{}'::jsonb), $5) "
        "ON CONFLICT (model_id) DO UPDATE SET "
        "model_path = EXCLUDED.model_path, "
        "manifest = EXCLUDED.manifest, "
        "metadata = EXCLUDED.metadata, "
        "manifest_fingerprint = EXCLUDED.manifest_fingerprint, "
        "created_at = now()",
        relation_name);
    values[0] = PointerGetDatum(model_id);
    values[1] = CStringGetTextDatum(model_path);
    values[2] = manifest;
    values[3] = metadata;
    values[4] = CStringGetTextDatum(fingerprint);

    spi_result = SPI_connect();
    if (spi_result != SPI_OK_CONNECT)
    {
        ereport(ERROR, (errmsg("could not connect to SPI")));
    }
    spi_result = SPI_execute_with_args(
        query,
        5,
        argtypes,
        values,
        nulls,
        false,
        0);
    if (spi_result < 0)
    {
        SPI_finish();
        ereport(ERROR, (errmsg("could not register A150 model")));
    }
    SPI_finish();
    PG_RETURN_VOID();
}

PG_FUNCTION_INFO_V1(ii42_a150_model_list);
Datum
ii42_a150_model_list(PG_FUNCTION_ARGS)
{
    Oid model_relation;
    char *relation_name;
    char *query;
    int spi_result;
    ReturnSetInfo *rsinfo = (ReturnSetInfo *) fcinfo->resultinfo;
    TupleDesc tupdesc;
    Tuplestorestate *tupstore;
    MemoryContext oldcontext;

    if (PG_ARGISNULL(0))
    {
        ereport(ERROR, (errmsg("A150 model table is required")));
    }
    if (rsinfo == NULL || !IsA(rsinfo, ReturnSetInfo))
    {
        ereport(ERROR, (errmsg("set-valued function called in context "
                               "that cannot accept a set")));
    }
    if ((rsinfo->allowedModes & SFRM_Materialize) == 0)
    {
        ereport(ERROR, (errmsg("materialize mode is required")));
    }
    if (get_call_result_type(fcinfo, NULL, &tupdesc) != TYPEFUNC_COMPOSITE)
    {
        ereport(ERROR, (errmsg("could not resolve result record type")));
    }

    oldcontext = MemoryContextSwitchTo(rsinfo->econtext->ecxt_per_query_memory);
    tupdesc = BlessTupleDesc(CreateTupleDescCopy(tupdesc));
    tupstore = tuplestore_begin_heap(true, false, work_mem);
    rsinfo->returnMode = SFRM_Materialize;
    rsinfo->setResult = tupstore;
    rsinfo->setDesc = tupdesc;
    MemoryContextSwitchTo(oldcontext);

    model_relation = PG_GETARG_OID(0);
    relation_name = sae_relation_name(model_relation);
    query = psprintf(
        "SELECT model_id, model_path, manifest, metadata, "
        "manifest_fingerprint, created_at "
        "FROM %s ORDER BY model_id",
        relation_name);

    spi_result = SPI_connect();
    if (spi_result != SPI_OK_CONNECT)
    {
        ereport(ERROR, (errmsg("could not connect to SPI")));
    }
    spi_result = SPI_execute(query, true, 0);
    if (spi_result < 0)
    {
        SPI_finish();
        ereport(ERROR, (errmsg("could not list A150 models")));
    }

    for (uint64 i = 0; i < SPI_processed; i++)
    {
        Datum values[A150_MODEL_LIST_COLS];
        bool nulls[A150_MODEL_LIST_COLS] = {false};
        bool isnull = false;

        for (int col = 0; col < A150_MODEL_LIST_COLS; col++)
        {
            values[col] = SPI_getbinval(
                SPI_tuptable->vals[i],
                SPI_tuptable->tupdesc,
                col + 1,
                &isnull);
            nulls[col] = isnull;
        }
        tuplestore_putvalues(tupstore, tupdesc, values, nulls);
    }
    SPI_finish();
    return (Datum) 0;
}

static bool
sae_tid_for_doc_ord(const SaeTidMap *map, uint32 doc_ord, Datum *datum_out)
{
    ItemPointer src;
    ItemPointerData *copy;

    if (map->datums == NULL || doc_ord >= (uint32) map->count)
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
sae_doc_visible(const SaeTidMap *map, uint32 doc_ord)
{
    if (map == NULL || map->datums == NULL)
    {
        return true;
    }
    if (doc_ord >= (uint32) map->count)
    {
        return false;
    }
    if (map->nulls != NULL && map->nulls[doc_ord])
    {
        return false;
    }
    return true;
}

static void
sae_emit_row(
    Tuplestorestate *tupstore,
    TupleDesc tupdesc,
    const SaePayload *payload,
    const SaeQueryRow *query,
    const SaeQueryResult *result,
    const SaeTidMap *tid_map,
    uint32 rank,
    uint64 memory_bytes)
{
    const SaeScoreRow *row = &result->rows[rank];
    Datum values[SBMX_RESULT_COLS];
    bool nulls[SBMX_RESULT_COLS] = {false};
    Datum tid_datum;

    values[0] = CStringGetTextDatum(query->query_id);
    values[1] = Int32GetDatum((int32) rank + 1);
    if (sae_tid_for_doc_ord(tid_map, row->doc_ord, &tid_datum))
    {
        values[2] = tid_datum;
    }
    else
    {
        nulls[2] = true;
        values[2] = (Datum) 0;
    }
    values[3] = Int32GetDatum((int32) row->doc_ord);
    values[4] = CStringGetTextDatum(payload->docs[row->doc_ord].document_id);
    values[5] = Float8GetDatum(row->score);
    values[6] = Int32GetDatum((int32) result->trace.opened_blocks);
    values[7] = Int32GetDatum((int32) result->trace.opened_docs);
    values[8] = Int32GetDatum((int32) result->trace.scored_docs);
    values[9] = Int64GetDatum((int64) result->trace.block_entry_visits);
    values[10] = Int64GetDatum((int64) result->trace.block_entry_binary_steps);
    values[11] = Int64GetDatum((int64) result->trace.posting_slice_hits);
    values[12] = Int64GetDatum((int64) result->trace.decoded_postings);
    values[13] = Int64GetDatum((int64) memory_bytes);
    tuplestore_putvalues(tupstore, tupdesc, values, nulls);
}

static void
sae_emit_generation_row(
    Tuplestorestate *tupstore,
    TupleDesc tupdesc,
    const SaeQueryResult *result,
    const SaeTidMap *tid_map,
    uint32 rank,
    uint64 memory_bytes)
{
    const SaeScoreRow *row = &result->rows[rank];
    Datum values[SBMX_GENERATION_RESULT_COLS];
    bool nulls[SBMX_GENERATION_RESULT_COLS] = {false};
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
    values[4] = Int32GetDatum((int32) result->trace.opened_blocks);
    values[5] = Int32GetDatum((int32) result->trace.opened_docs);
    values[6] = Int32GetDatum((int32) result->trace.scored_docs);
    values[7] = Int64GetDatum((int64) result->trace.block_entry_visits);
    values[8] = Int64GetDatum((int64) result->trace.block_entry_binary_steps);
    values[9] = Int64GetDatum((int64) result->trace.posting_slice_hits);
    values[10] = Int64GetDatum((int64) result->trace.decoded_postings);
    values[11] = Int64GetDatum((int64) memory_bytes);
    tuplestore_putvalues(tupstore, tupdesc, values, nulls);
}

static void
sae_emit_candidate_row(
    Tuplestorestate *tupstore,
    TupleDesc tupdesc,
    const SaePayload *payload,
    const SaeEvidenceResidentPayload *resident,
    const SaeCandidateResult *result,
    const SaeTidMap *tid_map,
    uint32 rank,
    uint64 memory_bytes,
    bool include_doc_id)
{
    const SaeScoreRow *row = &result->rows[rank];
    Datum values[SBMX_CANDIDATE_WITH_ID_RESULT_COLS];
    bool nulls[SBMX_CANDIDATE_WITH_ID_RESULT_COLS] = {false};
    Datum tid_datum;
    uint32 score_col = include_doc_id ? 4u : 3u;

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
    if (include_doc_id)
    {
        const char *document_id = NULL;
        Datum document_id_datum;

        if (payload != NULL && row->doc_ord < payload->doc_count)
        {
            document_id = payload->docs[row->doc_ord].document_id;
        }
        if (document_id != NULL && document_id[0] != '\0')
        {
            values[3] = CStringGetTextDatum(document_id);
        }
        else if (
            resident != NULL &&
            sae_resident_doc_id_datum(
                resident,
                row->doc_ord,
                &document_id_datum))
        {
            values[3] = document_id_datum;
        }
        else
        {
            nulls[3] = true;
            values[3] = (Datum) 0;
        }
    }
    values[score_col] = Float8GetDatum(row->score);
    values[score_col + 1u] =
        Int32GetDatum((int32) result->trace.selected_terms);
    values[score_col + 2u] =
        Int32GetDatum((int32) result->trace.candidate_docs);
    values[score_col + 3u] =
        Int32GetDatum((int32) result->trace.scored_docs);
    values[score_col + 4u] = Int64GetDatum(
        (int64) result->trace.generator_entry_visits);
    values[score_col + 5u] = Int64GetDatum(
        (int64) result->trace.generator_decoded_postings);
    values[score_col + 6u] =
        Int64GetDatum((int64) result->trace.candidate_postings);
    values[score_col + 7u] =
        Int64GetDatum((int64) result->trace.rerank_binary_steps);
    values[score_col + 8u] =
        Int64GetDatum((int64) result->trace.rerank_slice_hits);
    values[score_col + 9u] =
        Int64GetDatum((int64) result->trace.rerank_score_terms);
    values[score_col + 10u] =
        Int64GetDatum((int64) result->trace.rerank_doc_terms);
    values[score_col + 11u] = Int64GetDatum((int64) memory_bytes);
    tuplestore_putvalues(tupstore, tupdesc, values, nulls);
}

static void
ubmx_payload_error(const char *message)
{
    ereport(ERROR, (errmsg("invalid unified BM25+SAE payload: %s", message)));
}

static uint64
ubmx_payload_memory_bytes(const UbmxPayload *payload)
{
    uint64 total = 0;

    total += (uint64) payload->doc_count * sizeof(*payload->docs);
    total += ((uint64) payload->max_global_dim_id + 1u)
        * sizeof(*payload->dim_sources);
    total += ((uint64) payload->doc_count + 1u)
        * sizeof(*payload->doc_vector_starts);
    total += (uint64) payload->doc_vector_pair_count
        * sizeof(*payload->doc_vectors);
    total += ((uint64) payload->max_global_dim_id + 2u)
        * sizeof(*payload->impact_head_starts);
    total += (uint64) payload->impact_head_pair_count
        * sizeof(*payload->impact_heads);
    total += (uint64) payload->query_count * sizeof(*payload->queries);
    for (uint32 i = 0; i < payload->query_count; i++)
    {
        const UbmxQueryRow *query = &payload->queries[i];

        total += strlen(query->query_id) + 1u;
        total += (uint64) query->dim_count * sizeof(*query->dims);
        total += (uint64) query->expected_count * sizeof(*query->expected);
    }
    return total;
}

static int
ubmx_compare_score_part(const void *left_ptr, const void *right_ptr)
{
    const UbmxScorePart *left = (const UbmxScorePart *) left_ptr;
    const UbmxScorePart *right = (const UbmxScorePart *) right_ptr;

    if (left->final_score > right->final_score)
    {
        return -1;
    }
    if (left->final_score < right->final_score)
    {
        return 1;
    }
    if (
        ubmx_sort_payload->docs[left->doc_ord].tie_ord
        < ubmx_sort_payload->docs[right->doc_ord].tie_ord)
    {
        return -1;
    }
    if (
        ubmx_sort_payload->docs[left->doc_ord].tie_ord
        > ubmx_sort_payload->docs[right->doc_ord].tie_ord)
    {
        return 1;
    }
    return 0;
}

static int
ubmx_compare_candidate_score(const void *left_ptr, const void *right_ptr)
{
    const UbmxCandidateScore *left = (const UbmxCandidateScore *) left_ptr;
    const UbmxCandidateScore *right = (const UbmxCandidateScore *) right_ptr;

    if (left->score > right->score)
    {
        return -1;
    }
    if (left->score < right->score)
    {
        return 1;
    }
    if (
        ubmx_sort_payload->docs[left->doc_ord].tie_ord
        < ubmx_sort_payload->docs[right->doc_ord].tie_ord)
    {
        return -1;
    }
    if (
        ubmx_sort_payload->docs[left->doc_ord].tie_ord
        > ubmx_sort_payload->docs[right->doc_ord].tie_ord)
    {
        return 1;
    }
    return 0;
}

static int
ubmx_compare_query_dim_weight(const void *left_ptr, const void *right_ptr)
{
    const UbmxQueryDim *left = (const UbmxQueryDim *) left_ptr;
    const UbmxQueryDim *right = (const UbmxQueryDim *) right_ptr;
    double left_abs = fabs((double) left->query_weight);
    double right_abs = fabs((double) right->query_weight);

    if (left_abs > right_abs)
    {
        return -1;
    }
    if (left_abs < right_abs)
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

static float4
ubmx_dimension_head_impact(const UbmxPayload *payload, uint32 dim)
{
    uint32 start;
    uint32 end;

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

static int
ubmx_compare_query_dim_head(const void *left_ptr, const void *right_ptr)
{
    const UbmxQueryDim *left = (const UbmxQueryDim *) left_ptr;
    const UbmxQueryDim *right = (const UbmxQueryDim *) right_ptr;
    float4 left_impact = ubmx_dimension_head_impact(
        ubmx_sort_payload,
        left->global_dim_id);
    float4 right_impact = ubmx_dimension_head_impact(
        ubmx_sort_payload,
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

static UbmxPayload *
ubmx_load_payload_data(const uint8 *data, Size len)
{
    SaeCursor cursor;
    UbmxPayload *payload = palloc0(sizeof(*payload));
    const uint8 *magic;
    uint32 version;
    uint32 previous_start = 0;

    cursor.data = data;
    cursor.len = len;
    cursor.pos = 0;
    magic = sae_read_bytes(&cursor, SBMX_MAGIC_LEN);
    if (memcmp(magic, UBMX_UNIFIED_MAGIC, SBMX_MAGIC_LEN) != 0)
    {
        ubmx_payload_error("bad unified payload magic");
    }
    version = sae_read_u32(&cursor);
    if (version != UBMX_UNIFIED_VERSION)
    {
        ubmx_payload_error("unsupported unified payload version");
    }

    payload->top_k = sae_read_u32(&cursor);
    payload->doc_count = sae_read_u32(&cursor);
    payload->query_count = sae_read_u32(&cursor);
    payload->max_global_dim_id = sae_read_u32(&cursor);
    payload->doc_vector_pair_count = sae_read_u32(&cursor);
    payload->impact_head_pair_count = sae_read_u32(&cursor);
    payload->query_dim_count = sae_read_u32(&cursor);
    payload->expected_count = sae_read_u32(&cursor);
    payload->sae_active_dims = sae_read_u32(&cursor);
    payload->sae_postings_per_dim = sae_read_u32(&cursor);
    payload->bm25_active_terms = sae_read_u32(&cursor);
    payload->bm25_postings_per_term = sae_read_u32(&cursor);
    payload->bm25_candidate_k = sae_read_u32(&cursor);
    payload->bm25_weight = sae_read_f32(&cursor);
    payload->sae_weight = sae_read_f32(&cursor);

    payload->docs = palloc0((Size) payload->doc_count * sizeof(*payload->docs));
    for (uint32 i = 0; i < payload->doc_count; i++)
    {
        uint32 doc_ord = sae_read_u32(&cursor);

        if (doc_ord >= payload->doc_count)
        {
            ubmx_payload_error("doc_ord out of range");
        }
        payload->docs[doc_ord].doc_ord = doc_ord;
        payload->docs[doc_ord].tie_ord = sae_read_u32(&cursor);
    }

    payload->dim_sources = palloc0(
        ((Size) payload->max_global_dim_id + 1u)
        * sizeof(*payload->dim_sources));
    for (uint32 i = 0; i <= payload->max_global_dim_id; i++)
    {
        payload->dim_sources[i] = (uint8) sae_read_u8(&cursor);
    }

    payload->doc_vector_starts = palloc0(
        ((Size) payload->doc_count + 1u)
        * sizeof(*payload->doc_vector_starts));
    previous_start = 0;
    for (uint32 i = 0; i <= payload->doc_count; i++)
    {
        uint32 start = sae_read_u32(&cursor);

        if (start < previous_start || start > payload->doc_vector_pair_count)
        {
            ubmx_payload_error("doc-vector start out of bounds");
        }
        payload->doc_vector_starts[i] = start;
        previous_start = start;
    }
    payload->doc_vectors = palloc0(
        (Size) payload->doc_vector_pair_count * sizeof(*payload->doc_vectors));
    for (uint32 i = 0; i < payload->doc_vector_pair_count; i++)
    {
        payload->doc_vectors[i].global_dim_id = sae_read_u32(&cursor);
        payload->doc_vectors[i].impact = sae_read_f32(&cursor);
        if (payload->doc_vectors[i].global_dim_id > payload->max_global_dim_id)
        {
            ubmx_payload_error("doc-vector dimension out of range");
        }
    }

    payload->impact_head_starts = palloc0(
        ((Size) payload->max_global_dim_id + 2u)
        * sizeof(*payload->impact_head_starts));
    previous_start = 0;
    for (uint32 i = 0; i <= payload->max_global_dim_id + 1u; i++)
    {
        uint32 start = sae_read_u32(&cursor);

        if (start < previous_start || start > payload->impact_head_pair_count)
        {
            ubmx_payload_error("impact-head start out of bounds");
        }
        payload->impact_head_starts[i] = start;
        previous_start = start;
    }
    payload->impact_heads = palloc0(
        (Size) payload->impact_head_pair_count
        * sizeof(*payload->impact_heads));
    for (uint32 i = 0; i < payload->impact_head_pair_count; i++)
    {
        payload->impact_heads[i].doc_ord = sae_read_u32(&cursor);
        payload->impact_heads[i].impact = sae_read_f32(&cursor);
        if (payload->impact_heads[i].doc_ord >= payload->doc_count)
        {
            ubmx_payload_error("impact-head doc_ord out of range");
        }
    }

    payload->queries = palloc0(
        (Size) payload->query_count * sizeof(*payload->queries));
    for (uint32 i = 0; i < payload->query_count; i++)
    {
        UbmxQueryRow *query = &payload->queries[i];

        query->query_id = sae_read_string(&cursor);
        query->dim_count = sae_read_u32(&cursor);
        query->expected_count = sae_read_u32(&cursor);
        query->dims = palloc0((Size) query->dim_count * sizeof(*query->dims));
        query->expected = palloc0(
            (Size) query->expected_count * sizeof(*query->expected));
        for (uint32 j = 0; j < query->dim_count; j++)
        {
            query->dims[j].global_dim_id = sae_read_u32(&cursor);
            query->dims[j].query_weight = sae_read_f32(&cursor);
            if (query->dims[j].global_dim_id > payload->max_global_dim_id)
            {
                ubmx_payload_error("query dimension out of range");
            }
        }
        for (uint32 j = 0; j < query->expected_count; j++)
        {
            query->expected[j].doc_ord = sae_read_u32(&cursor);
            query->expected[j].score = sae_read_f32(&cursor);
            if (query->expected[j].doc_ord >= payload->doc_count)
            {
                ubmx_payload_error("expected doc_ord out of range");
            }
        }
    }
    if (cursor.pos != cursor.len)
    {
        ubmx_payload_error("payload has trailing bytes");
    }
    return payload;
}

static UbmxPayload *
ubmx_load_payload(bytea *raw_generation)
{
    return ubmx_load_payload_data(
        (const uint8 *) VARDATA_ANY(raw_generation),
        VARSIZE_ANY_EXHDR(raw_generation));
}

static void
ubmx_add_candidate_doc(
    uint32 doc_ord,
    bool *seen,
    uint32 *docs,
    uint32 *count)
{
    if (!seen[doc_ord])
    {
        seen[doc_ord] = true;
        docs[*count] = doc_ord;
        (*count)++;
    }
}

static uint32
ubmx_collect_sae_dims(
    const UbmxPayload *payload,
    const UbmxQueryRow *query,
    UbmxQueryDim *selected)
{
    uint32 count = 0;

    for (uint32 i = 0; i < query->dim_count; i++)
    {
        uint32 dim = query->dims[i].global_dim_id;

        if (payload->dim_sources[dim] == UBMX_SOURCE_SAE)
        {
            selected[count++] = query->dims[i];
        }
    }
    qsort(selected, count, sizeof(*selected), ubmx_compare_query_dim_weight);
    if (payload->sae_active_dims > 0u && payload->sae_active_dims < count)
    {
        count = payload->sae_active_dims;
    }
    return count;
}

static uint32
ubmx_collect_bm25_dims(
    const UbmxPayload *payload,
    const UbmxQueryRow *query,
    UbmxQueryDim *selected)
{
    uint32 count = 0;

    for (uint32 i = 0; i < query->dim_count; i++)
    {
        uint32 dim = query->dims[i].global_dim_id;

        if (payload->dim_sources[dim] == UBMX_SOURCE_BM25)
        {
            selected[count++] = query->dims[i];
        }
    }
    ubmx_sort_payload = payload;
    qsort(selected, count, sizeof(*selected), ubmx_compare_query_dim_head);
    if (payload->bm25_active_terms > 0u && payload->bm25_active_terms < count)
    {
        count = payload->bm25_active_terms;
    }
    return count;
}

static void
ubmx_collect_sae_candidates(
    const UbmxPayload *payload,
    const UbmxQueryRow *query,
    bool *seen,
    uint32 *docs,
    uint32 *count,
    UbmxQueryTrace *trace)
{
    UbmxQueryDim *selected = palloc0(
        (Size) query->dim_count * sizeof(*selected));
    uint32 selected_count = ubmx_collect_sae_dims(payload, query, selected);

    trace->selected_sae_terms = selected_count;
    for (uint32 i = 0; i < selected_count; i++)
    {
        uint32 dim = selected[i].global_dim_id;
        uint32 start = payload->impact_head_starts[dim];
        uint32 end = payload->impact_head_starts[dim + 1u];
        uint32 item_count = end - start;

        if (item_count > payload->sae_postings_per_dim)
        {
            item_count = payload->sae_postings_per_dim;
        }
        for (uint32 j = 0; j < item_count; j++)
        {
            const UbmxImpactHeadPair *pair =
                &payload->impact_heads[start + j];

            trace->sae_postings++;
            ubmx_add_candidate_doc(pair->doc_ord, seen, docs, count);
        }
    }
    pfree(selected);
}

static void
ubmx_collect_bm25_candidates(
    const UbmxPayload *payload,
    const UbmxQueryRow *query,
    bool *seen,
    uint32 *docs,
    uint32 *count,
    UbmxQueryTrace *trace)
{
    double *scores = palloc0((Size) payload->doc_count * sizeof(*scores));
    bool *touched = palloc0((Size) payload->doc_count * sizeof(*touched));
    uint32 *touched_docs = palloc0(
        (Size) payload->doc_count * sizeof(*touched_docs));
    UbmxQueryDim *selected = palloc0(
        (Size) query->dim_count * sizeof(*selected));
    UbmxCandidateScore *ranked;
    uint32 touched_count = 0;
    uint32 ranked_count = 0;
    uint32 selected_count = ubmx_collect_bm25_dims(payload, query, selected);

    trace->bm25_terms = selected_count;
    for (uint32 i = 0; i < selected_count; i++)
    {
        uint32 dim = selected[i].global_dim_id;
        uint32 start = payload->impact_head_starts[dim];
        uint32 end = payload->impact_head_starts[dim + 1u];
        uint32 item_count = end - start;

        if (item_count > payload->bm25_postings_per_term)
        {
            item_count = payload->bm25_postings_per_term;
        }
        for (uint32 j = 0; j < item_count; j++)
        {
            const UbmxImpactHeadPair *pair =
                &payload->impact_heads[start + j];

            trace->bm25_postings++;
            if (!touched[pair->doc_ord])
            {
                touched[pair->doc_ord] = true;
                touched_docs[touched_count++] = pair->doc_ord;
            }
            scores[pair->doc_ord] +=
                (double) selected[i].query_weight * (double) pair->impact;
        }
    }
    trace->bm25_docs_touched = touched_count;
    ranked = palloc0((Size) touched_count * sizeof(*ranked));
    for (uint32 i = 0; i < touched_count; i++)
    {
        uint32 doc_ord = touched_docs[i];

        if (scores[doc_ord] > 0.0)
        {
            ranked[ranked_count].doc_ord = doc_ord;
            ranked[ranked_count].score = scores[doc_ord];
            ranked_count++;
        }
    }
    ubmx_sort_payload = payload;
    qsort(ranked, ranked_count, sizeof(*ranked), ubmx_compare_candidate_score);
    if (ranked_count > payload->bm25_candidate_k)
    {
        ranked_count = payload->bm25_candidate_k;
    }
    for (uint32 i = 0; i < ranked_count; i++)
    {
        ubmx_add_candidate_doc(ranked[i].doc_ord, seen, docs, count);
    }
    pfree(ranked);
    pfree(selected);
    pfree(touched_docs);
    pfree(touched);
    pfree(scores);
}

static void
ubmx_score_doc_sources(
    const UbmxPayload *payload,
    const UbmxQueryRow *query,
    uint32 doc_ord,
    double *bm25_score,
    double *sae_score,
    UbmxQueryTrace *trace)
{
    uint32 doc_index = payload->doc_vector_starts[doc_ord];
    uint32 doc_end = payload->doc_vector_starts[doc_ord + 1u];
    uint32 query_index = 0;

    *bm25_score = 0.0;
    *sae_score = 0.0;
    while (doc_index < doc_end && query_index < query->dim_count)
    {
        const UbmxDocVectorPair *pair = &payload->doc_vectors[doc_index];
        const UbmxQueryDim *dim = &query->dims[query_index];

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
            double contribution =
                (double) dim->query_weight * (double) pair->impact;

            if (payload->dim_sources[pair->global_dim_id] == UBMX_SOURCE_BM25)
            {
                *bm25_score += contribution;
            }
            else if (
                payload->dim_sources[pair->global_dim_id] == UBMX_SOURCE_SAE)
            {
                *sae_score += contribution;
            }
            trace->rerank_score_terms++;
            doc_index++;
            query_index++;
        }
    }
}

static UbmxQueryResult
ubmx_run_query(
    const UbmxPayload *payload,
    const UbmxQueryRow *query,
    const SaeTidMap *visible_map)
{
    bool *sae_seen = palloc0((Size) payload->doc_count * sizeof(*sae_seen));
    bool *bm25_seen = palloc0((Size) payload->doc_count * sizeof(*bm25_seen));
    bool *candidate_seen = palloc0(
        (Size) payload->doc_count * sizeof(*candidate_seen));
    uint32 *sae_docs = palloc0((Size) payload->doc_count * sizeof(*sae_docs));
    uint32 *bm25_docs = palloc0((Size) payload->doc_count * sizeof(*bm25_docs));
    uint32 *candidate_docs = palloc0(
        (Size) payload->doc_count * sizeof(*candidate_docs));
    UbmxScorePart *scores = palloc0(
        (Size) payload->doc_count * sizeof(*scores));
    UbmxQueryResult result;
    uint32 sae_count = 0;
    uint32 bm25_count = 0;
    uint32 candidate_count = 0;
    uint32 scored_count = 0;
    double max_bm25 = 0.0;
    double max_sae = 0.0;

    memset(&result, 0, sizeof(result));
    result.trace.query_terms = query->dim_count;
    ubmx_collect_sae_candidates(
        payload,
        query,
        sae_seen,
        sae_docs,
        &sae_count,
        &result.trace);
    ubmx_collect_bm25_candidates(
        payload,
        query,
        bm25_seen,
        bm25_docs,
        &bm25_count,
        &result.trace);
    for (uint32 i = 0; i < sae_count; i++)
    {
        ubmx_add_candidate_doc(
            sae_docs[i],
            candidate_seen,
            candidate_docs,
            &candidate_count);
    }
    for (uint32 i = 0; i < bm25_count; i++)
    {
        if (sae_seen[bm25_docs[i]])
        {
            result.trace.candidate_overlap_docs++;
        }
        ubmx_add_candidate_doc(
            bm25_docs[i],
            candidate_seen,
            candidate_docs,
            &candidate_count);
    }
    result.trace.sae_candidate_docs = sae_count;
    result.trace.bm25_candidate_docs = bm25_count;
    result.trace.candidate_docs = candidate_count;

    for (uint32 i = 0; i < candidate_count; i++)
    {
        uint32 doc_ord = candidate_docs[i];

        if (!sae_doc_visible(visible_map, doc_ord))
        {
            continue;
        }
        scores[scored_count].doc_ord = doc_ord;
        ubmx_score_doc_sources(
            payload,
            query,
            doc_ord,
            &scores[scored_count].bm25_score,
            &scores[scored_count].sae_score,
            &result.trace);
        if (scores[scored_count].bm25_score > max_bm25)
        {
            max_bm25 = scores[scored_count].bm25_score;
        }
        if (scores[scored_count].sae_score > max_sae)
        {
            max_sae = scores[scored_count].sae_score;
        }
        scored_count++;
    }
    for (uint32 i = 0; i < scored_count; i++)
    {
        if (max_bm25 > 0.0)
        {
            scores[i].final_score +=
                (double) payload->bm25_weight
                * scores[i].bm25_score / max_bm25;
        }
        if (max_sae > 0.0)
        {
            scores[i].final_score +=
                (double) payload->sae_weight
                * scores[i].sae_score / max_sae;
        }
    }
    ubmx_sort_payload = payload;
    qsort(scores, scored_count, sizeof(*scores), ubmx_compare_score_part);
    result.rows = scores;
    result.row_count = scored_count < payload->top_k
        ? scored_count
        : payload->top_k;
    result.trace.scored_docs = scored_count;

    pfree(candidate_docs);
    pfree(bm25_docs);
    pfree(sae_docs);
    pfree(candidate_seen);
    pfree(bm25_seen);
    pfree(sae_seen);
    return result;
}

static void
ubmx_emit_row(
    Tuplestorestate *tupstore,
    TupleDesc tupdesc,
    const UbmxQueryRow *query,
    const UbmxQueryResult *result,
    const SaeTidMap *tid_map,
    uint32 rank,
    uint64 memory_bytes)
{
    const UbmxScorePart *row = &result->rows[rank];
    Datum values[UBMX_RESULT_COLS];
    bool nulls[UBMX_RESULT_COLS] = {false};
    Datum tid_datum;

    values[0] = CStringGetTextDatum(query->query_id);
    values[1] = Int32GetDatum((int32) rank + 1);
    if (sae_tid_for_doc_ord(tid_map, row->doc_ord, &tid_datum))
    {
        values[2] = tid_datum;
    }
    else
    {
        nulls[2] = true;
        values[2] = (Datum) 0;
    }
    values[3] = Int32GetDatum((int32) row->doc_ord);
    values[4] = Float8GetDatum(row->final_score);
    values[5] = Int32GetDatum((int32) result->trace.selected_sae_terms);
    values[6] = Int32GetDatum((int32) result->trace.bm25_terms);
    values[7] = Int32GetDatum((int32) result->trace.sae_candidate_docs);
    values[8] = Int32GetDatum((int32) result->trace.bm25_candidate_docs);
    values[9] = Int32GetDatum((int32) result->trace.candidate_overlap_docs);
    values[10] = Int32GetDatum((int32) result->trace.candidate_docs);
    values[11] = Int32GetDatum((int32) result->trace.scored_docs);
    values[12] = Int64GetDatum((int64) result->trace.sae_postings);
    values[13] = Int64GetDatum((int64) result->trace.bm25_postings);
    values[14] = Int64GetDatum((int64) result->trace.bm25_docs_touched);
    values[15] = Int64GetDatum((int64) result->trace.rerank_doc_terms);
    values[16] = Int64GetDatum((int64) result->trace.rerank_score_terms);
    values[17] = Int64GetDatum((int64) memory_bytes);
    tuplestore_putvalues(tupstore, tupdesc, values, nulls);
}

PG_FUNCTION_INFO_V1(ii42_unified_payload_query);
Datum
ii42_unified_payload_query(PG_FUNCTION_ARGS)
{
    bytea *raw_payload;
    char *query_filter = NULL;
    ArrayType *tid_array = NULL;
    UbmxPayload *payload;
    SaeTidMap tid_map;
    ReturnSetInfo *rsinfo = (ReturnSetInfo *) fcinfo->resultinfo;
    TupleDesc tupdesc;
    Tuplestorestate *tupstore;
    MemoryContext oldcontext;
    uint64 memory_bytes;

    if (PG_ARGISNULL(0))
    {
        ereport(ERROR, (errmsg("payload must not be null")));
    }
    if (rsinfo == NULL || !IsA(rsinfo, ReturnSetInfo))
    {
        ereport(ERROR, (errmsg("set-valued function called in context "
                               "that cannot accept a set")));
    }
    if ((rsinfo->allowedModes & SFRM_Materialize) == 0)
    {
        ereport(ERROR, (errmsg("materialize mode is required")));
    }
    if (get_call_result_type(fcinfo, NULL, &tupdesc) != TYPEFUNC_COMPOSITE)
    {
        ereport(ERROR, (errmsg("could not resolve result record type")));
    }

    oldcontext = MemoryContextSwitchTo(rsinfo->econtext->ecxt_per_query_memory);
    raw_payload = PG_GETARG_BYTEA_PP(0);
    if (!PG_ARGISNULL(1))
    {
        query_filter = text_to_cstring(PG_GETARG_TEXT_PP(1));
    }
    if (!PG_ARGISNULL(2))
    {
        tid_array = PG_GETARG_ARRAYTYPE_P(2);
    }

    payload = ubmx_load_payload(raw_payload);
    memory_bytes = ubmx_payload_memory_bytes(payload);
    sae_deconstruct_tid_map(tid_array, &tid_map);

    tupdesc = BlessTupleDesc(CreateTupleDescCopy(tupdesc));
    tupstore = tuplestore_begin_heap(true, false, work_mem);
    rsinfo->returnMode = SFRM_Materialize;
    rsinfo->setResult = tupstore;
    rsinfo->setDesc = tupdesc;

    for (uint32 i = 0; i < payload->query_count; i++)
    {
        UbmxQueryRow *query = &payload->queries[i];
        UbmxQueryResult result;

        if (query_filter != NULL && strcmp(query_filter, query->query_id) != 0)
        {
            continue;
        }
        result = ubmx_run_query(payload, query, &tid_map);
        for (uint32 rank = 0; rank < result.row_count; rank++)
        {
            ubmx_emit_row(
                tupstore,
                tupdesc,
                query,
                &result,
                &tid_map,
                rank,
                memory_bytes);
        }
        pfree(result.rows);
    }
    MemoryContextSwitchTo(oldcontext);
    return (Datum) 0;
}

PG_FUNCTION_INFO_V1(ii42_unified_payload_query_by_id);
Datum
ii42_unified_payload_query_by_id(PG_FUNCTION_ARGS)
{
    Oid generation_relation;
    text *generation_id;
    bytea *raw_payload;
    char *query_filter = NULL;
    char *revision = NULL;
    ArrayType *tid_array = NULL;
    UbmxPayload *payload;
    SaeTidMap tid_map;
    ReturnSetInfo *rsinfo = (ReturnSetInfo *) fcinfo->resultinfo;
    TupleDesc tupdesc;
    Tuplestorestate *tupstore;
    MemoryContext oldcontext;
    uint64 memory_bytes;
    char *generation_id_cstr;
    Ii42SharedResidentView shared_view;

    if (PG_ARGISNULL(0) || PG_ARGISNULL(1))
    {
        ereport(ERROR, (errmsg("generation table and generation id are "
                               "required")));
    }
    if (rsinfo == NULL || !IsA(rsinfo, ReturnSetInfo))
    {
        ereport(ERROR, (errmsg("set-valued function called in context "
                               "that cannot accept a set")));
    }
    if ((rsinfo->allowedModes & SFRM_Materialize) == 0)
    {
        ereport(ERROR, (errmsg("materialize mode is required")));
    }
    if (get_call_result_type(fcinfo, NULL, &tupdesc) != TYPEFUNC_COMPOSITE)
    {
        ereport(ERROR, (errmsg("could not resolve result record type")));
    }

    oldcontext = MemoryContextSwitchTo(rsinfo->econtext->ecxt_per_query_memory);
    generation_relation = PG_GETARG_OID(0);
    generation_id = PG_GETARG_TEXT_PP(1);
    generation_id_cstr = text_to_cstring(generation_id);
    if (!PG_ARGISNULL(2))
    {
        query_filter = text_to_cstring(PG_GETARG_TEXT_PP(2));
    }
    if (!PG_ARGISNULL(3))
    {
        tid_array = PG_GETARG_ARRAYTYPE_P(3);
    }

    revision = sae_fetch_generation_revision(generation_relation, generation_id);
    memset(&shared_view, 0, sizeof(shared_view));
    shared_view.slot = -1;
    if (ii42_shared_resident_attach_generation(
            generation_relation,
            generation_id_cstr,
            revision,
            (uint8) SAE_GENERATION_PAYLOAD_BLOCK_MAX,
            &shared_view))
    {
        PG_TRY();
        {
            payload = ubmx_load_payload_data(
                (const uint8 *) shared_view.data,
                shared_view.len);
            memory_bytes = ubmx_payload_memory_bytes(payload);
        }
        PG_CATCH();
        {
            ii42_shared_resident_release(&shared_view);
            PG_RE_THROW();
        }
        PG_END_TRY();
        ii42_shared_resident_release(&shared_view);
    }
    else
    {
        if (revision != NULL)
        {
            pfree(revision);
            revision = NULL;
        }
        raw_payload = sae_fetch_generation_by_id_with_revision(
            generation_relation,
            generation_id,
            &revision);
        payload = ubmx_load_payload(raw_payload);
        memory_bytes = ubmx_payload_memory_bytes(payload);
        (void) ii42_shared_resident_publish_generation(
            generation_relation,
            generation_id_cstr,
            revision,
            (uint8) SAE_GENERATION_PAYLOAD_BLOCK_MAX,
            VARDATA_ANY(raw_payload),
            VARSIZE_ANY_EXHDR(raw_payload));
    }
    sae_deconstruct_tid_map(tid_array, &tid_map);

    tupdesc = BlessTupleDesc(CreateTupleDescCopy(tupdesc));
    tupstore = tuplestore_begin_heap(true, false, work_mem);
    rsinfo->returnMode = SFRM_Materialize;
    rsinfo->setResult = tupstore;
    rsinfo->setDesc = tupdesc;

    for (uint32 i = 0; i < payload->query_count; i++)
    {
        UbmxQueryRow *query = &payload->queries[i];
        UbmxQueryResult result;

        if (query_filter != NULL && strcmp(query_filter, query->query_id) != 0)
        {
            continue;
        }
        result = ubmx_run_query(payload, query, &tid_map);
        for (uint32 rank = 0; rank < result.row_count; rank++)
        {
            ubmx_emit_row(
                tupstore,
                tupdesc,
                query,
                &result,
                &tid_map,
                rank,
                memory_bytes);
        }
        pfree(result.rows);
    }

    if (revision != NULL)
    {
        pfree(revision);
    }
    MemoryContextSwitchTo(oldcontext);
    return (Datum) 0;
}

PG_FUNCTION_INFO_V1(ii42_sae_block_max_query);
Datum
ii42_sae_block_max_query(PG_FUNCTION_ARGS)
{
    bytea *raw_payload;
    char *query_filter = NULL;
    ArrayType *tid_array = NULL;
    SaePayload *payload;
    SaeTidMap tid_map;
    ReturnSetInfo *rsinfo = (ReturnSetInfo *) fcinfo->resultinfo;
    TupleDesc tupdesc;
    Tuplestorestate *tupstore;
    MemoryContext oldcontext;
    uint64 memory_bytes;

    if (PG_ARGISNULL(0))
    {
        ereport(ERROR, (errmsg("payload must not be null")));
    }
    if (rsinfo == NULL || !IsA(rsinfo, ReturnSetInfo))
    {
        ereport(ERROR, (errmsg("set-valued function called in context "
                               "that cannot accept a set")));
    }
    if ((rsinfo->allowedModes & SFRM_Materialize) == 0)
    {
        ereport(ERROR, (errmsg("materialize mode is required")));
    }
    if (get_call_result_type(fcinfo, NULL, &tupdesc) != TYPEFUNC_COMPOSITE)
    {
        ereport(ERROR, (errmsg("could not resolve result record type")));
    }

    oldcontext = MemoryContextSwitchTo(rsinfo->econtext->ecxt_per_query_memory);
    raw_payload = PG_GETARG_BYTEA_PP(0);
    if (!PG_ARGISNULL(1))
    {
        query_filter = text_to_cstring(PG_GETARG_TEXT_PP(1));
    }
    if (!PG_ARGISNULL(2))
    {
        tid_array = PG_GETARG_ARRAYTYPE_P(2);
    }

    payload = sae_load_payload(raw_payload);
    memory_bytes = sae_payload_memory_bytes(payload);
    sae_deconstruct_tid_map(tid_array, &tid_map);

    tupdesc = BlessTupleDesc(CreateTupleDescCopy(tupdesc));
    tupstore = tuplestore_begin_heap(true, false, work_mem);
    rsinfo->returnMode = SFRM_Materialize;
    rsinfo->setResult = tupstore;
    rsinfo->setDesc = tupdesc;

    for (uint32 i = 0; i < payload->query_count; i++)
    {
        SaeQueryRow *query = &payload->queries[i];
        SaeQueryResult result;

        if (query_filter != NULL && strcmp(query_filter, query->query_id) != 0)
        {
            continue;
        }
        result = sae_run_query(payload, query, &tid_map);
        for (uint32 rank = 0; rank < result.row_count; rank++)
        {
            sae_emit_row(
                tupstore,
                tupdesc,
                payload,
                query,
                &result,
                &tid_map,
                rank,
                memory_bytes);
        }
        pfree(result.rows);
    }
    MemoryContextSwitchTo(oldcontext);
    return (Datum) 0;
}

PG_FUNCTION_INFO_V1(ii42_sae_block_max_query_generation);
Datum
ii42_sae_block_max_query_generation(PG_FUNCTION_ARGS)
{
    bytea *raw_generation;
    ArrayType *dims_array;
    ArrayType *weights_array;
    int32 top_k;
    ArrayType *tid_array = NULL;
    SaePayload *payload;
    SaeQueryRow query;
    SaeQueryResult result;
    SaeTidMap tid_map;
    ReturnSetInfo *rsinfo = (ReturnSetInfo *) fcinfo->resultinfo;
    TupleDesc tupdesc;
    Tuplestorestate *tupstore;
    MemoryContext oldcontext;
    uint64 memory_bytes;

    if (PG_ARGISNULL(0) || PG_ARGISNULL(1) || PG_ARGISNULL(2))
    {
        ereport(
            ERROR,
            (errmsg("generation, query_dims, and query_weights are required"))
        );
    }
    if (rsinfo == NULL || !IsA(rsinfo, ReturnSetInfo))
    {
        ereport(ERROR, (errmsg("set-valued function called in context "
                               "that cannot accept a set")));
    }
    if ((rsinfo->allowedModes & SFRM_Materialize) == 0)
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
    raw_generation = PG_GETARG_BYTEA_PP(0);
    dims_array = PG_GETARG_ARRAYTYPE_P(1);
    weights_array = PG_GETARG_ARRAYTYPE_P(2);
    if (!PG_ARGISNULL(4))
    {
        tid_array = PG_GETARG_ARRAYTYPE_P(4);
    }

    payload = sae_load_generation(raw_generation);
    payload->top_k = (uint32) top_k;
    memory_bytes = sae_payload_memory_bytes(payload);
    query = sae_query_from_arrays(dims_array, weights_array);
    sae_deconstruct_tid_map(tid_array, &tid_map);

    tupdesc = BlessTupleDesc(CreateTupleDescCopy(tupdesc));
    tupstore = tuplestore_begin_heap(true, false, work_mem);
    rsinfo->returnMode = SFRM_Materialize;
    rsinfo->setResult = tupstore;
    rsinfo->setDesc = tupdesc;

    result = sae_run_query(payload, &query, &tid_map);
    for (uint32 rank = 0; rank < result.row_count; rank++)
    {
        sae_emit_generation_row(
            tupstore,
            tupdesc,
            &result,
            &tid_map,
            rank,
            memory_bytes);
    }
    pfree(result.rows);

    MemoryContextSwitchTo(oldcontext);
    return (Datum) 0;
}

PG_FUNCTION_INFO_V1(ii42_sae_candidate_rerank_generation);
Datum
ii42_sae_candidate_rerank_generation(PG_FUNCTION_ARGS)
{
    bytea *raw_generation;
    ArrayType *dims_array;
    ArrayType *weights_array;
    int32 top_k;
    int32 active_dims;
    int32 postings_per_dim;
    ArrayType *tid_array = NULL;
    SaePayload *payload;
    SaeQueryRow query;
    SaeCandidateResult result;
    SaeTidMap tid_map;
    ReturnSetInfo *rsinfo = (ReturnSetInfo *) fcinfo->resultinfo;
    TupleDesc tupdesc;
    Tuplestorestate *tupstore;
    MemoryContext oldcontext;
    uint64 memory_bytes;

    if (PG_ARGISNULL(0) || PG_ARGISNULL(1) || PG_ARGISNULL(2))
    {
        ereport(
            ERROR,
            (errmsg("generation, query_dims, and query_weights are required"))
        );
    }
    if (rsinfo == NULL || !IsA(rsinfo, ReturnSetInfo))
    {
        ereport(ERROR, (errmsg("set-valued function called in context "
                               "that cannot accept a set")));
    }
    if ((rsinfo->allowedModes & SFRM_Materialize) == 0)
    {
        ereport(ERROR, (errmsg("materialize mode is required")));
    }
    if (get_call_result_type(fcinfo, NULL, &tupdesc) != TYPEFUNC_COMPOSITE)
    {
        ereport(ERROR, (errmsg("could not resolve result record type")));
    }

    top_k = PG_GETARG_INT32(3);
    active_dims = PG_GETARG_INT32(4);
    postings_per_dim = PG_GETARG_INT32(5);
    if (top_k < 0)
    {
        ereport(ERROR, (errmsg("k must be non-negative")));
    }
    if (active_dims < 0 || postings_per_dim < 0)
    {
        ereport(
            ERROR,
            (errmsg("active_dims and postings_per_dim must be non-negative"))
        );
    }

    oldcontext = MemoryContextSwitchTo(rsinfo->econtext->ecxt_per_query_memory);
    raw_generation = PG_GETARG_BYTEA_PP(0);
    dims_array = PG_GETARG_ARRAYTYPE_P(1);
    weights_array = PG_GETARG_ARRAYTYPE_P(2);
    if (!PG_ARGISNULL(6))
    {
        tid_array = PG_GETARG_ARRAYTYPE_P(6);
    }

    payload = sae_load_generation(raw_generation);
    payload->top_k = (uint32) top_k;
    memory_bytes = sae_payload_memory_bytes(payload);
    query = sae_query_from_arrays(dims_array, weights_array);
    sae_deconstruct_tid_map(tid_array, &tid_map);

    tupdesc = BlessTupleDesc(CreateTupleDescCopy(tupdesc));
    tupstore = tuplestore_begin_heap(true, false, work_mem);
    rsinfo->returnMode = SFRM_Materialize;
    rsinfo->setResult = tupstore;
    rsinfo->setDesc = tupdesc;

    result = sae_run_candidate_query(
        payload,
        &query,
        &tid_map,
        (uint32) active_dims,
        (uint32) postings_per_dim);
    for (uint32 rank = 0; rank < result.row_count; rank++)
    {
        sae_emit_candidate_row(
            tupstore,
            tupdesc,
            NULL,
            NULL,
            &result,
            &tid_map,
            rank,
            memory_bytes,
            false);
    }
    pfree(result.rows);

    MemoryContextSwitchTo(oldcontext);
    return (Datum) 0;
}

PG_FUNCTION_INFO_V1(ii42_bytea_sha256);
PG_FUNCTION_INFO_V1(ii42_evidence_atom_query);
PG_FUNCTION_INFO_V1(ii42_evidence_atom_validate);
PG_FUNCTION_INFO_V1(ii42_evidence_atom_profile);
PG_FUNCTION_INFO_V1(ii42_evidence_atom_dump_docs);
PG_FUNCTION_INFO_V1(ii42_evidence_atom_dump_docs_with_ids);

Datum
ii42_bytea_sha256(PG_FUNCTION_ARGS)
{
    bytea *payload;
    pg_cryptohash_ctx *ctx;
    uint8 digest[PG_SHA256_DIGEST_LENGTH];
    char *hex;
    static const char hex_chars[] = "0123456789abcdef";

    if (PG_ARGISNULL(0))
    {
        PG_RETURN_NULL();
    }

    payload = PG_GETARG_BYTEA_PP(0);
    ctx = pg_cryptohash_create(PG_SHA256);
    if (ctx == NULL ||
        pg_cryptohash_init(ctx) < 0 ||
        pg_cryptohash_update(
            ctx,
            (const uint8 *) VARDATA_ANY(payload),
            VARSIZE_ANY_EXHDR(payload)) < 0 ||
        pg_cryptohash_final(ctx, digest, sizeof(digest)) < 0)
    {
        const char *detail = ctx == NULL ? NULL : pg_cryptohash_error(ctx);

        if (ctx != NULL)
        {
            pg_cryptohash_free(ctx);
        }
        PG_FREE_IF_COPY(payload, 0);
        ereport(
            ERROR,
            (
                errmsg("could not compute ii42 bytea SHA-256"),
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
    PG_FREE_IF_COPY(payload, 0);

    PG_RETURN_TEXT_P(cstring_to_text(hex));
}

Datum
ii42_evidence_atom_validate(PG_FUNCTION_ARGS)
{
    bytea *raw_generation;
    SaePayload *payload = NULL;
    ErrorData *edata;
    MemoryContext oldcontext;
    char *reason = "ok";
    bool valid = true;
    bool compact = false;
    const char *payload_format = "unknown";
    uint32 doc_count = 0;
    uint32 atom_count = 0;
    uint32 impact_head_size = 0;
    char *result;

    if (PG_ARGISNULL(0))
    {
        PG_RETURN_TEXT_P(cstring_to_text(
            "ii42_evidence_atom_validation(valid=false, "
            "payload_format=unknown, compact=false, docs=0, atoms=0, "
            "impact_head_size=0, reason=null_payload)"
        ));
    }

    raw_generation = PG_GETARG_BYTEA_PP(0);
    compact = sae_is_compact_evidence_generation(raw_generation);
    payload_format = compact ? "EATMH002" : "EATMH001";
    oldcontext = CurrentMemoryContext;

    PG_TRY();
    {
        payload = sae_load_evidence_generation(raw_generation);
        doc_count = payload->doc_count;
        atom_count = payload->dimension_count == 0u
            ? 0u
            : payload->max_global_dim_id + 1u;
        impact_head_size = payload->impact_head_size;
    }
    PG_CATCH();
    {
        MemoryContextSwitchTo(oldcontext);
        edata = CopyErrorData();
        FlushErrorState();
        valid = false;
        reason = edata->message != NULL ? pstrdup(edata->message) : "error";
        payload_format = "unknown";
        FreeErrorData(edata);
    }
    PG_END_TRY();

    result = psprintf(
        "ii42_evidence_atom_validation(valid=%s, payload_format=%s, "
        "compact=%s, docs=%u, atoms=%u, impact_head_size=%u, reason=%s)",
        valid ? "true" : "false",
        payload_format,
        compact ? "true" : "false",
        doc_count,
        atom_count,
        impact_head_size,
        reason
    );
    PG_FREE_IF_COPY(raw_generation, 0);

    PG_RETURN_TEXT_P(cstring_to_text(result));
}

Datum
ii42_evidence_atom_profile(PG_FUNCTION_ARGS)
{
    bytea *raw_generation;
    SaePayload *payload;
    ReturnSetInfo *rsinfo = (ReturnSetInfo *) fcinfo->resultinfo;
    TupleDesc tupdesc;
    Tuplestorestate *tupstore;
    MemoryContext oldcontext;
    bool compact;
    int32 missing_doc_id_rows = 0;
    int32 duplicate_doc_id_rows = 0;
    uint32 present_doc_ids = 0;
    const char **doc_ids = NULL;
    Datum values[11];
    bool nulls[11] = {false};

    if (PG_ARGISNULL(0))
    {
        ereport(ERROR, (errmsg("generation is required")));
    }
    if (rsinfo == NULL || !IsA(rsinfo, ReturnSetInfo))
    {
        ereport(ERROR, (errmsg("set-valued function called in context "
                               "that cannot accept a set")));
    }
    if ((rsinfo->allowedModes & SFRM_Materialize) == 0)
    {
        ereport(ERROR, (errmsg("materialize mode is required")));
    }
    if (get_call_result_type(fcinfo, NULL, &tupdesc) != TYPEFUNC_COMPOSITE)
    {
        ereport(ERROR, (errmsg("could not resolve result record type")));
    }

    oldcontext = MemoryContextSwitchTo(rsinfo->econtext->ecxt_per_query_memory);
    raw_generation = PG_GETARG_BYTEA_PP(0);
    compact = sae_is_compact_evidence_generation(raw_generation);
    payload = sae_load_evidence_generation(raw_generation);

    if (payload->doc_count > (uint32) PG_INT32_MAX ||
        payload->dimension_count > (uint32) PG_INT32_MAX ||
        payload->doc_vector_pair_count > (uint32) PG_INT32_MAX ||
        payload->impact_head_pair_count > (uint32) PG_INT32_MAX ||
        payload->impact_head_size > (uint32) PG_INT32_MAX)
    {
        ereport(ERROR, (errmsg("evidence atom profile exceeds int4 range")));
    }

    if (compact)
    {
        missing_doc_id_rows = (int32) payload->doc_count;
    }
    else
    {
        doc_ids = palloc0((Size) payload->doc_count * sizeof(*doc_ids));
        for (uint32 i = 0; i < payload->doc_count; i++)
        {
            const char *document_id = payload->docs[i].document_id;

            if (document_id == NULL || document_id[0] == '\0')
            {
                missing_doc_id_rows++;
            }
            else
            {
                doc_ids[present_doc_ids++] = document_id;
            }
        }
        if (present_doc_ids > 1u)
        {
            qsort(
                doc_ids,
                present_doc_ids,
                sizeof(*doc_ids),
                sae_compare_cstring_ptr);
            for (uint32 i = 1; i < present_doc_ids; i++)
            {
                if (strcmp(doc_ids[i - 1], doc_ids[i]) == 0)
                {
                    duplicate_doc_id_rows++;
                }
            }
        }
    }

    tupdesc = BlessTupleDesc(CreateTupleDescCopy(tupdesc));
    tupstore = tuplestore_begin_heap(true, false, work_mem);
    rsinfo->returnMode = SFRM_Materialize;
    rsinfo->setResult = tupstore;
    rsinfo->setDesc = tupdesc;

    values[0] = CStringGetTextDatum(compact ? "EATMH002" : "EATMH001");
    values[1] = BoolGetDatum(compact);
    values[2] = Int32GetDatum((int32) payload->doc_count);
    values[3] = Int32GetDatum((int32) payload->dimension_count);
    values[4] = Int32GetDatum((int32) payload->doc_vector_pair_count);
    values[5] = Int32GetDatum((int32) payload->impact_head_pair_count);
    values[6] = Int32GetDatum((int32) payload->impact_head_size);
    values[7] = BoolGetDatum(!compact);
    values[8] = Int32GetDatum(missing_doc_id_rows);
    values[9] = Int32GetDatum(duplicate_doc_id_rows);
    values[10] = Int32GetDatum((int32) present_doc_ids);
    tuplestore_putvalues(tupstore, tupdesc, values, nulls);

    PG_FREE_IF_COPY(raw_generation, 0);
    MemoryContextSwitchTo(oldcontext);
    return (Datum) 0;
}

static Datum
ii42_evidence_atom_dump_docs_internal(FunctionCallInfo fcinfo, bool include_ids)
{
    bytea *raw_generation;
    SaePayload *payload;
    ReturnSetInfo *rsinfo = (ReturnSetInfo *) fcinfo->resultinfo;
    TupleDesc tupdesc;
    Tuplestorestate *tupstore;
    MemoryContext oldcontext;

    if (PG_ARGISNULL(0))
    {
        ereport(ERROR, (errmsg("generation is required")));
    }
    if (rsinfo == NULL || !IsA(rsinfo, ReturnSetInfo))
    {
        ereport(ERROR, (errmsg("set-valued function called in context "
                               "that cannot accept a set")));
    }
    if ((rsinfo->allowedModes & SFRM_Materialize) == 0)
    {
        ereport(ERROR, (errmsg("materialize mode is required")));
    }
    if (get_call_result_type(fcinfo, NULL, &tupdesc) != TYPEFUNC_COMPOSITE)
    {
        ereport(ERROR, (errmsg("could not resolve result record type")));
    }

    oldcontext = MemoryContextSwitchTo(rsinfo->econtext->ecxt_per_query_memory);
    raw_generation = PG_GETARG_BYTEA_PP(0);
    payload = sae_load_evidence_generation(raw_generation);
    if (payload->doc_vector_starts == NULL || payload->doc_vectors == NULL)
    {
        ereport(ERROR, (errmsg("evidence payload has no doc vectors")));
    }

    tupdesc = BlessTupleDesc(CreateTupleDescCopy(tupdesc));
    tupstore = tuplestore_begin_heap(true, false, work_mem);
    rsinfo->returnMode = SFRM_Materialize;
    rsinfo->setResult = tupstore;
    rsinfo->setDesc = tupdesc;

    for (uint32 doc_ord = 0; doc_ord < payload->doc_count; doc_ord++)
    {
        Datum values[4];
        bool nulls[4] = {false};
        uint32 start;
        uint32 end;
        uint32 atom_col = include_ids ? 2u : 1u;
        uint32 weight_col = include_ids ? 3u : 2u;

        if (doc_ord > (uint32) PG_INT32_MAX)
        {
            ereport(ERROR, (errmsg("doc_ord is too large for int4")));
        }
        start = payload->doc_vector_starts[doc_ord];
        end = payload->doc_vector_starts[doc_ord + 1u];
        values[0] = Int32GetDatum((int32) doc_ord);
        if (include_ids)
        {
            const char *document_id = payload->docs[doc_ord].document_id;

            if (document_id == NULL || document_id[0] == '\0')
            {
                nulls[1] = true;
                values[1] = (Datum) 0;
            }
            else
            {
                values[1] = CStringGetTextDatum(document_id);
            }
        }
        values[atom_col] = PointerGetDatum(
            sae_int4_array_from_doc_pairs(payload->doc_vectors, start, end));
        values[weight_col] = PointerGetDatum(
            sae_float4_array_from_doc_pairs(payload->doc_vectors, start, end));
        tuplestore_putvalues(tupstore, tupdesc, values, nulls);
    }

    PG_FREE_IF_COPY(raw_generation, 0);
    MemoryContextSwitchTo(oldcontext);
    return (Datum) 0;
}

Datum
ii42_evidence_atom_dump_docs(PG_FUNCTION_ARGS)
{
    return ii42_evidence_atom_dump_docs_internal(fcinfo, false);
}

Datum
ii42_evidence_atom_dump_docs_with_ids(PG_FUNCTION_ARGS)
{
    return ii42_evidence_atom_dump_docs_internal(fcinfo, true);
}

Datum
ii42_evidence_atom_query(PG_FUNCTION_ARGS)
{
    bytea *raw_generation;
    ArrayType *dims_array;
    ArrayType *weights_array;
    int32 top_k;
    ArrayType *tid_array = NULL;
    SaePayload *payload;
    SaeQueryRow query;
    SaeCandidateResult result;
    SaeTidMap tid_map;
    ReturnSetInfo *rsinfo = (ReturnSetInfo *) fcinfo->resultinfo;
    TupleDesc tupdesc;
    Tuplestorestate *tupstore;
    MemoryContext oldcontext;
    uint64 memory_bytes;

    if (PG_ARGISNULL(0) || PG_ARGISNULL(1) || PG_ARGISNULL(2))
    {
        ereport(
            ERROR,
            (errmsg("generation, query_atoms, and query_weights are required"))
        );
    }
    if (rsinfo == NULL || !IsA(rsinfo, ReturnSetInfo))
    {
        ereport(ERROR, (errmsg("set-valued function called in context "
                               "that cannot accept a set")));
    }
    if ((rsinfo->allowedModes & SFRM_Materialize) == 0)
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
    raw_generation = PG_GETARG_BYTEA_PP(0);
    dims_array = PG_GETARG_ARRAYTYPE_P(1);
    weights_array = PG_GETARG_ARRAYTYPE_P(2);
    if (!PG_ARGISNULL(4))
    {
        tid_array = PG_GETARG_ARRAYTYPE_P(4);
    }

    payload = sae_load_evidence_generation(raw_generation);
    payload->top_k = (uint32) top_k;
    memory_bytes = sae_payload_memory_bytes(payload);
    query = sae_query_from_arrays(dims_array, weights_array);
    sae_deconstruct_tid_map(tid_array, &tid_map);

    tupdesc = BlessTupleDesc(CreateTupleDescCopy(tupdesc));
    tupstore = tuplestore_begin_heap(true, false, work_mem);
    rsinfo->returnMode = SFRM_Materialize;
    rsinfo->setResult = tupstore;
    rsinfo->setDesc = tupdesc;

    result = sae_run_evidence_atom_query(payload, &query, &tid_map);
    for (uint32 rank = 0; rank < result.row_count; rank++)
    {
        sae_emit_candidate_row(
            tupstore,
            tupdesc,
            NULL,
            NULL,
            &result,
            &tid_map,
            rank,
            memory_bytes,
            false);
    }
    pfree(result.rows);

    MemoryContextSwitchTo(oldcontext);
    return (Datum) 0;
}

PG_FUNCTION_INFO_V1(ii42_sae_block_max_query_generation_by_id);
Datum
ii42_sae_block_max_query_generation_by_id(PG_FUNCTION_ARGS)
{
    Oid generation_relation;
    text *generation_id;
    ArrayType *dims_array;
    ArrayType *weights_array;
    int32 top_k;
    ArrayType *tid_array = NULL;
    SaePayload *payload;
    SaeQueryRow query;
    SaeQueryResult result;
    SaeTidMap tid_map;
    ReturnSetInfo *rsinfo = (ReturnSetInfo *) fcinfo->resultinfo;
    TupleDesc tupdesc;
    Tuplestorestate *tupstore;
    MemoryContext oldcontext;
    uint64 memory_bytes;

    if (
        PG_ARGISNULL(0)
        || PG_ARGISNULL(1)
        || PG_ARGISNULL(2)
        || PG_ARGISNULL(3))
    {
        ereport(
            ERROR,
            (errmsg(
                "generation table, generation id, query_dims, and "
                "query_weights are required"))
        );
    }
    if (rsinfo == NULL || !IsA(rsinfo, ReturnSetInfo))
    {
        ereport(ERROR, (errmsg("set-valued function called in context "
                               "that cannot accept a set")));
    }
    if ((rsinfo->allowedModes & SFRM_Materialize) == 0)
    {
        ereport(ERROR, (errmsg("materialize mode is required")));
    }
    if (get_call_result_type(fcinfo, NULL, &tupdesc) != TYPEFUNC_COMPOSITE)
    {
        ereport(ERROR, (errmsg("could not resolve result record type")));
    }

    top_k = PG_GETARG_INT32(4);
    if (top_k < 0)
    {
        ereport(ERROR, (errmsg("k must be non-negative")));
    }

    oldcontext = MemoryContextSwitchTo(rsinfo->econtext->ecxt_per_query_memory);
    generation_relation = PG_GETARG_OID(0);
    generation_id = PG_GETARG_TEXT_PP(1);
    dims_array = PG_GETARG_ARRAYTYPE_P(2);
    weights_array = PG_GETARG_ARRAYTYPE_P(3);
    if (!PG_ARGISNULL(5))
    {
        tid_array = PG_GETARG_ARRAYTYPE_P(5);
    }

    payload = sae_generation_cache_get_payload(
        generation_relation,
        generation_id,
        SAE_GENERATION_PAYLOAD_BLOCK_MAX,
        &memory_bytes);
    payload->top_k = (uint32) top_k;
    query = sae_query_from_arrays(dims_array, weights_array);
    sae_deconstruct_tid_map(tid_array, &tid_map);

    tupdesc = BlessTupleDesc(CreateTupleDescCopy(tupdesc));
    tupstore = tuplestore_begin_heap(true, false, work_mem);
    rsinfo->returnMode = SFRM_Materialize;
    rsinfo->setResult = tupstore;
    rsinfo->setDesc = tupdesc;

    result = sae_run_query(payload, &query, &tid_map);
    for (uint32 rank = 0; rank < result.row_count; rank++)
    {
        sae_emit_generation_row(
            tupstore,
            tupdesc,
            &result,
            &tid_map,
            rank,
            memory_bytes);
    }
    pfree(result.rows);

    MemoryContextSwitchTo(oldcontext);
    return (Datum) 0;
}

PG_FUNCTION_INFO_V1(ii42_sae_candidate_rerank_generation_by_id);
Datum
ii42_sae_candidate_rerank_generation_by_id(PG_FUNCTION_ARGS)
{
    Oid generation_relation;
    text *generation_id;
    ArrayType *dims_array;
    ArrayType *weights_array;
    int32 top_k;
    int32 active_dims;
    int32 postings_per_dim;
    ArrayType *tid_array = NULL;
    SaePayload *payload;
    SaeQueryRow query;
    SaeCandidateResult result;
    SaeTidMap tid_map;
    ReturnSetInfo *rsinfo = (ReturnSetInfo *) fcinfo->resultinfo;
    TupleDesc tupdesc;
    Tuplestorestate *tupstore;
    MemoryContext oldcontext;
    uint64 memory_bytes;

    if (
        PG_ARGISNULL(0)
        || PG_ARGISNULL(1)
        || PG_ARGISNULL(2)
        || PG_ARGISNULL(3))
    {
        ereport(
            ERROR,
            (errmsg(
                "generation table, generation id, query_dims, and "
                "query_weights are required"))
        );
    }
    if (rsinfo == NULL || !IsA(rsinfo, ReturnSetInfo))
    {
        ereport(ERROR, (errmsg("set-valued function called in context "
                               "that cannot accept a set")));
    }
    if ((rsinfo->allowedModes & SFRM_Materialize) == 0)
    {
        ereport(ERROR, (errmsg("materialize mode is required")));
    }
    if (get_call_result_type(fcinfo, NULL, &tupdesc) != TYPEFUNC_COMPOSITE)
    {
        ereport(ERROR, (errmsg("could not resolve result record type")));
    }

    top_k = PG_GETARG_INT32(4);
    active_dims = PG_GETARG_INT32(5);
    postings_per_dim = PG_GETARG_INT32(6);
    if (top_k < 0)
    {
        ereport(ERROR, (errmsg("k must be non-negative")));
    }
    if (active_dims < 0 || postings_per_dim < 0)
    {
        ereport(
            ERROR,
            (errmsg("active_dims and postings_per_dim must be non-negative"))
        );
    }

    oldcontext = MemoryContextSwitchTo(rsinfo->econtext->ecxt_per_query_memory);
    generation_relation = PG_GETARG_OID(0);
    generation_id = PG_GETARG_TEXT_PP(1);
    dims_array = PG_GETARG_ARRAYTYPE_P(2);
    weights_array = PG_GETARG_ARRAYTYPE_P(3);
    if (!PG_ARGISNULL(7))
    {
        tid_array = PG_GETARG_ARRAYTYPE_P(7);
    }

    payload = sae_generation_cache_get_payload(
        generation_relation,
        generation_id,
        SAE_GENERATION_PAYLOAD_BLOCK_MAX,
        &memory_bytes);
    payload->top_k = (uint32) top_k;
    query = sae_query_from_arrays(dims_array, weights_array);
    sae_deconstruct_tid_map(tid_array, &tid_map);

    tupdesc = BlessTupleDesc(CreateTupleDescCopy(tupdesc));
    tupstore = tuplestore_begin_heap(true, false, work_mem);
    rsinfo->returnMode = SFRM_Materialize;
    rsinfo->setResult = tupstore;
    rsinfo->setDesc = tupdesc;

    result = sae_run_candidate_query(
        payload,
        &query,
        &tid_map,
        (uint32) active_dims,
        (uint32) postings_per_dim);
    for (uint32 rank = 0; rank < result.row_count; rank++)
    {
        sae_emit_candidate_row(
            tupstore,
            tupdesc,
            NULL,
            NULL,
            &result,
            &tid_map,
            rank,
            memory_bytes,
            false);
    }
    pfree(result.rows);

    MemoryContextSwitchTo(oldcontext);
    return (Datum) 0;
}

PG_FUNCTION_INFO_V1(ii42_evidence_atom_query_by_id);
Datum
ii42_evidence_atom_query_by_id(PG_FUNCTION_ARGS)
{
    Oid generation_relation;
    text *generation_id;
    ArrayType *dims_array;
    ArrayType *weights_array;
    int32 top_k;
    ArrayType *tid_array = NULL;
    SaePayload *payload;
    SaeQueryRow query;
    SaeCandidateResult result;
    SaeTidMap tid_map;
    ReturnSetInfo *rsinfo = (ReturnSetInfo *) fcinfo->resultinfo;
    TupleDesc tupdesc;
    Tuplestorestate *tupstore;
    MemoryContext oldcontext;
    uint64 memory_bytes;
    char *generation_id_cstr;
    char *revision;
    Ii42SharedResidentView shared_view;
    SaeEvidenceResidentPayload resident_payload;
    bool used_shared_resident = false;

    if (
        PG_ARGISNULL(0)
        || PG_ARGISNULL(1)
        || PG_ARGISNULL(2)
        || PG_ARGISNULL(3))
    {
        ereport(
            ERROR,
            (errmsg(
                "generation table, generation id, query_atoms, and "
                "query_weights are required"))
        );
    }
    if (rsinfo == NULL || !IsA(rsinfo, ReturnSetInfo))
    {
        ereport(ERROR, (errmsg("set-valued function called in context "
                               "that cannot accept a set")));
    }
    if ((rsinfo->allowedModes & SFRM_Materialize) == 0)
    {
        ereport(ERROR, (errmsg("materialize mode is required")));
    }
    if (get_call_result_type(fcinfo, NULL, &tupdesc) != TYPEFUNC_COMPOSITE)
    {
        ereport(ERROR, (errmsg("could not resolve result record type")));
    }

    top_k = PG_GETARG_INT32(4);
    if (top_k < 0)
    {
        ereport(ERROR, (errmsg("k must be non-negative")));
    }

    oldcontext = MemoryContextSwitchTo(rsinfo->econtext->ecxt_per_query_memory);
    generation_relation = PG_GETARG_OID(0);
    generation_id = PG_GETARG_TEXT_PP(1);
    dims_array = PG_GETARG_ARRAYTYPE_P(2);
    weights_array = PG_GETARG_ARRAYTYPE_P(3);
    if (!PG_ARGISNULL(5))
    {
        tid_array = PG_GETARG_ARRAYTYPE_P(5);
    }

    query = sae_query_from_arrays(dims_array, weights_array);
    sae_deconstruct_tid_map(tid_array, &tid_map);

    tupdesc = BlessTupleDesc(CreateTupleDescCopy(tupdesc));
    tupstore = tuplestore_begin_heap(true, false, work_mem);
    rsinfo->returnMode = SFRM_Materialize;
    rsinfo->setResult = tupstore;
    rsinfo->setDesc = tupdesc;

    memset(&shared_view, 0, sizeof(shared_view));
    shared_view.slot = -1;
    generation_id_cstr = text_to_cstring(generation_id);
    revision = sae_fetch_generation_revision(generation_relation, generation_id);
    if (ii42_shared_resident_attach_generation(
            generation_relation,
            generation_id_cstr,
            revision,
            (uint8) SAE_GENERATION_PAYLOAD_EVIDENCE_ATOM,
            &shared_view))
    {
        PG_TRY();
        {
            if (sae_evidence_resident_view_init(
                    (const uint8 *) shared_view.data,
                    shared_view.len,
                    &resident_payload))
            {
                used_shared_resident = true;
                memory_bytes = (uint64) shared_view.len;
                result = sae_run_evidence_atom_query_resident(
                    &resident_payload,
                    &query,
                    &tid_map,
                    (uint32) top_k);
                for (uint32 rank = 0; rank < result.row_count; rank++)
                {
                    sae_emit_candidate_row(
                        tupstore,
                        tupdesc,
                        NULL,
                        NULL,
                        &result,
                        &tid_map,
                        rank,
                        memory_bytes,
                        false);
                }
                pfree(result.rows);
            }
            ii42_shared_resident_release(&shared_view);
        }
        PG_CATCH();
        {
            ii42_shared_resident_release(&shared_view);
            PG_RE_THROW();
        }
        PG_END_TRY();
    }
    if (used_shared_resident)
    {
        pfree(generation_id_cstr);
        pfree(revision);
        MemoryContextSwitchTo(oldcontext);
        return (Datum) 0;
    }
    pfree(generation_id_cstr);
    pfree(revision);

    payload = sae_generation_cache_get_payload(
        generation_relation,
        generation_id,
        SAE_GENERATION_PAYLOAD_EVIDENCE_ATOM,
        &memory_bytes);
    payload->top_k = (uint32) top_k;
    result = sae_run_evidence_atom_query(payload, &query, &tid_map);
    for (uint32 rank = 0; rank < result.row_count; rank++)
    {
        sae_emit_candidate_row(
            tupstore,
            tupdesc,
            NULL,
            NULL,
            &result,
            &tid_map,
            rank,
            memory_bytes,
            false);
    }
    pfree(result.rows);

    MemoryContextSwitchTo(oldcontext);
    return (Datum) 0;
}

PG_FUNCTION_INFO_V1(ii42_evidence_atom_query_by_id_with_ids);
Datum
ii42_evidence_atom_query_by_id_with_ids(PG_FUNCTION_ARGS)
{
    Oid generation_relation;
    text *generation_id;
    ArrayType *dims_array;
    ArrayType *weights_array;
    int32 top_k;
    ArrayType *tid_array = NULL;
    SaePayload *payload;
    SaeQueryRow query;
    SaeCandidateResult result;
    SaeTidMap tid_map;
    ReturnSetInfo *rsinfo = (ReturnSetInfo *) fcinfo->resultinfo;
    TupleDesc tupdesc;
    Tuplestorestate *tupstore;
    MemoryContext oldcontext;
    uint64 memory_bytes;
    char *generation_id_cstr;
    char *revision;
    Ii42SharedResidentView shared_view;
    SaeEvidenceResidentPayload resident_payload;
    bool used_shared_resident = false;

    if (
        PG_ARGISNULL(0)
        || PG_ARGISNULL(1)
        || PG_ARGISNULL(2)
        || PG_ARGISNULL(3))
    {
        ereport(
            ERROR,
            (errmsg(
                "generation table, generation id, query_atoms, and "
                "query_weights are required"))
        );
    }
    if (rsinfo == NULL || !IsA(rsinfo, ReturnSetInfo))
    {
        ereport(ERROR, (errmsg("set-valued function called in context "
                               "that cannot accept a set")));
    }
    if ((rsinfo->allowedModes & SFRM_Materialize) == 0)
    {
        ereport(ERROR, (errmsg("materialize mode is required")));
    }
    if (get_call_result_type(fcinfo, NULL, &tupdesc) != TYPEFUNC_COMPOSITE)
    {
        ereport(ERROR, (errmsg("could not resolve result record type")));
    }

    top_k = PG_GETARG_INT32(4);
    if (top_k < 0)
    {
        ereport(ERROR, (errmsg("k must be non-negative")));
    }

    oldcontext = MemoryContextSwitchTo(rsinfo->econtext->ecxt_per_query_memory);
    generation_relation = PG_GETARG_OID(0);
    generation_id = PG_GETARG_TEXT_PP(1);
    dims_array = PG_GETARG_ARRAYTYPE_P(2);
    weights_array = PG_GETARG_ARRAYTYPE_P(3);
    if (!PG_ARGISNULL(5))
    {
        tid_array = PG_GETARG_ARRAYTYPE_P(5);
    }

    query = sae_query_from_arrays(dims_array, weights_array);
    sae_deconstruct_tid_map(tid_array, &tid_map);

    tupdesc = BlessTupleDesc(CreateTupleDescCopy(tupdesc));
    tupstore = tuplestore_begin_heap(true, false, work_mem);
    rsinfo->returnMode = SFRM_Materialize;
    rsinfo->setResult = tupstore;
    rsinfo->setDesc = tupdesc;

    memset(&shared_view, 0, sizeof(shared_view));
    shared_view.slot = -1;
    generation_id_cstr = text_to_cstring(generation_id);
    revision = sae_fetch_generation_revision(generation_relation, generation_id);
    if (ii42_shared_resident_attach_generation(
            generation_relation,
            generation_id_cstr,
            revision,
            (uint8) SAE_GENERATION_PAYLOAD_EVIDENCE_ATOM,
            &shared_view))
    {
        PG_TRY();
        {
            if (sae_evidence_resident_view_init(
                    (const uint8 *) shared_view.data,
                    shared_view.len,
                    &resident_payload))
            {
                used_shared_resident = true;
                memory_bytes = (uint64) shared_view.len;
                result = sae_run_evidence_atom_query_resident(
                    &resident_payload,
                    &query,
                    &tid_map,
                    (uint32) top_k);
                for (uint32 rank = 0; rank < result.row_count; rank++)
                {
                    sae_emit_candidate_row(
                        tupstore,
                        tupdesc,
                        NULL,
                        &resident_payload,
                        &result,
                        &tid_map,
                        rank,
                        memory_bytes,
                        true);
                }
                pfree(result.rows);
            }
            ii42_shared_resident_release(&shared_view);
        }
        PG_CATCH();
        {
            ii42_shared_resident_release(&shared_view);
            PG_RE_THROW();
        }
        PG_END_TRY();
    }
    if (used_shared_resident)
    {
        MemoryContextSwitchTo(oldcontext);
        return (Datum) 0;
    }

    payload = sae_generation_cache_get_payload(
        generation_relation,
        generation_id,
        SAE_GENERATION_PAYLOAD_EVIDENCE_ATOM,
        &memory_bytes);
    payload->top_k = (uint32) top_k;
    result = sae_run_evidence_atom_query(payload, &query, &tid_map);
    for (uint32 rank = 0; rank < result.row_count; rank++)
    {
        sae_emit_candidate_row(
            tupstore,
            tupdesc,
            payload,
            NULL,
            &result,
            &tid_map,
            rank,
            memory_bytes,
            true);
    }
    pfree(result.rows);

    MemoryContextSwitchTo(oldcontext);
    return (Datum) 0;
}
