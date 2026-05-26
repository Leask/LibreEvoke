#include "postgres.h"

#include <errno.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define PSQL_BM25S_BM25V_HAS_NEON 1
#else
#define PSQL_BM25S_BM25V_HAS_NEON 0
#endif

#include "access/amapi.h"
#include "access/genam.h"
#include "access/htup_details.h"
#include "access/relscan.h"
#include "access/transam.h"
#include "access/xact.h"
#include "access/xloginsert.h"
#include "catalog/pg_class.h"
#include "catalog/index.h"
#include "catalog/pg_type_d.h"
#include "commands/defrem.h"
#include "commands/vacuum.h"
#include "fmgr.h"
#include "funcapi.h"
#include "miscadmin.h"
#include "nodes/pathnodes.h"
#include "portability/instr_time.h"
#include "storage/bufmgr.h"
#include "storage/bufpage.h"
#include "storage/fd.h"
#include "storage/procarray.h"
#include "utils/acl.h"
#include "utils/array.h"
#include "utils/builtins.h"
#include "utils/rel.h"
#include "utils/relcache.h"
#include "utils/selfuncs.h"
#include "utils/snapmgr.h"
#include "utils/snapshot.h"

PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_segment_inspect);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_segment_inspect_bytes);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_segment_layout_inspect);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_segment_layout_inspect_bytes);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_segment_query_l2);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_segment_query_l2_bytes);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_segment_query_l2_explain);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_segment_query_l2_explain_bytes);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_handler);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_index_publish);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_index_compact);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_index_inspect);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_index_layout_inspect);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_index_query_l2);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_index_query_l2_labels);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_index_query_l2_explain);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_index_query_l2_explain_labels);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_index_query_fused);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_index_query_fused_explain);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_index_query_fused_lexical);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_index_query_fused_lexical_explain);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_index_query_fused_lexical_owned);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_index_query_fused_lexical_owned_explain);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_index_query_fused_vector_owned);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_index_query_fused_vector_owned_explain);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_index_query_fused_lexical_row_owned);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_index_query_fused_lexical_row_owned_explain);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_index_query_source_union);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_index_query_source_union_explain);
PG_FUNCTION_INFO_V1(psql_bm25s_bm25v_index_query_source_union_overlay);

#define PSQL_BM25S_BM25V_SEGMENT_MAGIC "BM25VSG1"
#define PSQL_BM25S_BM25V_SEGMENT_HEADER_BYTES UINT32_C(128)
#define PSQL_BM25S_BM25V_SEGMENT_VERSION UINT32_C(1)
#define PSQL_BM25S_BM25V_SEGMENT_FLAG_BLOCK_METADATA UINT32_C(1)
#define PSQL_BM25S_BM25V_SEGMENT_FLAG_HIVF_METADATA UINT32_C(2)
#define PSQL_BM25S_BM25V_SEGMENT_FLAG_SHARD_FOREST_METADATA UINT32_C(4)
#define PSQL_BM25S_BM25V_SEGMENT_FLAGS_SUPPORTED \
    (PSQL_BM25S_BM25V_SEGMENT_FLAG_BLOCK_METADATA | \
     PSQL_BM25S_BM25V_SEGMENT_FLAG_HIVF_METADATA | \
     PSQL_BM25S_BM25V_SEGMENT_FLAG_SHARD_FOREST_METADATA)

#define PSQL_BM25S_BM25V_SHARD_FOREST_MAGIC "BM25VF1"
#define PSQL_BM25S_BM25V_SHARD_FOREST_HEADER_BYTES UINT32_C(96)
#define PSQL_BM25S_BM25V_SHARD_FOREST_RECORD_BYTES UINT32_C(56)
#define PSQL_BM25S_BM25V_SHARD_FOREST_VERSION UINT32_C(1)

#define PSQL_BM25S_BM25V_LEXICAL_UPPER_MAGIC "BM25VL1"
#define PSQL_BM25S_BM25V_LEXICAL_UPPER_HEADER_BYTES UINT32_C(104)
#define PSQL_BM25S_BM25V_LEXICAL_UPPER_FIELD_TERM_BYTES UINT32_C(32)
#define PSQL_BM25S_BM25V_LEXICAL_UPPER_POSTING_BYTES UINT32_C(8)
#define PSQL_BM25S_BM25V_LEXICAL_UPPER_VERSION UINT32_C(1)
#define PSQL_BM25S_BM25V_LEXICAL_ROW_MAGIC "BM25VR2"
#define PSQL_BM25S_BM25V_LEXICAL_ROW_HEADER_BYTES \
    PSQL_BM25S_BM25V_LEXICAL_UPPER_HEADER_BYTES
#define PSQL_BM25S_BM25V_LEXICAL_ROW_FIELD_TERM_BYTES \
    PSQL_BM25S_BM25V_LEXICAL_UPPER_FIELD_TERM_BYTES
#define PSQL_BM25S_BM25V_LEXICAL_ROW_POSTING_BYTES UINT32_C(0)
#define PSQL_BM25S_BM25V_LEXICAL_ROW_VERSION UINT32_C(2)
#define PSQL_BM25S_BM25V_LEXICAL_ROW_DENSE_MAX_BYTES \
    UINT64_C(67108864)
#define PSQL_BM25S_BM25V_LEXICAL_ROW_BLOCK_MAGIC "BM25RW1"
#define PSQL_BM25S_BM25V_LEXICAL_ROW_BLOCK_HEADER_BYTES UINT32_C(112)
#define PSQL_BM25S_BM25V_LEXICAL_ROW_BLOCK_LABEL_BYTES UINT32_C(32)
#define PSQL_BM25S_BM25V_LEXICAL_ROW_BLOCK_REF_BYTES UINT32_C(8)
#define PSQL_BM25S_BM25V_LEXICAL_ROW_BLOCK_VERSION UINT32_C(1)
#define PSQL_BM25S_BM25V_VECTOR_DENSE_MAX_CODE_BYTES \
    UINT64_C(67108864)
#define PSQL_BM25S_BM25V_VECTOR_DENSE_MIN_RECORDS UINT64_C(8192)
#define PSQL_BM25S_BM25V_EXACT_VECTOR_BATCH_MAX_BYTES \
    UINT64_C(1048576)
#define PSQL_BM25S_BM25V_VECTOR_LEAF_BATCH_MAX_CODE_BYTES \
    UINT64_C(1048576)
#define PSQL_BM25S_BM25V_FUSED_LAZY_SHARD_LIMIT UINT64_C(128)
#define PSQL_BM25S_BM25V_SCORE_SOURCE_PAYLOAD_CACHE_SLOTS 8
#define PSQL_BM25S_BM25V_SECTION_DIRECTORY_MAGIC "BM25VD1"
#define PSQL_BM25S_BM25V_SECTION_DIRECTORY_HEADER_BYTES UINT32_C(64)
#define PSQL_BM25S_BM25V_SECTION_DIRECTORY_RECORD_BYTES UINT32_C(32)
#define PSQL_BM25S_BM25V_SECTION_DIRECTORY_VERSION UINT32_C(1)
#define PSQL_BM25S_BM25V_SCORE_TABLE_MAGIC "BM25VS1"
#define PSQL_BM25S_BM25V_SCORE_TABLE_HEADER_BYTES UINT32_C(64)
#define PSQL_BM25S_BM25V_SCORE_TABLE_VERSION UINT32_C(1)
#define PSQL_BM25S_BM25V_VECTOR_PQ_MAGIC "BM25VP1"
#define PSQL_BM25S_BM25V_VECTOR_PQ_HEADER_BYTES UINT32_C(112)
#define PSQL_BM25S_BM25V_VECTOR_PQ_VERSION UINT32_C(1)
#define PSQL_BM25S_BM25V_VECTOR_PQ_METRIC_L2 UINT32_C(1)
#define PSQL_BM25S_BM25V_VECTOR_RQ_AFFINE_MAGIC "BM25VP2"
#define PSQL_BM25S_BM25V_VECTOR_RQ_AFFINE_HEADER_BYTES UINT32_C(140)
#define PSQL_BM25S_BM25V_VECTOR_RQ_AFFINE_VERSION UINT32_C(1)
#define PSQL_BM25S_BM25V_VECTOR_RQ_AFFINE_CODE_DTYPE_UINT8 UINT32_C(1)
#define PSQL_BM25S_BM25V_VECTOR_RQ_AFFINE_SCALAR_DTYPE_FLOAT32 UINT32_C(4)
#define PSQL_BM25S_BM25V_VECTOR_RQ_AFFINE_METRIC_L2 UINT32_C(1)
#define PSQL_BM25S_BM25V_VECTOR_AFFINE_QUANT_MAGIC "BM25VQ1"
#define PSQL_BM25S_BM25V_VECTOR_AFFINE_QUANT_HEADER_BYTES UINT32_C(140)
#define PSQL_BM25S_BM25V_VECTOR_AFFINE_QUANT_VERSION UINT32_C(1)
#define PSQL_BM25S_BM25V_VECTOR_AFFINE_QUANT_SCALAR_DTYPE_FLOAT32 UINT32_C(4)
#define PSQL_BM25S_BM25V_VECTOR_AFFINE_QUANT_METRIC_L2 UINT32_C(1)
#define PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_MAGIC "BM25VU2"
#define PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_HEADER_BYTES UINT32_C(92)
#define PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_ROW_HEADER_BYTES UINT32_C(16)
#define PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_VERSION UINT32_C(1)
#define PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_ROW_VALID UINT32_C(1)
#define PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_GATHER_MAGIC "BM25VU3"
#define PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_GATHER_HEADER_BYTES UINT32_C(100)
#define PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_GATHER_VERSION UINT32_C(2)
#define PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_ACTIVE_GATHER_MAGIC "BM25VU4"
#define PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_ACTIVE_GATHER_HEADER_BYTES \
    UINT32_C(92)
#define PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_ACTIVE_GATHER_VERSION UINT32_C(1)
#define PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_COMPACT_PROOF_MAGIC "BM25VU5"
#define PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_COMPACT_PROOF_HEADER_BYTES \
    UINT32_C(92)
#define PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_COMPACT_PROOF_VERSION UINT32_C(1)
#define PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_MAGIC "BM25VC1"
#define PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_HEADER_BYTES UINT32_C(112)
#define PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_LABEL_BYTES UINT32_C(40)
#define PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_VERSION UINT32_C(1)
#define PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_PREFETCH_MAX_ROWS \
    UINT64_C(4096)
#define PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_PREFETCH_SEEN_SLOTS \
    UINT64_C(8192)
#define PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_DYNAMIC_MIN_BLOCK_REFS \
    UINT64_C(64)
#define PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_DYNAMIC_ROW_BYTES \
    UINT64_C(8)
#define PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_DYNAMIC_MIN_BYTES \
    UINT64_C(2048)
#define PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_DYNAMIC_MIN_LABELS \
    UINT64_C(16)
#define PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_DYNAMIC_ROWS_PER_LABEL \
    UINT64_C(16)
#define PSQL_BM25S_BM25V_FULL_VECTOR_MAGIC "BM25VV1"
#define PSQL_BM25S_BM25V_FULL_VECTOR_HEADER_BYTES UINT32_C(88)
#define PSQL_BM25S_BM25V_FULL_VECTOR_VERSION UINT32_C(1)
#define PSQL_BM25S_BM25V_FULL_VECTOR_DTYPE_FLOAT32 UINT32_C(4)
#define PSQL_BM25S_BM25V_FULL_VECTOR_METRIC_L2 UINT32_C(1)
#define PSQL_BM25S_BM25V_HEAP_TID_MAP_MAGIC "BM25VI1"
#define PSQL_BM25S_BM25V_HEAP_TID_MAP_HEADER_BYTES UINT32_C(72)
#define PSQL_BM25S_BM25V_HEAP_TID_MAP_RECORD_BYTES UINT32_C(8)
#define PSQL_BM25S_BM25V_HEAP_TID_MAP_VERSION UINT32_C(1)
#define PSQL_BM25S_BM25V_HEAP_TID_MAP_RECORD_VALID UINT32_C(1)
#define PSQL_BM25S_BM25V_SOURCE_UNION_VECTOR_SHORTLIST_MIN_ROWS \
    UINT64_C(1024)
#define PSQL_BM25S_BM25V_SOURCE_UNION_VECTOR_SHORTLIST_MAX_ROWS \
    UINT64_C(16384)
#define PSQL_BM25S_BM25V_SOURCE_UNION_VECTOR_SHORTLIST_MULTIPLIER \
    UINT64_C(8)
#define PSQL_BM25S_BM25V_SOURCE_UNION_STABLE_MIN_MULTIPLIER 2.0f
#define PSQL_BM25S_BM25V_SOURCE_UNION_LEXICAL_BIASED_BM25_MULTIPLIER \
    3.0f
#define PSQL_BM25S_BM25V_SOURCE_UNION_SOURCE_AWARE_BM25_MULTIPLIER \
    2.0f
#define PSQL_BM25S_BM25V_SOURCE_UNION_EXACT_EVAL_BM25_MULTIPLIER \
    4.0f
#define PSQL_BM25S_BM25V_SOURCE_UNION_EXACT_EVAL_DIRECT_FALLBACK_MAX_LABELS \
    UINT64_C(20)
#define PSQL_BM25S_BM25V_SOURCE_UNION_LEXICAL_BIASED_VERIFY_VECTOR_MULTIPLIER \
    2.0f
#define PSQL_BM25S_BM25V_SOURCE_UNION_SOURCE_AWARE_VERIFY_VECTOR_MULTIPLIER \
    1.0f
#define PSQL_BM25S_BM25V_SOURCE_UNION_SOURCE_AWARE_HALF_VECTOR_MULTIPLIER \
    0.5f
#define PSQL_BM25S_BM25V_SOURCE_UNION_DOC_ID_FULL_READ_MAX_BYTES \
    UINT64_C(262144)
#define PSQL_BM25S_BM25V_SOURCE_UNION_DOC_ID_CACHE_BLOCK_ROWS \
    UINT64_C(4096)
#define PSQL_BM25S_BM25V_ROW_UPPER_PREFETCH_BATCH UINT64_C(64)
#define PSQL_BM25S_BM25V_ROW_UPPER_PREFETCH_MAX_SPAN_FACTOR UINT64_C(4)
#define PSQL_BM25S_BM25V_FIELD_TERM_COMPACT_OPTION_COUNT 4
#define PSQL_BM25S_BM25V_FIELD_TERM_COMPACT_MAX_STORAGE_RATIO 3.0
#define PSQL_BM25S_BM25V_FIELD_TERM_COMPACT_MAX_OVERREAD_RATIO 1.0
#define PSQL_BM25S_BM25V_FIELD_TERM_ROW_UPPER_PAYLOAD_BYTES UINT64_C(16)
#define PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_REF_BYTES UINT64_C(4)
#define PSQL_BM25S_BM25V_FIELD_TERM_LABEL_HEADER_BYTES UINT64_C(16)

static const uint64_t psql_bm25s_bm25v_field_term_compact_block_rows[
    PSQL_BM25S_BM25V_FIELD_TERM_COMPACT_OPTION_COUNT
] = {UINT64_C(8), UINT64_C(16), UINT64_C(32), UINT64_C(64)};

#define PSQL_BM25S_BM25V_HIVF_MAGIC "BM25VH1"
#define PSQL_BM25S_BM25V_HIVF_HEADER_BYTES UINT32_C(104)
#define PSQL_BM25S_BM25V_HIVF_NODE_BYTES UINT32_C(32)
#define PSQL_BM25S_BM25V_HIVF_VERSION UINT32_C(1)
#define PSQL_BM25S_BM25V_HIVF_FLAG_LEAF_CONTIGUOUS UINT32_C(1)
#define PSQL_BM25S_BM25V_HIVF_FLAG_QUANTIZED_BOXES UINT32_C(2)
#define PSQL_BM25S_BM25V_HIVF_FLAG_PIVOT_RANGES UINT32_C(4)
#define PSQL_BM25S_BM25V_HIVF_NODE_FLAG_LEAF UINT32_C(1)
#define PSQL_BM25S_BM25V_HIVF_NODE_FLAG_LEAF_RANGE UINT32_C(2)

#define PSQL_BM25S_BM25V_INDEX_MAGIC UINT32_C(0x56353242)
#define PSQL_BM25S_BM25V_INDEX_VERSION UINT16_C(1)
#define PSQL_BM25S_BM25V_INDEX_PAGE_META UINT16_C(1)
#define PSQL_BM25S_BM25V_INDEX_PAGE_DIRECTORY UINT16_C(2)
#define PSQL_BM25S_BM25V_INDEX_PAGE_PAYLOAD UINT16_C(3)
#define PSQL_BM25S_BM25V_STREAM_CHUNK_BYTES (8 * 1024 * 1024)
#define PSQL_BM25S_BM25V_OVERLAY_PATCH_MAGIC "BM25VO1\0"
#define PSQL_BM25S_BM25V_OVERLAY_PATCH_VERSION UINT32_C(1)
#define PSQL_BM25S_BM25V_OVERLAY_PATCH_HEADER_BYTES UINT32_C(56)
#define PSQL_BM25S_BM25V_OVERLAY_PATCH_RECORD_BYTES UINT32_C(24)
#define PSQL_BM25S_BM25V_OVERLAY_SECTION_MAGIC "BM25VO2\0"
#define PSQL_BM25S_BM25V_OVERLAY_SECTION_VERSION UINT32_C(1)
#define PSQL_BM25S_BM25V_OVERLAY_SECTION_HEADER_BYTES UINT32_C(48)
#define PSQL_BM25S_BM25V_OVERLAY_SECTION_RECORD_BYTES UINT32_C(32)

typedef struct psql_bm25s_bm25v_segment_view
{
    uint8_t *data;
    size_t file_size;
    uint32_t version;
    uint32_t header_bytes;
    uint32_t flags;
    uint32_t levels;
    uint32_t dimensions;
    uint32_t code_bytes_per_record;
    uint32_t full_vector_bytes_per_record;
    uint64_t generation_id;
    uint64_t base_records;
    uint64_t mins_offset;
    uint64_t steps_offset;
    uint64_t errors_offset;
    uint64_t doc_ids_offset;
    uint64_t codes_offset;
    uint32_t block_size;
    uint64_t block_metadata_offset;
    uint64_t block_count;
    uint64_t block_metadata_bytes;
    uint64_t segment_metadata_offset;
    uint64_t segment_metadata_bytes;
    uint64_t hivf_metadata_offset;
    uint64_t hivf_metadata_bytes;
    uint64_t shard_forest_metadata_offset;
    uint64_t shard_forest_metadata_bytes;
    uint64_t shard_forest_shard_count;
    uint64_t shard_forest_labels_bytes;
    uint64_t shard_forest_layout_metadata_offset;
    uint64_t shard_forest_layout_metadata_bytes;
    uint64_t shard_forest_lexical_upper_metadata_offset;
    uint64_t shard_forest_lexical_upper_metadata_bytes;
    uint64_t shard_forest_lexical_upper_field_term_count;
    uint64_t shard_forest_lexical_upper_posting_count;
    uint64_t shard_forest_hivf_blobs_offset;
    uint64_t shard_forest_total_shard_rows;
    uint64_t total_bytes;
} psql_bm25s_bm25v_segment_view;

typedef struct psql_bm25s_bm25v_range_overlay
{
    bool active;
    bool patch;
    bool section;
    uint64_t offset;
    uint64_t bytes;
    const uint8_t *data;
    uint64_t data_bytes;
    uint64_t record_count;
    uint64_t records_offset;
    uint64_t payload_offset;
} psql_bm25s_bm25v_range_overlay;

static psql_bm25s_bm25v_range_overlay psql_bm25s_bm25v_overlay = {0};

static bool
psql_bm25s_bm25v_range_inside_overlay(uint64_t offset, uint64_t length);

static bool
psql_bm25s_bm25v_overlay_copy_range(
    uint64_t offset,
    uint64_t length,
    void *dest
);

static bool
psql_bm25s_bm25v_overlay_patch_page(
    uint64_t page_start,
    uint64_t page_bytes,
    uint8_t *dest,
    uint64_t *used_bytes,
    bool *covers_page
);

static bool
psql_bm25s_bm25v_overlay_find_section(
    const char *tag,
    uint64_t *section_global_offset_out,
    uint64_t *section_bytes_out
);

typedef struct psql_bm25s_bm25v_candidate
{
    uint64_t doc_id;
    float lower_bound;
} psql_bm25s_bm25v_candidate;

typedef struct psql_bm25s_bm25v_query_result
{
    psql_bm25s_bm25v_candidate *candidates;
    size_t len;
    size_t pos;
    float gate;
    uint64_t generation_id;
    uint64_t scanned_records;
    uint64_t compressed_bytes_scanned;
    uint64_t full_vector_bytes_rerank;
    uint64_t blocks_total;
    uint64_t blocks_scanned;
    uint64_t blocks_skipped;
    uint32_t block_size;
    uint64_t shards_total;
    uint64_t shards_scanned;
    uint64_t shards_skipped;
    uint64_t shard_layout_metadata_bytes;
} psql_bm25s_bm25v_query_result;

typedef struct psql_bm25s_bm25v_shard_range
{
    uint64_t row_start;
    uint64_t row_count;
    uint64_t hivf_offset;
    uint64_t hivf_bytes;
    bool has_selector_lower;
    float selector_lower;
    bool query_label_match;
} psql_bm25s_bm25v_shard_range;

typedef struct psql_bm25s_bm25v_shard_ranges
{
    psql_bm25s_bm25v_shard_range *ranges;
    uint64_t count;
    uint64_t layout_metadata_bytes;
} psql_bm25s_bm25v_shard_ranges;

typedef struct psql_bm25s_bm25v_shard_scan_order
{
    size_t range_index;
    bool has_selector_lower;
    float selector_lower;
    bool query_label_match;
} psql_bm25s_bm25v_shard_scan_order;

typedef struct psql_bm25s_bm25v_leaf_range
{
    uint64_t row_start;
    uint64_t row_count;
    float lower;
    bool has_candidate_lower;
    float candidate_lower;
} psql_bm25s_bm25v_leaf_range;

typedef struct psql_bm25s_bm25v_leaf_ranges
{
    psql_bm25s_bm25v_leaf_range *ranges;
    size_t count;
} psql_bm25s_bm25v_leaf_ranges;

typedef struct psql_bm25s_bm25v_inspect_state
{
    bool returned;
    psql_bm25s_bm25v_segment_view segment;
} psql_bm25s_bm25v_inspect_state;

typedef struct psql_bm25s_bm25v_layout_inspect_state
{
    bool returned;
    psql_bm25s_bm25v_segment_view segment;
    char *layout_metadata_json;
} psql_bm25s_bm25v_layout_inspect_state;

typedef struct psql_bm25s_bm25v_explain_state
{
    bool returned;
    psql_bm25s_bm25v_query_result result;
} psql_bm25s_bm25v_explain_state;

typedef struct psql_bm25s_bm25v_index_meta_page
{
    uint32 magic;
    uint16 version;
    uint16 page_kind;
    uint16 flags;
    uint16 reserved;
    uint64 active_generation_id;
    BlockNumber active_directory_block;
    uint64 previous_generation_id;
    BlockNumber previous_directory_block;
    uint64 newest_generation_id;
    uint64 cleanup_safe_generation_id;
    uint32 dimensions;
    uint32 levels;
    uint32 segment_version;
    uint32 reserved2;
} psql_bm25s_bm25v_index_meta_page;

typedef struct psql_bm25s_bm25v_index_directory_page
{
    uint32 magic;
    uint16 version;
    uint16 page_kind;
    uint16 flags;
    uint16 reserved;
    TransactionId publish_xid;
    uint64 generation_id;
    uint64 base_records;
    uint32 dimensions;
    uint32 levels;
    uint32 code_bytes_per_record;
    uint32 full_vector_bytes_per_record;
    uint64 segment_total_bytes;
    BlockNumber first_payload_block;
    uint32 payload_page_count;
    BlockNumber previous_directory_block;
    uint64 previous_generation_id;
} psql_bm25s_bm25v_index_directory_page;

typedef struct psql_bm25s_bm25v_index_payload_page
{
    uint32 magic;
    uint16 version;
    uint16 page_kind;
    uint16 flags;
    uint16 reserved;
    uint64 generation_id;
    uint32 page_index;
    uint32 used_bytes;
    uint64 segment_total_bytes;
} psql_bm25s_bm25v_index_payload_page;

typedef struct psql_bm25s_bm25v_index_inspect_state
{
    bool returned;
    psql_bm25s_bm25v_index_meta_page meta;
    psql_bm25s_bm25v_index_directory_page directory;
    BlockNumber visible_directory_block;
    BlockNumber pages;
    bool has_visible_generation;
} psql_bm25s_bm25v_index_inspect_state;

typedef struct psql_bm25s_bm25v_index_layout_inspect_state
{
    bool returned;
    Oid index_oid;
    bool has_visible_generation;
    psql_bm25s_bm25v_segment_view segment;
    char *layout_metadata_json;
} psql_bm25s_bm25v_index_layout_inspect_state;

typedef struct psql_bm25s_bm25v_index_explain_state
{
    bool returned;
    psql_bm25s_bm25v_query_result result;
    uint32 payload_page_count;
} psql_bm25s_bm25v_index_explain_state;

typedef struct psql_bm25s_bm25v_fused_candidate
{
    uint64_t doc_id;
    uint64_t row;
    float score;
    float bm25_score;
    float vector_score;
    bool has_ctid;
    ItemPointerData ctid;
} psql_bm25s_bm25v_fused_candidate;

typedef struct psql_bm25s_bm25v_fused_result
{
    psql_bm25s_bm25v_fused_candidate *candidates;
    size_t len;
    size_t pos;
    float frontier_upper;
    float topk_threshold;
    uint64_t generation_id;
    uint64_t scored_records;
    uint64_t score_lookups;
    uint64_t nodes_popped;
    uint64_t leaves_opened;
    uint64_t shards_total;
    uint64_t query_label_matched_shards;
    uint64_t query_label_unmatched_shards;
    uint64_t query_label_matched_nodes_popped;
    uint64_t query_label_unmatched_nodes_popped;
    uint64_t hivf_shards_loaded;
    uint64_t query_label_matched_hivf_shards_loaded;
    uint64_t query_label_unmatched_hivf_shards_loaded;
    uint64_t node_upper_count;
    uint64_t bm25_upper_dominant_nodes;
    uint64_t vector_upper_dominant_nodes;
    double popped_bm25_upper_sum;
    double popped_vector_upper_sum;
    double preload_shards_ms;
    double upper_source_ms;
    double score_source_setup_ms;
    double scan_load_shards_ms;
    double frontier_ms;
    double hivf_load_ms;
    double score_lookup_ms;
    bool bound_certified;
} psql_bm25s_bm25v_fused_result;

typedef struct psql_bm25s_bm25v_fused_state
{
    bool returned;
    psql_bm25s_bm25v_fused_result result;
    uint32 payload_page_count;
    const char *path;
} psql_bm25s_bm25v_fused_state;

typedef struct psql_bm25s_bm25v_lexical_row_query_posting
{
    uint64_t posting_offset;
    uint32_t *row_ids;
    float *scores;
    uint64_t posting_count;
    float field_weight;
} psql_bm25s_bm25v_lexical_row_query_posting;

typedef struct psql_bm25s_bm25v_vector_pq_source
{
    uint8_t *section;
    uint64_t section_bytes;
    uint32_t dimensions;
    uint32_t subvector_count;
    uint32_t centroid_count;
    uint32_t code_dtype_bytes;
    uint64_t row_count;
    uint64_t codebook_offset;
    uint64_t codes_offset;
} psql_bm25s_bm25v_vector_pq_source;

typedef struct psql_bm25s_bm25v_source_order_item
{
    uint64_t row;
    uint64_t doc_id;
    float value;
} psql_bm25s_bm25v_source_order_item;

typedef struct psql_bm25s_bm25v_doc_id_reader
{
    Relation indexRelation;
    const psql_bm25s_bm25v_index_directory_page *directory;
    uint64_t doc_ids_offset;
    uint64_t record_count;
    uint8_t *full_doc_ids;
    uint64_t full_doc_id_bytes;
    uint8_t *block_doc_ids;
    uint64_t block_start;
    uint64_t block_count;
    uint64_t block_rows;
} psql_bm25s_bm25v_doc_id_reader;

typedef struct psql_bm25s_bm25v_source_scan_range
{
    uint64_t row_start;
    uint64_t row_count;
    bool has_lower;
    float lower;
    bool query_label_match;
    uint64_t serial;
} psql_bm25s_bm25v_source_scan_range;

typedef struct psql_bm25s_bm25v_source_union_probe
{
    psql_bm25s_bm25v_fused_candidate *candidates;
    size_t len;
    float threshold;
    uint64_t exact_rerank_count;
    uint64_t vector_candidate_count;
    uint64_t bm25_candidate_count;
    uint64_t union_candidate_count;
} psql_bm25s_bm25v_source_union_probe;

typedef struct psql_bm25s_bm25v_source_union_probe_bound_stats
{
    uint64_t checked_rows;
    uint64_t skipped_rows;
    uint64_t vector_upper_cache_hits;
    uint64_t vector_upper_cache_misses;
    double elapsed_ms;
} psql_bm25s_bm25v_source_union_probe_bound_stats;

typedef struct psql_bm25s_bm25v_source_union_result
{
    psql_bm25s_bm25v_fused_candidate *candidates;
    size_t len;
    size_t pos;
    uint64_t generation_id;
    float final_vector_multiplier;
    float final_bm25_multiplier;
    uint64_t vector_source_count;
    uint64_t bm25_source_count;
    uint64_t vector_order_count;
    uint64_t bm25_order_count;
    uint64_t vector_scanned_rows;
    uint64_t vector_scan_ranges;
    uint64_t vector_label_matched_ranges;
    uint64_t bm25_touched_rows;
    uint64_t vector_candidate_count;
    uint64_t bm25_candidate_count;
    uint64_t union_candidate_count;
    uint64_t exact_rerank_count;
    uint64_t exact_score_evaluations;
    uint64_t vector_probe_score_evaluations;
    uint64_t bm25_probe_score_evaluations;
    uint64_t bm25_bound_skippable_probes;
    uint64_t bm25_bound_skippable_score_evaluations;
    uint64_t bm25_bound_tail_rows;
    uint64_t bm25_bound_cheap_safe_rows;
    uint64_t bm25_bound_cheap_threat_rows;
    uint64_t bm25_bound_vector_safe_rows;
    uint64_t bm25_bound_exact_safe_rows;
    uint64_t bm25_bound_exact_threat_rows;
    uint64_t bm25_bound_vector_upper_cache_hits;
    uint64_t bm25_bound_vector_upper_cache_misses;
    uint64_t bm25_bound_vector_upper_contiguous_ranges;
    uint64_t bm25_bound_vector_upper_prefetch_batches;
    uint64_t bm25_bound_vector_upper_prefetch_rows;
    uint64_t bm25_bound_vector_upper_prefetch_unique_rows;
    uint64_t bm25_bound_vector_upper_prefetch_duplicate_rows;
    uint64_t bm25_bound_vector_upper_prefetch_contiguous_ranges;
    uint64_t bm25_bound_vector_upper_prefetch_span_rows;
    uint64_t bm25_bound_vector_upper_prefetch_range_reads;
    uint64_t bm25_bound_vector_upper_prefetch_range_read_rows;
    uint64_t bm25_bound_vector_upper_prefetch_range_overread_rows;
    uint64_t bm25_bound_vector_upper_prefetch_gather_map_reads;
    uint64_t bm25_bound_vector_upper_prefetch_gather_record_reads;
    uint64_t bm25_bound_vector_upper_prefetch_field_term_rows;
    uint64_t bm25_bound_vector_upper_prefetch_field_term_unknown_rows;
    uint64_t bm25_bound_vector_upper_prefetch_field_term_unmatched_rows;
    uint64_t bm25_bound_vector_upper_prefetch_field_term_multi_rows;
    uint64_t bm25_bound_vector_upper_prefetch_field_term_label_hits;
    uint64_t bm25_bound_vector_upper_prefetch_field_term_distinct_labels;
    uint64_t bm25_bound_vector_upper_prefetch_field_term_proto_block_rows;
    uint64_t bm25_bound_vector_upper_prefetch_field_term_proto_payload_blocks;
    uint64_t bm25_bound_vector_upper_prefetch_field_term_proto_label_blocks;
    uint64_t bm25_bound_vector_upper_prefetch_field_term_proto_read_estimate;
    double bm25_bound_vector_upper_prefetch_field_term_proto_read_gain;
    double bm25_bound_vector_upper_prefetch_field_term_proto_storage_ratio;
    uint64_t bm25_bound_vector_upper_prefetch_field_term_stream_query_labels;
    uint64_t bm25_bound_vector_upper_prefetch_field_term_stream_section_labels;
    uint64_t bm25_bound_vector_upper_prefetch_field_term_stream_matched_labels;
    uint64_t bm25_bound_vector_upper_prefetch_field_term_stream_block_refs;
    uint64_t bm25_bound_vector_upper_prefetch_field_term_stream_decoded_refs;
    uint64_t bm25_bound_vector_upper_prefetch_field_term_stream_decoded_bytes;
    double bm25_bound_vector_upper_prefetch_field_term_stream_decode_ms;
    uint64_t bm25_bound_vector_upper_prefetch_field_term_stream_prefetched;
    uint64_t bm25_bound_vector_upper_prefetch_field_term_stream_row_cap;
    uint64_t bm25_bound_vector_upper_prefetch_field_term_stream_rows;
    uint64_t bm25_bound_vector_upper_prefetch_field_term_stream_over_cap;
    uint64_t vector_discarded_probe_score_evaluations;
    uint64_t bm25_discarded_probe_score_evaluations;
    uint64_t source_union_probe_bound_checked_rows;
    uint64_t source_union_probe_bound_skipped_rows;
    uint64_t source_union_probe_bound_vector_upper_cache_hits;
    uint64_t source_union_probe_bound_vector_upper_cache_misses;
    uint64_t expansions;
    double vector_source_ms;
    double bm25_source_ms;
    double score_source_setup_ms;
    double adaptive_ms;
    double score_source_vector_setup_ms;
    double score_source_lexical_metadata_ms;
    double score_source_lexical_lookup_ms;
    double score_source_lexical_decode_ms;
    double score_source_lexical_dense_build_ms;
    double score_source_lexical_decode_alloc_ms;
    double score_source_lexical_decode_payload_copy_ms;
    uint64_t score_source_lexical_decode_posting_lists;
    uint64_t score_source_lexical_decode_postings;
    uint64_t score_source_lexical_decode_payload_bytes;
    uint64_t score_source_lexical_block_upper_enabled;
    uint64_t score_source_lexical_block_upper_block_rows;
    uint64_t score_source_lexical_block_upper_block_count;
    uint64_t score_source_lexical_block_upper_matched_labels;
    uint64_t score_source_lexical_block_upper_refs;
    uint64_t score_source_lexical_block_upper_distinct_blocks;
    uint64_t score_source_lexical_block_upper_source_order_checked_rows;
    uint64_t score_source_lexical_block_upper_source_order_pruned_rows;
    uint64_t score_source_payload_cache_hits;
    uint64_t score_source_payload_cache_misses;
    double bm25_bound_vector_upper_prefetch_ms;
    double source_union_probe_bound_ms;
    const char *stop_reason;
} psql_bm25s_bm25v_source_union_result;

typedef enum psql_bm25s_bm25v_source_union_scheduler
{
    PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_ADAPTIVE_STABLE,
    PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_LEXICAL_BIASED_VERIFY,
    PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_VERIFY,
    PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_VERIFY_PQ,
    PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_TAIL_PREFETCH,
    PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_EXACT_EVAL,
    PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_HALF_VECTOR,
    PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_TAIL_VECTOR_UPPER,
    PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_SCALAR_BOUND,
    PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_RQ_AFFINE,
} psql_bm25s_bm25v_source_union_scheduler;

typedef struct psql_bm25s_bm25v_source_union_state
{
    bool returned;
    psql_bm25s_bm25v_source_union_result result;
    uint32 payload_page_count;
} psql_bm25s_bm25v_source_union_state;

typedef enum psql_bm25s_bm25v_fused_score_mode
{
    PSQL_BM25S_BM25V_FUSED_SCORE_ARRAY = 0,
    PSQL_BM25S_BM25V_FUSED_SCORE_TABLE = 1,
    PSQL_BM25S_BM25V_FUSED_SCORE_LEXICAL_ROW_VECTOR = 2,
} psql_bm25s_bm25v_fused_score_mode;

typedef enum psql_bm25s_bm25v_score_source_kind
{
    PSQL_BM25S_BM25V_SCORE_SOURCE_ARRAY = 0,
    PSQL_BM25S_BM25V_SCORE_SOURCE_INDEX_TABLE = 1,
    PSQL_BM25S_BM25V_SCORE_SOURCE_VECTOR_L2 = 2,
    PSQL_BM25S_BM25V_SCORE_SOURCE_LEXICAL_ROW_VECTOR = 3,
} psql_bm25s_bm25v_score_source_kind;

typedef struct psql_bm25s_bm25v_score_source
{
    psql_bm25s_bm25v_score_source_kind kind;
    const float *array_scores;
    Relation indexRelation;
    const psql_bm25s_bm25v_index_directory_page *directory;
    uint64_t score_count;
    uint64_t scores_global_offset;
    uint64_t codes_offset;
    uint64_t errors_offset;
    uint64_t vector_rq_mins_global_offset;
    uint64_t vector_rq_scales_global_offset;
    uint64_t vector_rq_errors_global_offset;
    uint64_t vector_rq_codes_global_offset;
    uint64_t vector_affine_quant_mins_global_offset;
    uint64_t vector_affine_quant_scales_global_offset;
    uint64_t vector_affine_quant_errors_global_offset;
    uint64_t vector_affine_quant_codes_global_offset;
    uint64_t full_vector_global_offset;
    uint64_t full_vector_bytes;
    uint64_t full_vector_bytes_per_record;
    uint64_t tail_vector_upper_records_global_offset;
    uint64_t tail_vector_upper_gather_map_global_offset;
    uint64_t tail_vector_upper_gather_records_global_offset;
    uint64_t tail_vector_upper_active_gather_records_global_offset;
    uint64_t tail_vector_upper_active_gather_record_count;
    uint64_t tail_vector_upper_compact_proof_records_global_offset;
    uint64_t tail_vector_upper_compact_proof_record_count;
    uint32_t dimensions;
    uint32_t code_bytes_per_record;
    uint32_t vector_rq_code_bytes_per_record;
    uint32_t vector_affine_quant_code_bits;
    uint32_t vector_affine_quant_code_bytes_per_record;
    uint32_t tail_vector_upper_row_record_bytes;
    uint32_t tail_vector_upper_gather_map_slot_bytes;
    uint32_t tail_vector_upper_gather_row_record_bytes;
    uint32_t tail_vector_upper_active_gather_row_record_bytes;
    uint32_t tail_vector_upper_compact_proof_row_record_bytes;
    bool has_full_vectors;
    bool has_vector_rq_affine;
    bool has_vector_affine_quant;
    bool has_tail_vector_upper;
    bool has_tail_vector_upper_gather;
    bool has_tail_vector_upper_active_gather;
    bool has_tail_vector_upper_compact_proof;
    float vector_weight;
    const float *query;
    float *vector_dense_scores;
    uint64_t vector_dense_score_count;
    float *mins;
    float *steps;
    uint8_t *row_code;
    uint8_t *full_vector_row;
    uint8_t *lexical_row_metadata;
    uint64_t lexical_row_metadata_bytes;
    uint64_t lexical_row_field_term_count;
    uint64_t lexical_row_labels_offset;
    uint64_t lexical_row_labels_bytes;
    uint64_t lexical_row_postings_global_offset;
    uint64_t lexical_row_postings_global_end;
    uint8_t *lexical_row_block_metadata;
    uint64_t lexical_row_block_metadata_bytes;
    uint64_t lexical_row_block_rows;
    uint64_t lexical_row_block_count;
    uint64_t lexical_row_block_label_count;
    uint64_t lexical_row_block_labels_offset;
    uint64_t lexical_row_block_labels_bytes;
    uint64_t lexical_row_block_refs_offset;
    uint64_t lexical_row_block_ref_count;
    float *lexical_row_block_upper_raw;
    bool has_lexical_row_block_upper;
    psql_bm25s_bm25v_lexical_row_query_posting *lexical_row_queries;
    int lexical_row_query_count;
    float *lexical_row_dense_scores;
    uint64_t lexical_row_dense_score_count;
    uint32_t *lexical_row_touched_rows;
    uint64_t lexical_row_touched_row_count;
    uint64_t *lexical_row_query_mask;
    uint64_t lexical_row_query_mask_count;
    bool lexical_row_query_mask_complete;
    float bm25_weight;
    float bm25_pivot;
    uint8_t *cached_payload_pages[
        PSQL_BM25S_BM25V_SCORE_SOURCE_PAYLOAD_CACHE_SLOTS
    ];
    uint64_t cached_page_indexes[
        PSQL_BM25S_BM25V_SCORE_SOURCE_PAYLOAD_CACHE_SLOTS
    ];
    uint64_t cached_page_used_bytes[
        PSQL_BM25S_BM25V_SCORE_SOURCE_PAYLOAD_CACHE_SLOTS
    ];
    bool has_cached_pages[
        PSQL_BM25S_BM25V_SCORE_SOURCE_PAYLOAD_CACHE_SLOTS
    ];
    double vector_setup_ms;
    double lexical_metadata_ms;
    double lexical_lookup_ms;
    double lexical_decode_ms;
    double lexical_dense_build_ms;
    double lexical_decode_alloc_ms;
    double lexical_decode_payload_copy_ms;
    uint64_t lexical_decode_posting_lists;
    uint64_t lexical_decode_postings;
    uint64_t lexical_decode_payload_bytes;
    uint64_t lexical_block_upper_matched_labels;
    uint64_t lexical_block_upper_refs;
    uint64_t lexical_block_upper_distinct_blocks;
    uint64_t lexical_block_upper_source_order_checked_rows;
    uint64_t lexical_block_upper_source_order_pruned_rows;
    uint64_t payload_cache_hits;
    uint64_t payload_cache_misses;
    bool collect_decode_telemetry;
} psql_bm25s_bm25v_score_source;

typedef struct psql_bm25s_bm25v_row_float_cache_entry
{
    uint64_t row;
    float value;
} psql_bm25s_bm25v_row_float_cache_entry;

typedef struct psql_bm25s_bm25v_row_float_cache
{
    psql_bm25s_bm25v_row_float_cache_entry *entries;
    uint64_t count;
    uint64_t capacity;
} psql_bm25s_bm25v_row_float_cache;

typedef struct psql_bm25s_bm25v_score_cache_entry
{
    uint64_t row;
    float value;
    bool occupied;
} psql_bm25s_bm25v_score_cache_entry;

typedef struct psql_bm25s_bm25v_score_cache
{
    psql_bm25s_bm25v_score_cache_entry *entries;
    uint64_t count;
    uint64_t capacity;
} psql_bm25s_bm25v_score_cache;

typedef struct psql_bm25s_bm25v_tail_vector_upper_gather_request
{
    uint64_t row;
    uint64_t slot;
} psql_bm25s_bm25v_tail_vector_upper_gather_request;

typedef struct psql_bm25s_bm25v_row_upper_prefetch_stats
{
    uint64_t batches;
    uint64_t rows;
    uint64_t unique_rows;
    uint64_t duplicate_rows;
    uint64_t contiguous_ranges;
    uint64_t span_rows;
    uint64_t range_reads;
    uint64_t range_read_rows;
    uint64_t range_overread_rows;
    uint64_t tail_vector_upper_gather_map_reads;
    uint64_t tail_vector_upper_gather_record_reads;
    uint64_t field_term_rows;
    uint64_t field_term_unknown_rows;
    uint64_t field_term_unmatched_rows;
    uint64_t field_term_multi_rows;
    uint64_t field_term_label_hits;
    uint64_t field_term_label_mask;
    uint64_t field_term_compact_payload_blocks[
        PSQL_BM25S_BM25V_FIELD_TERM_COMPACT_OPTION_COUNT
    ];
    uint64_t field_term_compact_label_block_refs[
        PSQL_BM25S_BM25V_FIELD_TERM_COMPACT_OPTION_COUNT
    ];
    double elapsed_ms;
} psql_bm25s_bm25v_row_upper_prefetch_stats;

typedef struct psql_bm25s_bm25v_field_term_block_stream_stats
{
    uint64_t query_label_count;
    uint64_t section_label_count;
    uint64_t matched_label_count;
    uint64_t block_ref_count;
    uint64_t decoded_block_ref_count;
    uint64_t decoded_stream_bytes;
    uint64_t prefetch_row_cap;
    uint64_t prefetch_row_count;
    uint64_t prefetch_over_cap;
    double decode_ms;
} psql_bm25s_bm25v_field_term_block_stream_stats;

typedef struct psql_bm25s_bm25v_field_term_block_stream_label_record
{
    uint64_t label_offset;
    uint64_t label_bytes;
    uint64_t stream_offset;
    uint64_t stream_bytes;
    uint64_t block_ref_count;
} psql_bm25s_bm25v_field_term_block_stream_label_record;

static bool
psql_bm25s_bm25v_stream_dynamic_budget_exceeded(
    const psql_bm25s_bm25v_field_term_block_stream_stats *stats,
    uint64_t prefetch_max_rows
)
{
    uint64_t block_ref_cap;
    uint64_t byte_cap;
    uint64_t label_cap;

    block_ref_cap = Max(
        PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_DYNAMIC_MIN_BLOCK_REFS,
        prefetch_max_rows / 2
    );
    byte_cap = Max(
        PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_DYNAMIC_MIN_BYTES,
        prefetch_max_rows *
            PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_DYNAMIC_ROW_BYTES
    );
    label_cap = Max(
        PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_DYNAMIC_MIN_LABELS,
        prefetch_max_rows /
            PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_DYNAMIC_ROWS_PER_LABEL
    );

    return
        stats->block_ref_count > block_ref_cap ||
        stats->decoded_stream_bytes > byte_cap ||
        stats->matched_label_count > label_cap;
}

static void
psql_bm25s_bm25v_row_list_append(
    uint64_t **rows,
    uint64_t *row_count,
    uint64_t *row_capacity,
    uint64_t row
);

static bool
psql_bm25s_bm25v_row_set_seen_or_insert(
    uint64_t *slots,
    uint64_t slot_count,
    uint64_t row,
    bool allow_insert,
    bool *seen_out
);

static void
psql_bm25s_bm25v_prefetch_vector_upper_gather_slot_rows(
    psql_bm25s_bm25v_score_source *score_source,
    uint64_t *rows,
    uint64_t *slots,
    uint64_t row_count,
    psql_bm25s_bm25v_row_float_cache *vector_upper_cache,
    uint64_t *vector_upper_cache_hits,
    uint64_t *vector_upper_cache_misses,
    psql_bm25s_bm25v_row_upper_prefetch_stats *stats,
    bool collect_timing
);

static void
psql_bm25s_bm25v_prefetch_vector_upper_rows(
    psql_bm25s_bm25v_score_source *score_source,
    uint64_t *rows,
    uint64_t row_count,
    psql_bm25s_bm25v_row_float_cache *vector_upper_cache,
    uint64_t *vector_upper_cache_hits,
    uint64_t *vector_upper_cache_misses,
    psql_bm25s_bm25v_row_upper_prefetch_stats *stats,
    bool collect_timing,
    bool use_tail_vector_upper_prefetch
);

static void
psql_bm25s_bm25v_read_index_range(
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    uint64_t offset,
    uint64_t length,
    void *dest
);

static void *
psql_bm25s_bm25v_read_index_range_alloc(
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    uint64_t offset,
    uint64_t length,
    const char *field_name
);

static psql_bm25s_bm25v_fused_result *
psql_bm25s_bm25v_index_query_fused_lexical_result(
    Oid index_oid,
    ArrayType *query_array,
    ArrayType *query_terms_array,
    ArrayType *field_names_array,
    ArrayType *field_weights_array,
    ArrayType *row_scores_array,
    psql_bm25s_bm25v_fused_score_mode score_mode,
    float bm25_weight,
    float vector_weight,
    float bm25_pivot,
    int32 k,
    bool collect_timing,
    uint32 *payload_page_count_out
);

static psql_bm25s_bm25v_fused_result *
psql_bm25s_bm25v_index_query_fused_vector_result(
    Oid index_oid,
    ArrayType *query_array,
    float vector_weight,
    int32 k,
    bool collect_timing,
    uint32 *payload_page_count_out
);

static psql_bm25s_bm25v_source_union_result *
psql_bm25s_bm25v_index_query_source_union_result(
    Oid index_oid,
    ArrayType *query_array,
    ArrayType *query_terms_array,
    ArrayType *field_names_array,
    ArrayType *field_weights_array,
    float bm25_weight,
    float vector_weight,
    float bm25_pivot,
    int32 k,
    float initial_multiplier,
    float max_multiplier,
    float growth,
    psql_bm25s_bm25v_source_union_scheduler scheduler,
    uint64_t stream_prefetch_row_cap_override,
    bytea *shard_forest_overlay_bytes,
    bool collect_timing,
    uint32 *payload_page_count_out
);

typedef struct psql_bm25s_bm25v_fused_frontier_item
{
    float upper;
    float bm25_upper;
    float vector_upper;
    uint64_t shard_index;
    uint32_t node_id;
    uint64_t node_upper_offset;
    uint64_t serial;
} psql_bm25s_bm25v_fused_frontier_item;

typedef struct psql_bm25s_bm25v_score_heap_item
{
    float score;
    uint64_t doc_id;
    uint64_t row;
} psql_bm25s_bm25v_score_heap_item;

typedef struct psql_bm25s_bm25v_loaded_hivf
{
    uint8_t *blob;
    uint32_t node_count;
    uint32_t child_count;
    uint32_t leaf_row_count;
    uint32_t dimensions;
    uint32_t root_node_id;
    uint64_t nodes_offset;
    uint64_t child_ids_offset;
    uint64_t leaf_rows_offset;
    uint64_t centroids_offset;
    uint64_t total_bytes;
    uint32_t flags;
} psql_bm25s_bm25v_loaded_hivf;

typedef struct psql_bm25s_bm25v_loaded_shard
{
    psql_bm25s_bm25v_shard_range range;
    psql_bm25s_bm25v_loaded_hivf hivf;
} psql_bm25s_bm25v_loaded_shard;

static double
psql_bm25s_bm25v_elapsed_ms(instr_time start_time)
{
    instr_time elapsed;

    INSTR_TIME_SET_CURRENT(elapsed);
    INSTR_TIME_SUBTRACT(elapsed, start_time);
    return INSTR_TIME_GET_MILLISEC(elapsed);
}

static void psql_bm25s_bm25v_free_fused_shards(
    psql_bm25s_bm25v_loaded_shard *shards,
    uint64_t shard_count
);

static uint32_t psql_bm25s_bm25v_tail_vector_upper_gather_slot_bytes(
    uint64_t row_count
);

static bool psql_bm25s_bm25v_label_matches(
    const char *label,
    size_t label_len,
    char **query_labels,
    int query_label_count
);

static uint32_t
psql_bm25s_bm25v_read_u32_le(const uint8_t *ptr)
{
    return ((uint32_t) ptr[0]) |
        (((uint32_t) ptr[1]) << 8) |
        (((uint32_t) ptr[2]) << 16) |
        (((uint32_t) ptr[3]) << 24);
}

static uint16_t
psql_bm25s_bm25v_read_u16_le(const uint8_t *ptr)
{
    return ((uint16_t) ptr[0]) |
        (uint16_t) (((uint16_t) ptr[1]) << 8);
}

static uint64_t
psql_bm25s_bm25v_read_u64_le(const uint8_t *ptr)
{
    uint64_t lo = psql_bm25s_bm25v_read_u32_le(ptr);
    uint64_t hi = psql_bm25s_bm25v_read_u32_le(ptr + 4);

    return lo | (hi << 32);
}

static float
psql_bm25s_bm25v_read_f32_le(const uint8_t *ptr)
{
    union
    {
        float f;
        uint32_t u;
    } conv;

    conv.u = psql_bm25s_bm25v_read_u32_le(ptr);
    return conv.f;
}

static uint64_t
psql_bm25s_bm25v_read_uvarint_blob(
    const uint8_t *data,
    uint64_t pos,
    uint64_t limit,
    uint64_t *value_out
)
{
    uint64_t value = 0;
    int shift = 0;

    while (pos < limit)
    {
        uint8_t byte = data[pos++];
        uint64_t chunk = (uint64_t) (byte & UINT8_C(0x7f));

        if (shift == 63 && chunk > 1)
        {
            ereport(ERROR, (errmsg("BM25v varint is too large")));
        }
        value |= chunk << shift;
        if ((byte & UINT8_C(0x80)) == 0)
        {
            *value_out = value;
            return pos;
        }
        shift += 7;
        if (shift >= 64)
        {
            ereport(ERROR, (errmsg("BM25v varint is too large")));
        }
    }
    ereport(ERROR, (errmsg("truncated BM25v varint")));
}

static bool
psql_bm25s_bm25v_add_u64(uint64_t left, uint64_t right, uint64_t *out)
{
    if (UINT64_MAX - left < right)
    {
        return false;
    }
    *out = left + right;
    return true;
}

static bool
psql_bm25s_bm25v_mul_u64(uint64_t left, uint64_t right, uint64_t *out)
{
    if (left != 0 && right > UINT64_MAX / left)
    {
        return false;
    }
    *out = left * right;
    return true;
}

static int64
psql_bm25s_bm25v_i64(uint64_t value, const char *field_name)
{
    if (value > (uint64_t) PG_INT64_MAX)
    {
        ereport(
            ERROR,
            (
                errmsg("BM25v segment %s is too large for int8", field_name)
            )
        );
    }
    return (int64) value;
}

static Size
psql_bm25s_bm25v_alloc_size(uint64_t value, const char *field_name)
{
    if (value > (uint64_t) MaxAllocSize)
    {
        ereport(
            ERROR,
            (
                errmsg("BM25v segment %s is too large to allocate", field_name)
            )
        );
    }
    return (Size) value;
}

static bool
psql_bm25s_bm25v_range_valid(
    uint64_t file_size,
    uint64_t offset,
    uint64_t length
)
{
    if (offset > file_size)
    {
        return false;
    }
    return length <= file_size - offset;
}

static bool
psql_bm25s_bm25v_range_inside_overlay(uint64_t offset, uint64_t length)
{
    uint64_t overlay_end;
    uint64_t request_end;

    if (!psql_bm25s_bm25v_overlay.active)
    {
        return false;
    }
    if (psql_bm25s_bm25v_overlay.patch ||
        psql_bm25s_bm25v_overlay.section)
    {
        for (uint64_t index = 0;
             index < psql_bm25s_bm25v_overlay.record_count;
             index++)
        {
            uint64_t record_bytes = psql_bm25s_bm25v_overlay.patch ?
                PSQL_BM25S_BM25V_OVERLAY_PATCH_RECORD_BYTES :
                PSQL_BM25S_BM25V_OVERLAY_SECTION_RECORD_BYTES;
            uint64_t offset_delta = psql_bm25s_bm25v_overlay.section ? 8 : 0;
            uint64_t record_offset =
                psql_bm25s_bm25v_overlay.records_offset +
                index * record_bytes;
            uint64_t patch_offset =
                psql_bm25s_bm25v_overlay.offset +
                psql_bm25s_bm25v_read_u64_le(
                    psql_bm25s_bm25v_overlay.data + record_offset +
                        offset_delta
                );
            uint64_t patch_bytes = psql_bm25s_bm25v_read_u64_le(
                psql_bm25s_bm25v_overlay.data + record_offset +
                    offset_delta + 8
            );
            uint64_t patch_end;

            if (!psql_bm25s_bm25v_add_u64(
                    patch_offset,
                    patch_bytes,
                    &patch_end) ||
                !psql_bm25s_bm25v_add_u64(offset, length, &request_end))
            {
                ereport(ERROR, (errmsg("BM25v overlay range overflows")));
            }
            if (offset >= patch_offset && request_end <= patch_end)
            {
                return true;
            }
        }
        return false;
    }
    if (!psql_bm25s_bm25v_add_u64(
            psql_bm25s_bm25v_overlay.offset,
            psql_bm25s_bm25v_overlay.bytes,
            &overlay_end) ||
        !psql_bm25s_bm25v_add_u64(offset, length, &request_end))
    {
        ereport(ERROR, (errmsg("BM25v overlay range overflows")));
    }
    return offset >= psql_bm25s_bm25v_overlay.offset &&
        request_end <= overlay_end;
}

static bool
psql_bm25s_bm25v_overlay_copy_range(
    uint64_t offset,
    uint64_t length,
    void *dest
)
{
    if (!psql_bm25s_bm25v_range_inside_overlay(offset, length))
    {
        return false;
    }
    if (!psql_bm25s_bm25v_overlay.patch &&
        !psql_bm25s_bm25v_overlay.section)
    {
        memcpy(
            dest,
            psql_bm25s_bm25v_overlay.data +
                (offset - psql_bm25s_bm25v_overlay.offset),
            length
        );
        return true;
    }
    for (uint64_t index = 0;
         index < psql_bm25s_bm25v_overlay.record_count;
         index++)
    {
        uint64_t record_bytes = psql_bm25s_bm25v_overlay.patch ?
            PSQL_BM25S_BM25V_OVERLAY_PATCH_RECORD_BYTES :
            PSQL_BM25S_BM25V_OVERLAY_SECTION_RECORD_BYTES;
        uint64_t offset_delta = psql_bm25s_bm25v_overlay.section ? 8 : 0;
        uint64_t record_offset =
            psql_bm25s_bm25v_overlay.records_offset +
            index * record_bytes;
        uint64_t patch_offset =
            psql_bm25s_bm25v_overlay.offset +
            psql_bm25s_bm25v_read_u64_le(
                psql_bm25s_bm25v_overlay.data + record_offset + offset_delta
            );
        uint64_t patch_bytes = psql_bm25s_bm25v_read_u64_le(
            psql_bm25s_bm25v_overlay.data + record_offset + offset_delta + 8
        );
        uint64_t patch_data_offset = psql_bm25s_bm25v_read_u64_le(
            psql_bm25s_bm25v_overlay.data + record_offset + offset_delta + 16
        );
        uint64_t request_end;
        uint64_t patch_end;

        if (!psql_bm25s_bm25v_add_u64(offset, length, &request_end) ||
            !psql_bm25s_bm25v_add_u64(patch_offset, patch_bytes, &patch_end))
        {
            ereport(ERROR, (errmsg("BM25v overlay range overflows")));
        }
        if (offset >= patch_offset && request_end <= patch_end)
        {
            memcpy(
                dest,
                psql_bm25s_bm25v_overlay.data + patch_data_offset +
                    (offset - patch_offset),
                length
            );
            return true;
        }
    }
    return false;
}

static bool
psql_bm25s_bm25v_overlay_patch_page(
    uint64_t page_start,
    uint64_t page_bytes,
    uint8_t *dest,
    uint64_t *used_bytes,
    bool *covers_page
)
{
    bool patched = false;
    uint64_t page_end;

    *covers_page = false;
    if (!psql_bm25s_bm25v_overlay.active)
    {
        return false;
    }
    if (!psql_bm25s_bm25v_add_u64(page_start, page_bytes, &page_end))
    {
        ereport(ERROR, (errmsg("BM25v overlay range overflows")));
    }
    if (!psql_bm25s_bm25v_overlay.patch &&
        !psql_bm25s_bm25v_overlay.section)
    {
        uint64_t overlay_end;

        if (!psql_bm25s_bm25v_add_u64(
                psql_bm25s_bm25v_overlay.offset,
                psql_bm25s_bm25v_overlay.bytes,
                &overlay_end))
        {
            ereport(ERROR, (errmsg("BM25v overlay range overflows")));
        }
        if (page_start < overlay_end &&
            page_end > psql_bm25s_bm25v_overlay.offset)
        {
            uint64_t copy_start = Max(
                page_start,
                psql_bm25s_bm25v_overlay.offset
            );
            uint64_t copy_end = Min(page_end, overlay_end);
            uint64_t page_offset = copy_start - page_start;
            uint64_t overlay_offset =
                copy_start - psql_bm25s_bm25v_overlay.offset;
            uint64_t copy_bytes = copy_end - copy_start;

            memcpy(
                dest + page_offset,
                psql_bm25s_bm25v_overlay.data + overlay_offset,
                copy_bytes
            );
            *used_bytes = Max(*used_bytes, page_offset + copy_bytes);
            *covers_page = page_start >= psql_bm25s_bm25v_overlay.offset &&
                page_end <= overlay_end;
            patched = true;
        }
        return patched;
    }

    for (uint64_t index = 0;
         index < psql_bm25s_bm25v_overlay.record_count;
         index++)
    {
        uint64_t record_bytes = psql_bm25s_bm25v_overlay.patch ?
            PSQL_BM25S_BM25V_OVERLAY_PATCH_RECORD_BYTES :
            PSQL_BM25S_BM25V_OVERLAY_SECTION_RECORD_BYTES;
        uint64_t offset_delta = psql_bm25s_bm25v_overlay.section ? 8 : 0;
        uint64_t record_offset =
            psql_bm25s_bm25v_overlay.records_offset +
            index * record_bytes;
        uint64_t patch_offset =
            psql_bm25s_bm25v_overlay.offset +
            psql_bm25s_bm25v_read_u64_le(
                psql_bm25s_bm25v_overlay.data + record_offset + offset_delta
            );
        uint64_t patch_bytes = psql_bm25s_bm25v_read_u64_le(
            psql_bm25s_bm25v_overlay.data + record_offset + offset_delta + 8
        );
        uint64_t patch_data_offset = psql_bm25s_bm25v_read_u64_le(
            psql_bm25s_bm25v_overlay.data + record_offset + offset_delta + 16
        );
        uint64_t patch_end;

        if (!psql_bm25s_bm25v_add_u64(patch_offset, patch_bytes, &patch_end))
        {
            ereport(ERROR, (errmsg("BM25v overlay range overflows")));
        }
        if (page_start < patch_end && page_end > patch_offset)
        {
            uint64_t copy_start = Max(page_start, patch_offset);
            uint64_t copy_end = Min(page_end, patch_end);
            uint64_t page_offset = copy_start - page_start;
            uint64_t patch_data_delta = copy_start - patch_offset;
            uint64_t copy_bytes = copy_end - copy_start;

            memcpy(
                dest + page_offset,
                psql_bm25s_bm25v_overlay.data + patch_data_offset +
                    patch_data_delta,
                copy_bytes
            );
            *used_bytes = Max(*used_bytes, page_offset + copy_bytes);
            if (page_start >= patch_offset && page_end <= patch_end)
            {
                *covers_page = true;
            }
            patched = true;
        }
    }
    return patched;
}

static bool
psql_bm25s_bm25v_overlay_find_section(
    const char *tag,
    uint64_t *section_global_offset_out,
    uint64_t *section_bytes_out
)
{
    if (!psql_bm25s_bm25v_overlay.active ||
        !psql_bm25s_bm25v_overlay.section)
    {
        return false;
    }
    for (uint64_t index = 0;
         index < psql_bm25s_bm25v_overlay.record_count;
         index++)
    {
        uint64_t record_offset =
            psql_bm25s_bm25v_overlay.records_offset +
            index * PSQL_BM25S_BM25V_OVERLAY_SECTION_RECORD_BYTES;
        uint64_t section_offset;
        uint64_t section_bytes;

        if (memcmp(
                psql_bm25s_bm25v_overlay.data + record_offset,
                tag,
                8) != 0)
        {
            continue;
        }
        section_offset = psql_bm25s_bm25v_read_u64_le(
            psql_bm25s_bm25v_overlay.data + record_offset + 8
        );
        section_bytes = psql_bm25s_bm25v_read_u64_le(
            psql_bm25s_bm25v_overlay.data + record_offset + 16
        );
        if (!psql_bm25s_bm25v_add_u64(
                psql_bm25s_bm25v_overlay.offset,
                section_offset,
                section_global_offset_out))
        {
            ereport(ERROR, (errmsg("BM25v overlay section range overflows")));
        }
        *section_bytes_out = section_bytes;
        return true;
    }
    return false;
}

static uint64_t
psql_bm25s_bm25v_div_ceil_u64(uint64_t value, uint64_t divisor)
{
    if (divisor == 0)
    {
        ereport(ERROR, (errmsg("BM25v division by zero")));
    }
    return (value / divisor) + (value % divisor == 0 ? 0 : 1);
}

static bool
psql_bm25s_bm25v_has_block_metadata(
    const psql_bm25s_bm25v_segment_view *segment
)
{
    return segment->block_size > 0 ||
        segment->block_count > 0 ||
        segment->block_metadata_offset > 0 ||
        segment->block_metadata_bytes > 0;
}

static bool
psql_bm25s_bm25v_has_hivf_metadata(
    const psql_bm25s_bm25v_segment_view *segment
)
{
    return (
        segment->flags & PSQL_BM25S_BM25V_SEGMENT_FLAG_HIVF_METADATA
    ) != 0;
}

static bool
psql_bm25s_bm25v_has_shard_forest_metadata(
    const psql_bm25s_bm25v_segment_view *segment
)
{
    return (
        segment->flags & PSQL_BM25S_BM25V_SEGMENT_FLAG_SHARD_FOREST_METADATA
    ) != 0;
}

static uint64_t
psql_bm25s_bm25v_block_metadata_stride(
    const psql_bm25s_bm25v_segment_view *segment
)
{
    uint64_t codes;

    if (!psql_bm25s_bm25v_mul_u64(segment->dimensions, 2, &codes) ||
        !psql_bm25s_bm25v_add_u64(codes, sizeof(float) * 2ULL, &codes))
    {
        ereport(ERROR, (errmsg("BM25v block metadata stride overflows")));
    }
    return codes;
}

static bool
psql_bm25s_bm25v_can_use_hivf_qbox(
    const psql_bm25s_bm25v_segment_view *segment
)
{
    return segment->levels == 256 &&
        segment->code_bytes_per_record == segment->dimensions;
}

static float
psql_bm25s_bm25v_qbox_candidate_lower(
    const uint8_t *min_codes,
    const uint8_t *max_codes,
    float max_error,
    const float *mins,
    const float *steps,
    const float *query,
    size_t dimensions
)
{
    double squared = 0.0;
    float lower;

    if (max_error < 0.0f || !isfinite(max_error))
    {
        ereport(ERROR, (errmsg("BM25v hIVF qbox error is invalid")));
    }

    for (size_t dim = 0; dim < dimensions; dim++)
    {
        uint8_t min_code = min_codes[dim];
        uint8_t max_code = max_codes[dim];
        float min_value;
        float max_value;
        float diff = 0.0f;

        if (min_code > max_code)
        {
            ereport(ERROR, (errmsg("BM25v hIVF qbox codes are invalid")));
        }
        min_value = mins[dim] + (float) min_code * steps[dim];
        max_value = mins[dim] + (float) max_code * steps[dim];
        if (!isfinite(min_value) || !isfinite(max_value))
        {
            ereport(ERROR, (errmsg("BM25v hIVF qbox values are invalid")));
        }
        if (query[dim] < min_value)
        {
            diff = min_value - query[dim];
        }
        else if (query[dim] > max_value)
        {
            diff = query[dim] - max_value;
        }
        squared += (double) diff * (double) diff;
    }

    lower = sqrt(squared) - max_error;
    return lower > 0.0f ? lower : 0.0f;
}

static uint8_t *
psql_bm25s_bm25v_read_file(text *path_text, size_t *size_out)
{
    char *path = text_to_cstring(path_text);
    FILE *file;
    long file_size;
    uint8_t *data;

    if (!superuser())
    {
        ereport(
            ERROR,
            (
                errcode(ERRCODE_INSUFFICIENT_PRIVILEGE),
                errmsg("BM25v external segment diagnostics require superuser")
            )
        );
    }

    file = AllocateFile(path, "rb");
    if (file == NULL)
    {
        ereport(
            ERROR,
            (
                errcode_for_file_access(),
                errmsg("could not open BM25v segment file \"%s\": %m", path)
            )
        );
    }

    if (fseek(file, 0, SEEK_END) != 0)
    {
        FreeFile(file);
        ereport(
            ERROR,
            (
                errcode_for_file_access(),
                errmsg("could not seek BM25v segment file \"%s\": %m", path)
            )
        );
    }
    errno = 0;
    file_size = ftell(file);
    if (file_size < 0 || errno != 0)
    {
        FreeFile(file);
        ereport(
            ERROR,
            (
                errcode_for_file_access(),
                errmsg("could not size BM25v segment file \"%s\": %m", path)
            )
        );
    }
    if (file_size < (long) PSQL_BM25S_BM25V_SEGMENT_HEADER_BYTES)
    {
        FreeFile(file);
        ereport(ERROR, (errmsg("BM25v segment file is too small")));
    }
    if (fseek(file, 0, SEEK_SET) != 0)
    {
        FreeFile(file);
        ereport(
            ERROR,
            (
                errcode_for_file_access(),
                errmsg("could not rewind BM25v segment file \"%s\": %m", path)
            )
        );
    }

    data = palloc((Size) file_size);
    if (fread(data, 1, (size_t) file_size, file) != (size_t) file_size)
    {
        FreeFile(file);
        ereport(
            ERROR,
            (
                errcode_for_file_access(),
                errmsg("could not read BM25v segment file \"%s\": %m", path)
            )
        );
    }
    FreeFile(file);

    *size_out = (size_t) file_size;
    return data;
}

static void
psql_bm25s_bm25v_validate_canonical_layout(
    psql_bm25s_bm25v_segment_view *segment
)
{
    uint64_t dim = segment->dimensions;
    uint64_t records = segment->base_records;
    uint64_t mins_offset = PSQL_BM25S_BM25V_SEGMENT_HEADER_BYTES;
    uint64_t steps_offset;
    uint64_t errors_offset;
    uint64_t doc_ids_offset;
    uint64_t codes_offset;
    uint64_t codes_end;
    uint64_t total_bytes;
    uint64_t dim_floats;
    uint64_t record_errors;
    uint64_t record_doc_ids;
    uint64_t code_bytes;
    bool block_flag;
    bool hivf_flag;
    bool shard_forest_flag;

    if (!psql_bm25s_bm25v_mul_u64(dim, sizeof(float), &dim_floats) ||
        !psql_bm25s_bm25v_mul_u64(records, sizeof(float), &record_errors) ||
        !psql_bm25s_bm25v_mul_u64(records, sizeof(uint64_t), &record_doc_ids) ||
        !psql_bm25s_bm25v_mul_u64(
            records,
            segment->code_bytes_per_record,
            &code_bytes
        ) ||
        !psql_bm25s_bm25v_add_u64(mins_offset, dim_floats, &steps_offset) ||
        !psql_bm25s_bm25v_add_u64(steps_offset, dim_floats, &errors_offset) ||
        !psql_bm25s_bm25v_add_u64(
            errors_offset,
            record_errors,
            &doc_ids_offset
        ) ||
        !psql_bm25s_bm25v_add_u64(
            doc_ids_offset,
            record_doc_ids,
            &codes_offset
        ) ||
        !psql_bm25s_bm25v_add_u64(codes_offset, code_bytes, &codes_end))
    {
        ereport(ERROR, (errmsg("BM25v segment canonical layout overflows")));
    }

    block_flag = (
        segment->flags & PSQL_BM25S_BM25V_SEGMENT_FLAG_BLOCK_METADATA
    ) != 0;
    hivf_flag = psql_bm25s_bm25v_has_hivf_metadata(segment);
    shard_forest_flag = psql_bm25s_bm25v_has_shard_forest_metadata(segment);
    if ((segment->flags & ~PSQL_BM25S_BM25V_SEGMENT_FLAGS_SUPPORTED) != 0)
    {
        ereport(ERROR, (errmsg("BM25v segment has unsupported flags")));
    }
    if (hivf_flag && shard_forest_flag)
    {
        ereport(
            ERROR,
            (errmsg("BM25v segment cannot contain both hIVF and shard forest"))
        );
    }
    if (psql_bm25s_bm25v_has_block_metadata(segment) != block_flag)
    {
        ereport(ERROR, (errmsg("BM25v segment has invalid block flags")));
    }

    total_bytes = codes_end;
    if (block_flag)
    {
        uint64_t block_count;
        uint64_t block_metadata_bytes;
        uint64_t block_stride;
        uint64_t stream_record_bytes;
        uint64_t max_block_records;

        if (segment->block_size == 0)
        {
            ereport(ERROR, (errmsg("BM25v block metadata has zero block size")));
        }
        stream_record_bytes = (
            (uint64_t) segment->code_bytes_per_record +
            sizeof(float) +
            sizeof(uint64_t)
        );
        max_block_records = PSQL_BM25S_BM25V_STREAM_CHUNK_BYTES /
            stream_record_bytes;
        if (max_block_records == 0)
        {
            max_block_records = 1;
        }
        if ((uint64_t) segment->block_size > max_block_records)
        {
            ereport(
                ERROR,
                (errmsg("BM25v block size exceeds stream buffer budget"))
            );
        }
        block_count = psql_bm25s_bm25v_div_ceil_u64(
            records,
            segment->block_size
        );
        block_stride = psql_bm25s_bm25v_block_metadata_stride(segment);
        if (!psql_bm25s_bm25v_mul_u64(
                block_count,
                block_stride,
                &block_metadata_bytes) ||
            !psql_bm25s_bm25v_add_u64(
                codes_end,
                block_metadata_bytes,
                &total_bytes))
        {
            ereport(ERROR, (errmsg("BM25v block metadata layout overflows")));
        }
        if (segment->block_count != block_count ||
            segment->block_metadata_offset != codes_end ||
            segment->block_metadata_bytes != block_metadata_bytes)
        {
            ereport(
                ERROR,
                (errmsg("BM25v block metadata does not match canonical layout"))
            );
        }
    }
    if (hivf_flag || shard_forest_flag)
    {
        if (segment->total_bytes <= total_bytes)
        {
            ereport(ERROR, (errmsg("BM25v segment metadata is empty")));
        }
        segment->segment_metadata_offset = total_bytes;
        segment->segment_metadata_bytes = segment->total_bytes - total_bytes;
        if (hivf_flag)
        {
            segment->hivf_metadata_offset = segment->segment_metadata_offset;
            segment->hivf_metadata_bytes = segment->segment_metadata_bytes;
        }
        else
        {
            segment->shard_forest_metadata_offset =
                segment->segment_metadata_offset;
            segment->shard_forest_metadata_bytes =
                segment->segment_metadata_bytes;
        }
        total_bytes = segment->total_bytes;
    }

    if (segment->mins_offset != mins_offset ||
        segment->steps_offset != steps_offset ||
        segment->errors_offset != errors_offset ||
        segment->doc_ids_offset != doc_ids_offset ||
        segment->codes_offset != codes_offset ||
        segment->total_bytes != total_bytes)
    {
        ereport(
            ERROR,
            (errmsg("BM25v segment offsets do not match V1 canonical layout"))
        );
    }

    if (!psql_bm25s_bm25v_range_valid(segment->file_size, mins_offset, dim_floats) ||
        !psql_bm25s_bm25v_range_valid(segment->file_size, steps_offset, dim_floats) ||
        !psql_bm25s_bm25v_range_valid(
            segment->file_size,
            errors_offset,
            record_errors
        ) ||
        !psql_bm25s_bm25v_range_valid(
            segment->file_size,
            doc_ids_offset,
            record_doc_ids
        ) ||
        !psql_bm25s_bm25v_range_valid(
            segment->file_size,
            codes_offset,
            code_bytes
        ) ||
        (
            psql_bm25s_bm25v_has_block_metadata(segment) &&
            !psql_bm25s_bm25v_range_valid(
                segment->file_size,
                segment->block_metadata_offset,
                segment->block_metadata_bytes
            )
        ) ||
        (
            segment->segment_metadata_bytes > 0 &&
            !psql_bm25s_bm25v_range_valid(
                segment->file_size,
                segment->segment_metadata_offset,
                segment->segment_metadata_bytes
            )
        ))
    {
        ereport(ERROR, (errmsg("BM25v segment contains invalid ranges")));
    }
}

static psql_bm25s_bm25v_segment_view
psql_bm25s_bm25v_parse_segment_header(
    const uint8_t *header,
    size_t file_size
)
{
    psql_bm25s_bm25v_segment_view segment;

    memset(&segment, 0, sizeof(segment));
    if (file_size < PSQL_BM25S_BM25V_SEGMENT_HEADER_BYTES)
    {
        ereport(ERROR, (errmsg("BM25v segment is too small")));
    }
    segment.file_size = file_size;

    if (memcmp(header, PSQL_BM25S_BM25V_SEGMENT_MAGIC, 8) != 0)
    {
        ereport(ERROR, (errmsg("invalid BM25v segment magic")));
    }

    segment.version = psql_bm25s_bm25v_read_u32_le(header + 8);
    segment.header_bytes = psql_bm25s_bm25v_read_u32_le(header + 12);
    segment.flags = psql_bm25s_bm25v_read_u32_le(header + 16);
    segment.levels = psql_bm25s_bm25v_read_u32_le(header + 20);
    segment.dimensions = psql_bm25s_bm25v_read_u32_le(header + 24);
    segment.code_bytes_per_record =
        psql_bm25s_bm25v_read_u32_le(header + 28);
    segment.full_vector_bytes_per_record =
        psql_bm25s_bm25v_read_u32_le(header + 32);
    segment.block_size = psql_bm25s_bm25v_read_u32_le(header + 36);
    segment.generation_id = psql_bm25s_bm25v_read_u64_le(header + 40);
    segment.base_records = psql_bm25s_bm25v_read_u64_le(header + 48);
    segment.mins_offset = psql_bm25s_bm25v_read_u64_le(header + 56);
    segment.steps_offset = psql_bm25s_bm25v_read_u64_le(header + 64);
    segment.errors_offset = psql_bm25s_bm25v_read_u64_le(header + 72);
    segment.doc_ids_offset = psql_bm25s_bm25v_read_u64_le(header + 80);
    segment.codes_offset = psql_bm25s_bm25v_read_u64_le(header + 88);
    segment.total_bytes = psql_bm25s_bm25v_read_u64_le(header + 96);
    segment.block_metadata_offset =
        psql_bm25s_bm25v_read_u64_le(header + 104);
    segment.block_count = psql_bm25s_bm25v_read_u64_le(header + 112);
    segment.block_metadata_bytes =
        psql_bm25s_bm25v_read_u64_le(header + 120);

    if (segment.version != PSQL_BM25S_BM25V_SEGMENT_VERSION ||
        segment.header_bytes != PSQL_BM25S_BM25V_SEGMENT_HEADER_BYTES)
    {
        ereport(ERROR, (errmsg("unsupported BM25v segment version/header")));
    }
    if (segment.levels < 2 || segment.levels > 256)
    {
        ereport(ERROR, (errmsg("unsupported BM25v scalar level count")));
    }
    if (segment.dimensions == 0)
    {
        ereport(ERROR, (errmsg("BM25v segment dimensions must be positive")));
    }
    if (segment.base_records == 0)
    {
        ereport(ERROR, (errmsg("BM25v segment base_records must be positive")));
    }
    if (segment.base_records > (uint64_t) SIZE_MAX)
    {
        ereport(ERROR, (errmsg("BM25v segment has too many records")));
    }
    if (segment.code_bytes_per_record != segment.dimensions)
    {
        ereport(ERROR, (errmsg("BM25v V1 expects one code byte per dimension")));
    }
    if (segment.total_bytes != (uint64_t) segment.file_size)
    {
        ereport(ERROR, (errmsg("BM25v segment total size mismatch")));
    }

    psql_bm25s_bm25v_validate_canonical_layout(&segment);
    return segment;
}

static void
psql_bm25s_bm25v_validate_lexical_upper_metadata(
    const uint8_t *data,
    uint64_t offset,
    uint64_t bytes,
    uint64_t *field_term_count_out,
    uint64_t *posting_count_out
)
{
    uint64_t field_term_count;
    uint64_t posting_count;
    uint64_t field_term_records_offset;
    uint64_t labels_offset;
    uint64_t labels_bytes;
    uint64_t postings_offset;
    uint64_t total_bytes;
    uint64_t expected_labels_offset;
    uint64_t expected_postings_offset;
    uint64_t previous_posting_end = 0;
    uint64_t previous_label_offset = 0;
    uint64_t previous_label_bytes = 0;
    uint64_t field_term_records_bytes;
    uint64_t posting_bytes;
    bool have_previous_label = false;

    if (!psql_bm25s_bm25v_range_valid(
            bytes,
            0,
            PSQL_BM25S_BM25V_LEXICAL_UPPER_HEADER_BYTES))
    {
        ereport(ERROR, (errmsg("BM25v lexical upper header is too small")));
    }
    if (memcmp(data + offset, PSQL_BM25S_BM25V_LEXICAL_UPPER_MAGIC, 8) != 0)
    {
        ereport(ERROR, (errmsg("invalid BM25v lexical upper metadata magic")));
    }
    if (
        psql_bm25s_bm25v_read_u32_le(data + offset + 8) !=
            PSQL_BM25S_BM25V_LEXICAL_UPPER_VERSION ||
        psql_bm25s_bm25v_read_u32_le(data + offset + 12) !=
            PSQL_BM25S_BM25V_LEXICAL_UPPER_HEADER_BYTES ||
        psql_bm25s_bm25v_read_u32_le(data + offset + 16) !=
            PSQL_BM25S_BM25V_LEXICAL_UPPER_FIELD_TERM_BYTES ||
        psql_bm25s_bm25v_read_u32_le(data + offset + 20) !=
            PSQL_BM25S_BM25V_LEXICAL_UPPER_POSTING_BYTES)
    {
        ereport(
            ERROR,
            (errmsg("unsupported BM25v lexical upper metadata version/header"))
        );
    }

    field_term_count = psql_bm25s_bm25v_read_u64_le(data + offset + 24);
    posting_count = psql_bm25s_bm25v_read_u64_le(data + offset + 32);
    field_term_records_offset =
        psql_bm25s_bm25v_read_u64_le(data + offset + 40);
    labels_offset = psql_bm25s_bm25v_read_u64_le(data + offset + 48);
    labels_bytes = psql_bm25s_bm25v_read_u64_le(data + offset + 56);
    postings_offset = psql_bm25s_bm25v_read_u64_le(data + offset + 64);
    total_bytes = psql_bm25s_bm25v_read_u64_le(data + offset + 72);

    if (total_bytes != bytes)
    {
        ereport(ERROR, (errmsg("BM25v lexical upper size mismatch")));
    }
    if (!psql_bm25s_bm25v_mul_u64(
            field_term_count,
            PSQL_BM25S_BM25V_LEXICAL_UPPER_FIELD_TERM_BYTES,
            &expected_labels_offset) ||
        !psql_bm25s_bm25v_add_u64(
            PSQL_BM25S_BM25V_LEXICAL_UPPER_HEADER_BYTES,
            expected_labels_offset,
            &expected_labels_offset) ||
        !psql_bm25s_bm25v_add_u64(
            expected_labels_offset,
            labels_bytes,
            &expected_postings_offset))
    {
        ereport(ERROR, (errmsg("BM25v lexical upper layout overflows")));
    }
    if (
        field_term_records_offset !=
            PSQL_BM25S_BM25V_LEXICAL_UPPER_HEADER_BYTES ||
        labels_offset != expected_labels_offset ||
        postings_offset != expected_postings_offset)
    {
        ereport(ERROR, (errmsg("BM25v lexical upper offsets are not canonical")));
    }
    if (!psql_bm25s_bm25v_mul_u64(
            field_term_count,
            PSQL_BM25S_BM25V_LEXICAL_UPPER_FIELD_TERM_BYTES,
            &field_term_records_bytes) ||
        !psql_bm25s_bm25v_mul_u64(
            posting_count,
            PSQL_BM25S_BM25V_LEXICAL_UPPER_POSTING_BYTES,
            &posting_bytes))
    {
        ereport(ERROR, (errmsg("BM25v lexical upper range overflows")));
    }
    if (!psql_bm25s_bm25v_range_valid(
            bytes,
            field_term_records_offset,
            field_term_records_bytes) ||
        !psql_bm25s_bm25v_range_valid(bytes, labels_offset, labels_bytes) ||
        !psql_bm25s_bm25v_range_valid(
            bytes,
            postings_offset,
            posting_bytes))
    {
        ereport(ERROR, (errmsg("BM25v lexical upper has invalid ranges")));
    }

    for (uint64_t index = 0; index < field_term_count; index++)
    {
        uint64_t record_offset = offset + field_term_records_offset +
            index * PSQL_BM25S_BM25V_LEXICAL_UPPER_FIELD_TERM_BYTES;
        uint64_t label_offset = psql_bm25s_bm25v_read_u64_le(
            data + record_offset
        );
        uint64_t label_bytes_for_term = psql_bm25s_bm25v_read_u64_le(
            data + record_offset + 8
        );
        uint64_t posting_offset = psql_bm25s_bm25v_read_u64_le(
            data + record_offset + 16
        );
        uint64_t posting_count_for_term = psql_bm25s_bm25v_read_u64_le(
            data + record_offset + 24
        );

        if (!psql_bm25s_bm25v_range_valid(
                labels_bytes,
                label_offset,
                label_bytes_for_term) ||
            posting_offset != previous_posting_end)
        {
            ereport(ERROR, (errmsg("BM25v lexical upper record is invalid")));
        }
        if (label_bytes_for_term > (uint64_t) SIZE_MAX)
        {
            ereport(ERROR, (errmsg("BM25v lexical upper label is too large")));
        }
        if (have_previous_label)
        {
            size_t previous_size = (size_t) previous_label_bytes;
            size_t label_size = (size_t) label_bytes_for_term;
            size_t common = Min(previous_size, label_size);
            int cmp = memcmp(
                data + offset + labels_offset + previous_label_offset,
                data + offset + labels_offset + label_offset,
                common
            );

            if (cmp > 0 || (cmp == 0 && previous_size >= label_size))
            {
                ereport(
                    ERROR,
                    (errmsg("BM25v lexical upper labels are not sorted"))
                );
            }
        }
        previous_label_offset = label_offset;
        previous_label_bytes = label_bytes_for_term;
        have_previous_label = true;
        if (!psql_bm25s_bm25v_add_u64(
                previous_posting_end,
                posting_count_for_term,
                &previous_posting_end) ||
            previous_posting_end > posting_count)
        {
            ereport(ERROR, (errmsg("BM25v lexical upper postings overflow")));
        }
    }
    if (previous_posting_end != posting_count)
    {
        ereport(ERROR, (errmsg("BM25v lexical upper postings are incomplete")));
    }

    *field_term_count_out = field_term_count;
    *posting_count_out = posting_count;
}

static void
psql_bm25s_bm25v_validate_lexical_row_metadata(
    const uint8_t *data,
    uint64_t offset,
    uint64_t bytes,
    uint64_t base_records,
    uint64_t *field_term_count_out,
    uint64_t *posting_count_out
)
{
    uint64_t field_term_count;
    uint64_t posting_count;
    uint64_t decoded_posting_count = 0;
    uint64_t field_term_records_offset;
    uint64_t labels_offset;
    uint64_t labels_bytes;
    uint64_t postings_offset;
    uint64_t total_bytes;
    uint64_t expected_labels_offset;
    uint64_t expected_postings_offset;
    uint64_t previous_posting_end = 0;
    uint64_t previous_label_offset = 0;
    uint64_t previous_label_bytes = 0;
    uint64_t field_term_records_bytes;
    bool have_previous_label = false;

    if (!psql_bm25s_bm25v_range_valid(
            bytes,
            0,
            PSQL_BM25S_BM25V_LEXICAL_ROW_HEADER_BYTES))
    {
        ereport(ERROR, (errmsg("BM25v lexical row header is too small")));
    }
    if (memcmp(data + offset, PSQL_BM25S_BM25V_LEXICAL_ROW_MAGIC, 8) != 0)
    {
        ereport(ERROR, (errmsg("invalid BM25v lexical row metadata magic")));
    }
    if (
        psql_bm25s_bm25v_read_u32_le(data + offset + 8) !=
            PSQL_BM25S_BM25V_LEXICAL_ROW_VERSION ||
        psql_bm25s_bm25v_read_u32_le(data + offset + 12) !=
            PSQL_BM25S_BM25V_LEXICAL_ROW_HEADER_BYTES ||
        psql_bm25s_bm25v_read_u32_le(data + offset + 16) !=
            PSQL_BM25S_BM25V_LEXICAL_ROW_FIELD_TERM_BYTES ||
        psql_bm25s_bm25v_read_u32_le(data + offset + 20) !=
            PSQL_BM25S_BM25V_LEXICAL_ROW_POSTING_BYTES)
    {
        ereport(
            ERROR,
            (errmsg("unsupported BM25v lexical row metadata version/header"))
        );
    }

    field_term_count = psql_bm25s_bm25v_read_u64_le(data + offset + 24);
    posting_count = psql_bm25s_bm25v_read_u64_le(data + offset + 32);
    field_term_records_offset =
        psql_bm25s_bm25v_read_u64_le(data + offset + 40);
    labels_offset = psql_bm25s_bm25v_read_u64_le(data + offset + 48);
    labels_bytes = psql_bm25s_bm25v_read_u64_le(data + offset + 56);
    postings_offset = psql_bm25s_bm25v_read_u64_le(data + offset + 64);
    total_bytes = psql_bm25s_bm25v_read_u64_le(data + offset + 72);

    if (total_bytes != bytes)
    {
        ereport(ERROR, (errmsg("BM25v lexical row size mismatch")));
    }
    if (!psql_bm25s_bm25v_mul_u64(
            field_term_count,
            PSQL_BM25S_BM25V_LEXICAL_ROW_FIELD_TERM_BYTES,
            &expected_labels_offset) ||
        !psql_bm25s_bm25v_add_u64(
            PSQL_BM25S_BM25V_LEXICAL_ROW_HEADER_BYTES,
            expected_labels_offset,
            &expected_labels_offset) ||
        !psql_bm25s_bm25v_add_u64(
            expected_labels_offset,
            labels_bytes,
            &expected_postings_offset))
    {
        ereport(ERROR, (errmsg("BM25v lexical row layout overflows")));
    }
    if (
        field_term_records_offset !=
            PSQL_BM25S_BM25V_LEXICAL_ROW_HEADER_BYTES ||
        labels_offset != expected_labels_offset ||
        postings_offset != expected_postings_offset)
    {
        ereport(ERROR, (errmsg("BM25v lexical row offsets are not canonical")));
    }
    if (!psql_bm25s_bm25v_mul_u64(
            field_term_count,
            PSQL_BM25S_BM25V_LEXICAL_ROW_FIELD_TERM_BYTES,
            &field_term_records_bytes) ||
        postings_offset > bytes)
    {
        ereport(ERROR, (errmsg("BM25v lexical row range overflows")));
    }
    if (!psql_bm25s_bm25v_range_valid(
            bytes,
            field_term_records_offset,
            field_term_records_bytes) ||
        !psql_bm25s_bm25v_range_valid(bytes, labels_offset, labels_bytes) ||
        !psql_bm25s_bm25v_range_valid(bytes, postings_offset,
            total_bytes - postings_offset))
    {
        ereport(ERROR, (errmsg("BM25v lexical row has invalid ranges")));
    }

    for (uint64_t index = 0; index < field_term_count; index++)
    {
        uint64_t record_offset = offset + field_term_records_offset +
            index * PSQL_BM25S_BM25V_LEXICAL_ROW_FIELD_TERM_BYTES;
        uint64_t label_offset = psql_bm25s_bm25v_read_u64_le(
            data + record_offset
        );
        uint64_t label_bytes_for_term = psql_bm25s_bm25v_read_u64_le(
            data + record_offset + 8
        );
        uint64_t posting_offset = psql_bm25s_bm25v_read_u64_le(
            data + record_offset + 16
        );
        uint64_t posting_count_for_term = psql_bm25s_bm25v_read_u64_le(
            data + record_offset + 24
        );
        uint64_t payload_pos = offset + postings_offset + posting_offset;
        uint64_t payload_limit = offset + total_bytes;
        uint64_t previous_row_id = 0;
        bool have_previous_row = false;

        if (!psql_bm25s_bm25v_range_valid(
                labels_bytes,
                label_offset,
                label_bytes_for_term) ||
            posting_offset != previous_posting_end ||
            posting_offset > total_bytes - postings_offset)
        {
            ereport(ERROR, (errmsg("BM25v lexical row record is invalid")));
        }
        if (label_bytes_for_term > (uint64_t) SIZE_MAX)
        {
            ereport(ERROR, (errmsg("BM25v lexical row label is too large")));
        }
        if (have_previous_label)
        {
            size_t previous_size = (size_t) previous_label_bytes;
            size_t label_size = (size_t) label_bytes_for_term;
            size_t common = Min(previous_size, label_size);
            int cmp = memcmp(
                data + offset + labels_offset + previous_label_offset,
                data + offset + labels_offset + label_offset,
                common
            );

            if (cmp > 0 || (cmp == 0 && previous_size >= label_size))
            {
                ereport(ERROR, (errmsg("BM25v lexical row labels are not sorted")));
            }
        }
        previous_label_offset = label_offset;
        previous_label_bytes = label_bytes_for_term;
        have_previous_label = true;
        if (!psql_bm25s_bm25v_add_u64(
                decoded_posting_count,
                posting_count_for_term,
                &decoded_posting_count) ||
            decoded_posting_count > posting_count)
        {
            ereport(ERROR, (errmsg("BM25v lexical row postings overflow")));
        }
        for (uint64_t posting = 0; posting < posting_count_for_term; posting++)
        {
            uint64_t delta;
            uint64_t row_id;
            float contribution;

            payload_pos = psql_bm25s_bm25v_read_uvarint_blob(
                data,
                payload_pos,
                payload_limit,
                &delta
            );
            if (!psql_bm25s_bm25v_range_valid(
                    payload_limit,
                    payload_pos,
                    sizeof(float)))
            {
                ereport(
                    ERROR,
                    (errmsg("BM25v lexical row contribution is truncated"))
                );
            }
            contribution = psql_bm25s_bm25v_read_f32_le(data + payload_pos);
            payload_pos += sizeof(float);
            if (have_previous_row)
            {
                if (!psql_bm25s_bm25v_add_u64(
                        previous_row_id,
                        delta,
                        &row_id))
                {
                    ereport(ERROR, (errmsg("BM25v lexical row id overflows")));
                }
            }
            else
            {
                row_id = delta;
            }
            if ((uint64_t) row_id >= base_records ||
                (have_previous_row && row_id <= previous_row_id))
            {
                ereport(ERROR, (errmsg("BM25v lexical row id is invalid")));
            }
            if (!isfinite(contribution) || contribution < 0.0f)
            {
                ereport(
                    ERROR,
                    (errmsg("BM25v lexical row contribution is invalid"))
                );
            }
            previous_row_id = row_id;
            have_previous_row = true;
        }
        previous_posting_end = payload_pos - offset - postings_offset;
    }
    if (decoded_posting_count != posting_count)
    {
        ereport(ERROR, (errmsg("BM25v lexical row posting count mismatch")));
    }
    if (previous_posting_end != total_bytes - postings_offset)
    {
        ereport(ERROR, (errmsg("BM25v lexical row postings are incomplete")));
    }

    *field_term_count_out = field_term_count;
    *posting_count_out = posting_count;
}

static void
psql_bm25s_bm25v_validate_lexical_row_block_metadata(
    const uint8_t *data,
    uint64_t offset,
    uint64_t bytes,
    uint64_t base_records,
    uint64_t *label_count_out,
    uint64_t *block_ref_count_out,
    uint64_t *block_rows_out,
    uint64_t *block_count_out,
    uint64_t *labels_offset_out,
    uint64_t *labels_bytes_out,
    uint64_t *block_refs_offset_out
)
{
    uint64_t block_rows;
    uint64_t label_count;
    uint64_t block_ref_count;
    uint64_t label_records_offset;
    uint64_t labels_offset;
    uint64_t labels_bytes;
    uint64_t block_refs_offset;
    uint64_t total_bytes;
    uint64_t label_records_bytes;
    uint64_t block_ref_bytes;
    uint64_t expected_labels_offset;
    uint64_t expected_block_refs_offset;
    uint64_t expected_total_bytes;
    uint64_t block_count;
    uint64_t expected_ref_offset = 0;
    uint64_t previous_label_offset = 0;
    uint64_t previous_label_bytes = 0;
    bool have_previous_label = false;

    if (!psql_bm25s_bm25v_range_valid(
            bytes,
            0,
            PSQL_BM25S_BM25V_LEXICAL_ROW_BLOCK_HEADER_BYTES))
    {
        ereport(ERROR, (errmsg("BM25v lexical row block header is too small")));
    }
    if (memcmp(data + offset, PSQL_BM25S_BM25V_LEXICAL_ROW_BLOCK_MAGIC, 8) != 0)
    {
        ereport(
            ERROR,
            (errmsg("invalid BM25v lexical row block metadata magic"))
        );
    }
    if (
        psql_bm25s_bm25v_read_u32_le(data + offset + 8) !=
            PSQL_BM25S_BM25V_LEXICAL_ROW_BLOCK_VERSION ||
        psql_bm25s_bm25v_read_u32_le(data + offset + 12) !=
            PSQL_BM25S_BM25V_LEXICAL_ROW_BLOCK_HEADER_BYTES ||
        psql_bm25s_bm25v_read_u32_le(data + offset + 16) !=
            PSQL_BM25S_BM25V_LEXICAL_ROW_BLOCK_LABEL_BYTES ||
        psql_bm25s_bm25v_read_u32_le(data + offset + 20) !=
            PSQL_BM25S_BM25V_LEXICAL_ROW_BLOCK_REF_BYTES)
    {
        ereport(
            ERROR,
            (errmsg("unsupported BM25v lexical row block version/header"))
        );
    }

    block_rows = psql_bm25s_bm25v_read_u64_le(data + offset + 24);
    label_count = psql_bm25s_bm25v_read_u64_le(data + offset + 32);
    block_ref_count = psql_bm25s_bm25v_read_u64_le(data + offset + 40);
    label_records_offset = psql_bm25s_bm25v_read_u64_le(data + offset + 48);
    labels_offset = psql_bm25s_bm25v_read_u64_le(data + offset + 56);
    labels_bytes = psql_bm25s_bm25v_read_u64_le(data + offset + 64);
    block_refs_offset = psql_bm25s_bm25v_read_u64_le(data + offset + 72);
    total_bytes = psql_bm25s_bm25v_read_u64_le(data + offset + 80);

    if (total_bytes != bytes)
    {
        ereport(ERROR, (errmsg("BM25v lexical row block size mismatch")));
    }
    if (block_rows == 0)
    {
        ereport(ERROR, (errmsg("BM25v lexical row block_rows is invalid")));
    }
    block_count = base_records == 0 ? 0 : ((base_records - 1) / block_rows) + 1;
    if (!psql_bm25s_bm25v_mul_u64(
            label_count,
            PSQL_BM25S_BM25V_LEXICAL_ROW_BLOCK_LABEL_BYTES,
            &label_records_bytes) ||
        !psql_bm25s_bm25v_add_u64(
            PSQL_BM25S_BM25V_LEXICAL_ROW_BLOCK_HEADER_BYTES,
            label_records_bytes,
            &expected_labels_offset) ||
        !psql_bm25s_bm25v_add_u64(
            expected_labels_offset,
            labels_bytes,
            &expected_block_refs_offset) ||
        !psql_bm25s_bm25v_mul_u64(
            block_ref_count,
            PSQL_BM25S_BM25V_LEXICAL_ROW_BLOCK_REF_BYTES,
            &block_ref_bytes) ||
        !psql_bm25s_bm25v_add_u64(
            expected_block_refs_offset,
            block_ref_bytes,
            &expected_total_bytes))
    {
        ereport(ERROR, (errmsg("BM25v lexical row block layout overflows")));
    }
    if (label_records_offset !=
            PSQL_BM25S_BM25V_LEXICAL_ROW_BLOCK_HEADER_BYTES ||
        labels_offset != expected_labels_offset ||
        block_refs_offset != expected_block_refs_offset ||
        total_bytes != expected_total_bytes)
    {
        ereport(
            ERROR,
            (errmsg("BM25v lexical row block offsets are not canonical"))
        );
    }
    if (!psql_bm25s_bm25v_range_valid(
            bytes,
            label_records_offset,
            label_records_bytes) ||
        !psql_bm25s_bm25v_range_valid(bytes, labels_offset, labels_bytes) ||
        !psql_bm25s_bm25v_range_valid(
            bytes,
            block_refs_offset,
            block_ref_bytes))
    {
        ereport(ERROR, (errmsg("BM25v lexical row block range is invalid")));
    }

    for (uint64_t index = 0; index < label_count; index++)
    {
        uint64_t record_offset = offset + label_records_offset +
            index * PSQL_BM25S_BM25V_LEXICAL_ROW_BLOCK_LABEL_BYTES;
        uint64_t label_offset = psql_bm25s_bm25v_read_u64_le(
            data + record_offset
        );
        uint64_t label_bytes_for_term = psql_bm25s_bm25v_read_u64_le(
            data + record_offset + 8
        );
        uint64_t block_ref_offset = psql_bm25s_bm25v_read_u64_le(
            data + record_offset + 16
        );
        uint64_t block_ref_count_for_term = psql_bm25s_bm25v_read_u64_le(
            data + record_offset + 24
        );
        uint64_t block_ref_bytes_for_term;
        uint32_t previous_block_id = 0;
        bool have_previous_block = false;

        if (!psql_bm25s_bm25v_range_valid(
                labels_bytes,
                label_offset,
                label_bytes_for_term) ||
            block_ref_offset != expected_ref_offset)
        {
            ereport(
                ERROR,
                (errmsg("BM25v lexical row block label record is invalid"))
            );
        }
        if (label_bytes_for_term > (uint64_t) SIZE_MAX)
        {
            ereport(ERROR, (errmsg("BM25v lexical row block label is too large")));
        }
        if (have_previous_label)
        {
            size_t previous_size = (size_t) previous_label_bytes;
            size_t label_size = (size_t) label_bytes_for_term;
            size_t common = Min(previous_size, label_size);
            int cmp = memcmp(
                data + offset + labels_offset + previous_label_offset,
                data + offset + labels_offset + label_offset,
                common
            );

            if (cmp > 0 || (cmp == 0 && previous_size >= label_size))
            {
                ereport(
                    ERROR,
                    (errmsg("BM25v lexical row block labels are not sorted"))
                );
            }
        }
        previous_label_offset = label_offset;
        previous_label_bytes = label_bytes_for_term;
        have_previous_label = true;

        if (!psql_bm25s_bm25v_mul_u64(
                block_ref_count_for_term,
                PSQL_BM25S_BM25V_LEXICAL_ROW_BLOCK_REF_BYTES,
                &block_ref_bytes_for_term) ||
            !psql_bm25s_bm25v_range_valid(
                block_ref_bytes,
                block_ref_offset,
                block_ref_bytes_for_term))
        {
            ereport(
                ERROR,
                (errmsg("BM25v lexical row block ref range is invalid"))
            );
        }
        for (uint64_t ref_index = 0;
             ref_index < block_ref_count_for_term;
             ref_index++)
        {
            uint64_t ref_offset = offset + block_refs_offset +
                block_ref_offset +
                ref_index * PSQL_BM25S_BM25V_LEXICAL_ROW_BLOCK_REF_BYTES;
            uint32_t block_id = psql_bm25s_bm25v_read_u32_le(
                data + ref_offset
            );
            float upper = psql_bm25s_bm25v_read_f32_le(data + ref_offset + 4);

            if (block_id >= block_count ||
                (have_previous_block && block_id <= previous_block_id))
            {
                ereport(
                    ERROR,
                    (errmsg("BM25v lexical row block id is invalid"))
                );
            }
            if (!isfinite(upper) || upper < 0.0f)
            {
                ereport(
                    ERROR,
                    (errmsg("BM25v lexical row block upper is invalid"))
                );
            }
            previous_block_id = block_id;
            have_previous_block = true;
        }
        if (!psql_bm25s_bm25v_add_u64(
                expected_ref_offset,
                block_ref_bytes_for_term,
                &expected_ref_offset) ||
            expected_ref_offset > block_ref_bytes)
        {
            ereport(ERROR, (errmsg("BM25v lexical row block refs overflow")));
        }
    }
    if (expected_ref_offset != block_ref_bytes)
    {
        ereport(ERROR, (errmsg("BM25v lexical row block refs are incomplete")));
    }

    *label_count_out = label_count;
    *block_ref_count_out = block_ref_count;
    *block_rows_out = block_rows;
    *block_count_out = block_count;
    *labels_offset_out = labels_offset;
    *labels_bytes_out = labels_bytes;
    *block_refs_offset_out = block_refs_offset;
}

static uint8_t *
psql_bm25s_bm25v_read_lexical_row_block_directory(
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    uint64_t section_global_offset,
    uint64_t section_bytes,
    uint64_t base_records,
    uint64_t *metadata_bytes_out,
    uint64_t *label_count_out,
    uint64_t *block_ref_count_out,
    uint64_t *block_rows_out,
    uint64_t *block_count_out,
    uint64_t *labels_offset_out,
    uint64_t *labels_bytes_out,
    uint64_t *block_refs_offset_out
)
{
    uint8_t *metadata;

    metadata = psql_bm25s_bm25v_read_index_range_alloc(
        indexRelation,
        directory,
        section_global_offset,
        section_bytes,
        "BM25v lexical row block metadata"
    );
    psql_bm25s_bm25v_validate_lexical_row_block_metadata(
        metadata,
        0,
        section_bytes,
        base_records,
        label_count_out,
        block_ref_count_out,
        block_rows_out,
        block_count_out,
        labels_offset_out,
        labels_bytes_out,
        block_refs_offset_out
    );
    *metadata_bytes_out = section_bytes;
    return metadata;
}

static uint8_t *
psql_bm25s_bm25v_read_lexical_row_directory(
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    uint64_t section_global_offset,
    uint64_t section_bytes,
    uint64_t base_records,
    uint64_t *metadata_bytes_out,
    uint64_t *field_term_count_out,
    uint64_t *labels_offset_out,
    uint64_t *labels_bytes_out,
    uint64_t *postings_global_offset_out
)
{
    uint8_t header[PSQL_BM25S_BM25V_LEXICAL_ROW_HEADER_BYTES];
    uint64_t field_term_count;
    uint64_t field_term_records_offset;
    uint64_t labels_offset;
    uint64_t labels_bytes;
    uint64_t postings_offset;
    uint64_t total_bytes;
    uint64_t expected_labels_offset;
    uint64_t expected_postings_offset;
    uint64_t field_term_records_bytes;
    uint8_t *metadata;

    if (base_records > PG_UINT32_MAX)
    {
        ereport(
            ERROR,
            (errmsg("BM25v lexical row metadata supports at most uint32 rows"))
        );
    }
    psql_bm25s_bm25v_read_index_range(
        indexRelation,
        directory,
        section_global_offset,
        PSQL_BM25S_BM25V_LEXICAL_ROW_HEADER_BYTES,
        header
    );
    if (memcmp(header, PSQL_BM25S_BM25V_LEXICAL_ROW_MAGIC, 8) != 0)
    {
        ereport(ERROR, (errmsg("invalid BM25v lexical row metadata magic")));
    }
    if (
        psql_bm25s_bm25v_read_u32_le(header + 8) !=
            PSQL_BM25S_BM25V_LEXICAL_ROW_VERSION ||
        psql_bm25s_bm25v_read_u32_le(header + 12) !=
            PSQL_BM25S_BM25V_LEXICAL_ROW_HEADER_BYTES ||
        psql_bm25s_bm25v_read_u32_le(header + 16) !=
            PSQL_BM25S_BM25V_LEXICAL_ROW_FIELD_TERM_BYTES ||
        psql_bm25s_bm25v_read_u32_le(header + 20) !=
            PSQL_BM25S_BM25V_LEXICAL_ROW_POSTING_BYTES)
    {
        ereport(
            ERROR,
            (errmsg("unsupported BM25v lexical row metadata version/header"))
        );
    }

    field_term_count = psql_bm25s_bm25v_read_u64_le(header + 24);
    field_term_records_offset = psql_bm25s_bm25v_read_u64_le(header + 40);
    labels_offset = psql_bm25s_bm25v_read_u64_le(header + 48);
    labels_bytes = psql_bm25s_bm25v_read_u64_le(header + 56);
    postings_offset = psql_bm25s_bm25v_read_u64_le(header + 64);
    total_bytes = psql_bm25s_bm25v_read_u64_le(header + 72);

    if (total_bytes != section_bytes)
    {
        ereport(ERROR, (errmsg("BM25v lexical row size mismatch")));
    }
    if (!psql_bm25s_bm25v_mul_u64(
            field_term_count,
            PSQL_BM25S_BM25V_LEXICAL_ROW_FIELD_TERM_BYTES,
            &field_term_records_bytes) ||
        !psql_bm25s_bm25v_add_u64(
            PSQL_BM25S_BM25V_LEXICAL_ROW_HEADER_BYTES,
            field_term_records_bytes,
            &expected_labels_offset) ||
        !psql_bm25s_bm25v_add_u64(
            expected_labels_offset,
            labels_bytes,
            &expected_postings_offset))
    {
        ereport(ERROR, (errmsg("BM25v lexical row layout overflows")));
    }
    if (postings_offset > total_bytes)
    {
        ereport(ERROR, (errmsg("BM25v lexical row layout overflows")));
    }
    if (
        field_term_records_offset !=
            PSQL_BM25S_BM25V_LEXICAL_ROW_HEADER_BYTES ||
        labels_offset != expected_labels_offset ||
        postings_offset != expected_postings_offset)
    {
        ereport(ERROR, (errmsg("BM25v lexical row offsets are not canonical")));
    }
    metadata = psql_bm25s_bm25v_read_index_range_alloc(
        indexRelation,
        directory,
        section_global_offset,
        postings_offset,
        "BM25v lexical row directory"
    );
    /*
     * BM25VR2 is immutable generation-owned metadata. The query hot path keeps
     * header and section bounds checks here, then validates only probed label
     * and posting ranges while resolving query terms.
     */
    if (!psql_bm25s_bm25v_add_u64(
            section_global_offset,
            postings_offset,
            postings_global_offset_out))
    {
        ereport(ERROR, (errmsg("BM25v lexical row posting range is invalid")));
    }

    *metadata_bytes_out = postings_offset;
    *field_term_count_out = field_term_count;
    *labels_offset_out = labels_offset;
    *labels_bytes_out = labels_bytes;
    return metadata;
}

static uint64_t
psql_bm25s_bm25v_validate_score_table_metadata(
    const uint8_t *data,
    uint64_t offset,
    uint64_t bytes
)
{
    uint64_t score_count;
    uint64_t scores_offset;
    uint64_t total_bytes;
    uint64_t score_bytes;
    uint64_t scores_end;

    if (!psql_bm25s_bm25v_range_valid(
            bytes,
            0,
            PSQL_BM25S_BM25V_SCORE_TABLE_HEADER_BYTES))
    {
        ereport(ERROR, (errmsg("BM25v score table header is too small")));
    }
    if (memcmp(data + offset, PSQL_BM25S_BM25V_SCORE_TABLE_MAGIC, 8) != 0)
    {
        ereport(ERROR, (errmsg("invalid BM25v score table metadata magic")));
    }
    if (
        psql_bm25s_bm25v_read_u32_le(data + offset + 8) !=
            PSQL_BM25S_BM25V_SCORE_TABLE_VERSION ||
        psql_bm25s_bm25v_read_u32_le(data + offset + 12) !=
            PSQL_BM25S_BM25V_SCORE_TABLE_HEADER_BYTES)
    {
        ereport(
            ERROR,
            (errmsg("unsupported BM25v score table metadata version/header"))
        );
    }

    score_count = psql_bm25s_bm25v_read_u64_le(data + offset + 16);
    scores_offset = psql_bm25s_bm25v_read_u64_le(data + offset + 24);
    total_bytes = psql_bm25s_bm25v_read_u64_le(data + offset + 32);
    if (total_bytes != bytes ||
        scores_offset != PSQL_BM25S_BM25V_SCORE_TABLE_HEADER_BYTES)
    {
        ereport(ERROR, (errmsg("BM25v score table offsets are not canonical")));
    }
    if (!psql_bm25s_bm25v_mul_u64(score_count, sizeof(float), &score_bytes) ||
        !psql_bm25s_bm25v_add_u64(scores_offset, score_bytes, &scores_end) ||
        !psql_bm25s_bm25v_range_valid(bytes, scores_offset, score_bytes) ||
        scores_end != total_bytes)
    {
        ereport(ERROR, (errmsg("BM25v score table range is invalid")));
    }
    for (uint64_t index = 0; index < score_count; index++)
    {
        float score;

        memcpy(
            &score,
            data + offset + scores_offset + index * sizeof(float),
            sizeof(score)
        );
        if (!isfinite(score))
        {
            ereport(ERROR, (errmsg("BM25v score table contains non-finite score")));
        }
    }
    return score_count;
}

static void
psql_bm25s_bm25v_validate_section_directory_metadata(
    const uint8_t *data,
    uint64_t forest_offset,
    uint64_t forest_bytes,
    uint64_t directory_offset,
    uint64_t base_records,
    uint64_t *lexical_offset_out,
    uint64_t *lexical_bytes_out,
    uint64_t *field_term_count_out,
    uint64_t *posting_count_out
)
{
    uint64_t directory_global_offset;
    uint64_t directory_bytes;
    uint64_t section_count;
    uint64_t section_records_offset;
    uint64_t section_records_bytes;
    uint64_t total_bytes;
    uint64_t expected_payload_offset;
    uint64_t running_offset;
    uint64_t running_bytes;
    uint8_t previous_tag[8];
    bool have_previous_tag = false;
    bool have_lexical = false;
    bool have_score_table = false;
    bool have_lexical_row = false;
    bool have_lexical_row_block = false;

    if (directory_offset > forest_bytes ||
        !psql_bm25s_bm25v_add_u64(
            forest_offset,
            directory_offset,
            &directory_global_offset))
    {
        ereport(ERROR, (errmsg("BM25v section directory range is invalid")));
    }
    directory_bytes = forest_bytes - directory_offset;
    if (!psql_bm25s_bm25v_range_valid(
            directory_bytes,
            0,
            PSQL_BM25S_BM25V_SECTION_DIRECTORY_HEADER_BYTES))
    {
        ereport(ERROR, (errmsg("BM25v section directory header is too small")));
    }
    if (memcmp(
            data + directory_global_offset,
            PSQL_BM25S_BM25V_SECTION_DIRECTORY_MAGIC,
            8) != 0)
    {
        ereport(ERROR, (errmsg("invalid BM25v section directory magic")));
    }
    if (
        psql_bm25s_bm25v_read_u32_le(data + directory_global_offset + 8) !=
            PSQL_BM25S_BM25V_SECTION_DIRECTORY_VERSION ||
        psql_bm25s_bm25v_read_u32_le(data + directory_global_offset + 12) !=
            PSQL_BM25S_BM25V_SECTION_DIRECTORY_HEADER_BYTES ||
        psql_bm25s_bm25v_read_u32_le(data + directory_global_offset + 16) !=
            PSQL_BM25S_BM25V_SECTION_DIRECTORY_RECORD_BYTES)
    {
        ereport(
            ERROR,
            (errmsg("unsupported BM25v section directory version/header"))
        );
    }

    section_count = psql_bm25s_bm25v_read_u32_le(
        data + directory_global_offset + 20
    );
    section_records_offset = psql_bm25s_bm25v_read_u64_le(
        data + directory_global_offset + 24
    );
    total_bytes = psql_bm25s_bm25v_read_u64_le(
        data + directory_global_offset + 32
    );
    if (total_bytes != directory_bytes ||
        section_records_offset !=
            PSQL_BM25S_BM25V_SECTION_DIRECTORY_HEADER_BYTES)
    {
        ereport(ERROR, (errmsg("BM25v section directory offsets are invalid")));
    }
    if (!psql_bm25s_bm25v_mul_u64(
            section_count,
            PSQL_BM25S_BM25V_SECTION_DIRECTORY_RECORD_BYTES,
            &section_records_bytes) ||
        !psql_bm25s_bm25v_add_u64(
            PSQL_BM25S_BM25V_SECTION_DIRECTORY_HEADER_BYTES,
            section_records_bytes,
            &expected_payload_offset) ||
        !psql_bm25s_bm25v_range_valid(
            directory_bytes,
            section_records_offset,
            section_records_bytes))
    {
        ereport(ERROR, (errmsg("BM25v section directory range is invalid")));
    }
    if (!psql_bm25s_bm25v_add_u64(
            directory_offset,
            expected_payload_offset,
            &running_offset))
    {
        ereport(ERROR, (errmsg("BM25v section directory range is invalid")));
    }

    for (uint64_t index = 0; index < section_count; index++)
    {
        uint64_t record_offset = directory_global_offset +
            section_records_offset +
            index * PSQL_BM25S_BM25V_SECTION_DIRECTORY_RECORD_BYTES;
        const uint8_t *tag = data + record_offset;
        uint64_t section_offset = psql_bm25s_bm25v_read_u64_le(
            data + record_offset + 8
        );
        uint64_t section_bytes = psql_bm25s_bm25v_read_u64_le(
            data + record_offset + 16
        );

        if (have_previous_tag && memcmp(tag, previous_tag, 8) <= 0)
        {
            ereport(ERROR, (errmsg("BM25v section tags are not sorted")));
        }
        memcpy(previous_tag, tag, 8);
        have_previous_tag = true;
        if (section_offset != running_offset ||
            !psql_bm25s_bm25v_range_valid(
                forest_bytes,
                section_offset,
                section_bytes))
        {
            ereport(ERROR, (errmsg("BM25v section range is invalid")));
        }
        if (memcmp(tag, PSQL_BM25S_BM25V_LEXICAL_UPPER_MAGIC, 8) == 0)
        {
            psql_bm25s_bm25v_validate_lexical_upper_metadata(
                data,
                forest_offset + section_offset,
                section_bytes,
                field_term_count_out,
                posting_count_out
            );
            *lexical_offset_out = section_offset;
            *lexical_bytes_out = section_bytes;
            have_lexical = true;
        }
        else if (memcmp(tag, PSQL_BM25S_BM25V_SCORE_TABLE_MAGIC, 8) == 0)
        {
            if (psql_bm25s_bm25v_validate_score_table_metadata(
                    data,
                    forest_offset + section_offset,
                    section_bytes) != base_records)
            {
                ereport(ERROR, (errmsg("BM25v score table count mismatch")));
            }
            have_score_table = true;
        }
        else if (memcmp(tag, PSQL_BM25S_BM25V_LEXICAL_ROW_MAGIC, 8) == 0)
        {
            uint64_t row_field_term_count;
            uint64_t row_posting_count;

            psql_bm25s_bm25v_validate_lexical_row_metadata(
                data,
                forest_offset + section_offset,
                section_bytes,
                base_records,
                &row_field_term_count,
                &row_posting_count
            );
            (void) row_field_term_count;
            (void) row_posting_count;
            have_lexical_row = true;
        }
        else if (
            memcmp(tag, PSQL_BM25S_BM25V_LEXICAL_ROW_BLOCK_MAGIC, 8) == 0)
        {
            uint64_t block_label_count;
            uint64_t block_ref_count;
            uint64_t block_rows;
            uint64_t block_count;
            uint64_t block_labels_offset;
            uint64_t block_labels_bytes;
            uint64_t block_refs_offset;

            psql_bm25s_bm25v_validate_lexical_row_block_metadata(
                data,
                forest_offset + section_offset,
                section_bytes,
                base_records,
                &block_label_count,
                &block_ref_count,
                &block_rows,
                &block_count,
                &block_labels_offset,
                &block_labels_bytes,
                &block_refs_offset
            );
            (void) block_label_count;
            (void) block_ref_count;
            (void) block_rows;
            (void) block_count;
            (void) block_labels_offset;
            (void) block_labels_bytes;
            (void) block_refs_offset;
            have_lexical_row_block = true;
        }
        else if (memcmp(tag, PSQL_BM25S_BM25V_HEAP_TID_MAP_MAGIC, 8) == 0)
        {
            uint64_t record_count;
            uint64_t records_offset;
            uint64_t total_bytes;
            uint64_t expected_payload_bytes;
            uint64_t expected_total_bytes;

            if (section_bytes < PSQL_BM25S_BM25V_HEAP_TID_MAP_HEADER_BYTES)
            {
                ereport(ERROR, (errmsg("BM25VI1 heap TID map is too small")));
            }
            if (memcmp(
                    data + forest_offset + section_offset,
                    PSQL_BM25S_BM25V_HEAP_TID_MAP_MAGIC,
                    8) != 0 ||
                psql_bm25s_bm25v_read_u32_le(
                    data + forest_offset + section_offset + 8
                ) != PSQL_BM25S_BM25V_HEAP_TID_MAP_VERSION ||
                psql_bm25s_bm25v_read_u32_le(
                    data + forest_offset + section_offset + 12
                ) != PSQL_BM25S_BM25V_HEAP_TID_MAP_HEADER_BYTES ||
                psql_bm25s_bm25v_read_u32_le(
                    data + forest_offset + section_offset + 16
                ) != PSQL_BM25S_BM25V_HEAP_TID_MAP_RECORD_BYTES)
            {
                ereport(ERROR, (errmsg("unsupported BM25VI1 heap TID map")));
            }
            record_count = psql_bm25s_bm25v_read_u64_le(
                data + forest_offset + section_offset + 24
            );
            records_offset = psql_bm25s_bm25v_read_u64_le(
                data + forest_offset + section_offset + 32
            );
            total_bytes = psql_bm25s_bm25v_read_u64_le(
                data + forest_offset + section_offset + 40
            );
            if (record_count != base_records ||
                records_offset != PSQL_BM25S_BM25V_HEAP_TID_MAP_HEADER_BYTES ||
                total_bytes != section_bytes ||
                !psql_bm25s_bm25v_mul_u64(
                    record_count,
                    PSQL_BM25S_BM25V_HEAP_TID_MAP_RECORD_BYTES,
                    &expected_payload_bytes) ||
                !psql_bm25s_bm25v_add_u64(
                    records_offset,
                    expected_payload_bytes,
                    &expected_total_bytes) ||
                expected_total_bytes != total_bytes)
            {
                ereport(ERROR, (errmsg("invalid BM25VI1 heap TID map layout")));
            }
        }
        if (!psql_bm25s_bm25v_add_u64(
                running_offset,
                section_bytes,
                &running_offset))
        {
            ereport(ERROR, (errmsg("BM25v section range is invalid")));
        }
    }
    if (running_offset < directory_offset)
    {
        ereport(ERROR, (errmsg("BM25v section directory payload is invalid")));
    }
    running_bytes = running_offset - directory_offset;
    if (running_bytes != total_bytes)
    {
        ereport(ERROR, (errmsg("BM25v section directory payload is incomplete")));
    }
    if (have_score_table && !have_lexical)
    {
        ereport(ERROR, (errmsg("BM25v score table requires lexical metadata")));
    }
    if (have_lexical_row_block && !have_lexical_row)
    {
        ereport(
            ERROR,
            (errmsg("BM25v lexical row block requires lexical row metadata"))
        );
    }
}

static int
psql_bm25s_bm25v_lexical_label_cmp(
    const uint8_t *labels,
    uint64_t labels_bytes,
    uint64_t label_offset,
    uint64_t label_bytes,
    const char *needle,
    size_t needle_len
)
{
    size_t common;
    int result;

    if (!psql_bm25s_bm25v_range_valid(labels_bytes, label_offset, label_bytes))
    {
        ereport(ERROR, (errmsg("BM25v lexical upper label range is invalid")));
    }
    if (label_bytes > (uint64_t) SIZE_MAX)
    {
        ereport(ERROR, (errmsg("BM25v lexical upper label is too large")));
    }
    common = Min((size_t) label_bytes, needle_len);
    result = memcmp(labels + label_offset, needle, common);
    if (result != 0)
    {
        return result;
    }
    if ((size_t) label_bytes < needle_len)
    {
        return -1;
    }
    if ((size_t) label_bytes > needle_len)
    {
        return 1;
    }
    return 0;
}

static bool
psql_bm25s_bm25v_lexical_upper_find_label(
    const uint8_t *metadata,
    uint64_t field_term_count,
    uint64_t labels_offset,
    uint64_t labels_bytes,
    const char *label,
    uint64_t *posting_offset_out,
    uint64_t *posting_count_out,
    uint64_t *record_index_out
)
{
    uint64_t low = 0;
    uint64_t high = field_term_count;
    size_t label_len = strlen(label);

    while (low < high)
    {
        uint64_t mid = low + ((high - low) / 2);
        uint64_t record_offset =
            PSQL_BM25S_BM25V_LEXICAL_UPPER_HEADER_BYTES +
            mid * PSQL_BM25S_BM25V_LEXICAL_UPPER_FIELD_TERM_BYTES;
        uint64_t label_offset = psql_bm25s_bm25v_read_u64_le(
            metadata + record_offset
        );
        uint64_t label_bytes_for_term = psql_bm25s_bm25v_read_u64_le(
            metadata + record_offset + 8
        );
        int cmp = psql_bm25s_bm25v_lexical_label_cmp(
            metadata + labels_offset,
            labels_bytes,
            label_offset,
            label_bytes_for_term,
            label,
            label_len
        );

        if (cmp == 0)
        {
            *posting_offset_out = psql_bm25s_bm25v_read_u64_le(
                metadata + record_offset + 16
            );
            *posting_count_out = psql_bm25s_bm25v_read_u64_le(
                metadata + record_offset + 24
            );
            if (record_index_out != NULL)
            {
                *record_index_out = mid;
            }
            return true;
        }
        if (cmp < 0)
        {
            low = mid + 1;
        }
        else
        {
            high = mid;
        }
    }
    return false;
}

static bool
psql_bm25s_bm25v_lexical_row_block_find_label(
    const uint8_t *metadata,
    uint64_t label_count,
    uint64_t labels_offset,
    uint64_t labels_bytes,
    const char *label,
    uint64_t *block_ref_offset_out,
    uint64_t *block_ref_count_out
)
{
    uint64_t low = 0;
    uint64_t high = label_count;
    size_t label_len = strlen(label);

    while (low < high)
    {
        uint64_t mid = low + ((high - low) / 2);
        uint64_t record_offset =
            PSQL_BM25S_BM25V_LEXICAL_ROW_BLOCK_HEADER_BYTES +
            mid * PSQL_BM25S_BM25V_LEXICAL_ROW_BLOCK_LABEL_BYTES;
        uint64_t label_offset = psql_bm25s_bm25v_read_u64_le(
            metadata + record_offset
        );
        uint64_t label_bytes_for_term = psql_bm25s_bm25v_read_u64_le(
            metadata + record_offset + 8
        );
        int cmp = psql_bm25s_bm25v_lexical_label_cmp(
            metadata + labels_offset,
            labels_bytes,
            label_offset,
            label_bytes_for_term,
            label,
            label_len
        );

        if (cmp == 0)
        {
            *block_ref_offset_out = psql_bm25s_bm25v_read_u64_le(
                metadata + record_offset + 16
            );
            *block_ref_count_out = psql_bm25s_bm25v_read_u64_le(
                metadata + record_offset + 24
            );
            return true;
        }
        if (cmp < 0)
        {
            low = mid + 1;
        }
        else
        {
            high = mid;
        }
    }
    return false;
}

static void
psql_bm25s_bm25v_validate_shard_forest_metadata(
    psql_bm25s_bm25v_segment_view *segment
)
{
    const uint8_t *data = segment->data;
    uint64_t offset = segment->shard_forest_metadata_offset;
    uint64_t bytes = segment->shard_forest_metadata_bytes;
    uint64_t shard_count;
    uint64_t base_records;
    uint64_t shard_records_offset;
    uint64_t labels_offset;
    uint64_t labels_bytes;
    uint64_t hivf_blobs_offset;
    uint64_t total_bytes;
    uint64_t layout_metadata_offset;
    uint64_t layout_metadata_bytes;
    uint64_t metadata_extension_offset;
    uint64_t lexical_upper_metadata_offset = 0;
    uint64_t lexical_upper_metadata_bytes = 0;
    uint64_t lexical_upper_field_term_count = 0;
    uint64_t lexical_upper_posting_count = 0;
    uint64_t expected_labels_offset;
    uint64_t expected_layout_metadata_offset;
    uint64_t expected_hivf_blobs_offset;
    uint64_t expected_row_start = 0;
    uint64_t hivf_end = 0;

    if (!psql_bm25s_bm25v_has_shard_forest_metadata(segment))
    {
        return;
    }
    if (!psql_bm25s_bm25v_range_valid(
            segment->file_size,
            offset,
            PSQL_BM25S_BM25V_SHARD_FOREST_HEADER_BYTES))
    {
        ereport(ERROR, (errmsg("BM25v shard forest header is outside segment")));
    }
    if (memcmp(data + offset, PSQL_BM25S_BM25V_SHARD_FOREST_MAGIC, 8) != 0)
    {
        ereport(ERROR, (errmsg("invalid BM25v shard forest metadata magic")));
    }
    if (
        psql_bm25s_bm25v_read_u32_le(data + offset + 8) !=
            PSQL_BM25S_BM25V_SHARD_FOREST_VERSION ||
        psql_bm25s_bm25v_read_u32_le(data + offset + 12) !=
            PSQL_BM25S_BM25V_SHARD_FOREST_HEADER_BYTES ||
        psql_bm25s_bm25v_read_u32_le(data + offset + 16) !=
            PSQL_BM25S_BM25V_SHARD_FOREST_RECORD_BYTES)
    {
        ereport(
            ERROR,
            (errmsg("unsupported BM25v shard forest metadata version/header"))
        );
    }

    shard_count = psql_bm25s_bm25v_read_u32_le(data + offset + 20);
    base_records = psql_bm25s_bm25v_read_u64_le(data + offset + 24);
    shard_records_offset = psql_bm25s_bm25v_read_u64_le(data + offset + 32);
    labels_offset = psql_bm25s_bm25v_read_u64_le(data + offset + 40);
    labels_bytes = psql_bm25s_bm25v_read_u64_le(data + offset + 48);
    hivf_blobs_offset = psql_bm25s_bm25v_read_u64_le(data + offset + 56);
    total_bytes = psql_bm25s_bm25v_read_u64_le(data + offset + 64);
    layout_metadata_offset = psql_bm25s_bm25v_read_u64_le(data + offset + 72);
    layout_metadata_bytes = psql_bm25s_bm25v_read_u64_le(data + offset + 80);
    metadata_extension_offset =
        psql_bm25s_bm25v_read_u64_le(data + offset + 88);

    if (base_records != segment->base_records)
    {
        ereport(ERROR, (errmsg("BM25v shard forest base_records mismatch")));
    }
    if (shard_count == 0)
    {
        ereport(ERROR, (errmsg("BM25v shard forest has no shards")));
    }
    if (total_bytes != bytes)
    {
        ereport(ERROR, (errmsg("BM25v shard forest size mismatch")));
    }
    if (!psql_bm25s_bm25v_mul_u64(
            shard_count,
            PSQL_BM25S_BM25V_SHARD_FOREST_RECORD_BYTES,
            &expected_labels_offset) ||
        !psql_bm25s_bm25v_add_u64(
            PSQL_BM25S_BM25V_SHARD_FOREST_HEADER_BYTES,
            expected_labels_offset,
            &expected_labels_offset) ||
        !psql_bm25s_bm25v_add_u64(
            expected_labels_offset,
            labels_bytes,
            &expected_layout_metadata_offset) ||
        !psql_bm25s_bm25v_add_u64(
            expected_layout_metadata_offset,
            layout_metadata_bytes,
            &expected_hivf_blobs_offset))
    {
        ereport(ERROR, (errmsg("BM25v shard forest layout overflows")));
    }
    if (
        shard_records_offset != PSQL_BM25S_BM25V_SHARD_FOREST_HEADER_BYTES ||
        labels_offset != expected_labels_offset ||
        hivf_blobs_offset != expected_hivf_blobs_offset)
    {
        ereport(ERROR, (errmsg("BM25v shard forest offsets are not canonical")));
    }
    if (layout_metadata_bytes > 0)
    {
        if (layout_metadata_offset != expected_layout_metadata_offset)
        {
            ereport(
                ERROR,
                (errmsg("BM25v shard forest layout offset is not canonical"))
            );
        }
    }
    else if (layout_metadata_offset != 0)
    {
        ereport(ERROR, (errmsg("BM25v empty shard layout offset must be zero")));
    }
    if (metadata_extension_offset > 0 &&
        metadata_extension_offset < hivf_blobs_offset)
    {
        ereport(ERROR, (errmsg("BM25v metadata extension overlaps shard directory")));
    }
    if (!psql_bm25s_bm25v_range_valid(bytes, shard_records_offset,
            shard_count * PSQL_BM25S_BM25V_SHARD_FOREST_RECORD_BYTES) ||
        !psql_bm25s_bm25v_range_valid(bytes, labels_offset, labels_bytes) ||
        !psql_bm25s_bm25v_range_valid(
            bytes,
            layout_metadata_offset,
            layout_metadata_bytes
        ) ||
        !psql_bm25s_bm25v_range_valid(
            bytes,
            hivf_blobs_offset,
            bytes - hivf_blobs_offset
        ))
    {
        ereport(ERROR, (errmsg("BM25v shard forest has invalid ranges")));
    }

    hivf_end = hivf_blobs_offset;
    for (uint64_t shard = 0; shard < shard_count; shard++)
    {
        uint64_t record_offset = offset + shard_records_offset +
            shard * PSQL_BM25S_BM25V_SHARD_FOREST_RECORD_BYTES;
        uint64_t label_offset = psql_bm25s_bm25v_read_u64_le(
            data + record_offset
        );
        uint64_t record_label_bytes = psql_bm25s_bm25v_read_u64_le(
            data + record_offset + 8
        );
        uint64_t row_start = psql_bm25s_bm25v_read_u64_le(
            data + record_offset + 16
        );
        uint64_t row_count = psql_bm25s_bm25v_read_u64_le(
            data + record_offset + 24
        );
        uint64_t hivf_offset = psql_bm25s_bm25v_read_u64_le(
            data + record_offset + 32
        );
        uint64_t hivf_bytes = psql_bm25s_bm25v_read_u64_le(
            data + record_offset + 40
        );

        if (row_start != expected_row_start || row_count == 0)
        {
            ereport(ERROR, (errmsg("BM25v shard forest rows are invalid")));
        }
        if (!psql_bm25s_bm25v_add_u64(
                expected_row_start,
                row_count,
                &expected_row_start) ||
            expected_row_start > segment->base_records)
        {
            ereport(ERROR, (errmsg("BM25v shard forest row range overflows")));
        }
        if (!psql_bm25s_bm25v_range_valid(
                labels_bytes,
                label_offset,
                record_label_bytes) ||
            !psql_bm25s_bm25v_range_valid(bytes, hivf_offset, hivf_bytes) ||
            hivf_offset < hivf_blobs_offset)
        {
            ereport(ERROR, (errmsg("BM25v shard forest record is invalid")));
        }
        if (!psql_bm25s_bm25v_add_u64(hivf_offset, hivf_bytes, &hivf_offset))
        {
            ereport(ERROR, (errmsg("BM25v shard forest hIVF range overflows")));
        }
        if (hivf_offset > hivf_end)
        {
            hivf_end = hivf_offset;
        }
    }
    if (expected_row_start != segment->base_records)
    {
        ereport(ERROR, (errmsg("BM25v shard forest rows do not cover base")));
    }
    if (metadata_extension_offset > 0)
    {
        if (metadata_extension_offset != hivf_end)
        {
            ereport(ERROR, (errmsg("BM25v metadata extension offset is invalid")));
        }
        lexical_upper_metadata_bytes = bytes - metadata_extension_offset;
        if (memcmp(
                data + offset + metadata_extension_offset,
                PSQL_BM25S_BM25V_LEXICAL_UPPER_MAGIC,
                8) == 0)
        {
            psql_bm25s_bm25v_validate_lexical_upper_metadata(
                data,
                offset + metadata_extension_offset,
                lexical_upper_metadata_bytes,
                &lexical_upper_field_term_count,
                &lexical_upper_posting_count
            );
            lexical_upper_metadata_offset = metadata_extension_offset;
        }
        else if (memcmp(
                    data + offset + metadata_extension_offset,
                    PSQL_BM25S_BM25V_SECTION_DIRECTORY_MAGIC,
                    8) == 0)
        {
            psql_bm25s_bm25v_validate_section_directory_metadata(
                data,
                offset,
                bytes,
                metadata_extension_offset,
                segment->base_records,
                &lexical_upper_metadata_offset,
                &lexical_upper_metadata_bytes,
                &lexical_upper_field_term_count,
                &lexical_upper_posting_count
            );
        }
        else
        {
            ereport(ERROR, (errmsg("unsupported BM25v metadata extension magic")));
        }
    }
    else if (hivf_end != bytes)
    {
        ereport(ERROR, (errmsg("BM25v shard forest hIVF blobs are incomplete")));
    }

    segment->shard_forest_shard_count = shard_count;
    segment->shard_forest_labels_bytes = labels_bytes;
    segment->shard_forest_layout_metadata_offset = layout_metadata_offset;
    segment->shard_forest_layout_metadata_bytes = layout_metadata_bytes;
    segment->shard_forest_lexical_upper_metadata_offset =
        lexical_upper_metadata_offset;
    segment->shard_forest_lexical_upper_metadata_bytes =
        lexical_upper_metadata_bytes;
    segment->shard_forest_lexical_upper_field_term_count =
        lexical_upper_field_term_count;
    segment->shard_forest_lexical_upper_posting_count =
        lexical_upper_posting_count;
    segment->shard_forest_hivf_blobs_offset = hivf_blobs_offset;
    segment->shard_forest_total_shard_rows = expected_row_start;
}

static psql_bm25s_bm25v_segment_view
psql_bm25s_bm25v_parse_segment(uint8_t *data, size_t file_size)
{
    psql_bm25s_bm25v_segment_view segment;

    segment = psql_bm25s_bm25v_parse_segment_header(data, file_size);
    segment.data = data;
    psql_bm25s_bm25v_validate_shard_forest_metadata(&segment);
    return segment;
}

static char *
psql_bm25s_bm25v_copy_layout_metadata_json(
    const psql_bm25s_bm25v_segment_view *segment
)
{
    uint64_t global_offset;
    Size byte_size;
    char *copy;

    if (!psql_bm25s_bm25v_has_shard_forest_metadata(segment) ||
        segment->shard_forest_layout_metadata_bytes == 0)
    {
        return NULL;
    }
    if (!psql_bm25s_bm25v_add_u64(
            segment->shard_forest_metadata_offset,
            segment->shard_forest_layout_metadata_offset,
            &global_offset) ||
        !psql_bm25s_bm25v_range_valid(
            segment->file_size,
            global_offset,
            segment->shard_forest_layout_metadata_bytes))
    {
        ereport(ERROR, (errmsg("BM25v shard layout metadata range is invalid")));
    }

    byte_size = psql_bm25s_bm25v_alloc_size(
        segment->shard_forest_layout_metadata_bytes,
        "layout_metadata"
    );
    copy = palloc(byte_size + 1);
    memcpy(copy, segment->data + global_offset, byte_size);
    copy[byte_size] = '\0';
    return copy;
}

static psql_bm25s_bm25v_segment_view
psql_bm25s_bm25v_read_segment(text *path_text)
{
    size_t file_size = 0;
    uint8_t *data = psql_bm25s_bm25v_read_file(path_text, &file_size);

    return psql_bm25s_bm25v_parse_segment(data, file_size);
}

static psql_bm25s_bm25v_segment_view
psql_bm25s_bm25v_read_segment_bytes(bytea *segment_bytes)
{
    Size size;
    uint8_t *data;

    size = VARSIZE_ANY_EXHDR(segment_bytes);
    if (size < PSQL_BM25S_BM25V_SEGMENT_HEADER_BYTES)
    {
        ereport(ERROR, (errmsg("BM25v segment bytea is too small")));
    }
    data = palloc(size);
    memcpy(data, VARDATA_ANY(segment_bytes), size);
    return psql_bm25s_bm25v_parse_segment(data, size);
}

static Size
psql_bm25s_bm25v_payload_capacity(void)
{
    return BLCKSZ - SizeOfPageHeaderData -
        MAXALIGN(sizeof(psql_bm25s_bm25v_index_payload_page));
}

static void
psql_bm25s_bm25v_validate_directory_segment(
    const psql_bm25s_bm25v_index_directory_page *directory,
    const psql_bm25s_bm25v_segment_view *segment
)
{
    if (directory->generation_id != segment->generation_id ||
        directory->base_records != segment->base_records ||
        directory->dimensions != segment->dimensions ||
        directory->levels != segment->levels ||
        directory->code_bytes_per_record != segment->code_bytes_per_record ||
        directory->full_vector_bytes_per_record !=
            segment->full_vector_bytes_per_record ||
        directory->segment_total_bytes != segment->total_bytes)
    {
        ereport(ERROR, (errmsg("BM25v generation directory mismatches segment")));
    }
}

static BlockNumber
psql_bm25s_bm25v_write_new_page(
    Relation indexRelation,
    const void *contents,
    Size len
)
{
    Buffer buffer;
    Page page;
    BlockNumber blkno;

    if (len > BLCKSZ - SizeOfPageHeaderData)
    {
        ereport(ERROR, (errmsg("BM25v index page payload is too large")));
    }

    buffer = ReadBufferExtended(
        indexRelation,
        MAIN_FORKNUM,
        P_NEW,
        RBM_NORMAL,
        NULL
    );
    LockBuffer(buffer, BUFFER_LOCK_EXCLUSIVE);
    blkno = BufferGetBlockNumber(buffer);
    page = BufferGetPage(buffer);
    PageInit(page, BLCKSZ, 0);
    memcpy(PageGetContents(page), contents, len);
    MarkBufferDirty(buffer);
    if (RelationNeedsWAL(indexRelation))
    {
        log_newpage_buffer(buffer, false);
    }
    UnlockReleaseBuffer(buffer);
    return blkno;
}

static void
psql_bm25s_bm25v_init_meta_page(
    psql_bm25s_bm25v_index_meta_page *meta
)
{
    memset(meta, 0, sizeof(*meta));
    meta->magic = PSQL_BM25S_BM25V_INDEX_MAGIC;
    meta->version = PSQL_BM25S_BM25V_INDEX_VERSION;
    meta->page_kind = PSQL_BM25S_BM25V_INDEX_PAGE_META;
    meta->active_directory_block = InvalidBlockNumber;
    meta->previous_directory_block = InvalidBlockNumber;
    meta->segment_version = PSQL_BM25S_BM25V_SEGMENT_VERSION;
}

static void
psql_bm25s_bm25v_write_meta(
    Relation indexRelation,
    const psql_bm25s_bm25v_index_meta_page *meta
)
{
    char page_contents[BLCKSZ - SizeOfPageHeaderData];

    memset(page_contents, 0, sizeof(page_contents));
    memcpy(page_contents, meta, sizeof(*meta));

    if (RelationGetNumberOfBlocks(indexRelation) == 0)
    {
        psql_bm25s_bm25v_write_new_page(
            indexRelation,
            page_contents,
            sizeof(*meta)
        );
    }
    else
    {
        Buffer buffer;
        Page page;

        buffer = ReadBufferExtended(
            indexRelation,
            MAIN_FORKNUM,
            0,
            RBM_NORMAL,
            NULL
        );
        LockBuffer(buffer, BUFFER_LOCK_EXCLUSIVE);
        page = BufferGetPage(buffer);
        PageInit(page, BLCKSZ, 0);
        memcpy(PageGetContents(page), page_contents, sizeof(*meta));
        MarkBufferDirty(buffer);
        if (RelationNeedsWAL(indexRelation))
        {
            log_newpage_buffer(buffer, false);
        }
        UnlockReleaseBuffer(buffer);
    }
}

static void
psql_bm25s_bm25v_init_empty_index(Relation indexRelation)
{
    psql_bm25s_bm25v_index_meta_page meta;

    psql_bm25s_bm25v_init_meta_page(&meta);
    psql_bm25s_bm25v_write_meta(indexRelation, &meta);
}

static void
psql_bm25s_bm25v_read_meta(
    Relation indexRelation,
    psql_bm25s_bm25v_index_meta_page *meta
)
{
    Buffer buffer;
    Page page;

    if (RelationGetNumberOfBlocks(indexRelation) == 0)
    {
        ereport(ERROR, (errmsg("BM25v index relation is empty")));
    }

    buffer = ReadBufferExtended(
        indexRelation,
        MAIN_FORKNUM,
        0,
        RBM_NORMAL,
        NULL
    );
    LockBuffer(buffer, BUFFER_LOCK_SHARE);
    page = BufferGetPage(buffer);
    memcpy(meta, PageGetContents(page), sizeof(*meta));
    UnlockReleaseBuffer(buffer);

    if (meta->magic != PSQL_BM25S_BM25V_INDEX_MAGIC ||
        meta->version != PSQL_BM25S_BM25V_INDEX_VERSION ||
        meta->page_kind != PSQL_BM25S_BM25V_INDEX_PAGE_META)
    {
        ereport(ERROR, (errmsg("invalid BM25v index metapage")));
    }
}

static psql_bm25s_bm25v_index_directory_page
psql_bm25s_bm25v_read_directory(
    Relation indexRelation,
    BlockNumber directory_block
)
{
    Buffer buffer;
    Page page;
    psql_bm25s_bm25v_index_directory_page directory;

    if (!BlockNumberIsValid(directory_block) ||
        directory_block >= RelationGetNumberOfBlocks(indexRelation))
    {
        ereport(ERROR, (errmsg("invalid BM25v generation directory block")));
    }

    buffer = ReadBufferExtended(
        indexRelation,
        MAIN_FORKNUM,
        directory_block,
        RBM_NORMAL,
        NULL
    );
    LockBuffer(buffer, BUFFER_LOCK_SHARE);
    page = BufferGetPage(buffer);
    memcpy(&directory, PageGetContents(page), sizeof(directory));
    UnlockReleaseBuffer(buffer);

    if (directory.magic != PSQL_BM25S_BM25V_INDEX_MAGIC ||
        directory.version != PSQL_BM25S_BM25V_INDEX_VERSION ||
        directory.page_kind != PSQL_BM25S_BM25V_INDEX_PAGE_DIRECTORY)
    {
        ereport(ERROR, (errmsg("invalid BM25v generation directory page")));
    }

    return directory;
}

static bool
psql_bm25s_bm25v_generation_visible(
    const psql_bm25s_bm25v_index_directory_page *directory
)
{
    Snapshot snapshot;

    if (!TransactionIdIsValid(directory->publish_xid))
    {
        return false;
    }
    if (TransactionIdIsCurrentTransactionId(directory->publish_xid))
    {
        return true;
    }
    snapshot = GetTransactionSnapshot();
    if (snapshot != NULL && snapshot->snapshot_type == SNAPSHOT_MVCC &&
        (!TransactionIdPrecedes(directory->publish_xid, snapshot->xmax) ||
            XidInMVCCSnapshot(directory->publish_xid, snapshot)))
    {
        return false;
    }
    return TransactionIdDidCommit(directory->publish_xid);
}

static bool
psql_bm25s_bm25v_visible_directory(
    Relation indexRelation,
    const psql_bm25s_bm25v_index_meta_page *meta,
    psql_bm25s_bm25v_index_directory_page *directory_out,
    BlockNumber *directory_block_out
)
{
    psql_bm25s_bm25v_index_directory_page directory;
    BlockNumber directory_block;
    uint32_t depth = 0;

    if (BlockNumberIsValid(meta->active_directory_block))
    {
        directory_block = meta->active_directory_block;
    }
    else
    {
        directory_block = meta->previous_directory_block;
    }

    while (BlockNumberIsValid(directory_block))
    {
        if (depth++ > 1024)
        {
            ereport(
                ERROR,
                (errmsg("BM25v generation directory chain is too deep"))
            );
        }
        directory = psql_bm25s_bm25v_read_directory(
            indexRelation,
            directory_block
        );
        if (psql_bm25s_bm25v_generation_visible(&directory))
        {
            *directory_out = directory;
            if (directory_block_out != NULL)
            {
                *directory_block_out = directory_block;
            }
            return true;
        }
        directory_block = directory.previous_directory_block;
    }

    return false;
}

static uint8_t *
psql_bm25s_bm25v_read_index_segment(
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    size_t *size_out
)
{
    Size payload_capacity = psql_bm25s_bm25v_payload_capacity();
    uint64_t total_bytes = directory->segment_total_bytes;
    uint8_t *data;
    uint64_t copied = 0;
    uint32 page_index;

    if (total_bytes == 0 || total_bytes > (uint64_t) SIZE_MAX)
    {
        ereport(ERROR, (errmsg("invalid BM25v segment size in index")));
    }
    if (directory->payload_page_count == 0 ||
        !BlockNumberIsValid(directory->first_payload_block))
    {
        ereport(ERROR, (errmsg("BM25v generation has no payload pages")));
    }

    data = palloc((Size) total_bytes);
    for (page_index = 0;
         page_index < directory->payload_page_count;
         page_index++)
    {
        Buffer buffer;
        Page page;
        psql_bm25s_bm25v_index_payload_page payload_header;
        const char *payload_data;
        uint64_t remaining;

        buffer = ReadBufferExtended(
            indexRelation,
            MAIN_FORKNUM,
            directory->first_payload_block + page_index,
            RBM_NORMAL,
            NULL
        );
        LockBuffer(buffer, BUFFER_LOCK_SHARE);
        page = BufferGetPage(buffer);
        memcpy(&payload_header, PageGetContents(page), sizeof(payload_header));
        if (payload_header.magic != PSQL_BM25S_BM25V_INDEX_MAGIC ||
            payload_header.version != PSQL_BM25S_BM25V_INDEX_VERSION ||
            payload_header.page_kind != PSQL_BM25S_BM25V_INDEX_PAGE_PAYLOAD ||
            payload_header.generation_id != directory->generation_id ||
            payload_header.page_index != page_index ||
            payload_header.segment_total_bytes != total_bytes)
        {
            UnlockReleaseBuffer(buffer);
            ereport(ERROR, (errmsg("invalid BM25v segment payload page")));
        }
        if (payload_header.used_bytes > payload_capacity)
        {
            UnlockReleaseBuffer(buffer);
            ereport(ERROR, (errmsg("BM25v payload page overflows")));
        }
        remaining = total_bytes - copied;
        if ((uint64_t) payload_header.used_bytes > remaining)
        {
            UnlockReleaseBuffer(buffer);
            ereport(ERROR, (errmsg("BM25v payload page exceeds segment size")));
        }
        payload_data = (const char *) PageGetContents(page) +
            MAXALIGN(sizeof(payload_header));
        memcpy(data + copied, payload_data, payload_header.used_bytes);
        copied += payload_header.used_bytes;
        UnlockReleaseBuffer(buffer);
    }

    if (copied != total_bytes)
    {
        ereport(ERROR, (errmsg("BM25v index segment is incomplete")));
    }
    *size_out = (size_t) total_bytes;
    return data;
}

static void
psql_bm25s_bm25v_read_index_range(
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    uint64_t offset,
    uint64_t length,
    void *dest
)
{
    Size payload_capacity = psql_bm25s_bm25v_payload_capacity();
    uint64_t copied = 0;

    if (psql_bm25s_bm25v_overlay_copy_range(offset, length, dest))
    {
        return;
    }

    if (psql_bm25s_bm25v_overlay.active)
    {
        uint64_t request_end;
        uint64_t overlay_end;
        uint64_t max_total_bytes;
        uint8_t *page_buffer;

        if (!psql_bm25s_bm25v_add_u64(offset, length, &request_end) ||
            !psql_bm25s_bm25v_add_u64(
                psql_bm25s_bm25v_overlay.offset,
                psql_bm25s_bm25v_overlay.bytes,
                &overlay_end))
        {
            ereport(ERROR, (errmsg("BM25v index range overflows")));
        }
        max_total_bytes = Max(directory->segment_total_bytes, overlay_end);
        if (request_end > max_total_bytes)
        {
            ereport(ERROR, (errmsg("BM25v index range is outside segment")));
        }
        if (length == 0)
        {
            return;
        }
        if (directory->payload_page_count == 0 ||
            !BlockNumberIsValid(directory->first_payload_block))
        {
            ereport(ERROR, (errmsg("BM25v generation has no payload pages")));
        }

        page_buffer = palloc(payload_capacity);
        while (copied < length)
        {
            uint64_t absolute = offset + copied;
            uint64_t page_index_u64 = absolute / payload_capacity;
            uint64_t page_offset = absolute % payload_capacity;
            uint64_t page_start;
            uint64_t remaining = length - copied;
            uint64_t take = payload_capacity - page_offset;
            uint64_t page_used_bytes = 0;
            bool overlay_covers_page = false;
            bool overlay_patched = false;

            if (take > remaining)
            {
                take = remaining;
            }
            if (page_index_u64 > PG_UINT32_MAX ||
                !psql_bm25s_bm25v_mul_u64(
                    page_index_u64,
                    payload_capacity,
                    &page_start))
            {
                pfree(page_buffer);
                ereport(ERROR, (errmsg("BM25v index range references no page")));
            }

            memset(page_buffer, 0, payload_capacity);
            if (page_index_u64 < directory->payload_page_count)
            {
                uint32 page_index = (uint32) page_index_u64;
                Buffer buffer;
                Page page;
                psql_bm25s_bm25v_index_payload_page payload_header;
                const char *payload_data;

                buffer = ReadBufferExtended(
                    indexRelation,
                    MAIN_FORKNUM,
                    directory->first_payload_block + page_index,
                    RBM_NORMAL,
                    NULL
                );
                LockBuffer(buffer, BUFFER_LOCK_SHARE);
                page = BufferGetPage(buffer);
                memcpy(
                    &payload_header,
                    PageGetContents(page),
                    sizeof(payload_header)
                );
                if (payload_header.magic != PSQL_BM25S_BM25V_INDEX_MAGIC ||
                    payload_header.version != PSQL_BM25S_BM25V_INDEX_VERSION ||
                    payload_header.page_kind !=
                        PSQL_BM25S_BM25V_INDEX_PAGE_PAYLOAD ||
                    payload_header.generation_id !=
                        directory->generation_id ||
                    payload_header.page_index != page_index ||
                    payload_header.segment_total_bytes !=
                        directory->segment_total_bytes ||
                    payload_header.used_bytes > payload_capacity)
                {
                    UnlockReleaseBuffer(buffer);
                    pfree(page_buffer);
                    ereport(ERROR, (errmsg("invalid BM25v segment payload page")));
                }
                payload_data = (const char *) PageGetContents(page) +
                    MAXALIGN(sizeof(payload_header));
                memcpy(page_buffer, payload_data, payload_header.used_bytes);
                page_used_bytes = payload_header.used_bytes;
                UnlockReleaseBuffer(buffer);
            }

            overlay_patched = psql_bm25s_bm25v_overlay_patch_page(
                page_start,
                payload_capacity,
                page_buffer,
                &page_used_bytes,
                &overlay_covers_page
            );
            (void) overlay_covers_page;
            if (page_index_u64 >= directory->payload_page_count &&
                !overlay_patched)
            {
                pfree(page_buffer);
                ereport(ERROR, (errmsg("BM25v index range references no page")));
            }
            if (page_offset + take > page_used_bytes)
            {
                pfree(page_buffer);
                ereport(ERROR, (errmsg("BM25v payload range exceeds page")));
            }
            memcpy((char *) dest + copied, page_buffer + page_offset, take);
            copied += take;
        }
        pfree(page_buffer);
        return;
    }

    if (!psql_bm25s_bm25v_range_valid(
            directory->segment_total_bytes,
            offset,
            length))
    {
        ereport(ERROR, (errmsg("BM25v index range is outside segment")));
    }
    if (length == 0)
    {
        return;
    }
    if (directory->payload_page_count == 0 ||
        !BlockNumberIsValid(directory->first_payload_block))
    {
        ereport(ERROR, (errmsg("BM25v generation has no payload pages")));
    }

    while (copied < length)
    {
        uint64_t absolute = offset + copied;
        uint64_t page_index_u64 = absolute / payload_capacity;
        uint64_t page_offset = absolute % payload_capacity;
        uint64_t remaining = length - copied;
        uint64_t take = payload_capacity - page_offset;
        uint32 page_index;
        Buffer buffer;
        Page page;
        psql_bm25s_bm25v_index_payload_page payload_header;
        const char *payload_data;

        if (take > remaining)
        {
            take = remaining;
        }
        if (page_index_u64 >= directory->payload_page_count ||
            page_index_u64 > PG_UINT32_MAX)
        {
            ereport(ERROR, (errmsg("BM25v index range references no page")));
        }
        page_index = (uint32) page_index_u64;

        buffer = ReadBufferExtended(
            indexRelation,
            MAIN_FORKNUM,
            directory->first_payload_block + page_index,
            RBM_NORMAL,
            NULL
        );
        LockBuffer(buffer, BUFFER_LOCK_SHARE);
        page = BufferGetPage(buffer);
        memcpy(&payload_header, PageGetContents(page), sizeof(payload_header));
        if (payload_header.magic != PSQL_BM25S_BM25V_INDEX_MAGIC ||
            payload_header.version != PSQL_BM25S_BM25V_INDEX_VERSION ||
            payload_header.page_kind != PSQL_BM25S_BM25V_INDEX_PAGE_PAYLOAD ||
            payload_header.generation_id != directory->generation_id ||
            payload_header.page_index != page_index ||
            payload_header.segment_total_bytes != directory->segment_total_bytes)
        {
            UnlockReleaseBuffer(buffer);
            ereport(ERROR, (errmsg("invalid BM25v segment payload page")));
        }
        if (payload_header.used_bytes > payload_capacity)
        {
            UnlockReleaseBuffer(buffer);
            ereport(ERROR, (errmsg("BM25v payload page overflows")));
        }
        if (page_offset + take > payload_header.used_bytes)
        {
            UnlockReleaseBuffer(buffer);
            ereport(ERROR, (errmsg("BM25v payload range exceeds page")));
        }
        payload_data = (const char *) PageGetContents(page) +
            MAXALIGN(sizeof(payload_header));
        memcpy((char *) dest + copied, payload_data + page_offset, take);
        UnlockReleaseBuffer(buffer);

        copied += take;
    }
}

static void *
psql_bm25s_bm25v_read_index_range_alloc(
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    uint64_t offset,
    uint64_t length,
    const char *field_name
)
{
    void *dest;

    dest = palloc(psql_bm25s_bm25v_alloc_size(length, field_name));
    psql_bm25s_bm25v_read_index_range(
        indexRelation,
        directory,
        offset,
        length,
        dest
    );
    return dest;
}

static void
psql_bm25s_bm25v_doc_id_reader_init(
    psql_bm25s_bm25v_doc_id_reader *reader,
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    uint64_t doc_ids_offset,
    uint64_t record_count
)
{
    uint64_t doc_id_bytes;
    uint64_t block_bytes;

    memset(reader, 0, sizeof(*reader));
    reader->indexRelation = indexRelation;
    reader->directory = directory;
    reader->doc_ids_offset = doc_ids_offset;
    reader->record_count = record_count;
    reader->block_start = UINT64_MAX;
    reader->block_rows = PSQL_BM25S_BM25V_SOURCE_UNION_DOC_ID_CACHE_BLOCK_ROWS;

    if (!psql_bm25s_bm25v_mul_u64(
            record_count,
            sizeof(uint64_t),
            &doc_id_bytes))
    {
        ereport(ERROR, (errmsg("BM25v doc_id section overflows")));
    }
    if (doc_id_bytes <=
        PSQL_BM25S_BM25V_SOURCE_UNION_DOC_ID_FULL_READ_MAX_BYTES)
    {
        reader->full_doc_ids = psql_bm25s_bm25v_read_index_range_alloc(
            indexRelation,
            directory,
            doc_ids_offset,
            doc_id_bytes,
            "BM25v source-union doc ids"
        );
        reader->full_doc_id_bytes = doc_id_bytes;
        return;
    }
    if (reader->block_rows > record_count)
    {
        reader->block_rows = record_count;
    }
    if (!psql_bm25s_bm25v_mul_u64(
            reader->block_rows,
            sizeof(uint64_t),
            &block_bytes))
    {
        ereport(ERROR, (errmsg("BM25v doc_id cache block overflows")));
    }
    reader->block_doc_ids = palloc(psql_bm25s_bm25v_alloc_size(
        block_bytes,
        "BM25v source-union doc_id cache block"
    ));
}

static inline uint64_t
psql_bm25s_bm25v_doc_id_reader_get(
    psql_bm25s_bm25v_doc_id_reader *reader,
    uint64_t row
)
{
    if (row >= reader->record_count)
    {
        ereport(ERROR, (errmsg("BM25v doc_id row is out of range")));
    }
    if (reader->full_doc_ids != NULL)
    {
        return psql_bm25s_bm25v_read_u64_le(
            reader->full_doc_ids + row * sizeof(uint64_t)
        );
    }
    if (reader->block_doc_ids == NULL)
    {
        ereport(ERROR, (errmsg("BM25v doc_id reader is not initialized")));
    }
    if (reader->block_start == UINT64_MAX ||
        row < reader->block_start ||
        row >= reader->block_start + reader->block_count)
    {
        uint64_t block_start = (row / reader->block_rows) *
            reader->block_rows;
        uint64_t block_count = Min(
            reader->block_rows,
            reader->record_count - block_start
        );
        uint64_t block_offset;
        uint64_t block_bytes;

        if (!psql_bm25s_bm25v_mul_u64(
                block_start,
                sizeof(uint64_t),
                &block_offset) ||
            !psql_bm25s_bm25v_add_u64(
                reader->doc_ids_offset,
                block_offset,
                &block_offset) ||
            !psql_bm25s_bm25v_mul_u64(
                block_count,
                sizeof(uint64_t),
                &block_bytes))
        {
            ereport(ERROR, (errmsg("BM25v doc_id cache range overflows")));
        }
        psql_bm25s_bm25v_read_index_range(
            reader->indexRelation,
            reader->directory,
            block_offset,
            block_bytes,
            reader->block_doc_ids
        );
        reader->block_start = block_start;
        reader->block_count = block_count;
    }
    return psql_bm25s_bm25v_read_u64_le(
        reader->block_doc_ids + (row - reader->block_start) * sizeof(uint64_t)
    );
}

static void
psql_bm25s_bm25v_doc_id_reader_finish(
    psql_bm25s_bm25v_doc_id_reader *reader
)
{
    if (reader->full_doc_ids != NULL)
    {
        pfree(reader->full_doc_ids);
        reader->full_doc_ids = NULL;
    }
    if (reader->block_doc_ids != NULL)
    {
        pfree(reader->block_doc_ids);
        reader->block_doc_ids = NULL;
    }
}

static bool
psql_bm25s_bm25v_read_index_hivf_root_lower(
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    uint64_t metadata_offset,
    uint64_t metadata_bytes,
    uint64_t hivf_offset,
    uint64_t hivf_bytes,
    const float *query,
    size_t dimensions,
    float *lower_out
)
{
    uint8_t header[PSQL_BM25S_BM25V_HIVF_HEADER_BYTES];
    uint8_t node[PSQL_BM25S_BM25V_HIVF_NODE_BYTES];
    uint64_t hivf_global_offset;
    uint32_t version;
    uint32_t header_bytes;
    uint32_t node_bytes;
    uint32_t node_count;
    uint32_t child_count;
    uint32_t leaf_row_count;
    uint32_t metadata_dimensions;
    uint32_t root_node_id;
    uint64_t nodes_offset;
    uint64_t child_ids_offset;
    uint64_t leaf_rows_offset;
    uint64_t centroids_offset;
    uint64_t total_bytes;
    uint32_t flags;
    uint32_t pivot_count;
    uint64_t expected_child_ids_offset;
    uint64_t expected_leaf_rows_offset;
    uint64_t expected_centroids_offset;
    uint64_t centroid_bytes;
    uint64_t qbox_bytes = 0;
    uint64_t pivot_offset;
    uint64_t pivot_bytes;
    uint64_t pivot_ranges_offset;
    uint64_t pivot_range_bytes = 0;
    uint64_t expected_total_bytes;
    uint64_t root_node_offset;
    uint64_t root_centroid_offset;
    uint64_t global_root_node_offset;
    uint64_t global_root_centroid_offset;
    uint64_t dim_bytes;
    uint32_t node_id;
    float radius;
    uint8_t *centroid;
    float squared = 0.0f;
    float lower;

    if (hivf_bytes == 0)
    {
        return false;
    }
    if (!psql_bm25s_bm25v_range_valid(
            metadata_bytes,
            hivf_offset,
            hivf_bytes) ||
        !psql_bm25s_bm25v_add_u64(
            metadata_offset,
            hivf_offset,
            &hivf_global_offset))
    {
        ereport(ERROR, (errmsg("BM25v shard hIVF range is invalid")));
    }
    if (hivf_bytes < PSQL_BM25S_BM25V_HIVF_HEADER_BYTES)
    {
        ereport(ERROR, (errmsg("BM25v shard hIVF metadata is too small")));
    }

    psql_bm25s_bm25v_read_index_range(
        indexRelation,
        directory,
        hivf_global_offset,
        PSQL_BM25S_BM25V_HIVF_HEADER_BYTES,
        header
    );
    if (memcmp(header, PSQL_BM25S_BM25V_HIVF_MAGIC, 8) != 0)
    {
        ereport(ERROR, (errmsg("invalid BM25v shard hIVF metadata magic")));
    }

    version = psql_bm25s_bm25v_read_u32_le(header + 8);
    header_bytes = psql_bm25s_bm25v_read_u32_le(header + 12);
    node_bytes = psql_bm25s_bm25v_read_u32_le(header + 16);
    node_count = psql_bm25s_bm25v_read_u32_le(header + 20);
    child_count = psql_bm25s_bm25v_read_u32_le(header + 24);
    leaf_row_count = psql_bm25s_bm25v_read_u32_le(header + 28);
    metadata_dimensions = psql_bm25s_bm25v_read_u32_le(header + 32);
    root_node_id = psql_bm25s_bm25v_read_u32_le(header + 36);
    nodes_offset = psql_bm25s_bm25v_read_u64_le(header + 40);
    child_ids_offset = psql_bm25s_bm25v_read_u64_le(header + 48);
    leaf_rows_offset = psql_bm25s_bm25v_read_u64_le(header + 56);
    centroids_offset = psql_bm25s_bm25v_read_u64_le(header + 64);
    total_bytes = psql_bm25s_bm25v_read_u64_le(header + 72);
    flags = psql_bm25s_bm25v_read_u32_le(header + 80);
    pivot_count = psql_bm25s_bm25v_read_u32_le(header + 84);

    if ((flags & ~UINT32_C(7)) != 0 ||
        version != PSQL_BM25S_BM25V_HIVF_VERSION ||
        header_bytes != PSQL_BM25S_BM25V_HIVF_HEADER_BYTES ||
        node_bytes != PSQL_BM25S_BM25V_HIVF_NODE_BYTES ||
        metadata_dimensions != dimensions ||
        node_count == 0 ||
        root_node_id >= node_count ||
        total_bytes != hivf_bytes)
    {
        ereport(ERROR, (errmsg("unsupported BM25v shard hIVF metadata shape")));
    }
    if (!psql_bm25s_bm25v_mul_u64(node_count, node_bytes,
            &expected_child_ids_offset) ||
        !psql_bm25s_bm25v_add_u64(header_bytes, expected_child_ids_offset,
            &expected_child_ids_offset) ||
        !psql_bm25s_bm25v_mul_u64(child_count, sizeof(uint32_t),
            &expected_leaf_rows_offset) ||
        !psql_bm25s_bm25v_add_u64(child_ids_offset,
            expected_leaf_rows_offset, &expected_leaf_rows_offset) ||
        !psql_bm25s_bm25v_mul_u64(leaf_row_count, sizeof(uint32_t),
            &expected_centroids_offset) ||
        !psql_bm25s_bm25v_add_u64(leaf_rows_offset,
            expected_centroids_offset, &expected_centroids_offset) ||
        !psql_bm25s_bm25v_mul_u64(node_count, dimensions, &centroid_bytes) ||
        !psql_bm25s_bm25v_mul_u64(centroid_bytes, sizeof(float),
            &centroid_bytes))
    {
        ereport(ERROR, (errmsg("BM25v shard hIVF layout overflows")));
    }
    if (flags & UINT32_C(2))
    {
        uint64_t qbox_code_bytes;

        if (!psql_bm25s_bm25v_mul_u64(node_count, dimensions,
                &qbox_code_bytes) ||
            !psql_bm25s_bm25v_mul_u64(qbox_code_bytes, 2,
                &qbox_code_bytes) ||
            !psql_bm25s_bm25v_mul_u64(node_count, sizeof(float),
                &qbox_bytes) ||
            !psql_bm25s_bm25v_add_u64(qbox_code_bytes, qbox_bytes,
                &qbox_bytes))
        {
            ereport(ERROR, (errmsg("BM25v shard hIVF qbox overflows")));
        }
    }
    if (!psql_bm25s_bm25v_add_u64(centroids_offset, centroid_bytes,
            &pivot_offset) ||
        !psql_bm25s_bm25v_add_u64(pivot_offset, qbox_bytes, &pivot_offset) ||
        !psql_bm25s_bm25v_mul_u64(pivot_count, dimensions, &pivot_bytes) ||
        !psql_bm25s_bm25v_mul_u64(pivot_bytes, sizeof(float), &pivot_bytes) ||
        !psql_bm25s_bm25v_add_u64(pivot_offset, pivot_bytes,
            &pivot_ranges_offset))
    {
        ereport(ERROR, (errmsg("BM25v shard hIVF pivot layout overflows")));
    }
    if (flags & UINT32_C(4))
    {
        if (!psql_bm25s_bm25v_mul_u64(node_count, pivot_count,
                &pivot_range_bytes) ||
            !psql_bm25s_bm25v_mul_u64(pivot_range_bytes, 2 * sizeof(float),
                &pivot_range_bytes))
        {
            ereport(ERROR, (errmsg("BM25v shard hIVF pivot range overflows")));
        }
    }
    if (!psql_bm25s_bm25v_add_u64(pivot_ranges_offset, pivot_range_bytes,
            &expected_total_bytes))
    {
        ereport(ERROR, (errmsg("BM25v shard hIVF total overflows")));
    }
    if (nodes_offset != header_bytes ||
        child_ids_offset != expected_child_ids_offset ||
        leaf_rows_offset != expected_leaf_rows_offset ||
        centroids_offset != expected_centroids_offset ||
        expected_total_bytes != total_bytes)
    {
        ereport(ERROR, (errmsg("BM25v shard hIVF offsets are not canonical")));
    }
    if (!psql_bm25s_bm25v_mul_u64(root_node_id, node_bytes,
            &root_node_offset) ||
        !psql_bm25s_bm25v_add_u64(nodes_offset, root_node_offset,
            &root_node_offset) ||
        !psql_bm25s_bm25v_range_valid(hivf_bytes, root_node_offset,
            node_bytes) ||
        !psql_bm25s_bm25v_mul_u64(dimensions, sizeof(float), &dim_bytes) ||
        !psql_bm25s_bm25v_mul_u64(root_node_id, dim_bytes,
            &root_centroid_offset) ||
        !psql_bm25s_bm25v_add_u64(centroids_offset, root_centroid_offset,
            &root_centroid_offset) ||
        !psql_bm25s_bm25v_range_valid(hivf_bytes, root_centroid_offset,
            dim_bytes) ||
        !psql_bm25s_bm25v_add_u64(hivf_global_offset, root_node_offset,
            &global_root_node_offset) ||
        !psql_bm25s_bm25v_add_u64(hivf_global_offset, root_centroid_offset,
            &global_root_centroid_offset))
    {
        ereport(ERROR, (errmsg("BM25v shard hIVF root range is invalid")));
    }

    psql_bm25s_bm25v_read_index_range(
        indexRelation,
        directory,
        global_root_node_offset,
        node_bytes,
        node
    );
    node_id = psql_bm25s_bm25v_read_u32_le(node);
    radius = psql_bm25s_bm25v_read_f32_le(node + 24);
    if (node_id != root_node_id || radius < 0.0f || !isfinite(radius))
    {
        ereport(ERROR, (errmsg("BM25v shard hIVF root node is invalid")));
    }

    centroid = psql_bm25s_bm25v_read_index_range_alloc(
        indexRelation,
        directory,
        global_root_centroid_offset,
        dim_bytes,
        "hIVF root centroid"
    );
    for (size_t i = 0; i < dimensions; i++)
    {
        float value = psql_bm25s_bm25v_read_f32_le(
            centroid + i * sizeof(float)
        );
        float diff = value - query[i];

        squared += diff * diff;
    }
    pfree(centroid);

    lower = sqrtf(squared) - radius;
    *lower_out = lower > 0.0f ? lower : 0.0f;
    return true;
}

static int
psql_bm25s_bm25v_leaf_range_cmp(const void *left, const void *right)
{
    const psql_bm25s_bm25v_leaf_range *a = left;
    const psql_bm25s_bm25v_leaf_range *b = right;

    if (a->row_start < b->row_start)
    {
        return -1;
    }
    if (a->row_start > b->row_start)
    {
        return 1;
    }
    return 0;
}

static int
psql_bm25s_bm25v_leaf_candidate_lower_cmp(
    const void *left,
    const void *right
)
{
    const psql_bm25s_bm25v_leaf_range *a = left;
    const psql_bm25s_bm25v_leaf_range *b = right;

    if (a->has_candidate_lower != b->has_candidate_lower)
    {
        return a->has_candidate_lower ? -1 : 1;
    }
    if (a->has_candidate_lower && b->has_candidate_lower)
    {
        if (a->candidate_lower < b->candidate_lower)
        {
            return -1;
        }
        if (a->candidate_lower > b->candidate_lower)
        {
            return 1;
        }
    }
    if (a->lower < b->lower)
    {
        return -1;
    }
    if (a->lower > b->lower)
    {
        return 1;
    }
    return psql_bm25s_bm25v_leaf_range_cmp(left, right);
}

static bool
psql_bm25s_bm25v_read_index_hivf_leaf_ranges(
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    const psql_bm25s_bm25v_segment_view *segment,
    uint64_t metadata_offset,
    uint64_t metadata_bytes,
    const psql_bm25s_bm25v_shard_range *shard,
    const float *mins,
    const float *steps,
    const float *query,
    size_t dimensions,
    psql_bm25s_bm25v_leaf_ranges *leaf_ranges
)
{
    uint64_t hivf_global_offset;
    uint8_t *blob;
    uint32_t version;
    uint32_t header_bytes;
    uint32_t node_bytes;
    uint32_t node_count;
    uint32_t child_count;
    uint32_t leaf_row_count;
    uint32_t metadata_dimensions;
    uint64_t nodes_offset;
    uint64_t child_ids_offset;
    uint64_t leaf_rows_offset;
    uint64_t centroids_offset;
    uint64_t total_bytes;
    uint32_t flags;
    uint32_t pivot_count;
    uint64_t expected_child_ids_offset;
    uint64_t expected_leaf_rows_offset;
    uint64_t expected_centroids_offset;
    uint64_t centroid_bytes;
    uint64_t qbox_bytes = 0;
    uint64_t pivot_offset;
    uint64_t pivot_bytes;
    uint64_t pivot_ranges_offset;
    uint64_t pivot_range_bytes = 0;
    uint64_t qbox_min_codes_offset = 0;
    uint64_t qbox_max_codes_offset = 0;
    uint64_t qbox_errors_offset = 0;
    uint64_t expected_total_bytes;
    uint64_t dim_bytes;
    uint64_t leaf_bytes;
    size_t leaf_count = 0;
    bool can_use_qbox = false;

    memset(leaf_ranges, 0, sizeof(*leaf_ranges));
    if (shard->hivf_bytes == 0)
    {
        return false;
    }
    if (!psql_bm25s_bm25v_range_valid(
            metadata_bytes,
            shard->hivf_offset,
            shard->hivf_bytes) ||
        !psql_bm25s_bm25v_add_u64(
            metadata_offset,
            shard->hivf_offset,
            &hivf_global_offset))
    {
        ereport(ERROR, (errmsg("BM25v shard hIVF range is invalid")));
    }
    if (shard->hivf_bytes < PSQL_BM25S_BM25V_HIVF_HEADER_BYTES)
    {
        ereport(ERROR, (errmsg("BM25v shard hIVF metadata is too small")));
    }

    blob = psql_bm25s_bm25v_read_index_range_alloc(
        indexRelation,
        directory,
        hivf_global_offset,
        shard->hivf_bytes,
        "shard hIVF metadata"
    );
    if (memcmp(blob, PSQL_BM25S_BM25V_HIVF_MAGIC, 8) != 0)
    {
        ereport(ERROR, (errmsg("invalid BM25v shard hIVF metadata magic")));
    }

    version = psql_bm25s_bm25v_read_u32_le(blob + 8);
    header_bytes = psql_bm25s_bm25v_read_u32_le(blob + 12);
    node_bytes = psql_bm25s_bm25v_read_u32_le(blob + 16);
    node_count = psql_bm25s_bm25v_read_u32_le(blob + 20);
    child_count = psql_bm25s_bm25v_read_u32_le(blob + 24);
    leaf_row_count = psql_bm25s_bm25v_read_u32_le(blob + 28);
    metadata_dimensions = psql_bm25s_bm25v_read_u32_le(blob + 32);
    nodes_offset = psql_bm25s_bm25v_read_u64_le(blob + 40);
    child_ids_offset = psql_bm25s_bm25v_read_u64_le(blob + 48);
    leaf_rows_offset = psql_bm25s_bm25v_read_u64_le(blob + 56);
    centroids_offset = psql_bm25s_bm25v_read_u64_le(blob + 64);
    total_bytes = psql_bm25s_bm25v_read_u64_le(blob + 72);
    flags = psql_bm25s_bm25v_read_u32_le(blob + 80);
    pivot_count = psql_bm25s_bm25v_read_u32_le(blob + 84);

    if ((flags & ~UINT32_C(7)) != 0 ||
        version != PSQL_BM25S_BM25V_HIVF_VERSION ||
        header_bytes != PSQL_BM25S_BM25V_HIVF_HEADER_BYTES ||
        node_bytes != PSQL_BM25S_BM25V_HIVF_NODE_BYTES ||
        metadata_dimensions != dimensions ||
        node_count == 0 ||
        total_bytes != shard->hivf_bytes)
    {
        ereport(ERROR, (errmsg("unsupported BM25v shard hIVF metadata shape")));
    }
    if ((flags & PSQL_BM25S_BM25V_HIVF_FLAG_LEAF_CONTIGUOUS) == 0)
    {
        pfree(blob);
        return false;
    }
    if (!psql_bm25s_bm25v_mul_u64(node_count, node_bytes,
            &expected_child_ids_offset) ||
        !psql_bm25s_bm25v_add_u64(header_bytes, expected_child_ids_offset,
            &expected_child_ids_offset) ||
        !psql_bm25s_bm25v_mul_u64(child_count, sizeof(uint32_t),
            &expected_leaf_rows_offset) ||
        !psql_bm25s_bm25v_add_u64(child_ids_offset,
            expected_leaf_rows_offset, &expected_leaf_rows_offset) ||
        !psql_bm25s_bm25v_mul_u64(leaf_row_count, sizeof(uint32_t),
            &expected_centroids_offset) ||
        !psql_bm25s_bm25v_add_u64(leaf_rows_offset,
            expected_centroids_offset, &expected_centroids_offset) ||
        !psql_bm25s_bm25v_mul_u64(node_count, dimensions, &centroid_bytes) ||
        !psql_bm25s_bm25v_mul_u64(centroid_bytes, sizeof(float),
            &centroid_bytes))
    {
        ereport(ERROR, (errmsg("BM25v shard hIVF layout overflows")));
    }
    if (flags & PSQL_BM25S_BM25V_HIVF_FLAG_QUANTIZED_BOXES)
    {
        uint64_t qbox_code_bytes;

        if (!psql_bm25s_bm25v_mul_u64(node_count, dimensions,
                &qbox_code_bytes) ||
            !psql_bm25s_bm25v_mul_u64(qbox_code_bytes, 2,
                &qbox_code_bytes) ||
            !psql_bm25s_bm25v_mul_u64(node_count, sizeof(float),
                &qbox_bytes) ||
            !psql_bm25s_bm25v_add_u64(qbox_code_bytes, qbox_bytes,
                &qbox_bytes))
        {
            ereport(ERROR, (errmsg("BM25v shard hIVF qbox overflows")));
        }
        can_use_qbox = psql_bm25s_bm25v_can_use_hivf_qbox(segment);
    }
    if (!psql_bm25s_bm25v_add_u64(centroids_offset, centroid_bytes,
            &pivot_offset) ||
        !psql_bm25s_bm25v_add_u64(pivot_offset, qbox_bytes, &pivot_offset) ||
        !psql_bm25s_bm25v_mul_u64(pivot_count, dimensions, &pivot_bytes) ||
        !psql_bm25s_bm25v_mul_u64(pivot_bytes, sizeof(float), &pivot_bytes) ||
        !psql_bm25s_bm25v_add_u64(pivot_offset, pivot_bytes,
            &pivot_ranges_offset))
    {
        ereport(ERROR, (errmsg("BM25v shard hIVF pivot layout overflows")));
    }
    if (flags & PSQL_BM25S_BM25V_HIVF_FLAG_PIVOT_RANGES)
    {
        if (!psql_bm25s_bm25v_mul_u64(node_count, pivot_count,
                &pivot_range_bytes) ||
            !psql_bm25s_bm25v_mul_u64(pivot_range_bytes, 2 * sizeof(float),
                &pivot_range_bytes))
        {
            ereport(ERROR, (errmsg("BM25v shard hIVF pivot range overflows")));
        }
    }
    if (!psql_bm25s_bm25v_add_u64(pivot_ranges_offset, pivot_range_bytes,
            &expected_total_bytes))
    {
        ereport(ERROR, (errmsg("BM25v shard hIVF total overflows")));
    }
    if (nodes_offset != header_bytes ||
        child_ids_offset != expected_child_ids_offset ||
        leaf_rows_offset != expected_leaf_rows_offset ||
        centroids_offset != expected_centroids_offset ||
        expected_total_bytes != total_bytes)
    {
        ereport(ERROR, (errmsg("BM25v shard hIVF offsets are not canonical")));
    }
    if (!psql_bm25s_bm25v_mul_u64(node_count, sizeof(*leaf_ranges->ranges),
            &leaf_bytes))
    {
        ereport(ERROR, (errmsg("BM25v hIVF leaf ranges overflow")));
    }

    leaf_ranges->ranges = palloc0(psql_bm25s_bm25v_alloc_size(
        leaf_bytes,
        "hIVF leaf ranges"
    ));
    if (!psql_bm25s_bm25v_mul_u64(dimensions, sizeof(float), &dim_bytes))
    {
        ereport(ERROR, (errmsg("BM25v dimension byte count overflows")));
    }
    if (can_use_qbox)
    {
        uint64_t qbox_code_bytes;

        if (!psql_bm25s_bm25v_mul_u64(
                node_count,
                dimensions,
                &qbox_code_bytes))
        {
            ereport(ERROR, (errmsg("BM25v hIVF qbox code size overflows")));
        }
        if (!psql_bm25s_bm25v_add_u64(centroids_offset, centroid_bytes,
                &qbox_min_codes_offset) ||
            !psql_bm25s_bm25v_add_u64(
                qbox_min_codes_offset,
                qbox_code_bytes,
                &qbox_max_codes_offset) ||
            !psql_bm25s_bm25v_add_u64(
                qbox_max_codes_offset,
                qbox_code_bytes,
                &qbox_errors_offset))
        {
            ereport(ERROR, (errmsg("BM25v hIVF qbox offsets overflow")));
        }
    }

    for (uint32_t node_index = 0; node_index < node_count; node_index++)
    {
        const uint8_t *node = blob + nodes_offset +
            ((uint64_t) node_index * node_bytes);
        const uint8_t *centroid = blob + centroids_offset +
            ((uint64_t) node_index * dim_bytes);
        uint32_t node_id = psql_bm25s_bm25v_read_u32_le(node);
        uint32_t leaf_start = psql_bm25s_bm25v_read_u32_le(node + 16);
        uint32_t leaf_count_for_node =
            psql_bm25s_bm25v_read_u32_le(node + 20);
        float radius = psql_bm25s_bm25v_read_f32_le(node + 24);
        uint32_t node_flags = psql_bm25s_bm25v_read_u32_le(node + 28);
        uint64_t leaf_end;
        float squared = 0.0f;
        float lower;

        if (node_id != node_index)
        {
            ereport(ERROR, (errmsg("BM25v hIVF node ids are not canonical")));
        }
        if ((node_flags & PSQL_BM25S_BM25V_HIVF_NODE_FLAG_LEAF) == 0)
        {
            continue;
        }
        if ((node_flags & PSQL_BM25S_BM25V_HIVF_NODE_FLAG_LEAF_RANGE) == 0)
        {
            pfree(blob);
            pfree(leaf_ranges->ranges);
            memset(leaf_ranges, 0, sizeof(*leaf_ranges));
            return false;
        }
        if (radius < 0.0f || !isfinite(radius))
        {
            ereport(ERROR, (errmsg("BM25v hIVF leaf radius is invalid")));
        }
        if (!psql_bm25s_bm25v_add_u64(
                leaf_start,
                leaf_count_for_node,
                &leaf_end) ||
            leaf_start < shard->row_start ||
            leaf_end > shard->row_start + shard->row_count)
        {
            ereport(ERROR, (errmsg("BM25v hIVF leaf range escapes shard")));
        }
        for (size_t dim = 0; dim < dimensions; dim++)
        {
            float value = psql_bm25s_bm25v_read_f32_le(
                centroid + (dim * sizeof(float))
            );
            float diff;

            if (!isfinite(value))
            {
                ereport(ERROR, (errmsg("BM25v hIVF centroid is invalid")));
            }
            diff = query[dim] - value;
            squared += diff * diff;
        }
        lower = sqrtf(squared) - radius;
        leaf_ranges->ranges[leaf_count].row_start = leaf_start;
        leaf_ranges->ranges[leaf_count].row_count = leaf_count_for_node;
        leaf_ranges->ranges[leaf_count].lower = lower > 0.0f ? lower : 0.0f;
        if (can_use_qbox)
        {
            const uint8_t *min_codes = blob + qbox_min_codes_offset +
                ((uint64_t) node_index * dimensions);
            const uint8_t *max_codes = blob + qbox_max_codes_offset +
                ((uint64_t) node_index * dimensions);
            const uint8_t *max_error_ptr = blob + qbox_errors_offset +
                ((uint64_t) node_index * sizeof(float));
            float candidate_lower = psql_bm25s_bm25v_qbox_candidate_lower(
                min_codes,
                max_codes,
                psql_bm25s_bm25v_read_f32_le(max_error_ptr),
                mins,
                steps,
                query,
                dimensions
            );

            leaf_ranges->ranges[leaf_count].has_candidate_lower = true;
            leaf_ranges->ranges[leaf_count].candidate_lower = candidate_lower;
        }
        leaf_count++;
    }
    leaf_ranges->count = leaf_count;
    if (leaf_count > 1)
    {
        qsort(
            leaf_ranges->ranges,
            leaf_count,
            sizeof(*leaf_ranges->ranges),
            psql_bm25s_bm25v_leaf_range_cmp
        );
    }
    pfree(blob);
    return leaf_count > 0;
}

static bool
psql_bm25s_bm25v_read_index_shard_ranges(
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    const psql_bm25s_bm25v_segment_view *segment,
    const float *query,
    size_t dimensions,
    char **query_labels,
    int query_label_count,
    psql_bm25s_bm25v_shard_ranges *ranges
)
{
    uint8_t header[PSQL_BM25S_BM25V_SHARD_FOREST_HEADER_BYTES];
    uint64_t metadata_offset = segment->shard_forest_metadata_offset;
    uint64_t metadata_bytes = segment->shard_forest_metadata_bytes;
    uint64_t shard_count;
    uint64_t base_records;
    uint64_t shard_records_offset;
    uint64_t labels_offset;
    uint64_t labels_bytes;
    uint64_t hivf_blobs_offset;
    uint64_t total_bytes;
    uint64_t layout_metadata_offset;
    uint64_t layout_metadata_bytes;
    uint64_t expected_labels_offset;
    uint64_t expected_layout_metadata_offset;
    uint64_t expected_hivf_blobs_offset;
    uint64_t expected_row_start = 0;
    uint64_t records_bytes;
    uint64_t records_global_offset;
    uint64_t ranges_bytes;
    uint8_t *records_data;
    uint8_t *labels_data = NULL;

    memset(ranges, 0, sizeof(*ranges));
    if (!psql_bm25s_bm25v_has_shard_forest_metadata(segment))
    {
        return false;
    }
    if (metadata_bytes < PSQL_BM25S_BM25V_SHARD_FOREST_HEADER_BYTES)
    {
        ereport(ERROR, (errmsg("BM25v shard forest metadata is too small")));
    }

    psql_bm25s_bm25v_read_index_range(
        indexRelation,
        directory,
        metadata_offset,
        PSQL_BM25S_BM25V_SHARD_FOREST_HEADER_BYTES,
        header
    );
    if (memcmp(header, PSQL_BM25S_BM25V_SHARD_FOREST_MAGIC, 8) != 0)
    {
        ereport(ERROR, (errmsg("invalid BM25v shard forest metadata magic")));
    }
    if (
        psql_bm25s_bm25v_read_u32_le(header + 8) !=
            PSQL_BM25S_BM25V_SHARD_FOREST_VERSION ||
        psql_bm25s_bm25v_read_u32_le(header + 12) !=
            PSQL_BM25S_BM25V_SHARD_FOREST_HEADER_BYTES ||
        psql_bm25s_bm25v_read_u32_le(header + 16) !=
            PSQL_BM25S_BM25V_SHARD_FOREST_RECORD_BYTES)
    {
        ereport(
            ERROR,
            (errmsg("unsupported BM25v shard forest metadata version/header"))
        );
    }

    shard_count = psql_bm25s_bm25v_read_u32_le(header + 20);
    base_records = psql_bm25s_bm25v_read_u64_le(header + 24);
    shard_records_offset = psql_bm25s_bm25v_read_u64_le(header + 32);
    labels_offset = psql_bm25s_bm25v_read_u64_le(header + 40);
    labels_bytes = psql_bm25s_bm25v_read_u64_le(header + 48);
    hivf_blobs_offset = psql_bm25s_bm25v_read_u64_le(header + 56);
    total_bytes = psql_bm25s_bm25v_read_u64_le(header + 64);
    layout_metadata_offset = psql_bm25s_bm25v_read_u64_le(header + 72);
    layout_metadata_bytes = psql_bm25s_bm25v_read_u64_le(header + 80);

    if (shard_count == 0 || base_records != segment->base_records ||
        total_bytes != metadata_bytes)
    {
        ereport(ERROR, (errmsg("BM25v shard forest shape is invalid")));
    }
    if (!psql_bm25s_bm25v_mul_u64(
            shard_count,
            PSQL_BM25S_BM25V_SHARD_FOREST_RECORD_BYTES,
            &records_bytes) ||
        !psql_bm25s_bm25v_add_u64(
            PSQL_BM25S_BM25V_SHARD_FOREST_HEADER_BYTES,
            records_bytes,
            &expected_labels_offset) ||
        !psql_bm25s_bm25v_add_u64(
            expected_labels_offset,
            labels_bytes,
            &expected_layout_metadata_offset) ||
        !psql_bm25s_bm25v_add_u64(
            expected_layout_metadata_offset,
            layout_metadata_bytes,
            &expected_hivf_blobs_offset))
    {
        ereport(ERROR, (errmsg("BM25v shard forest layout overflows")));
    }
    if (
        shard_records_offset != PSQL_BM25S_BM25V_SHARD_FOREST_HEADER_BYTES ||
        labels_offset != expected_labels_offset ||
        hivf_blobs_offset != expected_hivf_blobs_offset)
    {
        ereport(ERROR, (errmsg("BM25v shard forest offsets are not canonical")));
    }
    if (layout_metadata_bytes > 0)
    {
        if (layout_metadata_offset != expected_layout_metadata_offset)
        {
            ereport(
                ERROR,
                (errmsg("BM25v shard forest layout offset is not canonical"))
            );
        }
    }
    else if (layout_metadata_offset != 0)
    {
        ereport(ERROR, (errmsg("BM25v empty shard layout offset must be zero")));
    }
    if (!psql_bm25s_bm25v_range_valid(
            metadata_bytes,
            shard_records_offset,
            records_bytes) ||
        !psql_bm25s_bm25v_add_u64(
            metadata_offset,
            shard_records_offset,
            &records_global_offset))
    {
        ereport(ERROR, (errmsg("BM25v shard forest record range is invalid")));
    }

    records_data = psql_bm25s_bm25v_read_index_range_alloc(
        indexRelation,
        directory,
        records_global_offset,
        records_bytes,
        "shard forest records"
    );
    if (query_label_count > 0 && labels_bytes > 0)
    {
        uint64_t labels_global_offset;

        if (!psql_bm25s_bm25v_add_u64(
                metadata_offset,
                labels_offset,
                &labels_global_offset))
        {
            ereport(ERROR, (errmsg("BM25v shard labels offset overflows")));
        }
        labels_data = psql_bm25s_bm25v_read_index_range_alloc(
            indexRelation,
            directory,
            labels_global_offset,
            labels_bytes,
            "shard forest labels"
        );
    }
    if (!psql_bm25s_bm25v_mul_u64(
            shard_count,
            sizeof(*ranges->ranges),
            &ranges_bytes))
    {
        ereport(ERROR, (errmsg("BM25v shard forest range array overflows")));
    }
    ranges->ranges = palloc0(psql_bm25s_bm25v_alloc_size(
        ranges_bytes,
        "shard forest ranges"
    ));
    ranges->count = shard_count;
    ranges->layout_metadata_bytes = layout_metadata_bytes;

    for (uint64_t shard = 0; shard < shard_count; shard++)
    {
        const uint8_t *record = records_data +
            shard * PSQL_BM25S_BM25V_SHARD_FOREST_RECORD_BYTES;
        uint64_t label_offset = psql_bm25s_bm25v_read_u64_le(record);
        uint64_t label_bytes_for_shard =
            psql_bm25s_bm25v_read_u64_le(record + 8);
        uint64_t row_start = psql_bm25s_bm25v_read_u64_le(record + 16);
        uint64_t row_count = psql_bm25s_bm25v_read_u64_le(record + 24);
        uint64_t hivf_offset = psql_bm25s_bm25v_read_u64_le(record + 32);
        uint64_t hivf_bytes = psql_bm25s_bm25v_read_u64_le(record + 40);

        if (row_start != expected_row_start || row_count == 0)
        {
            ereport(ERROR, (errmsg("BM25v shard forest rows are invalid")));
        }
        if (!psql_bm25s_bm25v_add_u64(
                expected_row_start,
                row_count,
                &expected_row_start) ||
            expected_row_start > segment->base_records)
        {
            ereport(ERROR, (errmsg("BM25v shard forest row range overflows")));
        }
        ranges->ranges[shard].row_start = row_start;
        ranges->ranges[shard].row_count = row_count;
        ranges->ranges[shard].hivf_offset = hivf_offset;
        ranges->ranges[shard].hivf_bytes = hivf_bytes;
        if (labels_data != NULL)
        {
            if (!psql_bm25s_bm25v_range_valid(
                    labels_bytes,
                    label_offset,
                    label_bytes_for_shard))
            {
                ereport(ERROR, (errmsg("BM25v shard label range is invalid")));
            }
            ranges->ranges[shard].query_label_match =
                psql_bm25s_bm25v_label_matches(
                    (const char *) labels_data + label_offset,
                    (size_t) label_bytes_for_shard,
                    query_labels,
                    query_label_count
                );
        }
        ranges->ranges[shard].has_selector_lower =
            psql_bm25s_bm25v_read_index_hivf_root_lower(
                indexRelation,
                directory,
                metadata_offset,
                metadata_bytes,
                hivf_offset,
                hivf_bytes,
                query,
                dimensions,
                &ranges->ranges[shard].selector_lower
            );
    }
    if (expected_row_start != segment->base_records)
    {
        ereport(ERROR, (errmsg("BM25v shard forest rows do not cover base")));
    }

    pfree(records_data);
    if (labels_data != NULL)
    {
        pfree(labels_data);
    }
    return true;
}

static int
psql_bm25s_bm25v_shard_scan_order_cmp(const void *left, const void *right)
{
    const psql_bm25s_bm25v_shard_scan_order *a = left;
    const psql_bm25s_bm25v_shard_scan_order *b = right;

    if (a->has_selector_lower != b->has_selector_lower)
    {
        return a->has_selector_lower ? -1 : 1;
    }
    if (a->query_label_match != b->query_label_match)
    {
        return a->query_label_match ? -1 : 1;
    }
    if (a->has_selector_lower && b->has_selector_lower)
    {
        if (a->selector_lower < b->selector_lower)
        {
            return -1;
        }
        if (a->selector_lower > b->selector_lower)
        {
            return 1;
        }
    }
    if (a->range_index < b->range_index)
    {
        return -1;
    }
    if (a->range_index > b->range_index)
    {
        return 1;
    }
    return 0;
}

static int
psql_bm25s_bm25v_source_scan_range_cmp(
    const void *left,
    const void *right
)
{
    const psql_bm25s_bm25v_source_scan_range *a = left;
    const psql_bm25s_bm25v_source_scan_range *b = right;

    if (a->has_lower != b->has_lower)
    {
        return a->has_lower ? -1 : 1;
    }
    if (a->query_label_match != b->query_label_match)
    {
        return a->query_label_match ? -1 : 1;
    }
    if (a->has_lower && b->has_lower)
    {
        if (a->lower < b->lower)
        {
            return -1;
        }
        if (a->lower > b->lower)
        {
            return 1;
        }
    }
    if (a->serial < b->serial)
    {
        return -1;
    }
    if (a->serial > b->serial)
    {
        return 1;
    }
    if (a->row_start < b->row_start)
    {
        return -1;
    }
    if (a->row_start > b->row_start)
    {
        return 1;
    }
    return 0;
}

static void
psql_bm25s_bm25v_source_scan_range_append(
    psql_bm25s_bm25v_source_scan_range **ranges,
    uint64_t *count,
    uint64_t *capacity,
    psql_bm25s_bm25v_source_scan_range range
)
{
    if (range.row_count == 0)
    {
        return;
    }
    if (*count == *capacity)
    {
        uint64_t new_capacity = *capacity == 0 ? 64 : *capacity * 2;
        uint64_t bytes;

        if (new_capacity < *capacity ||
            !psql_bm25s_bm25v_mul_u64(
                new_capacity,
                sizeof(**ranges),
                &bytes))
        {
            ereport(ERROR, (errmsg("BM25v source scan ranges overflow")));
        }
        if (*ranges == NULL)
        {
            *ranges = palloc(psql_bm25s_bm25v_alloc_size(
                bytes,
                "BM25v source scan ranges"
            ));
        }
        else
        {
            *ranges = repalloc(
                *ranges,
                psql_bm25s_bm25v_alloc_size(
                    bytes,
                    "BM25v source scan ranges"
                )
            );
        }
        *capacity = new_capacity;
    }
    (*ranges)[*count] = range;
    (*count)++;
}

static uint64_t
psql_bm25s_bm25v_vector_pq_shortlist_budget(
    uint64_t max_items,
    uint64_t base_records
)
{
    uint64_t budget;

    if (!psql_bm25s_bm25v_mul_u64(
            max_items,
            PSQL_BM25S_BM25V_SOURCE_UNION_VECTOR_SHORTLIST_MULTIPLIER,
            &budget))
    {
        budget = PSQL_BM25S_BM25V_SOURCE_UNION_VECTOR_SHORTLIST_MAX_ROWS;
    }
    budget = Max(
        budget,
        PSQL_BM25S_BM25V_SOURCE_UNION_VECTOR_SHORTLIST_MIN_ROWS
    );
    budget = Min(
        budget,
        PSQL_BM25S_BM25V_SOURCE_UNION_VECTOR_SHORTLIST_MAX_ROWS
    );
    return Min(budget, base_records);
}

static psql_bm25s_bm25v_source_scan_range *
psql_bm25s_bm25v_build_vector_pq_scan_ranges(
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    const psql_bm25s_bm25v_segment_view *segment,
    const float *query,
    char **query_labels,
    int query_label_count,
    uint64_t target_rows,
    uint64_t *range_count_out,
    uint64_t *selected_rows_out,
    uint64_t *label_matched_range_count_out
)
{
    psql_bm25s_bm25v_source_scan_range *scan_ranges = NULL;
    psql_bm25s_bm25v_shard_ranges shard_ranges;
    uint64_t scan_range_count = 0;
    uint64_t scan_range_capacity = 0;
    uint64_t selected_rows = 0;
    uint64_t selected_count = 0;
    uint64_t serial = 0;
    uint64_t dim_bytes;
    float *mins;
    float *steps;

    *range_count_out = 0;
    *selected_rows_out = 0;
    *label_matched_range_count_out = 0;
    if (target_rows >= segment->base_records ||
        !psql_bm25s_bm25v_has_shard_forest_metadata(segment))
    {
        return NULL;
    }
    if (!psql_bm25s_bm25v_mul_u64(
            segment->dimensions,
            sizeof(float),
            &dim_bytes))
    {
        ereport(ERROR, (errmsg("BM25v dimension byte count overflows")));
    }
    mins = psql_bm25s_bm25v_read_index_range_alloc(
        indexRelation,
        directory,
        segment->mins_offset,
        dim_bytes,
        "BM25v source-union mins"
    );
    steps = psql_bm25s_bm25v_read_index_range_alloc(
        indexRelation,
        directory,
        segment->steps_offset,
        dim_bytes,
        "BM25v source-union steps"
    );
    if (!psql_bm25s_bm25v_read_index_shard_ranges(
            indexRelation,
            directory,
            segment,
            query,
            segment->dimensions,
            query_labels,
            query_label_count,
            &shard_ranges))
    {
        pfree(steps);
        pfree(mins);
        return NULL;
    }
    for (uint64_t shard_index = 0; shard_index < shard_ranges.count;
         shard_index++)
    {
        const psql_bm25s_bm25v_shard_range *shard =
            &shard_ranges.ranges[shard_index];
        psql_bm25s_bm25v_leaf_ranges leaf_ranges;
        bool has_leaf_ranges = false;

        if (shard->hivf_bytes > 0)
        {
            has_leaf_ranges =
                psql_bm25s_bm25v_read_index_hivf_leaf_ranges(
                    indexRelation,
                    directory,
                    segment,
                    segment->shard_forest_metadata_offset,
                    segment->shard_forest_metadata_bytes,
                    shard,
                    mins,
                    steps,
                    query,
                    segment->dimensions,
                    &leaf_ranges
                );
        }
        if (has_leaf_ranges)
        {
            if (leaf_ranges.count > 1)
            {
                qsort(
                    leaf_ranges.ranges,
                    leaf_ranges.count,
                    sizeof(*leaf_ranges.ranges),
                    psql_bm25s_bm25v_leaf_candidate_lower_cmp
                );
            }
            for (size_t leaf_index = 0; leaf_index < leaf_ranges.count;
                leaf_index++)
            {
                psql_bm25s_bm25v_leaf_range *leaf =
                    &leaf_ranges.ranges[leaf_index];

                psql_bm25s_bm25v_source_scan_range_append(
                    &scan_ranges,
                    &scan_range_count,
                    &scan_range_capacity,
                    (psql_bm25s_bm25v_source_scan_range) {
                        .row_start = leaf->row_start,
                        .row_count = leaf->row_count,
                        .has_lower = true,
                        .lower = leaf->has_candidate_lower ?
                            leaf->candidate_lower : leaf->lower,
                        .query_label_match = shard->query_label_match,
                        .serial = serial++,
                    }
                );
            }
            pfree(leaf_ranges.ranges);
            continue;
        }
        psql_bm25s_bm25v_source_scan_range_append(
            &scan_ranges,
            &scan_range_count,
            &scan_range_capacity,
            (psql_bm25s_bm25v_source_scan_range) {
                .row_start = shard->row_start,
                .row_count = shard->row_count,
                .has_lower = shard->has_selector_lower,
                .lower = shard->selector_lower,
                .query_label_match = shard->query_label_match,
                .serial = serial++,
            }
        );
    }
    pfree(shard_ranges.ranges);
    pfree(steps);
    pfree(mins);

    if (scan_range_count == 0)
    {
        return NULL;
    }
    qsort(
        scan_ranges,
        (size_t) scan_range_count,
        sizeof(*scan_ranges),
        psql_bm25s_bm25v_source_scan_range_cmp
    );
    for (uint64_t range_index = 0; range_index < scan_range_count;
        range_index++)
    {
        uint64_t remaining;

        if (selected_rows >= target_rows)
        {
            break;
        }
        remaining = target_rows - selected_rows;
        if (scan_ranges[range_index].row_count > remaining)
        {
            scan_ranges[range_index].row_count = remaining;
        }
        selected_rows += scan_ranges[range_index].row_count;
        if (scan_ranges[range_index].query_label_match)
        {
            (*label_matched_range_count_out)++;
        }
        selected_count++;
    }
    if (selected_count == 0 || selected_rows == 0)
    {
        pfree(scan_ranges);
        return NULL;
    }
    *range_count_out = selected_count;
    *selected_rows_out = selected_rows;
    return scan_ranges;
}

static psql_bm25s_bm25v_segment_view
psql_bm25s_bm25v_read_index_visible_segment_header(
    Relation indexRelation,
    psql_bm25s_bm25v_index_directory_page *directory_out
)
{
    psql_bm25s_bm25v_index_meta_page meta;
    psql_bm25s_bm25v_index_directory_page directory;
    psql_bm25s_bm25v_segment_view segment;
    uint8_t header[PSQL_BM25S_BM25V_SEGMENT_HEADER_BYTES];

    psql_bm25s_bm25v_read_meta(indexRelation, &meta);
    if (!psql_bm25s_bm25v_visible_directory(
            indexRelation,
            &meta,
            &directory,
            NULL))
    {
        ereport(ERROR, (errmsg("BM25v index has no visible generation")));
    }
    if (directory.segment_total_bytes > (uint64_t) SIZE_MAX)
    {
        ereport(ERROR, (errmsg("invalid BM25v segment size in index")));
    }
    psql_bm25s_bm25v_read_index_range(
        indexRelation,
        &directory,
        0,
        PSQL_BM25S_BM25V_SEGMENT_HEADER_BYTES,
        header
    );
    segment = psql_bm25s_bm25v_parse_segment_header(
        header,
        (size_t) directory.segment_total_bytes
    );
    psql_bm25s_bm25v_validate_directory_segment(&directory, &segment);
    if (directory_out != NULL)
    {
        *directory_out = directory;
    }
    return segment;
}

static BlockNumber
psql_bm25s_bm25v_write_payload_pages(
    Relation indexRelation,
    const psql_bm25s_bm25v_segment_view *segment,
    uint32 *payload_page_count_out
)
{
    Size payload_capacity = psql_bm25s_bm25v_payload_capacity();
    uint64_t total_bytes = segment->total_bytes;
    uint64_t cursor = 0;
    uint32 page_index = 0;
    BlockNumber first_payload_block = InvalidBlockNumber;

    while (cursor < total_bytes)
    {
        char page_contents[BLCKSZ - SizeOfPageHeaderData];
        psql_bm25s_bm25v_index_payload_page payload_header;
        Size used = (Size) Min(
            (uint64_t) payload_capacity,
            total_bytes - cursor
        );
        BlockNumber block;

        memset(page_contents, 0, sizeof(page_contents));
        memset(&payload_header, 0, sizeof(payload_header));
        payload_header.magic = PSQL_BM25S_BM25V_INDEX_MAGIC;
        payload_header.version = PSQL_BM25S_BM25V_INDEX_VERSION;
        payload_header.page_kind = PSQL_BM25S_BM25V_INDEX_PAGE_PAYLOAD;
        payload_header.generation_id = segment->generation_id;
        payload_header.page_index = page_index;
        payload_header.used_bytes = (uint32) used;
        payload_header.segment_total_bytes = segment->total_bytes;
        memcpy(page_contents, &payload_header, sizeof(payload_header));
        memcpy(
            page_contents + MAXALIGN(sizeof(payload_header)),
            segment->data + cursor,
            used
        );
        block = psql_bm25s_bm25v_write_new_page(
            indexRelation,
            page_contents,
            MAXALIGN(sizeof(payload_header)) + used
        );
        if (page_index == 0)
        {
            first_payload_block = block;
        }
        cursor += used;
        page_index++;
    }

    *payload_page_count_out = page_index;
    return first_payload_block;
}

static BlockNumber
psql_bm25s_bm25v_write_directory(
    Relation indexRelation,
    const psql_bm25s_bm25v_segment_view *segment,
    TransactionId publish_xid,
    BlockNumber first_payload_block,
    uint32 payload_page_count,
    BlockNumber previous_directory_block,
    const psql_bm25s_bm25v_index_directory_page *previous
)
{
    char page_contents[BLCKSZ - SizeOfPageHeaderData];
    psql_bm25s_bm25v_index_directory_page directory;

    memset(page_contents, 0, sizeof(page_contents));
    memset(&directory, 0, sizeof(directory));
    directory.magic = PSQL_BM25S_BM25V_INDEX_MAGIC;
    directory.version = PSQL_BM25S_BM25V_INDEX_VERSION;
    directory.page_kind = PSQL_BM25S_BM25V_INDEX_PAGE_DIRECTORY;
    directory.publish_xid = publish_xid;
    directory.generation_id = segment->generation_id;
    directory.base_records = segment->base_records;
    directory.dimensions = segment->dimensions;
    directory.levels = segment->levels;
    directory.code_bytes_per_record = segment->code_bytes_per_record;
    directory.full_vector_bytes_per_record =
        segment->full_vector_bytes_per_record;
    directory.segment_total_bytes = segment->total_bytes;
    directory.first_payload_block = first_payload_block;
    directory.payload_page_count = payload_page_count;
    directory.previous_directory_block = previous_directory_block;
    if (previous != NULL)
    {
        directory.previous_generation_id = previous->generation_id;
    }
    memcpy(page_contents, &directory, sizeof(directory));
    return psql_bm25s_bm25v_write_new_page(
        indexRelation,
        page_contents,
        sizeof(directory)
    );
}

static void
psql_bm25s_bm25v_require_index_relation(Relation indexRelation)
{
    Oid am_oid = get_am_oid("bm25v", false);

    if (indexRelation->rd_rel->relkind != RELKIND_INDEX ||
        indexRelation->rd_rel->relam != am_oid)
    {
        ereport(ERROR, (errmsg("relation is not a bm25v index")));
    }
}

static void
psql_bm25s_bm25v_require_index_owner(Relation indexRelation)
{
    if (!object_ownercheck(
            RelationRelationId,
            RelationGetRelid(indexRelation),
            GetUserId()
        ))
    {
        aclcheck_error(
            ACLCHECK_NOT_OWNER,
            OBJECT_INDEX,
            RelationGetRelationName(indexRelation)
        );
    }
}

static BlockNumber
psql_bm25s_bm25v_publish_segment(
    Relation indexRelation,
    bytea *segment_bytes
)
{
    psql_bm25s_bm25v_segment_view segment;
    psql_bm25s_bm25v_index_meta_page meta;
    psql_bm25s_bm25v_index_directory_page previous;
    BlockNumber previous_directory_block = InvalidBlockNumber;
    BlockNumber first_payload_block;
    BlockNumber directory_block;
    uint32 payload_page_count = 0;
    bool has_previous;

    psql_bm25s_bm25v_require_index_relation(indexRelation);
    psql_bm25s_bm25v_require_index_owner(indexRelation);
    segment = psql_bm25s_bm25v_read_segment_bytes(segment_bytes);

    if (RelationGetNumberOfBlocks(indexRelation) == 0)
    {
        psql_bm25s_bm25v_init_empty_index(indexRelation);
    }
    psql_bm25s_bm25v_read_meta(indexRelation, &meta);
    has_previous = psql_bm25s_bm25v_visible_directory(
        indexRelation,
        &meta,
        &previous,
        &previous_directory_block
    );

    first_payload_block = psql_bm25s_bm25v_write_payload_pages(
        indexRelation,
        &segment,
        &payload_page_count
    );
    directory_block = psql_bm25s_bm25v_write_directory(
        indexRelation,
        &segment,
        GetCurrentTransactionId(),
        first_payload_block,
        payload_page_count,
        previous_directory_block,
        has_previous ? &previous : NULL
    );

    meta.active_generation_id = segment.generation_id;
    meta.active_directory_block = directory_block;
    meta.previous_directory_block = previous_directory_block;
    meta.previous_generation_id = has_previous ? previous.generation_id : 0;
    meta.newest_generation_id = segment.generation_id;
    meta.dimensions = segment.dimensions;
    meta.levels = segment.levels;
    meta.segment_version = segment.version;
    psql_bm25s_bm25v_write_meta(indexRelation, &meta);

    pfree(segment.data);
    return directory_block;
}

static int64
psql_bm25s_bm25v_compact_index(Relation indexRelation)
{
    psql_bm25s_bm25v_index_meta_page old_meta;
    psql_bm25s_bm25v_index_meta_page new_meta;
    psql_bm25s_bm25v_index_directory_page visible_directory;
    BlockNumber visible_directory_block = InvalidBlockNumber;
    BlockNumber first_payload_block;
    BlockNumber directory_block;
    BlockNumber before_pages;
    BlockNumber after_pages;
    uint32 payload_page_count = 0;
    uint8_t *data;
    size_t size;
    psql_bm25s_bm25v_segment_view segment;

    psql_bm25s_bm25v_require_index_relation(indexRelation);
    psql_bm25s_bm25v_require_index_owner(indexRelation);

    before_pages = RelationGetNumberOfBlocks(indexRelation);
    if (before_pages == 0)
    {
        psql_bm25s_bm25v_init_empty_index(indexRelation);
        return 0;
    }

    psql_bm25s_bm25v_read_meta(indexRelation, &old_meta);
    if (!psql_bm25s_bm25v_visible_directory(
            indexRelation,
            &old_meta,
            &visible_directory,
            &visible_directory_block))
    {
        RelationSetNewRelfilenumber(
            indexRelation,
            indexRelation->rd_rel->relpersistence
        );
        psql_bm25s_bm25v_init_empty_index(indexRelation);
        after_pages = RelationGetNumberOfBlocks(indexRelation);
        return before_pages > after_pages ? before_pages - after_pages : 0;
    }

    (void) visible_directory_block;
    data = psql_bm25s_bm25v_read_index_segment(
        indexRelation,
        &visible_directory,
        &size
    );
    segment = psql_bm25s_bm25v_parse_segment(data, size);
    psql_bm25s_bm25v_validate_directory_segment(
        &visible_directory,
        &segment
    );

    if (BlockNumberIsValid(old_meta.previous_directory_block))
    {
        TransactionId oldest_nonremovable;

        oldest_nonremovable = GetOldestNonRemovableTransactionId(
            indexRelation
        );
        if (TransactionIdIsValid(visible_directory.publish_xid) &&
            TransactionIdIsValid(oldest_nonremovable) &&
            !TransactionIdPrecedes(
                visible_directory.publish_xid,
                oldest_nonremovable
            ))
        {
            pfree(segment.data);
            return 0;
        }
    }

    RelationSetNewRelfilenumber(
        indexRelation,
        indexRelation->rd_rel->relpersistence
    );
    psql_bm25s_bm25v_init_empty_index(indexRelation);
    first_payload_block = psql_bm25s_bm25v_write_payload_pages(
        indexRelation,
        &segment,
        &payload_page_count
    );
    directory_block = psql_bm25s_bm25v_write_directory(
        indexRelation,
        &segment,
        GetCurrentTransactionId(),
        first_payload_block,
        payload_page_count,
        InvalidBlockNumber,
        NULL
    );

    psql_bm25s_bm25v_init_meta_page(&new_meta);
    new_meta.active_generation_id = segment.generation_id;
    new_meta.active_directory_block = directory_block;
    new_meta.newest_generation_id = segment.generation_id;
    new_meta.cleanup_safe_generation_id = segment.generation_id;
    new_meta.dimensions = segment.dimensions;
    new_meta.levels = segment.levels;
    new_meta.segment_version = segment.version;
    psql_bm25s_bm25v_write_meta(indexRelation, &new_meta);

    after_pages = RelationGetNumberOfBlocks(indexRelation);
    pfree(segment.data);
    return before_pages > after_pages ? before_pages - after_pages : 0;
}

static float *
psql_bm25s_bm25v_read_query_vector(
    ArrayType *array,
    uint32_t expected_dimensions
)
{
    Datum *datums;
    bool *nulls;
    int nelems;
    int i;
    float *query;

    if (ARR_NDIM(array) != 1)
    {
        ereport(ERROR, (errmsg("query_vector must be a one-dimensional real[]")));
    }
    if (expected_dimensions > (uint32_t) PG_INT32_MAX)
    {
        ereport(ERROR, (errmsg("BM25v segment dimensions exceed int4 range")));
    }

    deconstruct_array(
        array,
        FLOAT4OID,
        4,
        true,
        TYPALIGN_INT,
        &datums,
        &nulls,
        &nelems
    );

    if (nelems != (int) expected_dimensions)
    {
        ereport(
            ERROR,
            (
                errmsg(
                    "query_vector length must match BM25v segment dimensions"
                )
            )
        );
    }

    query = palloc(sizeof(*query) * (size_t) nelems);
    for (i = 0; i < nelems; i++)
    {
        if (nulls[i])
        {
            ereport(ERROR, (errmsg("query_vector cannot contain NULLs")));
        }
        query[i] = DatumGetFloat4(datums[i]);
    }

    pfree(datums);
    pfree(nulls);
    return query;
}

static float *
psql_bm25s_bm25v_read_real_array_exact(
    ArrayType *array,
    uint64_t expected_count,
    const char *field_name
)
{
    Datum *datums;
    bool *nulls;
    int nelems;
    float *values;

    if (ARR_NDIM(array) == 0 && expected_count == 0)
    {
        return palloc0(0);
    }
    if (ARR_NDIM(array) != 1)
    {
        ereport(ERROR, (errmsg("%s must be a one-dimensional real[]",
            field_name)));
    }
    if (expected_count > (uint64_t) PG_INT32_MAX)
    {
        ereport(ERROR, (errmsg("%s exceeds int4 array length", field_name)));
    }

    deconstruct_array(
        array,
        FLOAT4OID,
        4,
        true,
        TYPALIGN_INT,
        &datums,
        &nulls,
        &nelems
    );
    if (nelems != (int) expected_count)
    {
        ereport(ERROR, (errmsg("%s length does not match BM25v generation",
            field_name)));
    }

    values = palloc(sizeof(*values) * (size_t) nelems);
    for (int i = 0; i < nelems; i++)
    {
        if (nulls[i])
        {
            ereport(ERROR, (errmsg("%s cannot contain NULLs", field_name)));
        }
        values[i] = DatumGetFloat4(datums[i]);
    }

    pfree(datums);
    pfree(nulls);
    return values;
}

static char **
psql_bm25s_bm25v_read_text_array(
    ArrayType *array,
    const char *field_name,
    int *count_out
)
{
    Datum *datums;
    bool *nulls;
    int nelems;
    char **labels;

    if (ARR_NDIM(array) == 0)
    {
        *count_out = 0;
        return NULL;
    }
    if (ARR_NDIM(array) != 1)
    {
        ereport(ERROR, (errmsg("%s must be a text[] array", field_name)));
    }

    deconstruct_array(
        array,
        TEXTOID,
        -1,
        false,
        TYPALIGN_INT,
        &datums,
        &nulls,
        &nelems
    );

    labels = nelems > 0 ? palloc0(sizeof(*labels) * (size_t) nelems) : NULL;
    for (int i = 0; i < nelems; i++)
    {
        if (nulls[i])
        {
            ereport(ERROR, (errmsg("%s cannot contain NULLs", field_name)));
        }
        labels[i] = TextDatumGetCString(datums[i]);
    }

    pfree(datums);
    pfree(nulls);
    *count_out = nelems;
    return labels;
}

static char **
psql_bm25s_bm25v_read_query_labels(ArrayType *array, int *label_count_out)
{
    return psql_bm25s_bm25v_read_text_array(
        array,
        "query_labels",
        label_count_out
    );
}

static void
psql_bm25s_bm25v_free_cstrings(char **values, int count)
{
    for (int i = 0; i < count; i++)
    {
        pfree(values[i]);
    }
    if (values != NULL)
    {
        pfree(values);
    }
}

static char **
psql_bm25s_bm25v_build_field_term_query_labels(
    char **query_terms,
    int query_term_count,
    char **field_names,
    float *field_weights,
    int field_count,
    float bm25_weight,
    int *label_count_out
)
{
    uint64_t label_limit;
    int label_count = 0;
    char **labels;
    bool has_active_field = false;

    *label_count_out = 0;
    if (query_term_count < 0)
    {
        ereport(ERROR, (errmsg("query_terms length is invalid")));
    }
    if (field_count < 0)
    {
        ereport(ERROR, (errmsg("field_names length is invalid")));
    }
    if (!isfinite(bm25_weight))
    {
        ereport(ERROR, (errmsg("bm25_weight must be finite")));
    }
    if (bm25_weight < 0.0f)
    {
        ereport(ERROR, (errmsg("bm25_weight must be non-negative")));
    }
    for (int field_index = 0; field_index < field_count; field_index++)
    {
        if (field_names[field_index][0] == '\0')
        {
            ereport(ERROR, (errmsg("field_names cannot contain empty names")));
        }
        if (strchr(field_names[field_index], ':') != NULL)
        {
            ereport(ERROR, (errmsg("field_names cannot contain ':'")));
        }
        if (!isfinite(field_weights[field_index]))
        {
            ereport(ERROR, (errmsg("field_weights must be finite")));
        }
        if (field_weights[field_index] < 0.0f)
        {
            ereport(ERROR, (errmsg("field_weights must be non-negative")));
        }
        if (field_weights[field_index] > 0.0f)
        {
            has_active_field = true;
        }
    }
    if (bm25_weight == 0.0f || query_term_count == 0 ||
        field_count == 0 || !has_active_field)
    {
        return NULL;
    }
    if (!psql_bm25s_bm25v_mul_u64(
            (uint64_t) query_term_count,
            (uint64_t) field_count,
            &label_limit) ||
        label_limit > (uint64_t) INT_MAX)
    {
        ereport(ERROR, (errmsg("BM25v query label count overflows")));
    }
    labels = palloc0(sizeof(*labels) * (size_t) label_limit);
    for (int term_index = 0; term_index < query_term_count; term_index++)
    {
        for (int field_index = 0; field_index < field_count; field_index++)
        {
            if (field_weights[field_index] == 0.0f)
            {
                continue;
            }
            labels[label_count++] = psprintf(
                "%s:%s",
                field_names[field_index],
                query_terms[term_index]
            );
        }
    }
    *label_count_out = label_count;
    return labels;
}

static bool
psql_bm25s_bm25v_label_matches(
    const char *label,
    size_t label_len,
    char **query_labels,
    int query_label_count
)
{
    if (query_labels == NULL || query_label_count <= 0)
    {
        return false;
    }

    for (int i = 0; i < query_label_count; i++)
    {
        if (strlen(query_labels[i]) == label_len &&
            memcmp(query_labels[i], label, label_len) == 0)
        {
            return true;
        }
    }
    return false;
}

#if PSQL_BM25S_BM25V_HAS_NEON
static float
psql_bm25s_bm25v_horizontal_sum_f32x4(float32x4_t values)
{
    float32x2_t pair = vadd_f32(
        vget_low_f32(values),
        vget_high_f32(values)
    );

    pair = vpadd_f32(pair, pair);
    return vget_lane_f32(pair, 0);
}

static float
psql_bm25s_bm25v_l2_code_neon(
    const uint8_t *code,
    const float *mins,
    const float *steps,
    const float *query,
    size_t dimensions
)
{
    size_t i = 0;
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float sum;

    for (; i + 8 <= dimensions; i += 8)
    {
        uint8x8_t packed = vld1_u8(code + i);
        uint16x8_t widened16 = vmovl_u8(packed);
        uint32x4_t low32 = vmovl_u16(vget_low_u16(widened16));
        uint32x4_t high32 = vmovl_u16(vget_high_u16(widened16));
        float32x4_t low_codes = vcvtq_f32_u32(low32);
        float32x4_t high_codes = vcvtq_f32_u32(high32);
        float32x4_t low_rebuilt = vmlaq_f32(
            vld1q_f32(mins + i),
            low_codes,
            vld1q_f32(steps + i)
        );
        float32x4_t high_rebuilt = vmlaq_f32(
            vld1q_f32(mins + i + 4),
            high_codes,
            vld1q_f32(steps + i + 4)
        );
        float32x4_t low_diff = vsubq_f32(
            low_rebuilt,
            vld1q_f32(query + i)
        );
        float32x4_t high_diff = vsubq_f32(
            high_rebuilt,
            vld1q_f32(query + i + 4)
        );

        acc0 = vmlaq_f32(acc0, low_diff, low_diff);
        acc1 = vmlaq_f32(acc1, high_diff, high_diff);
    }

    sum = psql_bm25s_bm25v_horizontal_sum_f32x4(vaddq_f32(acc0, acc1));
    for (; i < dimensions; i++)
    {
        float rebuilt = mins[i] + ((float) code[i] * steps[i]);
        float diff = rebuilt - query[i];

        sum += diff * diff;
    }

    return sqrtf(sum);
}
#endif

static float
psql_bm25s_bm25v_l2_code(
    const uint8_t *code,
    const float *mins,
    const float *steps,
    const float *query,
    size_t dimensions
)
{
#if PSQL_BM25S_BM25V_HAS_NEON
    return psql_bm25s_bm25v_l2_code_neon(
        code,
        mins,
        steps,
        query,
        dimensions
    );
#else
    size_t i;
    float sum = 0.0f;

    for (i = 0; i < dimensions; i++)
    {
        float rebuilt = mins[i] + ((float) code[i] * steps[i]);
        float diff = rebuilt - query[i];

        sum += diff * diff;
    }

    return sqrtf(sum);
#endif
}

static float
psql_bm25s_bm25v_l2_rq_affine_code(
    const uint8_t *code,
    float row_min,
    float row_scale,
    const float *query,
    size_t dimensions
)
{
    size_t i;
    float sum = 0.0f;

    for (i = 0; i < dimensions; i++)
    {
        float rebuilt = row_min + ((float) code[i] * row_scale);
        float diff = rebuilt - query[i];

        sum += diff * diff;
    }

    return sqrtf(sum);
}

static uint32_t
psql_bm25s_bm25v_affine_quant_code_bytes_per_record(
    uint32_t dimensions,
    uint32_t code_bits
)
{
    uint64_t bits;
    uint64_t bytes;

    if (dimensions == 0 || (code_bits != 4 && code_bits != 8))
    {
        ereport(ERROR, (errmsg("invalid BM25v affine quant code shape")));
    }
    if (!psql_bm25s_bm25v_mul_u64(dimensions, code_bits, &bits) ||
        !psql_bm25s_bm25v_add_u64(bits, UINT64_C(7), &bits))
    {
        ereport(ERROR, (errmsg("BM25v affine quant code shape overflows")));
    }
    bytes = bits / UINT64_C(8);
    if (bytes > PG_UINT32_MAX)
    {
        ereport(ERROR, (errmsg("BM25v affine quant code stride overflows")));
    }
    return (uint32_t) bytes;
}

static inline uint8_t
psql_bm25s_bm25v_affine_quant_code_at(
    const uint8_t *code,
    uint32_t code_bits,
    size_t dimension
)
{
    if (code_bits == 8)
    {
        return code[dimension];
    }
    if ((dimension & 1) == 0)
    {
        return code[dimension / 2] & UINT8_C(0x0F);
    }
    return (code[dimension / 2] >> 4) & UINT8_C(0x0F);
}

static float
psql_bm25s_bm25v_l2_affine_quant_code(
    const uint8_t *code,
    uint32_t code_bits,
    float row_min,
    float row_scale,
    const float *query,
    size_t dimensions
)
{
    size_t i;
    float sum = 0.0f;

    for (i = 0; i < dimensions; i++)
    {
        uint8_t code_value = psql_bm25s_bm25v_affine_quant_code_at(
            code,
            code_bits,
            i
        );
        float rebuilt = row_min + ((float) code_value * row_scale);
        float diff = rebuilt - query[i];

        sum += diff * diff;
    }

    return sqrtf(sum);
}

static void
psql_bm25s_bm25v_block_error_bounds(
    const uint8_t *metadata,
    size_t dimensions,
    float *min_error_out,
    float *max_error_out
)
{
    const uint8_t *errors = metadata + (dimensions * 2);

    memcpy(min_error_out, errors, sizeof(float));
    memcpy(max_error_out, errors + sizeof(float), sizeof(float));
}

static float
psql_bm25s_bm25v_l2_code_aabb_min(
    const uint8_t *block_min_codes,
    const uint8_t *block_max_codes,
    const float *mins,
    const float *steps,
    const float *query,
    size_t dimensions
)
{
    size_t i;
    float sum = 0.0f;

    for (i = 0; i < dimensions; i++)
    {
        float lo = mins[i] + ((float) block_min_codes[i] * steps[i]);
        float hi = mins[i] + ((float) block_max_codes[i] * steps[i]);
        float diff = 0.0f;

        if (query[i] < lo)
        {
            diff = lo - query[i];
        }
        else if (query[i] > hi)
        {
            diff = query[i] - hi;
        }
        sum += diff * diff;
    }

    return sqrtf(sum);
}

static float
psql_bm25s_bm25v_block_min_true_lower(
    const uint8_t *metadata,
    const float *mins,
    const float *steps,
    const float *query,
    size_t dimensions
)
{
    const uint8_t *block_min_codes = metadata;
    const uint8_t *block_max_codes = metadata + dimensions;
    float min_error;
    float max_error;
    float min_approx;
    float lower;

    psql_bm25s_bm25v_block_error_bounds(
        metadata,
        dimensions,
        &min_error,
        &max_error
    );
    (void) min_error;
    min_approx = psql_bm25s_bm25v_l2_code_aabb_min(
        block_min_codes,
        block_max_codes,
        mins,
        steps,
        query,
        dimensions
    );
    lower = min_approx - max_error;
    return lower > 0.0f ? lower : 0.0f;
}

static float
psql_bm25s_bm25v_block_min_upper_lower(
    const uint8_t *metadata,
    const float *mins,
    const float *steps,
    const float *query,
    size_t dimensions
)
{
    const uint8_t *block_min_codes = metadata;
    const uint8_t *block_max_codes = metadata + dimensions;
    float min_error;
    float max_error;

    psql_bm25s_bm25v_block_error_bounds(
        metadata,
        dimensions,
        &min_error,
        &max_error
    );
    (void) max_error;
    return psql_bm25s_bm25v_l2_code_aabb_min(
        block_min_codes,
        block_max_codes,
        mins,
        steps,
        query,
        dimensions
    ) + min_error;
}

static uint64_t psql_bm25s_bm25v_record_offset(
    uint64_t base_offset,
    uint64_t record_index,
    uint64_t record_width,
    const char *field_name
);

static float
psql_bm25s_bm25v_index_range_max_error(
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    const psql_bm25s_bm25v_segment_view *segment,
    size_t range_start,
    size_t range_end,
    size_t chunk_records,
    float *errors
)
{
    float max_error = 0.0f;

    if (range_end < range_start || range_end > segment->base_records)
    {
        ereport(ERROR, (errmsg("BM25v range error bounds are invalid")));
    }

    for (size_t base = range_start; base < range_end;)
    {
        size_t count = Min(chunk_records, range_end - base);
        uint64_t errors_offset = psql_bm25s_bm25v_record_offset(
            segment->errors_offset,
            base,
            sizeof(float),
            "errors"
        );

        psql_bm25s_bm25v_read_index_range(
            indexRelation,
            directory,
            errors_offset,
            (uint64_t) count * sizeof(float),
            errors
        );
        for (size_t index = 0; index < count; index++)
        {
            if (!isfinite(errors[index]) || errors[index] < 0.0f)
            {
                ereport(ERROR, (errmsg("BM25v vector error is invalid")));
            }
            if (errors[index] > max_error)
            {
                max_error = errors[index];
            }
        }
        base += count;
    }

    return max_error;
}

static float
psql_bm25s_bm25v_candidate_effective_lower(
    float geometric_lower,
    float max_error
)
{
    float lower = geometric_lower - (2.0f * max_error);

    return lower > 0.0f ? lower : 0.0f;
}

static void
psql_bm25s_bm25v_topk_upper_push(
    float *values,
    size_t *count,
    size_t k,
    float value
)
{
    size_t i;
    size_t worst = 0;

    if (*count < k)
    {
        values[*count] = value;
        *count += 1;
        return;
    }

    for (i = 1; i < k; i++)
    {
        if (values[i] > values[worst])
        {
            worst = i;
        }
    }
    if (value < values[worst])
    {
        values[worst] = value;
    }
}

static float
psql_bm25s_bm25v_topk_upper_gate(const float *values, size_t count)
{
    size_t i;
    float worst = values[0];

    for (i = 1; i < count; i++)
    {
        if (values[i] > worst)
        {
            worst = values[i];
        }
    }
    return worst;
}

static void
psql_bm25s_bm25v_candidate_append(
    psql_bm25s_bm25v_query_result *result,
    size_t *capacity,
    uint64_t doc_id,
    float lower_bound
)
{
    if (result->len == *capacity)
    {
        size_t new_capacity = *capacity == 0 ? 64 : *capacity * 2;

        if (new_capacity < *capacity ||
            new_capacity > MaxAllocSize / sizeof(*result->candidates))
        {
            ereport(ERROR, (errmsg("too many BM25v candidates")));
        }
        if (result->candidates == NULL)
        {
            result->candidates = palloc(
                sizeof(*result->candidates) * new_capacity
            );
        }
        else
        {
            result->candidates = repalloc(
                result->candidates,
                sizeof(*result->candidates) * new_capacity
            );
        }
        *capacity = new_capacity;
    }

    result->candidates[result->len].doc_id = doc_id;
    result->candidates[result->len].lower_bound = lower_bound;
    result->len += 1;
}

static int
psql_bm25s_bm25v_candidate_cmp(const void *left_arg, const void *right_arg)
{
    const psql_bm25s_bm25v_candidate *left = left_arg;
    const psql_bm25s_bm25v_candidate *right = right_arg;

    if (left->lower_bound < right->lower_bound)
    {
        return -1;
    }
    if (left->lower_bound > right->lower_bound)
    {
        return 1;
    }
    if (left->doc_id < right->doc_id)
    {
        return -1;
    }
    if (left->doc_id > right->doc_id)
    {
        return 1;
    }
    return 0;
}

static psql_bm25s_bm25v_query_result *
psql_bm25s_bm25v_scan_l2(
    psql_bm25s_bm25v_segment_view *segment,
    const float *query,
    int32 k_arg
)
{
    psql_bm25s_bm25v_query_result *result;
    const float *mins = (const float *) (segment->data + segment->mins_offset);
    const float *steps = (const float *) (segment->data + segment->steps_offset);
    const float *errors = (const float *) (segment->data + segment->errors_offset);
    const uint8_t *codes = segment->data + segment->codes_offset;
    size_t records = (size_t) segment->base_records;
    size_t dimensions = (size_t) segment->dimensions;
    size_t stride = (size_t) segment->code_bytes_per_record;
    size_t k;
    size_t topk_count = 0;
    size_t candidate_capacity = 0;
    float *topk;
    size_t i;

    if (k_arg <= 0)
    {
        ereport(ERROR, (errmsg("k must be positive")));
    }

    k = (size_t) k_arg;
    if (k > records)
    {
        k = records;
    }

    result = palloc0(sizeof(*result));
    result->generation_id = segment->generation_id;
    result->scanned_records = segment->base_records;
    result->compressed_bytes_scanned = (
        segment->base_records * segment->code_bytes_per_record * 2ULL
    );

    topk = palloc(sizeof(*topk) * k);
    for (i = 0; i < records; i++)
    {
        const uint8_t *code = codes + (i * stride);
        float approx = psql_bm25s_bm25v_l2_code(
            code,
            mins,
            steps,
            query,
            dimensions
        );
        float upper = approx + errors[i];

        psql_bm25s_bm25v_topk_upper_push(topk, &topk_count, k, upper);
    }
    result->gate = psql_bm25s_bm25v_topk_upper_gate(topk, topk_count);

    for (i = 0; i < records; i++)
    {
        const uint8_t *code = codes + (i * stride);
        const uint8_t *doc_id_ptr = (
            segment->data + segment->doc_ids_offset + (i * sizeof(uint64_t))
        );
        float approx = psql_bm25s_bm25v_l2_code(
            code,
            mins,
            steps,
            query,
            dimensions
        );
        float lower = approx - errors[i];

        if (lower < 0.0f)
        {
            lower = 0.0f;
        }
        if (lower <= result->gate)
        {
            psql_bm25s_bm25v_candidate_append(
                result,
                &candidate_capacity,
                psql_bm25s_bm25v_read_u64_le(doc_id_ptr),
                lower
            );
        }
    }

    result->full_vector_bytes_rerank = (
        (uint64_t) result->len * segment->full_vector_bytes_per_record
    );

    if (result->len > 1)
    {
        qsort(
            result->candidates,
            result->len,
            sizeof(*result->candidates),
            psql_bm25s_bm25v_candidate_cmp
        );
    }
    pfree(topk);
    return result;
}

static uint64_t
psql_bm25s_bm25v_record_offset(
    uint64_t base_offset,
    uint64_t record_index,
    uint64_t record_width,
    const char *field_name
)
{
    uint64_t relative;
    uint64_t offset;

    if (!psql_bm25s_bm25v_mul_u64(record_index, record_width, &relative) ||
        !psql_bm25s_bm25v_add_u64(base_offset, relative, &offset))
    {
        ereport(
            ERROR,
            (
                errmsg("BM25v segment %s record offset overflows", field_name)
            )
        );
    }
    return offset;
}

static size_t
psql_bm25s_bm25v_stream_chunk_records(size_t stride)
{
    size_t record_bytes = stride + sizeof(float) + sizeof(uint64_t);
    size_t records;

    if (record_bytes < stride)
    {
        ereport(ERROR, (errmsg("BM25v stream record width overflows")));
    }
    records = PSQL_BM25S_BM25V_STREAM_CHUNK_BYTES / record_bytes;
    return records == 0 ? 1 : records;
}

static Size
psql_bm25s_bm25v_stream_buffer_size(
    size_t records,
    size_t record_width,
    const char *field_name
)
{
    uint64_t bytes;

    if (!psql_bm25s_bm25v_mul_u64(records, record_width, &bytes))
    {
        ereport(
            ERROR,
            (
                errmsg("BM25v stream %s buffer size overflows", field_name)
            )
        );
    }
    return psql_bm25s_bm25v_alloc_size(bytes, field_name);
}

static void
psql_bm25s_bm25v_scan_l2_index_stream_upper_range(
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    psql_bm25s_bm25v_segment_view *segment,
    psql_bm25s_bm25v_query_result *result,
    float *topk,
    size_t *topk_count,
    size_t k,
    size_t records,
    size_t dimensions,
    size_t stride,
    size_t chunk_records,
    uint8_t *block_metadata,
    uint64_t block_metadata_stride,
    float *mins,
    float *steps,
    float *errors,
    uint8_t *codes,
    const float *query,
    size_t range_start,
    size_t range_end
)
{
    for (size_t base = range_start; base < range_end;)
    {
        size_t block_index = base / chunk_records;
        size_t count = Min(chunk_records, range_end - base);
        const uint8_t *metadata = block_metadata == NULL ? NULL :
            block_metadata + (block_index * block_metadata_stride);
        uint64_t errors_offset;
        uint64_t codes_offset;

        if (block_metadata != NULL)
        {
            size_t block_end = Min(
                records,
                (block_index + 1) * chunk_records
            );

            count = Min(count, block_end - base);
        }
        errors_offset = psql_bm25s_bm25v_record_offset(
            segment->errors_offset,
            base,
            sizeof(float),
            "errors"
        );
        codes_offset = psql_bm25s_bm25v_record_offset(
            segment->codes_offset,
            base,
            stride,
            "codes"
        );

        if (metadata != NULL && *topk_count == k)
        {
            float gate = psql_bm25s_bm25v_topk_upper_gate(topk, *topk_count);
            float block_min_upper = psql_bm25s_bm25v_block_min_upper_lower(
                metadata,
                mins,
                steps,
                query,
                dimensions
            );

            if (block_min_upper > gate)
            {
                base += count;
                continue;
            }
        }

        psql_bm25s_bm25v_read_index_range(
            indexRelation,
            directory,
            errors_offset,
            (uint64_t) count * sizeof(float),
            errors
        );
        psql_bm25s_bm25v_read_index_range(
            indexRelation,
            directory,
            codes_offset,
            (uint64_t) count * stride,
            codes
        );
        result->compressed_bytes_scanned += (uint64_t) count * stride;

        for (size_t i = 0; i < count; i++)
        {
            const uint8_t *code = codes + (i * stride);
            float approx = psql_bm25s_bm25v_l2_code(
                code,
                mins,
                steps,
                query,
                dimensions
            );
            float upper = approx + errors[i];

            psql_bm25s_bm25v_topk_upper_push(
                topk,
                topk_count,
                k,
                upper
            );
        }
        base += count;
    }
}

static bool
psql_bm25s_bm25v_scan_l2_index_stream_lower_range(
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    psql_bm25s_bm25v_segment_view *segment,
    psql_bm25s_bm25v_query_result *result,
    size_t *candidate_capacity,
    size_t records,
    size_t dimensions,
    size_t stride,
    size_t chunk_records,
    uint8_t *block_metadata,
    uint64_t block_metadata_stride,
    bool *block_accounted,
    float *mins,
    float *steps,
    float *errors,
    uint64_t *doc_ids,
    uint8_t *codes,
    const float *query,
    size_t range_start,
    size_t range_end
)
{
    bool range_scanned = false;

    for (size_t base = range_start; base < range_end;)
    {
        size_t block_index = base / chunk_records;
        size_t count = Min(chunk_records, range_end - base);
        const uint8_t *metadata = block_metadata == NULL ? NULL :
            block_metadata + (block_index * block_metadata_stride);
        uint64_t errors_offset;
        uint64_t doc_ids_offset;
        uint64_t codes_offset;
        size_t i;

        if (block_metadata != NULL)
        {
            size_t block_end = Min(
                records,
                (block_index + 1) * chunk_records
            );

            count = Min(count, block_end - base);
        }
        errors_offset = psql_bm25s_bm25v_record_offset(
            segment->errors_offset,
            base,
            sizeof(float),
            "errors"
        );
        doc_ids_offset = psql_bm25s_bm25v_record_offset(
            segment->doc_ids_offset,
            base,
            sizeof(uint64_t),
            "doc_ids"
        );
        codes_offset = psql_bm25s_bm25v_record_offset(
            segment->codes_offset,
            base,
            stride,
            "codes"
        );

        if (metadata != NULL)
        {
            float block_lower = psql_bm25s_bm25v_block_min_true_lower(
                metadata,
                mins,
                steps,
                query,
                dimensions
            );

            if (block_lower > result->gate)
            {
                if (!block_accounted[block_index])
                {
                    block_accounted[block_index] = true;
                    result->blocks_skipped++;
                }
                base += count;
                continue;
            }
        }

        range_scanned = true;
        if (block_accounted != NULL)
        {
            if (!block_accounted[block_index])
            {
                block_accounted[block_index] = true;
                result->blocks_scanned++;
            }
        }
        else
        {
            result->blocks_scanned++;
        }
        psql_bm25s_bm25v_read_index_range(
            indexRelation,
            directory,
            errors_offset,
            (uint64_t) count * sizeof(float),
            errors
        );
        psql_bm25s_bm25v_read_index_range(
            indexRelation,
            directory,
            doc_ids_offset,
            (uint64_t) count * sizeof(uint64_t),
            doc_ids
        );
        psql_bm25s_bm25v_read_index_range(
            indexRelation,
            directory,
            codes_offset,
            (uint64_t) count * stride,
            codes
        );
        result->compressed_bytes_scanned += (uint64_t) count * stride;

        for (i = 0; i < count; i++)
        {
            const uint8_t *code = codes + (i * stride);
            float approx = psql_bm25s_bm25v_l2_code(
                code,
                mins,
                steps,
                query,
                dimensions
            );
            float lower = approx - errors[i];

            if (lower < 0.0f)
            {
                lower = 0.0f;
            }
            if (lower <= result->gate)
            {
                psql_bm25s_bm25v_candidate_append(
                    result,
                    candidate_capacity,
                    psql_bm25s_bm25v_read_u64_le(
                        (const uint8_t *) &doc_ids[i]
                    ),
                    lower
                );
            }
        }
        base += count;
    }
    return range_scanned;
}

static psql_bm25s_bm25v_query_result *
psql_bm25s_bm25v_scan_l2_index_stream(
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    psql_bm25s_bm25v_segment_view *segment,
    const float *query,
    int32 k_arg,
    char **query_labels,
    int query_label_count
)
{
    psql_bm25s_bm25v_query_result *result;
    size_t records = (size_t) segment->base_records;
    size_t dimensions = (size_t) segment->dimensions;
    size_t stride = (size_t) segment->code_bytes_per_record;
    size_t k;
    size_t chunk_records;
    uint8_t *block_metadata = NULL;
    bool *block_accounted = NULL;
    uint64_t block_metadata_stride = 0;
    size_t topk_count = 0;
    size_t candidate_capacity = 0;
    float *mins;
    float *steps;
    float *topk;
    float *errors;
    uint64_t *doc_ids;
    uint8_t *codes;
    uint64_t dim_bytes;
    uint64_t block_accounting_bytes;
    uint64_t range_order_bytes;
    psql_bm25s_bm25v_shard_ranges shard_ranges;
    psql_bm25s_bm25v_shard_scan_order *range_order = NULL;
    bool has_shard_ranges;
    size_t range_count;

    if (k_arg <= 0)
    {
        ereport(ERROR, (errmsg("k must be positive")));
    }
    if (stride > (size_t) MaxAllocSize)
    {
        ereport(ERROR, (errmsg("BM25v stream code width is too large")));
    }

    k = (size_t) k_arg;
    if (k > records)
    {
        k = records;
    }

    if (!psql_bm25s_bm25v_mul_u64(
            segment->dimensions,
            sizeof(float),
            &dim_bytes))
    {
        ereport(ERROR, (errmsg("BM25v dimension byte count overflows")));
    }

    mins = psql_bm25s_bm25v_read_index_range_alloc(
        indexRelation,
        directory,
        segment->mins_offset,
        dim_bytes,
        "mins"
    );
    steps = psql_bm25s_bm25v_read_index_range_alloc(
        indexRelation,
        directory,
        segment->steps_offset,
        dim_bytes,
        "steps"
    );

    chunk_records = psql_bm25s_bm25v_has_block_metadata(segment) ?
        (size_t) segment->block_size :
        psql_bm25s_bm25v_stream_chunk_records(stride);
    if (chunk_records > records)
    {
        chunk_records = records;
    }

    errors = palloc(
        psql_bm25s_bm25v_stream_buffer_size(
            chunk_records,
            sizeof(float),
            "errors"
        )
    );
    doc_ids = palloc(
        psql_bm25s_bm25v_stream_buffer_size(
            chunk_records,
            sizeof(uint64_t),
            "doc ids"
        )
    );
    codes = palloc(
        psql_bm25s_bm25v_stream_buffer_size(
            chunk_records,
            stride,
            "codes"
        )
    );

    result = palloc0(sizeof(*result));
    result->generation_id = segment->generation_id;
    result->scanned_records = segment->base_records;
    has_shard_ranges = psql_bm25s_bm25v_read_index_shard_ranges(
        indexRelation,
        directory,
        segment,
        query,
        dimensions,
        query_labels,
        query_label_count,
        &shard_ranges
    );
    if (has_shard_ranges)
    {
        result->shards_total = shard_ranges.count;
        result->shard_layout_metadata_bytes =
            shard_ranges.layout_metadata_bytes;
        if (!psql_bm25s_bm25v_mul_u64(
                shard_ranges.count,
                sizeof(*range_order),
                &range_order_bytes))
        {
            ereport(ERROR, (errmsg("BM25v shard order overflows")));
        }
        range_order = palloc(psql_bm25s_bm25v_alloc_size(
            range_order_bytes,
            "shard order"
        ));
        for (uint64_t range_index = 0; range_index < shard_ranges.count;
            range_index++)
        {
            range_order[range_index].range_index = (size_t) range_index;
            range_order[range_index].has_selector_lower =
                shard_ranges.ranges[range_index].has_selector_lower;
            range_order[range_index].selector_lower =
                shard_ranges.ranges[range_index].selector_lower;
            range_order[range_index].query_label_match =
                shard_ranges.ranges[range_index].query_label_match;
        }
        qsort(
            range_order,
            (size_t) shard_ranges.count,
            sizeof(*range_order),
            psql_bm25s_bm25v_shard_scan_order_cmp
        );
    }
    if (psql_bm25s_bm25v_has_block_metadata(segment))
    {
        block_metadata_stride =
            psql_bm25s_bm25v_block_metadata_stride(segment);
        block_metadata = psql_bm25s_bm25v_read_index_range_alloc(
            indexRelation,
            directory,
            segment->block_metadata_offset,
            segment->block_metadata_bytes,
            "block metadata"
        );
        result->blocks_total = segment->block_count;
        result->block_size = segment->block_size;
        if (!psql_bm25s_bm25v_mul_u64(
                segment->block_count,
                sizeof(*block_accounted),
                &block_accounting_bytes))
        {
            ereport(ERROR, (errmsg("BM25v block accounting overflows")));
        }
        block_accounted = palloc0(psql_bm25s_bm25v_alloc_size(
            block_accounting_bytes,
            "block accounting"
        ));
    }

    topk = palloc(sizeof(*topk) * k);
    range_count = has_shard_ranges ? (size_t) shard_ranges.count : 1;
    for (size_t range_index = 0; range_index < range_count; range_index++)
    {
        size_t actual_range_index = has_shard_ranges ?
            range_order[range_index].range_index : 0;
        const psql_bm25s_bm25v_shard_range *range = has_shard_ranges ?
            &shard_ranges.ranges[actual_range_index] : NULL;
        size_t range_start = has_shard_ranges ?
            (size_t) range->row_start : 0;
        size_t range_end = has_shard_ranges ?
            (size_t) (
                range->row_start + range->row_count
            ) : records;

        if (has_shard_ranges && range->has_selector_lower &&
            topk_count == k &&
            range->selector_lower >
                psql_bm25s_bm25v_topk_upper_gate(topk, topk_count))
        {
            continue;
        }

        if (has_shard_ranges && range->hivf_bytes > 0)
        {
            psql_bm25s_bm25v_leaf_ranges leaf_ranges;
            bool has_leaf_ranges =
                psql_bm25s_bm25v_read_index_hivf_leaf_ranges(
                    indexRelation,
                    directory,
                    segment,
                    segment->shard_forest_metadata_offset,
                    segment->shard_forest_metadata_bytes,
                    range,
                    mins,
                    steps,
                    query,
                    dimensions,
                    &leaf_ranges
                );
            bool has_candidate_lower = false;

            if (has_leaf_ranges)
            {
                for (size_t leaf_index = 0; leaf_index < leaf_ranges.count;
                    leaf_index++)
                {
                    if (leaf_ranges.ranges[leaf_index].has_candidate_lower)
                    {
                        has_candidate_lower = true;
                        break;
                    }
                }
            }
            if (has_leaf_ranges && has_candidate_lower)
            {
                qsort(
                    leaf_ranges.ranges,
                    leaf_ranges.count,
                    sizeof(*leaf_ranges.ranges),
                    psql_bm25s_bm25v_leaf_candidate_lower_cmp
                );
                for (size_t leaf_index = 0; leaf_index < leaf_ranges.count;
                    leaf_index++)
                {
                    psql_bm25s_bm25v_leaf_range *leaf =
                        &leaf_ranges.ranges[leaf_index];

                    if (topk_count == k && leaf->has_candidate_lower &&
                        leaf->candidate_lower >
                            psql_bm25s_bm25v_topk_upper_gate(
                                topk,
                                topk_count
                            ))
                    {
                        continue;
                    }
                    psql_bm25s_bm25v_scan_l2_index_stream_upper_range(
                        indexRelation,
                        directory,
                        segment,
                        result,
                        topk,
                        &topk_count,
                        k,
                        records,
                        dimensions,
                        stride,
                        chunk_records,
                        block_metadata,
                        block_metadata_stride,
                        mins,
                        steps,
                        errors,
                        codes,
                        query,
                        (size_t) leaf->row_start,
                        (size_t) (leaf->row_start + leaf->row_count)
                    );
                }
                pfree(leaf_ranges.ranges);
                continue;
            }
            if (has_leaf_ranges)
            {
                pfree(leaf_ranges.ranges);
            }
        }

        psql_bm25s_bm25v_scan_l2_index_stream_upper_range(
            indexRelation,
            directory,
            segment,
            result,
            topk,
            &topk_count,
            k,
            records,
            dimensions,
            stride,
            chunk_records,
            block_metadata,
            block_metadata_stride,
            mins,
            steps,
            errors,
            codes,
            query,
            range_start,
            range_end
        );
    }
    result->gate = psql_bm25s_bm25v_topk_upper_gate(topk, topk_count);

    for (size_t range_index = 0; range_index < range_count; range_index++)
    {
        size_t actual_range_index = has_shard_ranges ?
            range_order[range_index].range_index : 0;
        const psql_bm25s_bm25v_shard_range *range = has_shard_ranges ?
            &shard_ranges.ranges[actual_range_index] : NULL;
        size_t range_start = has_shard_ranges ?
            (size_t) range->row_start : 0;
        size_t range_end = has_shard_ranges ?
            (size_t) (
                range->row_start + range->row_count
            ) : records;
        bool range_scanned = false;
        bool skip_range = false;

        if (has_shard_ranges && range->has_selector_lower)
        {
            float max_error = psql_bm25s_bm25v_index_range_max_error(
                indexRelation,
                directory,
                segment,
                range_start,
                range_end,
                chunk_records,
                errors
            );
            float effective_lower =
                psql_bm25s_bm25v_candidate_effective_lower(
                    range->selector_lower,
                    max_error
                );

            if (effective_lower > result->gate)
            {
                skip_range = true;
            }
        }
        if (skip_range)
        {
            if (block_accounted != NULL)
            {
                for (size_t base = range_start; base < range_end;)
                {
                    size_t block_index = base / chunk_records;
                    size_t block_end = Min(
                        records,
                        (block_index + 1) * chunk_records
                    );
                    size_t count = Min(range_end - base, block_end - base);

                    if (!block_accounted[block_index])
                    {
                        block_accounted[block_index] = true;
                        result->blocks_skipped++;
                    }
                    base += count;
                }
            }
            result->shards_skipped++;
            continue;
        }

        if (has_shard_ranges && range->hivf_bytes > 0)
        {
            psql_bm25s_bm25v_leaf_ranges leaf_ranges;
            bool has_leaf_ranges =
                psql_bm25s_bm25v_read_index_hivf_leaf_ranges(
                    indexRelation,
                    directory,
                    segment,
                    segment->shard_forest_metadata_offset,
                    segment->shard_forest_metadata_bytes,
                    range,
                    mins,
                    steps,
                    query,
                    dimensions,
                    &leaf_ranges
                );

            if (has_leaf_ranges)
            {
                for (size_t leaf_index = 0; leaf_index < leaf_ranges.count;
                    leaf_index++)
                {
                    psql_bm25s_bm25v_leaf_range *leaf =
                        &leaf_ranges.ranges[leaf_index];
                    float effective_lower = leaf->candidate_lower;

                    if (!leaf->has_candidate_lower)
                    {
                        float max_error =
                            psql_bm25s_bm25v_index_range_max_error(
                                indexRelation,
                                directory,
                                segment,
                                (size_t) leaf->row_start,
                                (size_t) (
                                    leaf->row_start + leaf->row_count
                                ),
                                chunk_records,
                                errors
                            );

                        effective_lower =
                            psql_bm25s_bm25v_candidate_effective_lower(
                                leaf->lower,
                                max_error
                            );
                    }

                    if (effective_lower > result->gate)
                    {
                        continue;
                    }
                    range_scanned |=
                        psql_bm25s_bm25v_scan_l2_index_stream_lower_range(
                            indexRelation,
                            directory,
                            segment,
                            result,
                            &candidate_capacity,
                            records,
                            dimensions,
                            stride,
                            chunk_records,
                            block_metadata,
                            block_metadata_stride,
                            block_accounted,
                            mins,
                            steps,
                            errors,
                            doc_ids,
                            codes,
                            query,
                            (size_t) leaf->row_start,
                            (size_t) (leaf->row_start + leaf->row_count)
                        );
                }
                pfree(leaf_ranges.ranges);
            }
            if (!has_leaf_ranges)
            {
                range_scanned =
                    psql_bm25s_bm25v_scan_l2_index_stream_lower_range(
                        indexRelation,
                        directory,
                        segment,
                        result,
                        &candidate_capacity,
                        records,
                        dimensions,
                        stride,
                        chunk_records,
                        block_metadata,
                        block_metadata_stride,
                        block_accounted,
                        mins,
                        steps,
                        errors,
                        doc_ids,
                        codes,
                        query,
                        range_start,
                        range_end
                    );
            }
        }
        else
        {
            range_scanned = psql_bm25s_bm25v_scan_l2_index_stream_lower_range(
                indexRelation,
                directory,
                segment,
                result,
                &candidate_capacity,
                records,
                dimensions,
                stride,
                chunk_records,
                block_metadata,
                block_metadata_stride,
                block_accounted,
                mins,
                steps,
                errors,
                doc_ids,
                codes,
                query,
                range_start,
                range_end
            );
        }
        if (has_shard_ranges)
        {
            if (range_scanned)
            {
                result->shards_scanned++;
            }
            else
            {
                result->shards_skipped++;
            }
        }
    }

    result->full_vector_bytes_rerank = (
        (uint64_t) result->len * segment->full_vector_bytes_per_record
    );

    if (result->len > 1)
    {
        qsort(
            result->candidates,
            result->len,
            sizeof(*result->candidates),
            psql_bm25s_bm25v_candidate_cmp
        );
    }

    pfree(mins);
    pfree(steps);
    if (block_metadata != NULL)
    {
        pfree(block_metadata);
    }
    if (block_accounted != NULL)
    {
        pfree(block_accounted);
    }
    if (range_order != NULL)
    {
        pfree(range_order);
    }
    if (has_shard_ranges)
    {
        pfree(shard_ranges.ranges);
    }
    pfree(errors);
    pfree(doc_ids);
    pfree(codes);
    pfree(topk);
    return result;
}

static float
psql_bm25s_bm25v_fixed_bm25_norm(float value, float pivot)
{
    if (!isfinite(value) || value <= 0.0f)
    {
        return 0.0f;
    }
    if (!isfinite(pivot) || pivot <= 0.0f)
    {
        ereport(ERROR, (errmsg("bm25_pivot must be a positive finite value")));
    }
    return value / (value + pivot);
}

static float
psql_bm25s_bm25v_fixed_vector_norm_l2(float distance)
{
    if (!isfinite(distance))
    {
        return 0.0f;
    }
    if (distance < 0.0f)
    {
        distance = 0.0f;
    }
    return 1.0f / (1.0f + distance);
}

static bool
psql_bm25s_bm25v_score_item_better(
    const psql_bm25s_bm25v_score_heap_item *left,
    const psql_bm25s_bm25v_score_heap_item *right
)
{
    if (left->score > right->score)
    {
        return true;
    }
    if (left->score < right->score)
    {
        return false;
    }
    return left->doc_id < right->doc_id;
}

static bool
psql_bm25s_bm25v_score_item_worse(
    const psql_bm25s_bm25v_score_heap_item *left,
    const psql_bm25s_bm25v_score_heap_item *right
)
{
    if (left->score < right->score)
    {
        return true;
    }
    if (left->score > right->score)
    {
        return false;
    }
    return left->doc_id > right->doc_id;
}

static void
psql_bm25s_bm25v_score_heap_swap(
    psql_bm25s_bm25v_score_heap_item *left,
    psql_bm25s_bm25v_score_heap_item *right
)
{
    psql_bm25s_bm25v_score_heap_item temp = *left;

    *left = *right;
    *right = temp;
}

static void
psql_bm25s_bm25v_score_heap_push(
    psql_bm25s_bm25v_score_heap_item *heap,
    size_t *count,
    size_t capacity,
    psql_bm25s_bm25v_score_heap_item item
)
{
    size_t index;

    if (*count >= capacity)
    {
        ereport(ERROR, (errmsg("BM25v fused top-k heap overflow")));
    }
    index = (*count)++;
    heap[index] = item;
    while (index > 0)
    {
        size_t parent = (index - 1) / 2;

        if (!psql_bm25s_bm25v_score_item_worse(
                heap + index,
                heap + parent))
        {
            break;
        }
        psql_bm25s_bm25v_score_heap_swap(heap + index, heap + parent);
        index = parent;
    }
}

static void
psql_bm25s_bm25v_score_heapify_down(
    psql_bm25s_bm25v_score_heap_item *heap,
    size_t count,
    size_t index
)
{
    for (;;)
    {
        size_t left = index * 2 + 1;
        size_t right = left + 1;
        size_t worst = index;

        if (left < count &&
            psql_bm25s_bm25v_score_item_worse(heap + left, heap + worst))
        {
            worst = left;
        }
        if (right < count &&
            psql_bm25s_bm25v_score_item_worse(heap + right, heap + worst))
        {
            worst = right;
        }
        if (worst == index)
        {
            break;
        }
        psql_bm25s_bm25v_score_heap_swap(heap + index, heap + worst);
        index = worst;
    }
}

static void
psql_bm25s_bm25v_score_heap_offer(
    psql_bm25s_bm25v_score_heap_item *heap,
    size_t *count,
    size_t k,
    psql_bm25s_bm25v_score_heap_item item
)
{
    if (*count < k)
    {
        psql_bm25s_bm25v_score_heap_push(heap, count, k, item);
        return;
    }
    if (psql_bm25s_bm25v_score_item_better(&item, heap))
    {
        heap[0] = item;
        psql_bm25s_bm25v_score_heapify_down(heap, *count, 0);
    }
}

static int
psql_bm25s_bm25v_fused_candidate_cmp(const void *left, const void *right)
{
    const psql_bm25s_bm25v_fused_candidate *a = left;
    const psql_bm25s_bm25v_fused_candidate *b = right;

    if (a->score > b->score)
    {
        return -1;
    }
    if (a->score < b->score)
    {
        return 1;
    }
    if (a->doc_id < b->doc_id)
    {
        return -1;
    }
    if (a->doc_id > b->doc_id)
    {
        return 1;
    }
    return 0;
}

static int
psql_bm25s_bm25v_source_vector_cmp(const void *left, const void *right)
{
    const psql_bm25s_bm25v_source_order_item *a = left;
    const psql_bm25s_bm25v_source_order_item *b = right;

    if (a->value < b->value)
    {
        return -1;
    }
    if (a->value > b->value)
    {
        return 1;
    }
    if (a->doc_id < b->doc_id)
    {
        return -1;
    }
    if (a->doc_id > b->doc_id)
    {
        return 1;
    }
    return 0;
}

static int
psql_bm25s_bm25v_source_bm25_cmp(const void *left, const void *right)
{
    const psql_bm25s_bm25v_source_order_item *a = left;
    const psql_bm25s_bm25v_source_order_item *b = right;

    if (a->value > b->value)
    {
        return -1;
    }
    if (a->value < b->value)
    {
        return 1;
    }
    if (a->doc_id < b->doc_id)
    {
        return -1;
    }
    if (a->doc_id > b->doc_id)
    {
        return 1;
    }
    return 0;
}

static int
psql_bm25s_bm25v_source_row_cmp(const void *left, const void *right)
{
    const psql_bm25s_bm25v_source_order_item *a = left;
    const psql_bm25s_bm25v_source_order_item *b = right;

    if (a->row < b->row)
    {
        return -1;
    }
    if (a->row > b->row)
    {
        return 1;
    }
    return 0;
}

static bool
psql_bm25s_bm25v_source_item_better(
    const psql_bm25s_bm25v_source_order_item *left,
    const psql_bm25s_bm25v_source_order_item *right,
    bool lower_value_better
)
{
    if (lower_value_better)
    {
        if (left->value < right->value)
        {
            return true;
        }
        if (left->value > right->value)
        {
            return false;
        }
    }
    else
    {
        if (left->value > right->value)
        {
            return true;
        }
        if (left->value < right->value)
        {
            return false;
        }
    }
    if (left->doc_id < right->doc_id)
    {
        return true;
    }
    if (left->doc_id > right->doc_id)
    {
        return false;
    }
    return left->row < right->row;
}

static bool
psql_bm25s_bm25v_source_item_worse(
    const psql_bm25s_bm25v_source_order_item *left,
    const psql_bm25s_bm25v_source_order_item *right,
    bool lower_value_better
)
{
    return psql_bm25s_bm25v_source_item_better(
        right,
        left,
        lower_value_better
    );
}

static void
psql_bm25s_bm25v_source_item_swap(
    psql_bm25s_bm25v_source_order_item *left,
    psql_bm25s_bm25v_source_order_item *right
)
{
    psql_bm25s_bm25v_source_order_item temp = *left;

    *left = *right;
    *right = temp;
}

static void
psql_bm25s_bm25v_source_heap_sift_up(
    psql_bm25s_bm25v_source_order_item *heap,
    size_t index,
    bool lower_value_better
)
{
    while (index > 0)
    {
        size_t parent = (index - 1) / 2;

        if (!psql_bm25s_bm25v_source_item_worse(
                heap + index,
                heap + parent,
                lower_value_better))
        {
            break;
        }
        psql_bm25s_bm25v_source_item_swap(heap + index, heap + parent);
        index = parent;
    }
}

static void
psql_bm25s_bm25v_source_heap_sift_down(
    psql_bm25s_bm25v_source_order_item *heap,
    size_t count,
    size_t index,
    bool lower_value_better
)
{
    for (;;)
    {
        size_t left = index * 2 + 1;
        size_t right = left + 1;
        size_t worst = index;

        if (left < count &&
            psql_bm25s_bm25v_source_item_worse(
                heap + left,
                heap + worst,
                lower_value_better))
        {
            worst = left;
        }
        if (right < count &&
            psql_bm25s_bm25v_source_item_worse(
                heap + right,
                heap + worst,
                lower_value_better))
        {
            worst = right;
        }
        if (worst == index)
        {
            break;
        }
        psql_bm25s_bm25v_source_item_swap(heap + index, heap + worst);
        index = worst;
    }
}

static void
psql_bm25s_bm25v_source_heap_offer(
    psql_bm25s_bm25v_source_order_item *heap,
    size_t *count,
    size_t capacity,
    psql_bm25s_bm25v_source_order_item item,
    bool lower_value_better
)
{
    if (capacity == 0)
    {
        return;
    }
    if (*count < capacity)
    {
        heap[*count] = item;
        psql_bm25s_bm25v_source_heap_sift_up(
            heap,
            *count,
            lower_value_better
        );
        (*count)++;
        return;
    }
    if (!psql_bm25s_bm25v_source_item_better(
            &item,
            heap,
            lower_value_better))
    {
        return;
    }
    heap[0] = item;
    psql_bm25s_bm25v_source_heap_sift_down(
        heap,
        *count,
        0,
        lower_value_better
    );
}

static bool
psql_bm25s_bm25v_source_signature_equal(
    const psql_bm25s_bm25v_source_union_probe *left,
    const psql_bm25s_bm25v_source_union_probe *right
)
{
    if (left == NULL || right == NULL || left->len != right->len)
    {
        return false;
    }
    for (size_t index = 0; index < left->len; index++)
    {
        if (left->candidates[index].doc_id != right->candidates[index].doc_id)
        {
            return false;
        }
    }
    return true;
}

static double
psql_bm25s_bm25v_source_probe_utility(
    const psql_bm25s_bm25v_source_union_probe *current,
    const psql_bm25s_bm25v_source_union_probe *probe
)
{
    double gain = 0.0;
    double cost = 1.0;
    uint64_t delta;

    if (current == NULL || probe == NULL)
    {
        return -INFINITY;
    }
    if (isfinite(probe->threshold))
    {
        if (isfinite(current->threshold))
        {
            gain = Max(0.0, (double) probe->threshold -
                (double) current->threshold);
        }
        else
        {
            gain = Max(1.0, fabs((double) probe->threshold));
        }
    }
    if (!psql_bm25s_bm25v_source_signature_equal(current, probe))
    {
        gain += 0.000001;
    }
    delta = (
        probe->exact_rerank_count > current->exact_rerank_count ?
        probe->exact_rerank_count - current->exact_rerank_count :
        1
    );
    cost = (double) Max(delta, UINT64_C(1));
    return gain / cost;
}

static uint64_t
psql_bm25s_bm25v_source_prefix_count(
    int32 k,
    float multiplier,
    uint64_t source_count
)
{
    double count;

    if (source_count == 0)
    {
        return 0;
    }
    count = ceil((double) k * (double) Max(multiplier, 1.0f));
    if (count <= 0.0)
    {
        return 0;
    }
    if (count >= (double) source_count)
    {
        return source_count;
    }
    return (uint64_t) count;
}

static uint64_t
psql_bm25s_bm25v_source_fractional_prefix_count(
    int32 k,
    float multiplier,
    uint64_t source_count
)
{
    double count;

    if (source_count == 0 || !isfinite(multiplier) || multiplier <= 0.0f)
    {
        return 0;
    }
    count = ceil((double) k * (double) multiplier);
    if (count <= 0.0)
    {
        return 0;
    }
    if (count < 1.0)
    {
        count = 1.0;
    }
    if (count >= (double) source_count)
    {
        return source_count;
    }
    return (uint64_t) count;
}

static psql_bm25s_bm25v_source_union_scheduler
psql_bm25s_bm25v_source_union_scheduler_parse(const char *name)
{
    if (name == NULL ||
        pg_strcasecmp(name, "adaptive_stable") == 0)
    {
        return PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_ADAPTIVE_STABLE;
    }
    if (pg_strcasecmp(name, "lexical_biased_verify") == 0)
    {
        return (
            PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_LEXICAL_BIASED_VERIFY
        );
    }
    if (pg_strcasecmp(name, "source_aware_verify") == 0)
    {
        return (
            PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_VERIFY
        );
    }
    if (pg_strcasecmp(name, "source_aware_verify_pq") == 0)
    {
        return (
            PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_VERIFY_PQ
        );
    }
    if (pg_strcasecmp(name, "source_aware_verify_tail_prefetch") == 0)
    {
        return (
            PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_TAIL_PREFETCH
        );
    }
    if (pg_strcasecmp(name, "source_aware_verify_exact_eval") == 0)
    {
        return (
            PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_EXACT_EVAL
        );
    }
    if (pg_strcasecmp(name, "source_aware_verify_half_vector") == 0)
    {
        return (
            PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_HALF_VECTOR
        );
    }
    if (pg_strcasecmp(name, "source_aware_verify_tail_vector_upper") == 0)
    {
        return (
            PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_TAIL_VECTOR_UPPER
        );
    }
    if (pg_strcasecmp(name, "source_aware_verify_scalar_bound") == 0)
    {
        return (
            PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_SCALAR_BOUND
        );
    }
    if (pg_strcasecmp(name, "source_aware_verify_rq_affine") == 0)
    {
        return (
            PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_RQ_AFFINE
        );
    }
    ereport(
        ERROR,
        (
            errcode(ERRCODE_INVALID_PARAMETER_VALUE),
            errmsg("unknown BM25v source-union scheduler: %s", name),
            errhint(
                "Use adaptive_stable, lexical_biased_verify, "
                "source_aware_verify, source_aware_verify_pq, "
                "source_aware_verify_tail_prefetch, "
                "source_aware_verify_exact_eval, "
                "source_aware_verify_half_vector, or "
                "source_aware_verify_tail_vector_upper, "
                "source_aware_verify_scalar_bound, or "
                "source_aware_verify_rq_affine."
            )
        )
    );
    return PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_ADAPTIVE_STABLE;
}

static uint64_t
psql_bm25s_bm25v_source_stable_prefix_target(
    int32 k,
    uint64_t source_count
)
{
    return psql_bm25s_bm25v_source_prefix_count(
        k,
        PSQL_BM25S_BM25V_SOURCE_UNION_STABLE_MIN_MULTIPLIER,
        source_count
    );
}

static bool
psql_bm25s_bm25v_source_probe_expands_vector(
    const psql_bm25s_bm25v_source_union_probe *current,
    const psql_bm25s_bm25v_source_union_probe *probe
)
{
    return probe != NULL &&
        probe->vector_candidate_count > current->vector_candidate_count;
}

static bool
psql_bm25s_bm25v_source_probe_expands_bm25(
    const psql_bm25s_bm25v_source_union_probe *current,
    const psql_bm25s_bm25v_source_union_probe *probe
)
{
    return probe != NULL &&
        probe->bm25_candidate_count > current->bm25_candidate_count;
}

static const char *
psql_bm25s_bm25v_choose_stable_window_axis(
    const psql_bm25s_bm25v_source_union_probe *current,
    const psql_bm25s_bm25v_source_union_probe *vector_probe,
    const psql_bm25s_bm25v_source_union_probe *bm25_probe,
    int32 k,
    uint64_t vector_source_count,
    uint64_t bm25_source_count
)
{
    uint64_t vector_target =
        psql_bm25s_bm25v_source_stable_prefix_target(
            k,
            vector_source_count
        );
    uint64_t bm25_target =
        psql_bm25s_bm25v_source_stable_prefix_target(k, bm25_source_count);
    bool need_vector = current->vector_candidate_count < vector_target &&
        psql_bm25s_bm25v_source_probe_expands_vector(
            current,
            vector_probe
        );
    bool need_bm25 = current->bm25_candidate_count < bm25_target &&
        psql_bm25s_bm25v_source_probe_expands_bm25(current, bm25_probe);

    if (!need_vector && !need_bm25)
    {
        return NULL;
    }
    if (need_vector && !need_bm25)
    {
        return "vector";
    }
    if (need_bm25 && !need_vector)
    {
        return "bm25";
    }
    {
        double vector_coverage = vector_target > 0 ?
            (double) current->vector_candidate_count /
                (double) vector_target :
            1.0;
        double bm25_coverage = bm25_target > 0 ?
            (double) current->bm25_candidate_count /
                (double) bm25_target :
            1.0;

        if (vector_coverage < bm25_coverage)
        {
            return "vector";
        }
        if (bm25_coverage < vector_coverage)
        {
            return "bm25";
        }
    }
    return (
        bm25_probe->exact_rerank_count <= vector_probe->exact_rerank_count ?
        "bm25" :
        "vector"
    );
}

static bool
psql_bm25s_bm25v_fused_frontier_better(
    const psql_bm25s_bm25v_fused_frontier_item *left,
    const psql_bm25s_bm25v_fused_frontier_item *right
)
{
    if (left->upper > right->upper)
    {
        return true;
    }
    if (left->upper < right->upper)
    {
        return false;
    }
    return left->serial < right->serial;
}

static void
psql_bm25s_bm25v_fused_frontier_swap(
    psql_bm25s_bm25v_fused_frontier_item *left,
    psql_bm25s_bm25v_fused_frontier_item *right
)
{
    psql_bm25s_bm25v_fused_frontier_item temp = *left;

    *left = *right;
    *right = temp;
}

static void
psql_bm25s_bm25v_fused_frontier_push(
    psql_bm25s_bm25v_fused_frontier_item *heap,
    size_t *count,
    size_t capacity,
    psql_bm25s_bm25v_fused_frontier_item item
)
{
    size_t index;

    if (*count >= capacity)
    {
        ereport(ERROR, (errmsg("BM25v fused frontier overflow")));
    }
    index = (*count)++;
    heap[index] = item;
    while (index > 0)
    {
        size_t parent = (index - 1) / 2;

        if (!psql_bm25s_bm25v_fused_frontier_better(
                heap + index,
                heap + parent))
        {
            break;
        }
        psql_bm25s_bm25v_fused_frontier_swap(heap + index, heap + parent);
        index = parent;
    }
}

static psql_bm25s_bm25v_fused_frontier_item
psql_bm25s_bm25v_fused_frontier_pop(
    psql_bm25s_bm25v_fused_frontier_item *heap,
    size_t *count
)
{
    psql_bm25s_bm25v_fused_frontier_item result = heap[0];
    size_t index = 0;

    heap[0] = heap[--(*count)];
    for (;;)
    {
        size_t left = index * 2 + 1;
        size_t right = left + 1;
        size_t best = index;

        if (left < *count &&
            psql_bm25s_bm25v_fused_frontier_better(heap + left, heap + best))
        {
            best = left;
        }
        if (right < *count &&
            psql_bm25s_bm25v_fused_frontier_better(heap + right, heap + best))
        {
            best = right;
        }
        if (best == index)
        {
            break;
        }
        psql_bm25s_bm25v_fused_frontier_swap(heap + index, heap + best);
        index = best;
    }
    return result;
}

static const uint8_t *
psql_bm25s_bm25v_hivf_node_ptr(
    const psql_bm25s_bm25v_loaded_hivf *hivf,
    uint32_t node_id
)
{
    if (node_id >= hivf->node_count)
    {
        ereport(ERROR, (errmsg("BM25v hIVF node id is out of range")));
    }
    return hivf->blob + hivf->nodes_offset +
        ((uint64_t) node_id * PSQL_BM25S_BM25V_HIVF_NODE_BYTES);
}

static float
psql_bm25s_bm25v_loaded_hivf_node_lower(
    const psql_bm25s_bm25v_loaded_hivf *hivf,
    uint32_t node_id,
    const float *query
)
{
    const uint8_t *node = psql_bm25s_bm25v_hivf_node_ptr(hivf, node_id);
    const uint8_t *centroid;
    float radius = psql_bm25s_bm25v_read_f32_le(node + 24);
    double squared = 0.0;

    if (radius < 0.0f || !isfinite(radius))
    {
        ereport(ERROR, (errmsg("BM25v hIVF node radius is invalid")));
    }
    centroid = hivf->blob + hivf->centroids_offset +
        ((uint64_t) node_id * hivf->dimensions * sizeof(float));
    for (uint32_t dim = 0; dim < hivf->dimensions; dim++)
    {
        float value = psql_bm25s_bm25v_read_f32_le(
            centroid + (uint64_t) dim * sizeof(float)
        );
        float diff;

        if (!isfinite(value))
        {
            ereport(ERROR, (errmsg("BM25v hIVF centroid is invalid")));
        }
        diff = value - query[dim];
        squared += (double) diff * (double) diff;
    }
    radius = sqrt(squared) - radius;
    return radius > 0.0f ? radius : 0.0f;
}

static float
psql_bm25s_bm25v_loaded_hivf_node_vector_upper(
    const psql_bm25s_bm25v_loaded_hivf *hivf,
    uint32_t node_id,
    float vector_weight,
    const float *query
)
{
    float lower = psql_bm25s_bm25v_loaded_hivf_node_lower(
        hivf,
        node_id,
        query
    );

    return vector_weight * psql_bm25s_bm25v_fixed_vector_norm_l2(lower);
}

static psql_bm25s_bm25v_fused_frontier_item
psql_bm25s_bm25v_loaded_hivf_node_fused_item(
    const psql_bm25s_bm25v_loaded_hivf *hivf,
    uint32_t node_id,
    const float *node_bm25_upper,
    uint64_t node_upper_offset,
    float vector_weight,
    const float *query,
    uint64_t shard_index,
    uint64_t serial
)
{
    float bm25_upper = node_bm25_upper[node_upper_offset + node_id];
    float vector_upper = psql_bm25s_bm25v_loaded_hivf_node_vector_upper(
        hivf,
        node_id,
        vector_weight,
        query
    );

    if (!isfinite(bm25_upper) || bm25_upper < 0.0f)
    {
        ereport(ERROR, (errmsg("BM25v fused BM25 upper is invalid")));
    }
    if (!isfinite(vector_upper) || vector_upper < 0.0f)
    {
        ereport(ERROR, (errmsg("BM25v fused vector upper is invalid")));
    }
    return (psql_bm25s_bm25v_fused_frontier_item) {
        .upper = bm25_upper + vector_upper,
        .bm25_upper = bm25_upper,
        .vector_upper = vector_upper,
        .shard_index = shard_index,
        .node_id = node_id,
        .node_upper_offset = node_upper_offset,
        .serial = serial,
    };
}

static psql_bm25s_bm25v_fused_frontier_item
psql_bm25s_bm25v_loaded_hivf_root_fused_item(
    const psql_bm25s_bm25v_loaded_hivf *hivf,
    const psql_bm25s_bm25v_shard_range *range,
    const float *node_bm25_upper,
    uint64_t node_upper_offset,
    float vector_weight,
    uint64_t shard_index,
    uint64_t serial
)
{
    float bm25_upper = node_bm25_upper[
        node_upper_offset + hivf->root_node_id
    ];
    float vector_upper;

    if (!range->has_selector_lower)
    {
        ereport(ERROR, (errmsg("BM25v fused root selector lower is missing")));
    }
    vector_upper = vector_weight * psql_bm25s_bm25v_fixed_vector_norm_l2(
        range->selector_lower
    );
    if (!isfinite(bm25_upper) || bm25_upper < 0.0f)
    {
        ereport(ERROR, (errmsg("BM25v fused BM25 upper is invalid")));
    }
    if (!isfinite(vector_upper) || vector_upper < 0.0f)
    {
        ereport(ERROR, (errmsg("BM25v fused vector upper is invalid")));
    }
    return (psql_bm25s_bm25v_fused_frontier_item) {
        .upper = bm25_upper + vector_upper,
        .bm25_upper = bm25_upper,
        .vector_upper = vector_upper,
        .shard_index = shard_index,
        .node_id = hivf->root_node_id,
        .node_upper_offset = node_upper_offset,
        .serial = serial,
    };
}

static void
psql_bm25s_bm25v_apply_lexical_upper_label(
    const uint8_t *metadata,
    uint64_t field_term_count,
    uint64_t labels_offset,
    uint64_t labels_bytes,
    uint64_t postings_offset,
    const char *label,
    float field_weight,
    uint64_t node_count,
    float *raw_node_upper
)
{
    uint64_t posting_offset;
    uint64_t posting_count;

    if (field_weight == 0.0f ||
        !psql_bm25s_bm25v_lexical_upper_find_label(
            metadata,
            field_term_count,
            labels_offset,
            labels_bytes,
            label,
            &posting_offset,
            &posting_count,
            NULL))
    {
        return;
    }

    for (uint64_t index = 0; index < posting_count; index++)
    {
        uint64_t offset = postings_offset +
            (posting_offset + index) *
            PSQL_BM25S_BM25V_LEXICAL_UPPER_POSTING_BYTES;
        uint32_t node_id = psql_bm25s_bm25v_read_u32_le(metadata + offset);
        float upper = psql_bm25s_bm25v_read_f32_le(metadata + offset + 4);

        if ((uint64_t) node_id >= node_count)
        {
            ereport(ERROR, (errmsg("BM25v lexical upper node id is invalid")));
        }
        if (!isfinite(upper) || upper < 0.0f)
        {
            ereport(ERROR, (errmsg("BM25v lexical upper score is invalid")));
        }
        raw_node_upper[node_id] += field_weight * upper;
    }
}

static void
psql_bm25s_bm25v_apply_lexical_upper_term(
    const uint8_t *metadata,
    uint64_t field_term_count,
    uint64_t labels_offset,
    uint64_t labels_bytes,
    uint64_t postings_offset,
    const char *prefix,
    const char *term,
    float field_weight,
    uint64_t node_count,
    float *raw_node_upper
)
{
    char *label;

    if (field_weight == 0.0f)
    {
        return;
    }
    label = psprintf("%s%s", prefix, term);
    psql_bm25s_bm25v_apply_lexical_upper_label(
        metadata,
        field_term_count,
        labels_offset,
        labels_bytes,
        postings_offset,
        label,
        field_weight,
        node_count,
        raw_node_upper
    );
    pfree(label);
}

static bool
psql_bm25s_bm25v_locate_index_shard_forest_section(
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    const psql_bm25s_bm25v_segment_view *segment,
    const char *tag,
    uint64_t *section_global_offset_out,
    uint64_t *section_bytes_out
)
{
    uint8_t header[PSQL_BM25S_BM25V_SHARD_FOREST_HEADER_BYTES];
    uint8_t magic[8];
    uint64_t extension_offset;
    uint64_t extension_global_offset;

    if (!psql_bm25s_bm25v_has_shard_forest_metadata(segment))
    {
        return false;
    }
    if (segment->shard_forest_metadata_bytes <
        PSQL_BM25S_BM25V_SHARD_FOREST_HEADER_BYTES)
    {
        ereport(ERROR, (errmsg("BM25v shard forest metadata is too small")));
    }
    if (psql_bm25s_bm25v_overlay_find_section(
            tag,
            section_global_offset_out,
            section_bytes_out))
    {
        return true;
    }
    psql_bm25s_bm25v_read_index_range(
        indexRelation,
        directory,
        segment->shard_forest_metadata_offset,
        PSQL_BM25S_BM25V_SHARD_FOREST_HEADER_BYTES,
        header
    );
    extension_offset = psql_bm25s_bm25v_read_u64_le(header + 88);
    if (extension_offset == 0)
    {
        return false;
    }
    if (!psql_bm25s_bm25v_range_valid(
            segment->shard_forest_metadata_bytes,
            extension_offset,
            sizeof(magic)) ||
        !psql_bm25s_bm25v_add_u64(
            segment->shard_forest_metadata_offset,
            extension_offset,
            &extension_global_offset))
    {
        ereport(ERROR, (errmsg("BM25v metadata extension range is invalid")));
    }
    psql_bm25s_bm25v_read_index_range(
        indexRelation,
        directory,
        extension_global_offset,
        sizeof(magic),
        magic
    );

    if (memcmp(magic, tag, sizeof(magic)) == 0)
    {
        *section_global_offset_out = extension_global_offset;
        *section_bytes_out = segment->shard_forest_metadata_bytes -
            extension_offset;
        return true;
    }
    if (memcmp(
            magic,
            PSQL_BM25S_BM25V_SECTION_DIRECTORY_MAGIC,
            sizeof(magic)) != 0)
    {
        ereport(ERROR, (errmsg("unsupported BM25v metadata extension magic")));
    }

    {
        uint8_t directory_header[
            PSQL_BM25S_BM25V_SECTION_DIRECTORY_HEADER_BYTES
        ];
        uint64_t section_count;
        uint64_t records_offset;
        uint64_t total_bytes;
        uint64_t expected_records_bytes;

        psql_bm25s_bm25v_read_index_range(
            indexRelation,
            directory,
            extension_global_offset,
            PSQL_BM25S_BM25V_SECTION_DIRECTORY_HEADER_BYTES,
            directory_header
        );
        if (
            psql_bm25s_bm25v_read_u32_le(directory_header + 8) !=
                PSQL_BM25S_BM25V_SECTION_DIRECTORY_VERSION ||
            psql_bm25s_bm25v_read_u32_le(directory_header + 12) !=
                PSQL_BM25S_BM25V_SECTION_DIRECTORY_HEADER_BYTES ||
            psql_bm25s_bm25v_read_u32_le(directory_header + 16) !=
                PSQL_BM25S_BM25V_SECTION_DIRECTORY_RECORD_BYTES)
        {
            ereport(
                ERROR,
                (errmsg("unsupported BM25v section directory version/header"))
            );
        }
        section_count = psql_bm25s_bm25v_read_u32_le(directory_header + 20);
        records_offset = psql_bm25s_bm25v_read_u64_le(directory_header + 24);
        total_bytes = psql_bm25s_bm25v_read_u64_le(directory_header + 32);
        if (records_offset != PSQL_BM25S_BM25V_SECTION_DIRECTORY_HEADER_BYTES ||
            total_bytes != segment->shard_forest_metadata_bytes -
                extension_offset ||
            !psql_bm25s_bm25v_mul_u64(
                section_count,
                PSQL_BM25S_BM25V_SECTION_DIRECTORY_RECORD_BYTES,
                &expected_records_bytes) ||
            !psql_bm25s_bm25v_range_valid(
                total_bytes,
                records_offset,
                expected_records_bytes))
        {
            ereport(ERROR, (errmsg("BM25v section directory range is invalid")));
        }

        for (uint64_t index = 0; index < section_count; index++)
        {
            uint8_t record[PSQL_BM25S_BM25V_SECTION_DIRECTORY_RECORD_BYTES];
            uint64_t section_offset;
            uint64_t section_bytes;
            uint64_t section_global_offset;

            psql_bm25s_bm25v_read_index_range(
                indexRelation,
                directory,
                extension_global_offset + records_offset +
                    index * PSQL_BM25S_BM25V_SECTION_DIRECTORY_RECORD_BYTES,
                PSQL_BM25S_BM25V_SECTION_DIRECTORY_RECORD_BYTES,
                record
            );
            if (memcmp(record, tag, sizeof(magic)) != 0)
            {
                continue;
            }
            section_offset = psql_bm25s_bm25v_read_u64_le(record + 8);
            section_bytes = psql_bm25s_bm25v_read_u64_le(record + 16);
            if (!psql_bm25s_bm25v_range_valid(
                    segment->shard_forest_metadata_bytes,
                    section_offset,
                    section_bytes) ||
                !psql_bm25s_bm25v_add_u64(
                    segment->shard_forest_metadata_offset,
                    section_offset,
                    &section_global_offset))
            {
                ereport(ERROR, (errmsg("BM25v section range is invalid")));
            }
            *section_global_offset_out = section_global_offset;
            *section_bytes_out = section_bytes;
            return true;
        }
    }
    return false;
}

static bool
psql_bm25s_bm25v_locate_heap_tid_map_records(
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    const psql_bm25s_bm25v_segment_view *segment,
    uint64_t *records_global_offset_out
)
{
    uint64_t section_global_offset;
    uint64_t section_bytes;
    uint64_t record_count;
    uint64_t records_offset;
    uint64_t total_bytes;
    uint64_t expected_records_bytes;
    uint64_t records_end;
    uint8_t header[PSQL_BM25S_BM25V_HEAP_TID_MAP_HEADER_BYTES];

    if (!psql_bm25s_bm25v_locate_index_shard_forest_section(
            indexRelation,
            directory,
            segment,
            PSQL_BM25S_BM25V_HEAP_TID_MAP_MAGIC,
            &section_global_offset,
            &section_bytes))
    {
        return false;
    }
    if (section_bytes < PSQL_BM25S_BM25V_HEAP_TID_MAP_HEADER_BYTES)
    {
        ereport(ERROR, (errmsg("BM25VI1 heap TID map is too small")));
    }
    psql_bm25s_bm25v_read_index_range(
        indexRelation,
        directory,
        section_global_offset,
        PSQL_BM25S_BM25V_HEAP_TID_MAP_HEADER_BYTES,
        header
    );
    if (memcmp(header, PSQL_BM25S_BM25V_HEAP_TID_MAP_MAGIC, 8) != 0 ||
        psql_bm25s_bm25v_read_u32_le(header + 8) !=
            PSQL_BM25S_BM25V_HEAP_TID_MAP_VERSION ||
        psql_bm25s_bm25v_read_u32_le(header + 12) !=
            PSQL_BM25S_BM25V_HEAP_TID_MAP_HEADER_BYTES ||
        psql_bm25s_bm25v_read_u32_le(header + 16) !=
            PSQL_BM25S_BM25V_HEAP_TID_MAP_RECORD_BYTES)
    {
        ereport(ERROR, (errmsg("unsupported BM25VI1 heap TID map header")));
    }
    record_count = psql_bm25s_bm25v_read_u64_le(header + 24);
    records_offset = psql_bm25s_bm25v_read_u64_le(header + 32);
    total_bytes = psql_bm25s_bm25v_read_u64_le(header + 40);
    if (record_count != segment->base_records ||
        records_offset != PSQL_BM25S_BM25V_HEAP_TID_MAP_HEADER_BYTES ||
        total_bytes != section_bytes ||
        !psql_bm25s_bm25v_mul_u64(
            record_count,
            PSQL_BM25S_BM25V_HEAP_TID_MAP_RECORD_BYTES,
            &expected_records_bytes) ||
        !psql_bm25s_bm25v_add_u64(
            records_offset,
            expected_records_bytes,
            &records_end) ||
        records_end != total_bytes ||
        !psql_bm25s_bm25v_range_valid(
            section_bytes,
            records_offset,
            expected_records_bytes) ||
        !psql_bm25s_bm25v_add_u64(
            section_global_offset,
            records_offset,
            records_global_offset_out))
    {
        ereport(ERROR, (errmsg("invalid BM25VI1 heap TID map layout")));
    }
    return true;
}

static bool
psql_bm25s_bm25v_read_heap_tid_map_row(
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    uint64_t records_global_offset,
    uint64_t row,
    ItemPointerData *ctid_out
)
{
    uint64_t record_offset;
    uint8_t record[PSQL_BM25S_BM25V_HEAP_TID_MAP_RECORD_BYTES];
    uint32_t block_number;
    uint16_t offset_number;
    uint16_t flags;

    if (!psql_bm25s_bm25v_mul_u64(
            row,
            PSQL_BM25S_BM25V_HEAP_TID_MAP_RECORD_BYTES,
            &record_offset) ||
        !psql_bm25s_bm25v_add_u64(
            records_global_offset,
            record_offset,
            &record_offset))
    {
        ereport(ERROR, (errmsg("BM25VI1 heap TID map row overflows")));
    }
    psql_bm25s_bm25v_read_index_range(
        indexRelation,
        directory,
        record_offset,
        PSQL_BM25S_BM25V_HEAP_TID_MAP_RECORD_BYTES,
        record
    );
    block_number = psql_bm25s_bm25v_read_u32_le(record);
    offset_number = psql_bm25s_bm25v_read_u16_le(record + 4);
    flags = psql_bm25s_bm25v_read_u16_le(record + 6);
    if ((flags & PSQL_BM25S_BM25V_HEAP_TID_MAP_RECORD_VALID) == 0 ||
        offset_number == 0)
    {
        return false;
    }
    ItemPointerSet(ctid_out, block_number, offset_number);
    return true;
}

static bool
psql_bm25s_bm25v_query_label_seen_before(
    char **query_labels,
    int query_label_index
)
{
    const char *label = query_labels[query_label_index];
    size_t label_len;

    if (label == NULL)
    {
        return true;
    }
    label_len = strlen(label);
    for (int index = 0; index < query_label_index; index++)
    {
        if (query_labels[index] != NULL &&
            strlen(query_labels[index]) == label_len &&
            memcmp(query_labels[index], label, label_len) == 0)
        {
            return true;
        }
    }
    return false;
}

static void
psql_bm25s_bm25v_read_block_stream_label_record(
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    uint64_t section_global_offset,
    uint64_t label_records_offset,
    uint64_t label_index,
    psql_bm25s_bm25v_field_term_block_stream_label_record *record
)
{
    uint8_t raw[PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_LABEL_BYTES];
    uint64_t record_offset;

    if (!psql_bm25s_bm25v_mul_u64(
            label_index,
            PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_LABEL_BYTES,
            &record_offset) ||
        !psql_bm25s_bm25v_add_u64(
            label_records_offset,
            record_offset,
            &record_offset) ||
        !psql_bm25s_bm25v_add_u64(
            section_global_offset,
            record_offset,
            &record_offset))
    {
        ereport(ERROR, (errmsg("BM25VC1 label record overflows")));
    }
    psql_bm25s_bm25v_read_index_range(
        indexRelation,
        directory,
        record_offset,
        PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_LABEL_BYTES,
        raw
    );
    record->label_offset = psql_bm25s_bm25v_read_u64_le(raw);
    record->label_bytes = psql_bm25s_bm25v_read_u64_le(raw + 8);
    record->stream_offset = psql_bm25s_bm25v_read_u64_le(raw + 16);
    record->stream_bytes = psql_bm25s_bm25v_read_u64_le(raw + 24);
    record->block_ref_count = psql_bm25s_bm25v_read_u64_le(raw + 32);
}

static int
psql_bm25s_bm25v_compare_block_stream_label(
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    uint64_t section_global_offset,
    uint64_t labels_offset,
    uint64_t labels_bytes,
    const psql_bm25s_bm25v_field_term_block_stream_label_record *record,
    const char *target,
    size_t target_len
)
{
    uint64_t label_local_offset;
    uint64_t label_global_offset;
    char *label;
    size_t label_len;
    size_t common;
    int cmp;

    if (record->label_bytes > (uint64_t) SIZE_MAX ||
        !psql_bm25s_bm25v_range_valid(
            labels_bytes,
            record->label_offset,
            record->label_bytes) ||
        !psql_bm25s_bm25v_add_u64(
            labels_offset,
            record->label_offset,
            &label_local_offset) ||
        !psql_bm25s_bm25v_add_u64(
            section_global_offset,
            label_local_offset,
            &label_global_offset))
    {
        ereport(ERROR, (errmsg("BM25VC1 label range is invalid")));
    }

    label_len = (size_t) record->label_bytes;
    label = palloc(psql_bm25s_bm25v_alloc_size(
        record->label_bytes,
        "BM25VC1 label compare"
    ));
    psql_bm25s_bm25v_read_index_range(
        indexRelation,
        directory,
        label_global_offset,
        record->label_bytes,
        label
    );
    common = Min(label_len, target_len);
    cmp = common > 0 ? memcmp(label, target, common) : 0;
    pfree(label);
    if (cmp != 0)
    {
        return cmp;
    }
    if (label_len < target_len)
    {
        return -1;
    }
    if (label_len > target_len)
    {
        return 1;
    }
    return 0;
}

static bool
psql_bm25s_bm25v_find_block_stream_label(
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    uint64_t section_global_offset,
    uint64_t label_records_offset,
    uint64_t labels_offset,
    uint64_t labels_bytes,
    uint64_t streams_bytes,
    uint64_t label_count,
    const char *target,
    size_t target_len,
    psql_bm25s_bm25v_field_term_block_stream_label_record *found
)
{
    uint64_t left = 0;
    uint64_t right = label_count;

    while (left < right)
    {
        uint64_t mid = left + ((right - left) / 2);
        psql_bm25s_bm25v_field_term_block_stream_label_record record;
        int cmp;

        psql_bm25s_bm25v_read_block_stream_label_record(
            indexRelation,
            directory,
            section_global_offset,
            label_records_offset,
            mid,
            &record
        );
        cmp = psql_bm25s_bm25v_compare_block_stream_label(
            indexRelation,
            directory,
            section_global_offset,
            labels_offset,
            labels_bytes,
            &record,
            target,
            target_len
        );
        if (cmp == 0)
        {
            if (!psql_bm25s_bm25v_range_valid(
                    streams_bytes,
                    record.stream_offset,
                    record.stream_bytes))
            {
                ereport(ERROR, (errmsg("BM25VC1 stream range is invalid")));
            }
            *found = record;
            return true;
        }
        if (cmp < 0)
        {
            left = mid + 1;
        }
        else
        {
            right = mid;
        }
    }
    return false;
}

static bool
psql_bm25s_bm25v_decode_field_term_block_stream_query_stats(
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    const psql_bm25s_bm25v_segment_view *segment,
    char **query_labels,
    int query_label_count,
    psql_bm25s_bm25v_field_term_block_stream_stats *stats,
    psql_bm25s_bm25v_score_source *score_source,
    psql_bm25s_bm25v_row_float_cache *vector_upper_cache,
    uint64_t *vector_upper_cache_hits,
    uint64_t *vector_upper_cache_misses,
    psql_bm25s_bm25v_row_upper_prefetch_stats *vector_upper_prefetch_stats,
    uint64_t prefetch_max_rows,
    bool prefetch_vector_upper,
    bool force_prefetch_cap,
    bool collect_timing
)
{
    uint64_t section_global_offset;
    uint64_t section_bytes;
    uint8_t header[PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_HEADER_BYTES];
    uint32_t block_rows;
    uint64_t label_count;
    uint64_t block_ref_count;
    uint64_t label_records_offset;
    uint64_t labels_offset;
    uint64_t labels_bytes;
    uint64_t streams_offset;
    uint64_t streams_bytes;
    uint64_t total_bytes;
    uint64_t label_records_bytes;
    uint64_t expected_labels_offset;
    uint64_t expected_streams_offset;
    uint64_t expected_total_bytes;
    uint64_t *prefetch_rows = NULL;
    uint64_t prefetch_row_count = 0;
    uint64_t prefetch_row_capacity = 0;
    uint64_t *prefetch_row_seen = NULL;
    bool prefetch_rows_enabled = prefetch_vector_upper;
    bool stream_prefetched = false;
    instr_time phase_start;

    memset(stats, 0, sizeof(*stats));
    stats->query_label_count = query_label_count > 0 ?
        (uint64_t) query_label_count : 0;
    if (query_labels == NULL || query_label_count <= 0)
    {
        return false;
    }
    if (!psql_bm25s_bm25v_locate_index_shard_forest_section(
            indexRelation,
            directory,
            segment,
            PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_MAGIC,
            &section_global_offset,
            &section_bytes))
    {
        return false;
    }
    if (prefetch_rows_enabled &&
        (score_source == NULL ||
         vector_upper_cache == NULL ||
         prefetch_max_rows == 0 ||
         score_source->vector_weight <= 0.0f))
    {
        prefetch_rows_enabled = false;
    }
    if (prefetch_max_rows >
        PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_PREFETCH_MAX_ROWS)
    {
        prefetch_max_rows =
            PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_PREFETCH_MAX_ROWS;
    }
    stats->prefetch_row_cap = prefetch_rows_enabled ? prefetch_max_rows : 0;
    if (prefetch_rows_enabled)
    {
        uint64_t slot_bytes;

        if (!psql_bm25s_bm25v_mul_u64(
                PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_PREFETCH_SEEN_SLOTS,
                sizeof(*prefetch_row_seen),
                &slot_bytes))
        {
            ereport(ERROR, (errmsg("BM25VC1 prefetch row set overflows")));
        }
        prefetch_row_seen = palloc(psql_bm25s_bm25v_alloc_size(
            slot_bytes,
            "BM25VC1 prefetch row set"
        ));
        for (uint64_t slot = 0;
             slot < PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_PREFETCH_SEEN_SLOTS;
             slot++)
        {
            prefetch_row_seen[slot] = UINT64_MAX;
        }
    }
    if (collect_timing)
    {
        INSTR_TIME_SET_CURRENT(phase_start);
    }
    if (section_bytes <
        PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_HEADER_BYTES)
    {
        ereport(ERROR, (errmsg("BM25VC1 section is too small")));
    }
    psql_bm25s_bm25v_read_index_range(
        indexRelation,
        directory,
        section_global_offset,
        PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_HEADER_BYTES,
        header
    );
    if (memcmp(
            header,
            PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_MAGIC,
            8) != 0 ||
        psql_bm25s_bm25v_read_u32_le(header + 8) !=
            PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_VERSION ||
        psql_bm25s_bm25v_read_u32_le(header + 12) !=
            PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_HEADER_BYTES ||
        psql_bm25s_bm25v_read_u32_le(header + 16) !=
            PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_LABEL_BYTES)
    {
        ereport(ERROR, (errmsg("unsupported BM25VC1 section header")));
    }
    block_rows = psql_bm25s_bm25v_read_u32_le(header + 20);
    label_count = psql_bm25s_bm25v_read_u64_le(header + 24);
    block_ref_count = psql_bm25s_bm25v_read_u64_le(header + 32);
    label_records_offset = psql_bm25s_bm25v_read_u64_le(header + 40);
    labels_offset = psql_bm25s_bm25v_read_u64_le(header + 48);
    labels_bytes = psql_bm25s_bm25v_read_u64_le(header + 56);
    streams_offset = psql_bm25s_bm25v_read_u64_le(header + 64);
    streams_bytes = psql_bm25s_bm25v_read_u64_le(header + 72);
    total_bytes = psql_bm25s_bm25v_read_u64_le(header + 80);

    if (block_rows == 0 || block_rows > 64 || total_bytes != section_bytes)
    {
        ereport(ERROR, (errmsg("BM25VC1 section layout is invalid")));
    }
    if (!psql_bm25s_bm25v_mul_u64(
            label_count,
            PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_LABEL_BYTES,
            &label_records_bytes) ||
        !psql_bm25s_bm25v_add_u64(
            PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_HEADER_BYTES,
            label_records_bytes,
            &expected_labels_offset) ||
        !psql_bm25s_bm25v_add_u64(
            expected_labels_offset,
            labels_bytes,
            &expected_streams_offset) ||
        !psql_bm25s_bm25v_add_u64(
            expected_streams_offset,
            streams_bytes,
            &expected_total_bytes))
    {
        ereport(ERROR, (errmsg("BM25VC1 section layout overflows")));
    }
    if (label_records_offset !=
            PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_HEADER_BYTES ||
        labels_offset != expected_labels_offset ||
        streams_offset != expected_streams_offset ||
        expected_total_bytes != total_bytes ||
        !psql_bm25s_bm25v_range_valid(
            section_bytes,
            label_records_offset,
            label_records_bytes) ||
        !psql_bm25s_bm25v_range_valid(
            section_bytes,
            labels_offset,
            labels_bytes) ||
        !psql_bm25s_bm25v_range_valid(
            section_bytes,
            streams_offset,
            streams_bytes))
    {
        ereport(ERROR, (errmsg("BM25VC1 section offsets are invalid")));
    }

    stats->section_label_count = label_count;
    for (int label_index = 0; label_index < query_label_count; label_index++)
    {
        psql_bm25s_bm25v_field_term_block_stream_label_record record;
        const char *query_label;
        size_t query_label_len;

        if (psql_bm25s_bm25v_query_label_seen_before(
                query_labels,
                label_index))
        {
            continue;
        }
        query_label = query_labels[label_index];
        query_label_len = strlen(query_label);
        if (!psql_bm25s_bm25v_find_block_stream_label(
                indexRelation,
                directory,
                section_global_offset,
                label_records_offset,
                labels_offset,
                labels_bytes,
                streams_bytes,
                label_count,
                query_label,
                query_label_len,
                &record))
        {
            continue;
        }

        stats->matched_label_count++;
        stats->block_ref_count += record.block_ref_count;
        stats->decoded_stream_bytes += record.stream_bytes;
        if (prefetch_rows_enabled && !force_prefetch_cap)
        {
            if (psql_bm25s_bm25v_stream_dynamic_budget_exceeded(
                    stats,
                    prefetch_max_rows))
            {
                stats->prefetch_over_cap = 1;
                stats->prefetch_row_count = prefetch_row_count;
                prefetch_rows_enabled = false;
                if (prefetch_rows != NULL)
                {
                    pfree(prefetch_rows);
                    prefetch_rows = NULL;
                }
                prefetch_row_count = 0;
                prefetch_row_capacity = 0;
            }
        }
        if (record.stream_bytes > 0)
        {
            uint64_t stream_global_offset;
            uint64_t stream_local_offset;
            uint64_t pos = 0;
            uint64_t previous_block = UINT64_MAX;
            uint8_t *stream = NULL;

            if (!psql_bm25s_bm25v_add_u64(
                    streams_offset,
                    record.stream_offset,
                    &stream_local_offset) ||
                !psql_bm25s_bm25v_add_u64(
                    section_global_offset,
                    stream_local_offset,
                    &stream_global_offset))
            {
                ereport(ERROR, (errmsg("BM25VC1 stream range overflows")));
            }
            stream = psql_bm25s_bm25v_read_index_range_alloc(
                indexRelation,
                directory,
                stream_global_offset,
                record.stream_bytes,
                "BM25VC1 query label stream"
            );
            for (uint64_t ref_index = 0;
                 ref_index < record.block_ref_count;
                 ref_index++)
            {
                uint64_t delta;
                uint64_t bitmap;
                uint64_t block_id;
                uint64_t block_start;
                uint64_t valid_bits;

                pos = psql_bm25s_bm25v_read_uvarint_blob(
                    stream,
                    pos,
                    record.stream_bytes,
                    &delta
                );
                pos = psql_bm25s_bm25v_read_uvarint_blob(
                    stream,
                    pos,
                    record.stream_bytes,
                    &bitmap
                );
                if (delta == 0 || bitmap == 0)
                {
                    ereport(ERROR, (errmsg("BM25VC1 stream record invalid")));
                }
                if (previous_block == UINT64_MAX)
                {
                    block_id = delta - 1;
                }
                else if (!psql_bm25s_bm25v_add_u64(
                            previous_block,
                            delta,
                            &block_id))
                {
                    ereport(ERROR, (errmsg("BM25VC1 block id overflows")));
                }
                if (block_id > UINT64_MAX / block_rows)
                {
                    ereport(ERROR, (errmsg("BM25VC1 block range overflows")));
                }
                block_start = block_id * block_rows;
                if (block_start >= segment->base_records)
                {
                    ereport(ERROR, (errmsg("BM25VC1 block id is invalid")));
                }
                valid_bits = Min(
                    (uint64_t) block_rows,
                    segment->base_records - block_start
                );
                if (valid_bits < 64 && (bitmap >> valid_bits) != 0)
                {
                    ereport(ERROR, (errmsg("BM25VC1 bitmap is invalid")));
                }
                if (prefetch_rows_enabled)
                {
                    for (uint64_t bit = 0; bit < valid_bits; bit++)
                    {
                        uint64_t row;
                        bool row_seen;

                        if ((bitmap & (UINT64_C(1) << bit)) == 0)
                        {
                            continue;
                        }
                        row = block_start + bit;
                        if (!psql_bm25s_bm25v_row_set_seen_or_insert(
                                prefetch_row_seen,
                                PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_PREFETCH_SEEN_SLOTS,
                                row,
                                prefetch_row_count <
                                    prefetch_max_rows,
                                &row_seen) ||
                            (!row_seen &&
                             prefetch_row_count >= prefetch_max_rows))
                        {
                            stats->prefetch_over_cap = 1;
                            stats->prefetch_row_count = prefetch_row_count;
                            prefetch_rows_enabled = false;
                            if (prefetch_rows != NULL)
                            {
                                pfree(prefetch_rows);
                                prefetch_rows = NULL;
                            }
                            prefetch_row_count = 0;
                            prefetch_row_capacity = 0;
                            break;
                        }
                        if (row_seen)
                        {
                            continue;
                        }
                        psql_bm25s_bm25v_row_list_append(
                            &prefetch_rows,
                            &prefetch_row_count,
                            &prefetch_row_capacity,
                            row
                        );
                        stats->prefetch_row_count = prefetch_row_count;
                    }
                }
                previous_block = block_id;
                stats->decoded_block_ref_count++;
            }
            if (pos != record.stream_bytes)
            {
                ereport(ERROR, (errmsg("BM25VC1 stream has trailing data")));
            }
            pfree(stream);
        }
    }
    if (stats->decoded_block_ref_count > block_ref_count)
    {
        ereport(ERROR, (errmsg("BM25VC1 decoded refs exceed section refs")));
    }
    if (collect_timing)
    {
        stats->decode_ms = psql_bm25s_bm25v_elapsed_ms(phase_start);
    }
    if (prefetch_rows_enabled && prefetch_row_count > 0)
    {
        psql_bm25s_bm25v_prefetch_vector_upper_rows(
            score_source,
            prefetch_rows,
            prefetch_row_count,
            vector_upper_cache,
            vector_upper_cache_hits,
            vector_upper_cache_misses,
            vector_upper_prefetch_stats,
            collect_timing,
            false
        );
        stream_prefetched = true;
    }
    if (prefetch_rows != NULL)
    {
        pfree(prefetch_rows);
    }
    if (prefetch_row_seen != NULL)
    {
        pfree(prefetch_row_seen);
    }
    return stream_prefetched;
}

static uint32_t
psql_bm25s_bm25v_vector_pq_read_code(
    const uint8_t *ptr,
    uint32_t width
)
{
    uint32_t value = 0;

    memcpy(&value, ptr, width);
    return value;
}

static void
psql_bm25s_bm25v_vector_pq_source_finish(
    psql_bm25s_bm25v_vector_pq_source *source
)
{
    if (source->section != NULL)
    {
        pfree(source->section);
        source->section = NULL;
    }
}

static void
psql_bm25s_bm25v_vector_pq_source_init(
    psql_bm25s_bm25v_vector_pq_source *source,
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    const psql_bm25s_bm25v_segment_view *segment
)
{
    uint64_t section_global_offset;
    uint64_t section_bytes;
    uint64_t codebook_bytes;
    uint64_t codes_bytes;
    uint64_t subvector_width;
    uint64_t expected_codes_offset;
    uint64_t expected_total_bytes;

    memset(source, 0, sizeof(*source));
    if (!psql_bm25s_bm25v_locate_index_shard_forest_section(
            indexRelation,
            directory,
            segment,
            PSQL_BM25S_BM25V_VECTOR_PQ_MAGIC,
            &section_global_offset,
            &section_bytes))
    {
        ereport(ERROR, (errmsg("BM25v generation has no BM25VP1 vector PQ")));
    }
    source->section = psql_bm25s_bm25v_read_index_range_alloc(
        indexRelation,
        directory,
        section_global_offset,
        section_bytes,
        "BM25v vector PQ metadata"
    );
    source->section_bytes = section_bytes;
    if (section_bytes < PSQL_BM25S_BM25V_VECTOR_PQ_HEADER_BYTES ||
        memcmp(source->section, PSQL_BM25S_BM25V_VECTOR_PQ_MAGIC, 8) != 0 ||
        psql_bm25s_bm25v_read_u32_le(source->section + 8) !=
            PSQL_BM25S_BM25V_VECTOR_PQ_VERSION ||
        psql_bm25s_bm25v_read_u32_le(source->section + 12) !=
            PSQL_BM25S_BM25V_VECTOR_PQ_HEADER_BYTES ||
        psql_bm25s_bm25v_read_u32_le(source->section + 32) !=
            PSQL_BM25S_BM25V_VECTOR_PQ_METRIC_L2)
    {
        ereport(ERROR, (errmsg("unsupported BM25VP1 vector PQ header")));
    }
    source->dimensions = psql_bm25s_bm25v_read_u32_le(source->section + 16);
    source->subvector_count =
        psql_bm25s_bm25v_read_u32_le(source->section + 20);
    source->centroid_count =
        psql_bm25s_bm25v_read_u32_le(source->section + 24);
    source->code_dtype_bytes =
        psql_bm25s_bm25v_read_u32_le(source->section + 28);
    source->row_count = psql_bm25s_bm25v_read_u64_le(source->section + 40);
    source->codebook_offset =
        psql_bm25s_bm25v_read_u64_le(source->section + 48);
    source->codes_offset =
        psql_bm25s_bm25v_read_u64_le(source->section + 64);

    if (source->row_count != segment->base_records ||
        source->dimensions != segment->dimensions ||
        source->dimensions == 0 ||
        source->subvector_count == 0 ||
        source->dimensions % source->subvector_count != 0 ||
        source->centroid_count == 0 ||
        (source->code_dtype_bytes != 1 &&
            source->code_dtype_bytes != 2 &&
            source->code_dtype_bytes != 4))
    {
        ereport(ERROR, (errmsg("invalid BM25VP1 vector PQ shape")));
    }
    subvector_width = source->dimensions / source->subvector_count;
    if (!psql_bm25s_bm25v_mul_u64(
            source->subvector_count,
            source->centroid_count,
            &codebook_bytes) ||
        !psql_bm25s_bm25v_mul_u64(
            codebook_bytes,
            subvector_width,
            &codebook_bytes) ||
        !psql_bm25s_bm25v_mul_u64(
            codebook_bytes,
            sizeof(float),
            &codebook_bytes) ||
        !psql_bm25s_bm25v_mul_u64(
            source->row_count,
            source->subvector_count,
            &codes_bytes) ||
        !psql_bm25s_bm25v_mul_u64(
            codes_bytes,
            source->code_dtype_bytes,
            &codes_bytes) ||
        !psql_bm25s_bm25v_add_u64(
            source->codebook_offset,
            codebook_bytes,
            &expected_codes_offset) ||
        !psql_bm25s_bm25v_add_u64(
            source->codes_offset,
            codes_bytes,
            &expected_total_bytes))
    {
        ereport(ERROR, (errmsg("BM25VP1 vector PQ layout overflows")));
    }
    if (source->codebook_offset != PSQL_BM25S_BM25V_VECTOR_PQ_HEADER_BYTES ||
        psql_bm25s_bm25v_read_u64_le(source->section + 56) !=
            codebook_bytes ||
        source->codes_offset != expected_codes_offset ||
        psql_bm25s_bm25v_read_u64_le(source->section + 72) != codes_bytes ||
        psql_bm25s_bm25v_read_u64_le(source->section + 80) != section_bytes ||
        expected_total_bytes != section_bytes)
    {
        ereport(ERROR, (errmsg("non-canonical BM25VP1 vector PQ layout")));
    }
}

static float
psql_bm25s_bm25v_vector_pq_lut_squared_distance(
    const psql_bm25s_bm25v_vector_pq_source *source,
    const float *query_lut,
    uint64_t row
)
{
    uint64_t row_code_offset = source->codes_offset +
        row * source->subvector_count * source->code_dtype_bytes;
    double squared = 0.0;

    for (uint32_t subspace = 0;
         subspace < source->subvector_count;
         subspace++)
    {
        const uint8_t *code_ptr = source->section + row_code_offset +
            (uint64_t) subspace * source->code_dtype_bytes;
        uint32_t code = psql_bm25s_bm25v_vector_pq_read_code(
            code_ptr,
            source->code_dtype_bytes
        );

        if (code >= source->centroid_count)
        {
            ereport(ERROR, (errmsg("BM25VP1 code references missing centroid")));
        }
        squared += query_lut[
            (uint64_t) subspace * source->centroid_count + code
        ];
    }
    return (float) squared;
}

static float *
psql_bm25s_bm25v_vector_pq_build_query_lut(
    const psql_bm25s_bm25v_vector_pq_source *source,
    const float *query
)
{
    uint32_t subvector_width = source->dimensions / source->subvector_count;
    uint64_t lut_count;
    uint64_t lut_bytes;
    float *query_lut;

    if (!psql_bm25s_bm25v_mul_u64(
            source->subvector_count,
            source->centroid_count,
            &lut_count) ||
        !psql_bm25s_bm25v_mul_u64(lut_count, sizeof(float), &lut_bytes))
    {
        ereport(ERROR, (errmsg("BM25VP1 query lookup table overflows")));
    }
    query_lut = palloc(psql_bm25s_bm25v_alloc_size(
        lut_bytes,
        "BM25v vector PQ query lookup table"
    ));
    for (uint32_t subspace = 0;
         subspace < source->subvector_count;
         subspace++)
    {
        for (uint32_t centroid_id = 0;
             centroid_id < source->centroid_count;
             centroid_id++)
        {
            uint64_t centroid_offset = source->codebook_offset +
                (((uint64_t) subspace * source->centroid_count +
                  centroid_id) * subvector_width * sizeof(float));
            double squared = 0.0;

            for (uint32_t dim = 0; dim < subvector_width; dim++)
            {
                uint32_t query_dim = subspace * subvector_width + dim;
                float centroid = psql_bm25s_bm25v_read_f32_le(
                    source->section + centroid_offset +
                    (uint64_t) dim * sizeof(float)
                );
                double delta = (double) centroid - (double) query[query_dim];

                squared += delta * delta;
            }
            query_lut[
                (uint64_t) subspace * source->centroid_count + centroid_id
            ] = (float) squared;
        }
    }
    return query_lut;
}

static psql_bm25s_bm25v_source_order_item *
psql_bm25s_bm25v_build_vector_pq_order(
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    const psql_bm25s_bm25v_segment_view *segment,
    const float *query,
    char **query_labels,
    int query_label_count,
    psql_bm25s_bm25v_doc_id_reader *doc_ids,
    uint64_t max_items,
    uint64_t *source_count_out,
    uint64_t *count_out,
    uint64_t *scanned_rows_out,
    uint64_t *scan_ranges_out,
    uint64_t *label_matched_ranges_out
)
{
    psql_bm25s_bm25v_vector_pq_source source;
    psql_bm25s_bm25v_source_scan_range *scan_ranges = NULL;
    psql_bm25s_bm25v_source_order_item *order;
    float *query_lut;
    uint64_t order_limit;
    uint64_t order_bytes;
    uint64_t scan_range_count = 0;
    uint64_t selected_scan_rows = 0;
    uint64_t scan_budget;
    size_t order_count = 0;

    psql_bm25s_bm25v_vector_pq_source_init(
        &source,
        indexRelation,
        directory,
        segment
    );
    *source_count_out = segment->base_records;
    *scanned_rows_out = segment->base_records;
    *scan_ranges_out = 0;
    *label_matched_ranges_out = 0;
    order_limit = Min(max_items, segment->base_records);
    if (order_limit == 0)
    {
        *count_out = 0;
        psql_bm25s_bm25v_vector_pq_source_finish(&source);
        return NULL;
    }
    if (!psql_bm25s_bm25v_mul_u64(
            order_limit,
            sizeof(*order),
            &order_bytes))
    {
        *scanned_rows_out = 0;
        *scan_ranges_out = 0;
        *label_matched_ranges_out = 0;
        psql_bm25s_bm25v_vector_pq_source_finish(&source);
        ereport(ERROR, (errmsg("BM25v source-union vector order overflows")));
    }
    order = palloc(psql_bm25s_bm25v_alloc_size(
        order_bytes,
        "BM25v source-union vector order"
    ));
    query_lut = psql_bm25s_bm25v_vector_pq_build_query_lut(&source, query);
    scan_budget = psql_bm25s_bm25v_vector_pq_shortlist_budget(
        order_limit,
        segment->base_records
    );
    scan_ranges = psql_bm25s_bm25v_build_vector_pq_scan_ranges(
        indexRelation,
        directory,
        segment,
        query,
        query_labels,
        query_label_count,
        scan_budget,
        &scan_range_count,
        &selected_scan_rows,
        label_matched_ranges_out
    );
    if (scan_ranges != NULL)
    {
        *scanned_rows_out = selected_scan_rows;
        *scan_ranges_out = scan_range_count;
        for (uint64_t range_index = 0; range_index < scan_range_count;
            range_index++)
        {
            uint64_t start = scan_ranges[range_index].row_start;
            uint64_t end;

            if (!psql_bm25s_bm25v_add_u64(
                    start,
                    scan_ranges[range_index].row_count,
                    &end) ||
                end > segment->base_records)
            {
                pfree(scan_ranges);
                pfree(query_lut);
                psql_bm25s_bm25v_vector_pq_source_finish(&source);
                ereport(
                    ERROR,
                    (errmsg("BM25v source-union scan range is invalid"))
                );
            }
            for (uint64_t row = start; row < end; row++)
            {
                float squared_distance =
                    psql_bm25s_bm25v_vector_pq_lut_squared_distance(
                        &source,
                        query_lut,
                        row
                    );

                psql_bm25s_bm25v_source_heap_offer(
                    order,
                    &order_count,
                    (size_t) order_limit,
                    (psql_bm25s_bm25v_source_order_item) {
                        .row = row,
                        .doc_id =
                            psql_bm25s_bm25v_doc_id_reader_get(doc_ids, row),
                        .value = squared_distance,
                    },
                    true
                );
            }
        }
        pfree(scan_ranges);
    }
    else
    {
        for (uint64_t row = 0; row < segment->base_records; row++)
        {
            float squared_distance =
                psql_bm25s_bm25v_vector_pq_lut_squared_distance(
                    &source,
                    query_lut,
                    row
                );

            psql_bm25s_bm25v_source_heap_offer(
                order,
                &order_count,
                (size_t) order_limit,
                (psql_bm25s_bm25v_source_order_item) {
                    .row = row,
                    .doc_id =
                        psql_bm25s_bm25v_doc_id_reader_get(doc_ids, row),
                    .value = squared_distance,
                },
                true
            );
        }
    }
    qsort(
        order,
        order_count,
        sizeof(*order),
        psql_bm25s_bm25v_source_vector_cmp
    );
    *count_out = order_count;
    pfree(query_lut);
    psql_bm25s_bm25v_vector_pq_source_finish(&source);
    return order;
}

static void
psql_bm25s_bm25v_score_source_init_array(
    psql_bm25s_bm25v_score_source *source,
    const float *row_scores,
    uint64_t score_count
)
{
    memset(source, 0, sizeof(*source));
    source->kind = PSQL_BM25S_BM25V_SCORE_SOURCE_ARRAY;
    source->array_scores = row_scores;
    source->score_count = score_count;
}

static void
psql_bm25s_bm25v_score_source_init_index_table(
    psql_bm25s_bm25v_score_source *source,
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    const psql_bm25s_bm25v_segment_view *segment
)
{
    uint64_t section_global_offset;
    uint64_t section_bytes;
    uint64_t score_count;
    uint64_t scores_offset;
    uint64_t total_bytes;
    uint64_t score_bytes;
    uint64_t scores_end;
    uint8_t header[PSQL_BM25S_BM25V_SCORE_TABLE_HEADER_BYTES];

    memset(source, 0, sizeof(*source));
    if (!psql_bm25s_bm25v_locate_index_shard_forest_section(
            indexRelation,
            directory,
            segment,
            PSQL_BM25S_BM25V_SCORE_TABLE_MAGIC,
            &section_global_offset,
            &section_bytes))
    {
        ereport(ERROR, (errmsg("BM25v generation has no BM25VS1 score table")));
    }
    psql_bm25s_bm25v_read_index_range(
        indexRelation,
        directory,
        section_global_offset,
        PSQL_BM25S_BM25V_SCORE_TABLE_HEADER_BYTES,
        header
    );
    if (memcmp(header, PSQL_BM25S_BM25V_SCORE_TABLE_MAGIC, 8) != 0)
    {
        ereport(ERROR, (errmsg("invalid BM25v score table metadata magic")));
    }
    if (
        psql_bm25s_bm25v_read_u32_le(header + 8) !=
            PSQL_BM25S_BM25V_SCORE_TABLE_VERSION ||
        psql_bm25s_bm25v_read_u32_le(header + 12) !=
            PSQL_BM25S_BM25V_SCORE_TABLE_HEADER_BYTES)
    {
        ereport(
            ERROR,
            (errmsg("unsupported BM25v score table metadata version/header"))
        );
    }

    score_count = psql_bm25s_bm25v_read_u64_le(header + 16);
    scores_offset = psql_bm25s_bm25v_read_u64_le(header + 24);
    total_bytes = psql_bm25s_bm25v_read_u64_le(header + 32);
    if (score_count != segment->base_records ||
        total_bytes != section_bytes ||
        scores_offset != PSQL_BM25S_BM25V_SCORE_TABLE_HEADER_BYTES ||
        !psql_bm25s_bm25v_mul_u64(score_count, sizeof(float), &score_bytes) ||
        !psql_bm25s_bm25v_add_u64(scores_offset, score_bytes, &scores_end) ||
        scores_end != total_bytes)
    {
        ereport(ERROR, (errmsg("BM25v score table header is invalid")));
    }
    if (!psql_bm25s_bm25v_add_u64(
            section_global_offset,
            scores_offset,
            &source->scores_global_offset))
    {
        ereport(ERROR, (errmsg("BM25v score table range is invalid")));
    }

    source->kind = PSQL_BM25S_BM25V_SCORE_SOURCE_INDEX_TABLE;
    source->indexRelation = indexRelation;
    source->directory = directory;
    source->score_count = score_count;
}

static bool
psql_bm25s_bm25v_score_source_try_init_vector_rq_affine(
    psql_bm25s_bm25v_score_source *source,
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    const psql_bm25s_bm25v_segment_view *segment
)
{
    uint64_t section_global_offset;
    uint64_t section_bytes;
    uint64_t row_count;
    uint64_t mins_offset;
    uint64_t mins_bytes;
    uint64_t scales_offset;
    uint64_t scales_bytes;
    uint64_t errors_offset;
    uint64_t errors_bytes;
    uint64_t codes_offset;
    uint64_t codes_bytes;
    uint64_t total_bytes;
    uint64_t scalar_bytes;
    uint64_t code_bytes;
    uint8_t header[PSQL_BM25S_BM25V_VECTOR_RQ_AFFINE_HEADER_BYTES];

    if (!psql_bm25s_bm25v_locate_index_shard_forest_section(
            indexRelation,
            directory,
            segment,
            PSQL_BM25S_BM25V_VECTOR_RQ_AFFINE_MAGIC,
            &section_global_offset,
            &section_bytes))
    {
        return false;
    }
    if (section_bytes < PSQL_BM25S_BM25V_VECTOR_RQ_AFFINE_HEADER_BYTES)
    {
        ereport(ERROR, (errmsg("BM25VP2 RQ-affine section is too small")));
    }
    psql_bm25s_bm25v_read_index_range(
        indexRelation,
        directory,
        section_global_offset,
        PSQL_BM25S_BM25V_VECTOR_RQ_AFFINE_HEADER_BYTES,
        header
    );
    row_count = psql_bm25s_bm25v_read_u64_le(header + 36);
    mins_offset = psql_bm25s_bm25v_read_u64_le(header + 44);
    mins_bytes = psql_bm25s_bm25v_read_u64_le(header + 52);
    scales_offset = psql_bm25s_bm25v_read_u64_le(header + 60);
    scales_bytes = psql_bm25s_bm25v_read_u64_le(header + 68);
    errors_offset = psql_bm25s_bm25v_read_u64_le(header + 76);
    errors_bytes = psql_bm25s_bm25v_read_u64_le(header + 84);
    codes_offset = psql_bm25s_bm25v_read_u64_le(header + 92);
    codes_bytes = psql_bm25s_bm25v_read_u64_le(header + 100);
    total_bytes = psql_bm25s_bm25v_read_u64_le(header + 108);

    if (memcmp(header, PSQL_BM25S_BM25V_VECTOR_RQ_AFFINE_MAGIC, 8) != 0 ||
        psql_bm25s_bm25v_read_u32_le(header + 8) !=
            PSQL_BM25S_BM25V_VECTOR_RQ_AFFINE_VERSION ||
        psql_bm25s_bm25v_read_u32_le(header + 12) !=
            PSQL_BM25S_BM25V_VECTOR_RQ_AFFINE_HEADER_BYTES ||
        psql_bm25s_bm25v_read_u32_le(header + 16) != segment->dimensions ||
        psql_bm25s_bm25v_read_u32_le(header + 20) !=
            PSQL_BM25S_BM25V_VECTOR_RQ_AFFINE_CODE_DTYPE_UINT8 ||
        psql_bm25s_bm25v_read_u32_le(header + 24) !=
            PSQL_BM25S_BM25V_VECTOR_RQ_AFFINE_SCALAR_DTYPE_FLOAT32 ||
        psql_bm25s_bm25v_read_u32_le(header + 28) !=
            PSQL_BM25S_BM25V_VECTOR_RQ_AFFINE_METRIC_L2 ||
        psql_bm25s_bm25v_read_u32_le(header + 32) != 0 ||
        row_count != segment->base_records)
    {
        ereport(ERROR, (errmsg("unsupported BM25VP2 RQ-affine header")));
    }
    if (!psql_bm25s_bm25v_mul_u64(
            row_count,
            sizeof(float),
            &scalar_bytes) ||
        !psql_bm25s_bm25v_mul_u64(
            row_count,
            segment->dimensions,
            &code_bytes))
    {
        ereport(ERROR, (errmsg("BM25VP2 RQ-affine layout overflows")));
    }
    if (mins_offset != PSQL_BM25S_BM25V_VECTOR_RQ_AFFINE_HEADER_BYTES ||
        mins_bytes != scalar_bytes ||
        scales_offset != mins_offset + mins_bytes ||
        scales_bytes != scalar_bytes ||
        errors_offset != scales_offset + scales_bytes ||
        errors_bytes != scalar_bytes ||
        codes_offset != errors_offset + errors_bytes ||
        codes_bytes != code_bytes ||
        total_bytes != section_bytes ||
        total_bytes != codes_offset + codes_bytes ||
        !psql_bm25s_bm25v_range_valid(section_bytes, mins_offset,
            mins_bytes) ||
        !psql_bm25s_bm25v_range_valid(section_bytes, scales_offset,
            scales_bytes) ||
        !psql_bm25s_bm25v_range_valid(section_bytes, errors_offset,
            errors_bytes) ||
        !psql_bm25s_bm25v_range_valid(section_bytes, codes_offset,
            codes_bytes) ||
        !psql_bm25s_bm25v_add_u64(
            section_global_offset,
            mins_offset,
            &source->vector_rq_mins_global_offset) ||
        !psql_bm25s_bm25v_add_u64(
            section_global_offset,
            scales_offset,
            &source->vector_rq_scales_global_offset) ||
        !psql_bm25s_bm25v_add_u64(
            section_global_offset,
            errors_offset,
            &source->vector_rq_errors_global_offset) ||
        !psql_bm25s_bm25v_add_u64(
            section_global_offset,
            codes_offset,
            &source->vector_rq_codes_global_offset))
    {
        ereport(ERROR, (errmsg("non-canonical BM25VP2 RQ-affine layout")));
    }
    source->vector_rq_code_bytes_per_record = segment->dimensions;
    source->has_vector_rq_affine = true;
    return true;
}

static bool
psql_bm25s_bm25v_score_source_try_init_vector_affine_quant(
    psql_bm25s_bm25v_score_source *source,
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    const psql_bm25s_bm25v_segment_view *segment
)
{
    uint64_t section_global_offset;
    uint64_t section_bytes;
    uint64_t row_count;
    uint64_t mins_offset;
    uint64_t mins_bytes;
    uint64_t scales_offset;
    uint64_t scales_bytes;
    uint64_t errors_offset;
    uint64_t errors_bytes;
    uint64_t codes_offset;
    uint64_t codes_bytes;
    uint64_t total_bytes;
    uint64_t scalar_bytes;
    uint64_t code_bytes;
    uint32_t code_bits;
    uint32_t code_bytes_per_record;
    uint8_t header[PSQL_BM25S_BM25V_VECTOR_AFFINE_QUANT_HEADER_BYTES];

    if (!psql_bm25s_bm25v_locate_index_shard_forest_section(
            indexRelation,
            directory,
            segment,
            PSQL_BM25S_BM25V_VECTOR_AFFINE_QUANT_MAGIC,
            &section_global_offset,
            &section_bytes))
    {
        return false;
    }
    if (section_bytes < PSQL_BM25S_BM25V_VECTOR_AFFINE_QUANT_HEADER_BYTES)
    {
        ereport(ERROR, (errmsg("BM25VQ1 affine quant section is too small")));
    }
    psql_bm25s_bm25v_read_index_range(
        indexRelation,
        directory,
        section_global_offset,
        PSQL_BM25S_BM25V_VECTOR_AFFINE_QUANT_HEADER_BYTES,
        header
    );
    code_bits = psql_bm25s_bm25v_read_u32_le(header + 20);
    row_count = psql_bm25s_bm25v_read_u64_le(header + 36);
    mins_offset = psql_bm25s_bm25v_read_u64_le(header + 44);
    mins_bytes = psql_bm25s_bm25v_read_u64_le(header + 52);
    scales_offset = psql_bm25s_bm25v_read_u64_le(header + 60);
    scales_bytes = psql_bm25s_bm25v_read_u64_le(header + 68);
    errors_offset = psql_bm25s_bm25v_read_u64_le(header + 76);
    errors_bytes = psql_bm25s_bm25v_read_u64_le(header + 84);
    codes_offset = psql_bm25s_bm25v_read_u64_le(header + 92);
    codes_bytes = psql_bm25s_bm25v_read_u64_le(header + 100);
    total_bytes = psql_bm25s_bm25v_read_u64_le(header + 108);

    if (memcmp(header, PSQL_BM25S_BM25V_VECTOR_AFFINE_QUANT_MAGIC, 8) != 0 ||
        psql_bm25s_bm25v_read_u32_le(header + 8) !=
            PSQL_BM25S_BM25V_VECTOR_AFFINE_QUANT_VERSION ||
        psql_bm25s_bm25v_read_u32_le(header + 12) !=
            PSQL_BM25S_BM25V_VECTOR_AFFINE_QUANT_HEADER_BYTES ||
        psql_bm25s_bm25v_read_u32_le(header + 16) != segment->dimensions ||
        (code_bits != 4 && code_bits != 8) ||
        psql_bm25s_bm25v_read_u32_le(header + 24) !=
            PSQL_BM25S_BM25V_VECTOR_AFFINE_QUANT_SCALAR_DTYPE_FLOAT32 ||
        psql_bm25s_bm25v_read_u32_le(header + 28) !=
            PSQL_BM25S_BM25V_VECTOR_AFFINE_QUANT_METRIC_L2 ||
        psql_bm25s_bm25v_read_u32_le(header + 32) != 0 ||
        row_count != segment->base_records)
    {
        ereport(ERROR, (errmsg("unsupported BM25VQ1 affine quant header")));
    }
    code_bytes_per_record =
        psql_bm25s_bm25v_affine_quant_code_bytes_per_record(
            segment->dimensions,
            code_bits
        );
    if (!psql_bm25s_bm25v_mul_u64(
            row_count,
            sizeof(float),
            &scalar_bytes) ||
        !psql_bm25s_bm25v_mul_u64(
            row_count,
            code_bytes_per_record,
            &code_bytes))
    {
        ereport(ERROR, (errmsg("BM25VQ1 affine quant layout overflows")));
    }
    if (mins_offset != PSQL_BM25S_BM25V_VECTOR_AFFINE_QUANT_HEADER_BYTES ||
        mins_bytes != scalar_bytes ||
        scales_offset != mins_offset + mins_bytes ||
        scales_bytes != scalar_bytes ||
        errors_offset != scales_offset + scales_bytes ||
        errors_bytes != scalar_bytes ||
        codes_offset != errors_offset + errors_bytes ||
        codes_bytes != code_bytes ||
        total_bytes != section_bytes ||
        total_bytes != codes_offset + codes_bytes ||
        !psql_bm25s_bm25v_range_valid(section_bytes, mins_offset,
            mins_bytes) ||
        !psql_bm25s_bm25v_range_valid(section_bytes, scales_offset,
            scales_bytes) ||
        !psql_bm25s_bm25v_range_valid(section_bytes, errors_offset,
            errors_bytes) ||
        !psql_bm25s_bm25v_range_valid(section_bytes, codes_offset,
            codes_bytes) ||
        !psql_bm25s_bm25v_add_u64(
            section_global_offset,
            mins_offset,
            &source->vector_affine_quant_mins_global_offset) ||
        !psql_bm25s_bm25v_add_u64(
            section_global_offset,
            scales_offset,
            &source->vector_affine_quant_scales_global_offset) ||
        !psql_bm25s_bm25v_add_u64(
            section_global_offset,
            errors_offset,
            &source->vector_affine_quant_errors_global_offset) ||
        !psql_bm25s_bm25v_add_u64(
            section_global_offset,
            codes_offset,
            &source->vector_affine_quant_codes_global_offset))
    {
        ereport(ERROR, (errmsg("non-canonical BM25VQ1 affine quant layout")));
    }
    source->vector_affine_quant_code_bits = code_bits;
    source->vector_affine_quant_code_bytes_per_record =
        code_bytes_per_record;
    source->has_vector_affine_quant = true;
    return true;
}

static bool
psql_bm25s_bm25v_score_source_try_init_full_vectors(
    psql_bm25s_bm25v_score_source *source,
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    const psql_bm25s_bm25v_segment_view *segment
)
{
    uint64_t section_global_offset;
    uint64_t section_bytes;
    uint64_t vector_bytes_per_record;
    uint64_t vector_bytes;
    uint64_t vectors_offset;
    uint64_t vectors_bytes;
    uint64_t vectors_end;
    uint64_t total_bytes;
    uint64_t vectors_global_offset;
    uint8_t header[PSQL_BM25S_BM25V_FULL_VECTOR_HEADER_BYTES];

    if (!psql_bm25s_bm25v_locate_index_shard_forest_section(
            indexRelation,
            directory,
            segment,
            PSQL_BM25S_BM25V_FULL_VECTOR_MAGIC,
            &section_global_offset,
            &section_bytes))
    {
        return false;
    }
    if (section_bytes < PSQL_BM25S_BM25V_FULL_VECTOR_HEADER_BYTES)
    {
        ereport(ERROR, (errmsg("BM25VV1 full-vector section is too small")));
    }
    psql_bm25s_bm25v_read_index_range(
        indexRelation,
        directory,
        section_global_offset,
        PSQL_BM25S_BM25V_FULL_VECTOR_HEADER_BYTES,
        header
    );
    if (memcmp(header, PSQL_BM25S_BM25V_FULL_VECTOR_MAGIC, 8) != 0 ||
        psql_bm25s_bm25v_read_u32_le(header + 8) !=
            PSQL_BM25S_BM25V_FULL_VECTOR_VERSION ||
        psql_bm25s_bm25v_read_u32_le(header + 12) !=
            PSQL_BM25S_BM25V_FULL_VECTOR_HEADER_BYTES ||
        psql_bm25s_bm25v_read_u32_le(header + 16) != segment->dimensions ||
        psql_bm25s_bm25v_read_u32_le(header + 20) !=
            PSQL_BM25S_BM25V_FULL_VECTOR_DTYPE_FLOAT32 ||
        psql_bm25s_bm25v_read_u32_le(header + 24) !=
            PSQL_BM25S_BM25V_FULL_VECTOR_METRIC_L2 ||
        psql_bm25s_bm25v_read_u32_le(header + 28) != 0 ||
        psql_bm25s_bm25v_read_u64_le(header + 32) != segment->base_records)
    {
        ereport(ERROR, (errmsg("unsupported BM25VV1 full-vector header")));
    }
    vectors_offset = psql_bm25s_bm25v_read_u64_le(header + 40);
    vectors_bytes = psql_bm25s_bm25v_read_u64_le(header + 48);
    total_bytes = psql_bm25s_bm25v_read_u64_le(header + 56);
    if (!psql_bm25s_bm25v_mul_u64(
            segment->dimensions,
            sizeof(float),
            &vector_bytes_per_record) ||
        !psql_bm25s_bm25v_mul_u64(
            segment->base_records,
            vector_bytes_per_record,
            &vector_bytes) ||
        !psql_bm25s_bm25v_add_u64(
            section_global_offset,
            vectors_offset,
            &vectors_global_offset) ||
        !psql_bm25s_bm25v_add_u64(
            vectors_offset,
            vectors_bytes,
            &vectors_end))
    {
        ereport(ERROR, (errmsg("BM25VV1 full-vector layout overflows")));
    }
    if (vectors_offset != PSQL_BM25S_BM25V_FULL_VECTOR_HEADER_BYTES ||
        vectors_bytes != vector_bytes ||
        total_bytes != section_bytes ||
        vectors_end != total_bytes ||
        !psql_bm25s_bm25v_range_valid(section_bytes, vectors_offset,
            vectors_bytes))
    {
        ereport(ERROR, (errmsg("non-canonical BM25VV1 full-vector layout")));
    }
    source->full_vector_global_offset = vectors_global_offset;
    source->full_vector_bytes = vectors_bytes;
    source->full_vector_bytes_per_record = vector_bytes_per_record;
    source->full_vector_row = palloc(psql_bm25s_bm25v_alloc_size(
        vector_bytes_per_record,
        "BM25v full-vector row"
    ));
    source->has_full_vectors = true;
    return true;
}

static bool
psql_bm25s_bm25v_score_source_try_init_tail_vector_upper(
    psql_bm25s_bm25v_score_source *source,
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    const psql_bm25s_bm25v_segment_view *segment
)
{
    uint64_t section_global_offset;
    uint64_t section_bytes;
    uint64_t record_count;
    uint64_t records_offset;
    uint64_t total_bytes;
    uint64_t record_bytes;
    uint64_t records_bytes;
    uint64_t records_end;
    uint8_t header[PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_HEADER_BYTES];

    if (!psql_bm25s_bm25v_locate_index_shard_forest_section(
            indexRelation,
            directory,
            segment,
            PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_MAGIC,
            &section_global_offset,
            &section_bytes))
    {
        return false;
    }
    if (section_bytes < PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_HEADER_BYTES)
    {
        ereport(ERROR, (errmsg("BM25VU2 vector-upper section is too small")));
    }
    psql_bm25s_bm25v_read_index_range(
        indexRelation,
        directory,
        section_global_offset,
        PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_HEADER_BYTES,
        header
    );
    record_bytes = (uint64_t) psql_bm25s_bm25v_read_u32_le(header + 16);
    record_count = psql_bm25s_bm25v_read_u64_le(header + 44);
    records_offset = psql_bm25s_bm25v_read_u64_le(header + 52);
    total_bytes = psql_bm25s_bm25v_read_u64_le(header + 60);
    if (memcmp(header, PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_MAGIC, 8) != 0 ||
        psql_bm25s_bm25v_read_u32_le(header + 8) !=
            PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_VERSION ||
        psql_bm25s_bm25v_read_u32_le(header + 12) !=
            PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_HEADER_BYTES ||
        psql_bm25s_bm25v_read_u32_le(header + 20) !=
            PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_ROW_HEADER_BYTES ||
        psql_bm25s_bm25v_read_u32_le(header + 24) !=
            segment->code_bytes_per_record ||
        psql_bm25s_bm25v_read_u32_le(header + 28) != segment->dimensions ||
        psql_bm25s_bm25v_read_u32_le(header + 32) != 0 ||
        psql_bm25s_bm25v_read_u64_le(header + 36) != segment->base_records ||
        record_count != segment->base_records)
    {
        ereport(ERROR, (errmsg("unsupported BM25VU2 vector-upper header")));
    }
    if (record_bytes !=
            (uint64_t) PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_ROW_HEADER_BYTES +
            segment->code_bytes_per_record ||
        records_offset != PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_HEADER_BYTES ||
        total_bytes != section_bytes ||
        !psql_bm25s_bm25v_mul_u64(record_count, record_bytes,
            &records_bytes) ||
        !psql_bm25s_bm25v_add_u64(records_offset, records_bytes,
            &records_end) ||
        records_end != total_bytes ||
        !psql_bm25s_bm25v_range_valid(section_bytes, records_offset,
            records_bytes) ||
        !psql_bm25s_bm25v_add_u64(
            section_global_offset,
            records_offset,
            &source->tail_vector_upper_records_global_offset))
    {
        ereport(ERROR, (errmsg("non-canonical BM25VU2 vector-upper layout")));
    }
    source->tail_vector_upper_row_record_bytes = (uint32_t) record_bytes;
    source->has_tail_vector_upper = true;
    return true;
}

static bool
psql_bm25s_bm25v_score_source_try_init_tail_vector_upper_gather(
    psql_bm25s_bm25v_score_source *source,
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    const psql_bm25s_bm25v_segment_view *segment
)
{
    uint64_t section_global_offset;
    uint64_t section_bytes;
    uint32_t map_slot_bytes;
    uint64_t record_count;
    uint64_t row_count;
    uint64_t row_to_slot_offset;
    uint64_t records_offset;
    uint64_t total_bytes;
    uint64_t record_bytes;
    uint64_t map_bytes;
    uint64_t dense_map_bytes;
    uint64_t map_end;
    uint64_t records_bytes;
    uint64_t expected_records_offset;
    uint64_t records_end;
    uint8_t header[
        PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_GATHER_HEADER_BYTES
    ];

    if (!psql_bm25s_bm25v_locate_index_shard_forest_section(
            indexRelation,
            directory,
            segment,
            PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_GATHER_MAGIC,
            &section_global_offset,
            &section_bytes))
    {
        return false;
    }
    if (section_bytes <
            PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_GATHER_HEADER_BYTES)
    {
        ereport(ERROR, (errmsg("BM25VU3 vector-upper section is too small")));
    }
    psql_bm25s_bm25v_read_index_range(
        indexRelation,
        directory,
        section_global_offset,
        PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_GATHER_HEADER_BYTES,
        header
    );
    record_bytes = (uint64_t) psql_bm25s_bm25v_read_u32_le(header + 16);
    map_slot_bytes = psql_bm25s_bm25v_read_u32_le(header + 32);
    row_count = psql_bm25s_bm25v_read_u64_le(header + 36);
    record_count = psql_bm25s_bm25v_read_u64_le(header + 44);
    row_to_slot_offset = psql_bm25s_bm25v_read_u64_le(header + 52);
    records_offset = psql_bm25s_bm25v_read_u64_le(header + 60);
    total_bytes = psql_bm25s_bm25v_read_u64_le(header + 68);
    if (memcmp(header, PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_GATHER_MAGIC, 8) !=
            0 ||
        psql_bm25s_bm25v_read_u32_le(header + 8) !=
            PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_GATHER_VERSION ||
        psql_bm25s_bm25v_read_u32_le(header + 12) !=
            PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_GATHER_HEADER_BYTES ||
        psql_bm25s_bm25v_read_u32_le(header + 20) !=
            PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_ROW_HEADER_BYTES ||
        psql_bm25s_bm25v_read_u32_le(header + 24) !=
            segment->code_bytes_per_record ||
        psql_bm25s_bm25v_read_u32_le(header + 28) != segment->dimensions ||
        row_count != segment->base_records ||
        record_count != segment->base_records)
    {
        ereport(ERROR, (errmsg("unsupported BM25VU3 vector-upper header")));
    }
    if (record_bytes !=
            (uint64_t) PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_ROW_HEADER_BYTES +
            segment->code_bytes_per_record ||
        row_to_slot_offset !=
            PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_GATHER_HEADER_BYTES ||
        map_slot_bytes !=
            psql_bm25s_bm25v_tail_vector_upper_gather_slot_bytes(row_count) ||
        total_bytes != section_bytes ||
        !psql_bm25s_bm25v_mul_u64(row_count, map_slot_bytes, &map_bytes) ||
        !psql_bm25s_bm25v_add_u64(
            row_to_slot_offset,
            map_bytes,
            &map_end) ||
        !psql_bm25s_bm25v_mul_u64(
            row_count,
            sizeof(uint64_t),
            &dense_map_bytes) ||
        !psql_bm25s_bm25v_add_u64(
            row_to_slot_offset,
            dense_map_bytes,
            &expected_records_offset) ||
        records_offset < map_end ||
        records_offset != expected_records_offset ||
        !psql_bm25s_bm25v_mul_u64(record_count, record_bytes,
            &records_bytes) ||
        !psql_bm25s_bm25v_add_u64(records_offset, records_bytes,
            &records_end) ||
        records_end != total_bytes ||
        !psql_bm25s_bm25v_range_valid(section_bytes, row_to_slot_offset,
            map_bytes) ||
        !psql_bm25s_bm25v_range_valid(section_bytes, records_offset,
            records_bytes) ||
        !psql_bm25s_bm25v_add_u64(
            section_global_offset,
            row_to_slot_offset,
            &source->tail_vector_upper_gather_map_global_offset) ||
        !psql_bm25s_bm25v_add_u64(
            section_global_offset,
            records_offset,
            &source->tail_vector_upper_gather_records_global_offset))
    {
        ereport(ERROR, (errmsg("non-canonical BM25VU3 vector-upper layout")));
    }
    source->tail_vector_upper_gather_map_slot_bytes = map_slot_bytes;
    source->tail_vector_upper_gather_row_record_bytes =
        (uint32_t) record_bytes;
    source->has_tail_vector_upper_gather = true;
    return true;
}

static bool
psql_bm25s_bm25v_score_source_try_init_tail_vector_upper_active_gather(
    psql_bm25s_bm25v_score_source *source,
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    const psql_bm25s_bm25v_segment_view *segment
)
{
    uint64_t section_global_offset;
    uint64_t section_bytes;
    uint64_t record_count;
    uint64_t row_count;
    uint64_t records_offset;
    uint64_t total_bytes;
    uint64_t record_bytes;
    uint64_t records_bytes;
    uint64_t records_end;
    uint8_t header[
        PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_ACTIVE_GATHER_HEADER_BYTES
    ];

    if (!psql_bm25s_bm25v_locate_index_shard_forest_section(
            indexRelation,
            directory,
            segment,
            PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_ACTIVE_GATHER_MAGIC,
            &section_global_offset,
            &section_bytes))
    {
        return false;
    }
    if (section_bytes <
            PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_ACTIVE_GATHER_HEADER_BYTES)
    {
        ereport(ERROR, (errmsg("BM25VU4 vector-upper section is too small")));
    }
    psql_bm25s_bm25v_read_index_range(
        indexRelation,
        directory,
        section_global_offset,
        PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_ACTIVE_GATHER_HEADER_BYTES,
        header
    );
    record_bytes = (uint64_t) psql_bm25s_bm25v_read_u32_le(header + 16);
    row_count = psql_bm25s_bm25v_read_u64_le(header + 36);
    record_count = psql_bm25s_bm25v_read_u64_le(header + 44);
    records_offset = psql_bm25s_bm25v_read_u64_le(header + 52);
    total_bytes = psql_bm25s_bm25v_read_u64_le(header + 60);
    if (memcmp(
            header,
            PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_ACTIVE_GATHER_MAGIC,
            8) != 0 ||
        psql_bm25s_bm25v_read_u32_le(header + 8) !=
            PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_ACTIVE_GATHER_VERSION ||
        psql_bm25s_bm25v_read_u32_le(header + 12) !=
            PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_ACTIVE_GATHER_HEADER_BYTES ||
        psql_bm25s_bm25v_read_u32_le(header + 20) !=
            PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_ROW_HEADER_BYTES ||
        psql_bm25s_bm25v_read_u32_le(header + 24) != 0 ||
        psql_bm25s_bm25v_read_u32_le(header + 28) != segment->dimensions ||
        psql_bm25s_bm25v_read_u32_le(header + 32) != 0 ||
        row_count != segment->base_records ||
        record_count == 0 ||
        record_count > segment->base_records)
    {
        ereport(ERROR, (errmsg("unsupported BM25VU4 vector-upper header")));
    }
    if (record_bytes !=
            (uint64_t) PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_ROW_HEADER_BYTES ||
        records_offset !=
            PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_ACTIVE_GATHER_HEADER_BYTES ||
        total_bytes != section_bytes ||
        !psql_bm25s_bm25v_mul_u64(record_count, record_bytes,
            &records_bytes) ||
        !psql_bm25s_bm25v_add_u64(records_offset, records_bytes,
            &records_end) ||
        records_end != total_bytes ||
        !psql_bm25s_bm25v_range_valid(section_bytes, records_offset,
            records_bytes) ||
        !psql_bm25s_bm25v_add_u64(
            section_global_offset,
            records_offset,
            &source->tail_vector_upper_active_gather_records_global_offset))
    {
        ereport(ERROR, (errmsg("non-canonical BM25VU4 vector-upper layout")));
    }
    source->tail_vector_upper_active_gather_record_count = record_count;
    source->tail_vector_upper_active_gather_row_record_bytes =
        (uint32_t) record_bytes;
    source->has_tail_vector_upper_active_gather = true;
    return true;
}

static bool
psql_bm25s_bm25v_score_source_try_init_tail_vector_upper_compact_proof(
    psql_bm25s_bm25v_score_source *source,
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    const psql_bm25s_bm25v_segment_view *segment
)
{
    uint64_t section_global_offset;
    uint64_t section_bytes;
    uint64_t record_count;
    uint64_t row_count;
    uint64_t records_offset;
    uint64_t total_bytes;
    uint64_t record_bytes;
    uint64_t records_bytes;
    uint64_t records_end;
    uint8_t header[
        PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_COMPACT_PROOF_HEADER_BYTES
    ];

    if (!psql_bm25s_bm25v_locate_index_shard_forest_section(
            indexRelation,
            directory,
            segment,
            PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_COMPACT_PROOF_MAGIC,
            &section_global_offset,
            &section_bytes))
    {
        return false;
    }
    if (section_bytes <
            PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_COMPACT_PROOF_HEADER_BYTES)
    {
        ereport(ERROR, (errmsg("BM25VU5 vector-upper section is too small")));
    }
    psql_bm25s_bm25v_read_index_range(
        indexRelation,
        directory,
        section_global_offset,
        PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_COMPACT_PROOF_HEADER_BYTES,
        header
    );
    record_bytes = (uint64_t) psql_bm25s_bm25v_read_u32_le(header + 16);
    row_count = psql_bm25s_bm25v_read_u64_le(header + 36);
    record_count = psql_bm25s_bm25v_read_u64_le(header + 44);
    records_offset = psql_bm25s_bm25v_read_u64_le(header + 52);
    total_bytes = psql_bm25s_bm25v_read_u64_le(header + 60);
    if (memcmp(
            header,
            PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_COMPACT_PROOF_MAGIC,
            8) != 0 ||
        psql_bm25s_bm25v_read_u32_le(header + 8) !=
            PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_COMPACT_PROOF_VERSION ||
        psql_bm25s_bm25v_read_u32_le(header + 12) !=
            PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_COMPACT_PROOF_HEADER_BYTES ||
        psql_bm25s_bm25v_read_u32_le(header + 20) !=
            PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_ROW_HEADER_BYTES ||
        psql_bm25s_bm25v_read_u32_le(header + 24) != 0 ||
        psql_bm25s_bm25v_read_u32_le(header + 28) != segment->dimensions ||
        psql_bm25s_bm25v_read_u32_le(header + 32) != 0 ||
        row_count != segment->base_records ||
        record_count == 0 ||
        record_count > segment->base_records)
    {
        ereport(ERROR, (errmsg("unsupported BM25VU5 vector-upper header")));
    }
    if (record_bytes !=
            (uint64_t) PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_ROW_HEADER_BYTES ||
        records_offset !=
            PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_COMPACT_PROOF_HEADER_BYTES ||
        total_bytes != section_bytes ||
        !psql_bm25s_bm25v_mul_u64(record_count, record_bytes,
            &records_bytes) ||
        !psql_bm25s_bm25v_add_u64(records_offset, records_bytes,
            &records_end) ||
        records_end != total_bytes ||
        !psql_bm25s_bm25v_range_valid(section_bytes, records_offset,
            records_bytes) ||
        !psql_bm25s_bm25v_add_u64(
            section_global_offset,
            records_offset,
            &source->tail_vector_upper_compact_proof_records_global_offset))
    {
        ereport(ERROR, (errmsg("non-canonical BM25VU5 vector-upper layout")));
    }
    source->tail_vector_upper_compact_proof_record_count = record_count;
    source->tail_vector_upper_compact_proof_row_record_bytes =
        (uint32_t) record_bytes;
    source->has_tail_vector_upper_compact_proof = true;
    return true;
}

static void
psql_bm25s_bm25v_score_source_init_vector_l2(
    psql_bm25s_bm25v_score_source *source,
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    const psql_bm25s_bm25v_segment_view *segment,
    const float *query,
    float vector_weight,
    bool prefer_full_vectors
)
{
    uint64_t axis_bytes;

    memset(source, 0, sizeof(*source));
    if (!isfinite(vector_weight))
    {
        ereport(ERROR, (errmsg("vector_weight must be finite")));
    }
    if (vector_weight < 0.0f)
    {
        ereport(ERROR, (errmsg("vector_weight must be non-negative")));
    }
    if (segment->code_bytes_per_record < segment->dimensions)
    {
        ereport(ERROR, (errmsg("BM25v vector code stride is invalid")));
    }
    if (!psql_bm25s_bm25v_mul_u64(
            segment->dimensions,
            sizeof(float),
            &axis_bytes))
    {
        ereport(ERROR, (errmsg("BM25v vector axis bytes overflow")));
    }

    source->mins = palloc(psql_bm25s_bm25v_alloc_size(
        axis_bytes,
        "BM25v vector mins"
    ));
    source->steps = palloc(psql_bm25s_bm25v_alloc_size(
        axis_bytes,
        "BM25v vector steps"
    ));
    source->row_code = palloc(psql_bm25s_bm25v_alloc_size(
        segment->code_bytes_per_record,
        "BM25v vector row code"
    ));
    psql_bm25s_bm25v_read_index_range(
        indexRelation,
        directory,
        segment->mins_offset,
        axis_bytes,
        source->mins
    );
    psql_bm25s_bm25v_read_index_range(
        indexRelation,
        directory,
        segment->steps_offset,
        axis_bytes,
        source->steps
    );

    source->kind = PSQL_BM25S_BM25V_SCORE_SOURCE_VECTOR_L2;
    source->indexRelation = indexRelation;
    source->directory = directory;
    source->score_count = segment->base_records;
    source->codes_offset = segment->codes_offset;
    source->errors_offset = segment->errors_offset;
    source->dimensions = segment->dimensions;
    source->code_bytes_per_record = segment->code_bytes_per_record;
    source->vector_weight = vector_weight;
    source->query = query;
    if (vector_weight > 0.0f)
    {
        (void) psql_bm25s_bm25v_score_source_try_init_vector_affine_quant(
            source,
            indexRelation,
            directory,
            segment
        );
        (void) psql_bm25s_bm25v_score_source_try_init_vector_rq_affine(
            source,
            indexRelation,
            directory,
            segment
        );
    }
    if (prefer_full_vectors && vector_weight > 0.0f)
    {
        (void) psql_bm25s_bm25v_score_source_try_init_full_vectors(
            source,
            indexRelation,
            directory,
            segment
        );
    }
}

static void
psql_bm25s_bm25v_score_source_decode_lexical_row_postings(
    psql_bm25s_bm25v_score_source *source,
    uint64_t posting_offset,
    uint64_t posting_end_offset,
    uint64_t posting_count,
    float field_weight,
    psql_bm25s_bm25v_lexical_row_query_posting *query
);

static void
psql_bm25s_bm25v_score_source_build_lexical_row_dense_scores(
    psql_bm25s_bm25v_score_source *source
);

static void
psql_bm25s_bm25v_score_source_build_vector_dense_scores(
    psql_bm25s_bm25v_score_source *source
);

static void
psql_bm25s_bm25v_score_source_accumulate_lexical_row_block_label(
    psql_bm25s_bm25v_score_source *source,
    const char *label,
    float field_weight,
    uint8_t *block_seen
)
{
    uint64_t block_ref_offset;
    uint64_t block_ref_count;

    if (!source->has_lexical_row_block_upper)
    {
        return;
    }
    if (!psql_bm25s_bm25v_lexical_row_block_find_label(
            source->lexical_row_block_metadata,
            source->lexical_row_block_label_count,
            source->lexical_row_block_labels_offset,
            source->lexical_row_block_labels_bytes,
            label,
            &block_ref_offset,
            &block_ref_count))
    {
        return;
    }

    source->lexical_block_upper_matched_labels++;
    if (!psql_bm25s_bm25v_add_u64(
            source->lexical_block_upper_refs,
            block_ref_count,
            &source->lexical_block_upper_refs))
    {
        ereport(ERROR, (errmsg("BM25v lexical row block refs overflow")));
    }
    for (uint64_t index = 0; index < block_ref_count; index++)
    {
        uint64_t ref_offset = source->lexical_row_block_refs_offset +
            block_ref_offset +
            index * PSQL_BM25S_BM25V_LEXICAL_ROW_BLOCK_REF_BYTES;
        uint32_t block_id;
        float upper;

        if (!psql_bm25s_bm25v_range_valid(
                source->lexical_row_block_metadata_bytes,
                ref_offset,
                PSQL_BM25S_BM25V_LEXICAL_ROW_BLOCK_REF_BYTES))
        {
            ereport(ERROR, (errmsg("BM25v lexical row block ref is invalid")));
        }
        block_id = psql_bm25s_bm25v_read_u32_le(
            source->lexical_row_block_metadata + ref_offset
        );
        upper = psql_bm25s_bm25v_read_f32_le(
            source->lexical_row_block_metadata + ref_offset + 4
        );
        if ((uint64_t) block_id >= source->lexical_row_block_count ||
            !isfinite(upper) ||
            upper < 0.0f)
        {
            ereport(ERROR, (errmsg("BM25v lexical row block ref is invalid")));
        }
        if (block_seen != NULL && block_seen[block_id] == 0)
        {
            block_seen[block_id] = 1;
            source->lexical_block_upper_distinct_blocks++;
        }
        if (source->lexical_row_block_upper_raw != NULL &&
            field_weight > 0.0f)
        {
            float weighted_upper = field_weight * upper;
            float merged_upper =
                source->lexical_row_block_upper_raw[block_id] +
                weighted_upper;

            if (!isfinite(weighted_upper) || !isfinite(merged_upper))
            {
                ereport(
                    ERROR,
                    (errmsg("BM25v lexical row block upper overflows"))
                );
            }
            source->lexical_row_block_upper_raw[block_id] = merged_upper;
        }
    }
}

static void
psql_bm25s_bm25v_score_source_init_lexical_row_vector(
    psql_bm25s_bm25v_score_source *source,
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    const psql_bm25s_bm25v_segment_view *segment,
    const float *query,
    char **query_terms,
    int query_term_count,
    char **field_names,
    float *field_weights,
    int field_count,
    float bm25_weight,
    float vector_weight,
    float bm25_pivot,
    bool build_vector_dense_scores,
    bool prefer_full_vectors,
    bool collect_timing
)
{
    uint64_t section_global_offset;
    uint64_t section_bytes;
    uint64_t field_term_count = 0;
    bool has_active_field = false;
    uint64_t query_limit;
    uint64_t block_upper_bytes;
    char **field_prefixes;
    uint8_t *block_seen = NULL;
    instr_time phase_start;

    if (collect_timing)
    {
        INSTR_TIME_SET_CURRENT(phase_start);
    }
    psql_bm25s_bm25v_score_source_init_vector_l2(
        source,
        indexRelation,
        directory,
        segment,
        query,
        vector_weight,
        prefer_full_vectors
    );
    source->vector_setup_ms = collect_timing ?
        psql_bm25s_bm25v_elapsed_ms(phase_start) : 0.0;
    source->kind = PSQL_BM25S_BM25V_SCORE_SOURCE_LEXICAL_ROW_VECTOR;
    source->bm25_weight = bm25_weight;
    source->bm25_pivot = bm25_pivot;
    source->collect_decode_telemetry = collect_timing;

    if (build_vector_dense_scores)
    {
        psql_bm25s_bm25v_score_source_build_vector_dense_scores(source);
    }

    if (!isfinite(bm25_weight))
    {
        ereport(ERROR, (errmsg("bm25_weight must be finite")));
    }
    if (bm25_weight < 0.0f)
    {
        ereport(ERROR, (errmsg("bm25_weight must be non-negative")));
    }
    if (!isfinite(bm25_pivot) || bm25_pivot <= 0.0f)
    {
        ereport(ERROR, (errmsg("bm25_pivot must be finite and positive")));
    }
    for (int field_index = 0; field_index < field_count; field_index++)
    {
        if (field_names[field_index][0] == '\0')
        {
            ereport(ERROR, (errmsg("field_names cannot contain empty names")));
        }
        if (strchr(field_names[field_index], ':') != NULL)
        {
            ereport(ERROR, (errmsg("field_names cannot contain ':'")));
        }
        if (!isfinite(field_weights[field_index]))
        {
            ereport(ERROR, (errmsg("field_weights must be finite")));
        }
        if (field_weights[field_index] < 0.0f)
        {
            ereport(ERROR, (errmsg("field_weights must be non-negative")));
        }
        if (field_weights[field_index] > 0.0f)
        {
            has_active_field = true;
        }
    }
    if (bm25_weight == 0.0f || query_term_count == 0 ||
        field_count == 0 || !has_active_field)
    {
        return;
    }
    if (collect_timing)
    {
        INSTR_TIME_SET_CURRENT(phase_start);
    }
    if (!psql_bm25s_bm25v_locate_index_shard_forest_section(
            indexRelation,
            directory,
            segment,
            PSQL_BM25S_BM25V_LEXICAL_ROW_MAGIC,
            &section_global_offset,
            &section_bytes))
    {
        ereport(ERROR, (errmsg("BM25v generation has no BM25VR2 row metadata")));
    }
    source->lexical_row_metadata = psql_bm25s_bm25v_read_lexical_row_directory(
        indexRelation,
        directory,
        section_global_offset,
        section_bytes,
        segment->base_records,
        &source->lexical_row_metadata_bytes,
        &field_term_count,
        &source->lexical_row_labels_offset,
        &source->lexical_row_labels_bytes,
        &source->lexical_row_postings_global_offset
    );
    source->lexical_metadata_ms = collect_timing ?
        psql_bm25s_bm25v_elapsed_ms(phase_start) : 0.0;
    if (!psql_bm25s_bm25v_add_u64(
            section_global_offset,
            section_bytes,
            &source->lexical_row_postings_global_end))
    {
        ereport(ERROR, (errmsg("BM25v lexical row range is invalid")));
    }
    source->lexical_row_field_term_count = field_term_count;
    if (psql_bm25s_bm25v_locate_index_shard_forest_section(
            indexRelation,
            directory,
            segment,
            PSQL_BM25S_BM25V_LEXICAL_ROW_BLOCK_MAGIC,
            &section_global_offset,
            &section_bytes))
    {
        source->lexical_row_block_metadata =
            psql_bm25s_bm25v_read_lexical_row_block_directory(
                indexRelation,
                directory,
                section_global_offset,
                section_bytes,
                segment->base_records,
                &source->lexical_row_block_metadata_bytes,
                &source->lexical_row_block_label_count,
                &source->lexical_row_block_ref_count,
                &source->lexical_row_block_rows,
                &source->lexical_row_block_count,
                &source->lexical_row_block_labels_offset,
                &source->lexical_row_block_labels_bytes,
                &source->lexical_row_block_refs_offset
            );
        source->has_lexical_row_block_upper = true;
        if (source->lexical_row_block_count > 0 &&
            psql_bm25s_bm25v_mul_u64(
                source->lexical_row_block_count,
                sizeof(*source->lexical_row_block_upper_raw),
                &block_upper_bytes) &&
            block_upper_bytes <=
                PSQL_BM25S_BM25V_LEXICAL_ROW_DENSE_MAX_BYTES)
        {
            source->lexical_row_block_upper_raw = palloc0(
                psql_bm25s_bm25v_alloc_size(
                    block_upper_bytes,
                    "BM25v lexical row block upper array"
                )
            );
        }
        if (source->lexical_row_block_count > 0 &&
            source->lexical_row_block_count <= (uint64_t) MaxAllocSize)
        {
            block_seen = palloc0((Size) source->lexical_row_block_count);
        }
    }

    if (!psql_bm25s_bm25v_mul_u64(
            (uint64_t) query_term_count,
            (uint64_t) field_count,
            &query_limit) ||
        query_limit > (uint64_t) INT_MAX)
    {
        ereport(ERROR, (errmsg("BM25v lexical row query count overflows")));
    }
    source->lexical_row_queries = palloc0(sizeof(*source->lexical_row_queries) *
        (size_t) query_limit);
    field_prefixes = palloc0(sizeof(*field_prefixes) * (size_t) field_count);
    for (int field_index = 0; field_index < field_count; field_index++)
    {
        field_prefixes[field_index] = psprintf("%s:", field_names[field_index]);
    }
    for (int term_index = 0; term_index < query_term_count; term_index++)
    {
        for (int field_index = 0; field_index < field_count; field_index++)
        {
            uint64_t posting_offset;
            uint64_t posting_end_offset;
            uint64_t posting_count_for_term;
            uint64_t record_index;
            char *label;

            if (field_weights[field_index] == 0.0f)
            {
                continue;
            }
            if (collect_timing)
            {
                INSTR_TIME_SET_CURRENT(phase_start);
            }
            label = psprintf("%s%s", field_prefixes[field_index],
                query_terms[term_index]);
            if (psql_bm25s_bm25v_lexical_upper_find_label(
                    source->lexical_row_metadata,
                    field_term_count,
                    source->lexical_row_labels_offset,
                    source->lexical_row_labels_bytes,
                    label,
                    &posting_offset,
                    &posting_count_for_term,
                    &record_index))
            {
                bool merged_query = false;

                source->lexical_lookup_ms += collect_timing ?
                    psql_bm25s_bm25v_elapsed_ms(phase_start) : 0.0;
                psql_bm25s_bm25v_score_source_accumulate_lexical_row_block_label(
                    source,
                    label,
                    field_weights[field_index],
                    block_seen
                );
                for (int query_index = 0;
                     query_index < source->lexical_row_query_count;
                     query_index++)
                {
                    psql_bm25s_bm25v_lexical_row_query_posting *query =
                        source->lexical_row_queries + query_index;

                    if (query->posting_offset == posting_offset &&
                        query->posting_count == posting_count_for_term)
                    {
                        query->field_weight += field_weights[field_index];
                        if (!isfinite(query->field_weight))
                        {
                            ereport(
                                ERROR,
                                (errmsg("field_weights sum must be finite"))
                            );
                        }
                        merged_query = true;
                        break;
                    }
                }
                if (merged_query)
                {
                    pfree(label);
                    continue;
                }
                if (collect_timing)
                {
                    INSTR_TIME_SET_CURRENT(phase_start);
                }
                if (record_index + 1 < field_term_count)
                {
                    uint64_t next_record_offset =
                        PSQL_BM25S_BM25V_LEXICAL_ROW_HEADER_BYTES +
                        (record_index + 1) *
                        PSQL_BM25S_BM25V_LEXICAL_ROW_FIELD_TERM_BYTES;

                    posting_end_offset = psql_bm25s_bm25v_read_u64_le(
                        source->lexical_row_metadata +
                            next_record_offset + 16
                    );
                }
                else
                {
                    posting_end_offset =
                        source->lexical_row_postings_global_end -
                        source->lexical_row_postings_global_offset;
                }
                psql_bm25s_bm25v_score_source_decode_lexical_row_postings(
                    source,
                    posting_offset,
                    posting_end_offset,
                    posting_count_for_term,
                    field_weights[field_index],
                    source->lexical_row_queries +
                        source->lexical_row_query_count
                );
                source->lexical_decode_ms += collect_timing ?
                    psql_bm25s_bm25v_elapsed_ms(phase_start) : 0.0;
                source->lexical_row_query_count++;
            }
            else
            {
                source->lexical_lookup_ms += collect_timing ?
                    psql_bm25s_bm25v_elapsed_ms(phase_start) : 0.0;
            }
            pfree(label);
        }
    }
    psql_bm25s_bm25v_free_cstrings(field_prefixes, field_count);
    if (block_seen != NULL)
    {
        pfree(block_seen);
    }
    if (collect_timing)
    {
        INSTR_TIME_SET_CURRENT(phase_start);
    }
    psql_bm25s_bm25v_score_source_build_lexical_row_dense_scores(source);
    source->lexical_dense_build_ms = collect_timing ?
        psql_bm25s_bm25v_elapsed_ms(phase_start) : 0.0;
}

static void
psql_bm25s_bm25v_score_source_finish(
    psql_bm25s_bm25v_score_source *source
)
{
    if (source->mins != NULL)
    {
        pfree(source->mins);
        source->mins = NULL;
    }
    if (source->steps != NULL)
    {
        pfree(source->steps);
        source->steps = NULL;
    }
    if (source->row_code != NULL)
    {
        pfree(source->row_code);
        source->row_code = NULL;
    }
    if (source->full_vector_row != NULL)
    {
        pfree(source->full_vector_row);
        source->full_vector_row = NULL;
    }
    if (source->vector_dense_scores != NULL)
    {
        pfree(source->vector_dense_scores);
        source->vector_dense_scores = NULL;
    }
    if (source->lexical_row_metadata != NULL)
    {
        pfree(source->lexical_row_metadata);
        source->lexical_row_metadata = NULL;
    }
    if (source->lexical_row_block_metadata != NULL)
    {
        pfree(source->lexical_row_block_metadata);
        source->lexical_row_block_metadata = NULL;
    }
    if (source->lexical_row_block_upper_raw != NULL)
    {
        pfree(source->lexical_row_block_upper_raw);
        source->lexical_row_block_upper_raw = NULL;
    }
    if (source->lexical_row_dense_scores != NULL)
    {
        pfree(source->lexical_row_dense_scores);
        source->lexical_row_dense_scores = NULL;
    }
    if (source->lexical_row_touched_rows != NULL)
    {
        pfree(source->lexical_row_touched_rows);
        source->lexical_row_touched_rows = NULL;
    }
    if (source->lexical_row_query_mask != NULL)
    {
        pfree(source->lexical_row_query_mask);
        source->lexical_row_query_mask = NULL;
        source->lexical_row_query_mask_count = 0;
        source->lexical_row_query_mask_complete = false;
    }
    if (source->lexical_row_queries != NULL)
    {
        for (int index = 0; index < source->lexical_row_query_count; index++)
        {
            if (source->lexical_row_queries[index].row_ids != NULL)
            {
                pfree(source->lexical_row_queries[index].row_ids);
            }
            if (source->lexical_row_queries[index].scores != NULL)
            {
                pfree(source->lexical_row_queries[index].scores);
            }
        }
        pfree(source->lexical_row_queries);
        source->lexical_row_queries = NULL;
    }
    for (int index = 0;
         index < PSQL_BM25S_BM25V_SCORE_SOURCE_PAYLOAD_CACHE_SLOTS;
         index++)
    {
        if (source->cached_payload_pages[index] != NULL)
        {
            pfree(source->cached_payload_pages[index]);
            source->cached_payload_pages[index] = NULL;
        }
    }
}

static void
psql_bm25s_bm25v_score_source_load_payload_page(
    psql_bm25s_bm25v_score_source *source,
    uint64_t page_index_u64,
    int cache_slot
)
{
    Size payload_capacity = psql_bm25s_bm25v_payload_capacity();
    uint64_t page_start;
    uint64_t page_end;
    bool overlay_covers_page = false;
    bool overlay_patched = false;
    uint32 page_index;
    uint64_t used_bytes = 0;

    if (page_index_u64 > PG_UINT32_MAX ||
        !psql_bm25s_bm25v_mul_u64(
            page_index_u64,
            payload_capacity,
            &page_start) ||
        !psql_bm25s_bm25v_add_u64(page_start, payload_capacity, &page_end))
    {
        ereport(ERROR, (errmsg("BM25v score table references no page")));
    }
    page_index = (uint32) page_index_u64;
    if (source->cached_payload_pages[cache_slot] == NULL)
    {
        source->cached_payload_pages[cache_slot] = palloc(payload_capacity);
    }

    memset(source->cached_payload_pages[cache_slot], 0, payload_capacity);
    overlay_patched = psql_bm25s_bm25v_overlay_patch_page(
        page_start,
        payload_capacity,
        source->cached_payload_pages[cache_slot],
        &used_bytes,
        &overlay_covers_page
    );
    if (page_index_u64 >= source->directory->payload_page_count &&
        !overlay_patched)
    {
        ereport(ERROR, (errmsg("BM25v score table references no page")));
    }

    if (page_index_u64 < source->directory->payload_page_count &&
        !overlay_covers_page)
    {
        Buffer buffer;
        Page page;
        psql_bm25s_bm25v_index_payload_page payload_header;
        const char *payload_data;

        buffer = ReadBufferExtended(
            source->indexRelation,
            MAIN_FORKNUM,
            source->directory->first_payload_block + page_index,
            RBM_NORMAL,
            NULL
        );
        LockBuffer(buffer, BUFFER_LOCK_SHARE);
        page = BufferGetPage(buffer);
        memcpy(&payload_header, PageGetContents(page), sizeof(payload_header));
        if (payload_header.magic != PSQL_BM25S_BM25V_INDEX_MAGIC ||
            payload_header.version != PSQL_BM25S_BM25V_INDEX_VERSION ||
            payload_header.page_kind != PSQL_BM25S_BM25V_INDEX_PAGE_PAYLOAD ||
            payload_header.generation_id != source->directory->generation_id ||
            payload_header.page_index != page_index ||
            payload_header.segment_total_bytes !=
                source->directory->segment_total_bytes ||
            payload_header.used_bytes > payload_capacity)
        {
            UnlockReleaseBuffer(buffer);
            ereport(ERROR, (errmsg("invalid BM25v score payload page")));
        }
        payload_data = (const char *) PageGetContents(page) +
            MAXALIGN(sizeof(payload_header));
        memcpy(
            source->cached_payload_pages[cache_slot],
            payload_data,
            payload_header.used_bytes
        );
        used_bytes = payload_header.used_bytes;
        UnlockReleaseBuffer(buffer);
    }
    if (overlay_patched && !overlay_covers_page)
    {
        (void) psql_bm25s_bm25v_overlay_patch_page(
            page_start,
            payload_capacity,
            source->cached_payload_pages[cache_slot],
            &used_bytes,
            &overlay_covers_page
        );
    }
    source->cached_page_indexes[cache_slot] = page_index_u64;
    source->cached_page_used_bytes[cache_slot] = used_bytes;
    source->has_cached_pages[cache_slot] = true;
}

static uint8_t *
psql_bm25s_bm25v_score_source_get_payload_page(
    psql_bm25s_bm25v_score_source *source,
    uint64_t page_index,
    uint64_t *used_bytes_out
)
{
    int cache_slot = (int) (
        page_index % PSQL_BM25S_BM25V_SCORE_SOURCE_PAYLOAD_CACHE_SLOTS
    );

    if (!source->has_cached_pages[cache_slot] ||
        source->cached_page_indexes[cache_slot] != page_index)
    {
        if (source->collect_decode_telemetry)
        {
            source->payload_cache_misses++;
        }
        psql_bm25s_bm25v_score_source_load_payload_page(
            source,
            page_index,
            cache_slot
        );
    }
    else if (source->collect_decode_telemetry)
    {
        source->payload_cache_hits++;
    }
    *used_bytes_out = source->cached_page_used_bytes[cache_slot];
    return source->cached_payload_pages[cache_slot];
}

static uint8_t *
psql_bm25s_bm25v_score_source_read_cached_alloc(
    psql_bm25s_bm25v_score_source *source,
    uint64_t offset,
    uint64_t length,
    const char *label
)
{
    Size payload_capacity = psql_bm25s_bm25v_payload_capacity();
    uint8_t *data;
    uint64_t copied = 0;

    data = palloc(psql_bm25s_bm25v_alloc_size(length, label));
    if (psql_bm25s_bm25v_overlay_copy_range(offset, length, data))
    {
        return data;
    }

    if (!psql_bm25s_bm25v_range_valid(
            source->directory->segment_total_bytes,
            offset,
            length))
    {
        ereport(ERROR, (errmsg("BM25v score source range is outside segment")));
    }
    while (copied < length)
    {
        uint64_t current_offset = offset + copied;
        uint64_t page_index = current_offset / payload_capacity;
        uint64_t page_offset = current_offset % payload_capacity;
        uint64_t page_used_bytes;
        uint64_t available;
        uint64_t remaining = length - copied;
        uint64_t chunk;
        const uint8_t *payload_page =
            psql_bm25s_bm25v_score_source_get_payload_page(
                source,
                page_index,
                &page_used_bytes
            );

        if (page_offset >= page_used_bytes)
        {
            ereport(ERROR, (errmsg("BM25v score source range exceeds page")));
        }
        available = page_used_bytes - page_offset;
        chunk = Min(remaining, available);
        if (chunk == 0)
        {
            ereport(ERROR, (errmsg("BM25v score source range is empty")));
        }
        memcpy(data + copied, payload_page + page_offset, chunk);
        copied += chunk;
    }
    return data;
}

static void
psql_bm25s_bm25v_score_source_decode_lexical_row_postings(
    psql_bm25s_bm25v_score_source *source,
    uint64_t posting_offset,
    uint64_t posting_end_offset,
    uint64_t posting_count,
    float field_weight,
    psql_bm25s_bm25v_lexical_row_query_posting *query
)
{
    uint64_t row_bytes;
    uint64_t score_bytes;
    uint64_t payload_global_offset;
    uint64_t posting_bytes;
    uint64_t payload_pos = 0;
    uint64_t previous_row_id = 0;
    bool have_previous_row = false;
    uint8_t *payload;
    instr_time phase_start;

    query->posting_offset = posting_offset;
    query->posting_count = posting_count;
    query->field_weight = field_weight;
    if (posting_count == 0)
    {
        return;
    }
    if (!psql_bm25s_bm25v_mul_u64(
            posting_count,
            sizeof(uint32_t),
            &row_bytes) ||
        !psql_bm25s_bm25v_mul_u64(posting_count, sizeof(float), &score_bytes) ||
        !psql_bm25s_bm25v_add_u64(
            source->lexical_row_postings_global_offset,
            posting_offset,
            &payload_global_offset))
    {
        ereport(ERROR, (errmsg("BM25v lexical row range overflows")));
    }
    if (posting_end_offset < posting_offset ||
        !psql_bm25s_bm25v_add_u64(
            source->lexical_row_postings_global_offset,
            posting_end_offset,
            &posting_bytes) ||
        posting_bytes > source->lexical_row_postings_global_end ||
        payload_global_offset > source->lexical_row_postings_global_end)
    {
        ereport(ERROR, (errmsg("BM25v lexical row range is invalid")));
    }
    posting_bytes -= payload_global_offset;
    if (posting_bytes == 0)
    {
        ereport(ERROR, (errmsg("BM25v lexical row payload is empty")));
    }
    if (source->collect_decode_telemetry)
    {
        INSTR_TIME_SET_CURRENT(phase_start);
    }
    query->row_ids = palloc(psql_bm25s_bm25v_alloc_size(
        row_bytes,
        "lexical row ids"
    ));
    query->scores = palloc(psql_bm25s_bm25v_alloc_size(
        score_bytes,
        "lexical row scores"
    ));
    if (source->collect_decode_telemetry)
    {
        source->lexical_decode_alloc_ms +=
            psql_bm25s_bm25v_elapsed_ms(phase_start);
    }
    if (source->collect_decode_telemetry)
    {
        INSTR_TIME_SET_CURRENT(phase_start);
    }
    payload = psql_bm25s_bm25v_score_source_read_cached_alloc(
        source,
        payload_global_offset,
        posting_bytes,
        "BM25v lexical row posting payload"
    );
    if (source->collect_decode_telemetry)
    {
        source->lexical_decode_payload_copy_ms +=
            psql_bm25s_bm25v_elapsed_ms(phase_start);
    }

    for (uint64_t index = 0; index < posting_count; index++)
    {
        uint64_t delta;
        uint64_t row_id;
        float contribution;

        payload_pos = psql_bm25s_bm25v_read_uvarint_blob(
            payload,
            payload_pos,
            posting_bytes,
            &delta
        );
        if (!psql_bm25s_bm25v_range_valid(
                posting_bytes,
                payload_pos,
                sizeof(float)))
        {
            ereport(
                ERROR,
                (errmsg("BM25v lexical row contribution is truncated"))
            );
        }
        contribution = psql_bm25s_bm25v_read_f32_le(payload + payload_pos);
        payload_pos += sizeof(float);
        if (have_previous_row)
        {
            if (!psql_bm25s_bm25v_add_u64(previous_row_id, delta, &row_id))
            {
                ereport(ERROR, (errmsg("BM25v lexical row id overflows")));
            }
        }
        else
        {
            row_id = delta;
        }
        if (row_id >= source->score_count || row_id > PG_UINT32_MAX ||
            (have_previous_row && row_id <= previous_row_id))
        {
            ereport(ERROR, (errmsg("BM25v lexical row id is invalid")));
        }
        if (!isfinite(contribution) || contribution < 0.0f)
        {
            ereport(
                ERROR,
                (errmsg("BM25v lexical row contribution is invalid"))
            );
        }
        query->row_ids[index] = (uint32_t) row_id;
        query->scores[index] = contribution;
        previous_row_id = row_id;
        have_previous_row = true;
    }
    if (source->collect_decode_telemetry)
    {
        source->lexical_decode_posting_lists++;
        source->lexical_decode_postings += posting_count;
        source->lexical_decode_payload_bytes += payload_pos;
    }
    if (payload_pos != posting_bytes)
    {
        ereport(ERROR, (errmsg("BM25v lexical row payload has trailing data")));
    }
    pfree(payload);
}

static void
psql_bm25s_bm25v_score_source_build_lexical_row_dense_scores(
    psql_bm25s_bm25v_score_source *source
)
{
    uint64_t score_bytes;
    uint64_t touched_bytes;

    if (source->lexical_row_query_count == 0)
    {
        return;
    }
    if (!psql_bm25s_bm25v_mul_u64(
            source->score_count,
            sizeof(float),
            &score_bytes) ||
        score_bytes > PSQL_BM25S_BM25V_LEXICAL_ROW_DENSE_MAX_BYTES)
    {
        return;
    }
    source->lexical_row_dense_scores = palloc0(psql_bm25s_bm25v_alloc_size(
        score_bytes,
        "lexical row dense scores"
    ));
    source->lexical_row_dense_score_count = source->score_count;
    if (source->score_count <= PG_UINT32_MAX &&
        psql_bm25s_bm25v_mul_u64(
            source->score_count,
            sizeof(uint32_t),
            &touched_bytes))
    {
        source->lexical_row_touched_rows =
            palloc(psql_bm25s_bm25v_alloc_size(
                touched_bytes,
                "lexical row touched rows"
            ));
    }
    if (source->collect_decode_telemetry &&
        source->lexical_row_query_count > 0 &&
        source->lexical_row_query_count <= 64)
    {
        uint64_t mask_bytes;

        /*
         * This is an explain-only diagnostic.  It tracks effective decoded
         * field/term posting lists after identical posting payloads have been
         * merged by query setup, which is the useful unit for a compact
         * label-local row-upper directory.
         */
        if (psql_bm25s_bm25v_mul_u64(
                source->score_count,
                sizeof(uint64_t),
                &mask_bytes) &&
            mask_bytes <= PSQL_BM25S_BM25V_LEXICAL_ROW_DENSE_MAX_BYTES)
        {
            source->lexical_row_query_mask = palloc0(
                psql_bm25s_bm25v_alloc_size(
                    mask_bytes,
                    "lexical row query mask"
                )
            );
            source->lexical_row_query_mask_count = source->score_count;
            source->lexical_row_query_mask_complete = true;
        }
    }
    for (int query_index = 0;
         query_index < source->lexical_row_query_count;
         query_index++)
    {
        psql_bm25s_bm25v_lexical_row_query_posting *query =
            source->lexical_row_queries + query_index;

        for (uint64_t posting_index = 0;
             posting_index < query->posting_count;
             posting_index++)
        {
            uint32_t row_id = query->row_ids[posting_index];
            float weighted_score =
                query->field_weight * query->scores[posting_index];

            if (source->lexical_row_touched_rows != NULL &&
                weighted_score > 0.0f &&
                source->lexical_row_dense_scores[row_id] == 0.0f)
            {
                source->lexical_row_touched_rows[
                    source->lexical_row_touched_row_count++
                ] = row_id;
            }
            if (source->lexical_row_query_mask != NULL &&
                query_index < 64)
            {
                source->lexical_row_query_mask[row_id] |=
                    UINT64_C(1) << (uint64_t) query_index;
            }
            source->lexical_row_dense_scores[row_id] += weighted_score;
        }
        if (query->row_ids != NULL)
        {
            pfree(query->row_ids);
            query->row_ids = NULL;
        }
        if (query->scores != NULL)
        {
            pfree(query->scores);
            query->scores = NULL;
        }
        query->posting_count = 0;
    }
}

static void
psql_bm25s_bm25v_score_source_build_vector_dense_scores(
    psql_bm25s_bm25v_score_source *source
)
{
    uint64_t code_bytes;
    uint64_t score_bytes;
    uint8_t *codes;

    if (source->vector_weight == 0.0f)
    {
        return;
    }
    if (source->has_full_vectors)
    {
        return;
    }
    if (source->score_count < PSQL_BM25S_BM25V_VECTOR_DENSE_MIN_RECORDS)
    {
        return;
    }
    if (!psql_bm25s_bm25v_mul_u64(
            source->score_count,
            source->code_bytes_per_record,
            &code_bytes) ||
        !psql_bm25s_bm25v_mul_u64(
            source->score_count,
            sizeof(float),
            &score_bytes) ||
        code_bytes > PSQL_BM25S_BM25V_VECTOR_DENSE_MAX_CODE_BYTES ||
        score_bytes > PSQL_BM25S_BM25V_LEXICAL_ROW_DENSE_MAX_BYTES)
    {
        return;
    }
    codes = palloc(psql_bm25s_bm25v_alloc_size(
        code_bytes,
        "BM25v dense vector codes"
    ));
    source->vector_dense_scores = palloc(psql_bm25s_bm25v_alloc_size(
        score_bytes,
        "BM25v dense vector scores"
    ));
    source->vector_dense_score_count = source->score_count;
    psql_bm25s_bm25v_read_index_range(
        source->indexRelation,
        source->directory,
        source->codes_offset,
        code_bytes,
        codes
    );
    for (uint64_t row = 0; row < source->score_count; row++)
    {
        const uint8_t *row_code = codes + (row * source->code_bytes_per_record);
        float distance = psql_bm25s_bm25v_l2_code(
            row_code,
            source->mins,
            source->steps,
            source->query,
            source->dimensions
        );

        source->vector_dense_scores[row] = source->vector_weight *
            psql_bm25s_bm25v_fixed_vector_norm_l2(distance);
    }
    pfree(codes);
}

static float
psql_bm25s_bm25v_score_source_lookup_full_vector_l2(
    psql_bm25s_bm25v_score_source *source,
    uint64_t row
)
{
    uint64_t row_bytes;
    uint64_t vector_offset;
    double squared = 0.0;

    if (!source->has_full_vectors)
    {
        ereport(ERROR, (errmsg("BM25v full-vector source is unavailable")));
    }
    if (!psql_bm25s_bm25v_mul_u64(
            row,
            source->full_vector_bytes_per_record,
            &row_bytes) ||
        !psql_bm25s_bm25v_add_u64(
            source->full_vector_global_offset,
            row_bytes,
            &vector_offset))
    {
        ereport(ERROR, (errmsg("BM25v full-vector range overflows")));
    }
    psql_bm25s_bm25v_read_index_range(
        source->indexRelation,
        source->directory,
        vector_offset,
        source->full_vector_bytes_per_record,
        source->full_vector_row
    );
    for (uint32_t dim = 0; dim < source->dimensions; dim++)
    {
        float value = psql_bm25s_bm25v_read_f32_le(
            source->full_vector_row + (uint64_t) dim * sizeof(float)
        );
        double delta = (double) value - (double) source->query[dim];

        squared += delta * delta;
    }
    return source->vector_weight *
        psql_bm25s_bm25v_fixed_vector_norm_l2(sqrt(squared));
}

static float
psql_bm25s_bm25v_score_source_lookup_vector_l2(
    psql_bm25s_bm25v_score_source *source,
    uint64_t row
)
{
    uint64_t row_bytes;
    uint64_t code_offset;
    float distance;

    if (source->vector_weight == 0.0f)
    {
        return 0.0f;
    }
    if (source->has_full_vectors)
    {
        return psql_bm25s_bm25v_score_source_lookup_full_vector_l2(
            source,
            row
        );
    }
    if (source->vector_dense_scores != NULL)
    {
        if (row >= source->vector_dense_score_count)
        {
            ereport(ERROR, (errmsg("BM25v vector dense score is invalid")));
        }
        return source->vector_dense_scores[row];
    }
    if (!psql_bm25s_bm25v_mul_u64(
            row,
            source->code_bytes_per_record,
            &row_bytes) ||
        !psql_bm25s_bm25v_add_u64(
            source->codes_offset,
            row_bytes,
            &code_offset))
    {
        ereport(ERROR, (errmsg("BM25v vector score range overflows")));
    }
    psql_bm25s_bm25v_read_index_range(
        source->indexRelation,
        source->directory,
        code_offset,
        source->code_bytes_per_record,
        source->row_code
    );
    distance = psql_bm25s_bm25v_l2_code(
        source->row_code,
        source->mins,
        source->steps,
        source->query,
        source->dimensions
    );
    return source->vector_weight *
        psql_bm25s_bm25v_fixed_vector_norm_l2(distance);
}

static bool
psql_bm25s_bm25v_row_float_cache_lookup(
    psql_bm25s_bm25v_row_float_cache *cache,
    uint64_t row,
    float *value_out
)
{
    if (cache == NULL)
    {
        return false;
    }
    for (uint64_t index = 0; index < cache->count; index++)
    {
        if (cache->entries[index].row == row)
        {
            *value_out = cache->entries[index].value;
            return true;
        }
    }
    return false;
}

static void
psql_bm25s_bm25v_row_float_cache_store(
    psql_bm25s_bm25v_row_float_cache *cache,
    uint64_t row,
    float value
)
{
    uint64_t entry_bytes;

    if (cache == NULL)
    {
        return;
    }
    for (uint64_t index = 0; index < cache->count; index++)
    {
        if (cache->entries[index].row == row)
        {
            cache->entries[index].value = value;
            return;
        }
    }
    if (cache->count == cache->capacity)
    {
        uint64_t new_capacity = cache->capacity == 0 ?
            UINT64_C(32) : cache->capacity * 2;

        if (new_capacity < cache->capacity ||
            !psql_bm25s_bm25v_mul_u64(
                new_capacity,
                sizeof(*cache->entries),
                &entry_bytes))
        {
            ereport(ERROR, (errmsg("BM25v row float cache overflows")));
        }
        cache->entries = cache->entries == NULL ?
            palloc(psql_bm25s_bm25v_alloc_size(
                entry_bytes,
                "BM25v row float cache"
            )) :
            repalloc(
                cache->entries,
                psql_bm25s_bm25v_alloc_size(
                    entry_bytes,
                    "BM25v row float cache"
                )
            );
        cache->capacity = new_capacity;
    }
    cache->entries[cache->count++] = (psql_bm25s_bm25v_row_float_cache_entry) {
        .row = row,
        .value = value,
    };
}

static void
psql_bm25s_bm25v_row_float_cache_finish(
    psql_bm25s_bm25v_row_float_cache *cache
)
{
    if (cache != NULL && cache->entries != NULL)
    {
        pfree(cache->entries);
        cache->entries = NULL;
        cache->count = 0;
        cache->capacity = 0;
    }
}

static int
psql_bm25s_bm25v_row_float_cache_entry_cmp(const void *left, const void *right)
{
    const psql_bm25s_bm25v_row_float_cache_entry *left_entry = left;
    const psql_bm25s_bm25v_row_float_cache_entry *right_entry = right;

    if (left_entry->row < right_entry->row)
    {
        return -1;
    }
    if (left_entry->row > right_entry->row)
    {
        return 1;
    }
    return 0;
}

static uint64_t
psql_bm25s_bm25v_row_float_cache_contiguous_ranges(
    psql_bm25s_bm25v_row_float_cache *cache
)
{
    uint64_t ranges = 0;
    uint64_t previous_row = 0;

    if (cache == NULL || cache->count == 0)
    {
        return 0;
    }
    qsort(
        cache->entries,
        cache->count,
        sizeof(*cache->entries),
        psql_bm25s_bm25v_row_float_cache_entry_cmp
    );
    for (uint64_t index = 0; index < cache->count; index++)
    {
        uint64_t row = cache->entries[index].row;

        if (index == 0 || row != previous_row + 1)
        {
            ranges++;
        }
        previous_row = row;
    }
    return ranges;
}

static int
psql_bm25s_bm25v_u64_cmp(const void *left, const void *right)
{
    uint64_t left_value = *((const uint64_t *) left);
    uint64_t right_value = *((const uint64_t *) right);

    if (left_value < right_value)
    {
        return -1;
    }
    if (left_value > right_value)
    {
        return 1;
    }
    return 0;
}

static int
psql_bm25s_bm25v_tail_vector_upper_gather_request_cmp(
    const void *left,
    const void *right
)
{
    const psql_bm25s_bm25v_tail_vector_upper_gather_request *left_request =
        (const psql_bm25s_bm25v_tail_vector_upper_gather_request *) left;
    const psql_bm25s_bm25v_tail_vector_upper_gather_request *right_request =
        (const psql_bm25s_bm25v_tail_vector_upper_gather_request *) right;

    if (left_request->slot < right_request->slot)
    {
        return -1;
    }
    if (left_request->slot > right_request->slot)
    {
        return 1;
    }
    if (left_request->row < right_request->row)
    {
        return -1;
    }
    if (left_request->row > right_request->row)
    {
        return 1;
    }
    return 0;
}

static uint64_t
psql_bm25s_bm25v_popcount_u64(uint64_t value)
{
    uint64_t count = 0;

    while (value != 0)
    {
        value &= value - 1;
        count++;
    }
    return count;
}

static uint64_t
psql_bm25s_bm25v_sorted_u64_contiguous_ranges(
    const uint64_t *rows,
    uint64_t row_count
)
{
    uint64_t ranges = 0;
    uint64_t previous_row = 0;

    for (uint64_t index = 0; index < row_count; index++)
    {
        uint64_t row = rows[index];

        if (index == 0 || row != previous_row + 1)
        {
            ranges++;
        }
        previous_row = row;
    }
    return ranges;
}

static uint64_t
psql_bm25s_bm25v_hash_u64(uint64_t value)
{
    value ^= value >> 33;
    value *= UINT64_C(0xff51afd7ed558ccd);
    value ^= value >> 33;
    value *= UINT64_C(0xc4ceb9fe1a85ec53);
    value ^= value >> 33;
    return value;
}

static void
psql_bm25s_bm25v_score_cache_store(
    psql_bm25s_bm25v_score_cache *cache,
    uint64_t row,
    float value
);

static bool
psql_bm25s_bm25v_score_cache_lookup(
    psql_bm25s_bm25v_score_cache *cache,
    uint64_t row,
    float *value_out
)
{
    uint64_t mask;
    uint64_t slot;

    if (cache == NULL || value_out == NULL || cache->entries == NULL ||
        cache->capacity == 0 || (cache->capacity & (cache->capacity - 1)) != 0)
    {
        return false;
    }
    mask = cache->capacity - 1;
    slot = psql_bm25s_bm25v_hash_u64(row) & mask;
    for (uint64_t probe = 0; probe < cache->capacity; probe++)
    {
        psql_bm25s_bm25v_score_cache_entry *entry =
            cache->entries + slot;

        if (!entry->occupied)
        {
            return false;
        }
        if (entry->row == row)
        {
            *value_out = entry->value;
            return true;
        }
        slot = (slot + 1) & mask;
    }
    return false;
}

static void
psql_bm25s_bm25v_score_cache_grow(
    psql_bm25s_bm25v_score_cache *cache
)
{
    psql_bm25s_bm25v_score_cache_entry *old_entries;
    psql_bm25s_bm25v_score_cache_entry *new_entries;
    uint64_t old_capacity;
    uint64_t new_capacity;
    uint64_t entry_bytes;
    uint64_t old_count;

    if (cache == NULL)
    {
        return;
    }
    old_entries = cache->entries;
    old_capacity = cache->capacity;
    old_count = cache->count;
    new_capacity = old_capacity == 0 ? UINT64_C(64) : old_capacity * 2;
    if (new_capacity < old_capacity ||
        !psql_bm25s_bm25v_mul_u64(
            new_capacity,
            sizeof(*new_entries),
            &entry_bytes))
    {
        ereport(ERROR, (errmsg("BM25v score cache overflows")));
    }
    new_entries = palloc0(psql_bm25s_bm25v_alloc_size(
        entry_bytes,
        "BM25v source-union score cache"
    ));
    cache->entries = new_entries;
    cache->capacity = new_capacity;
    cache->count = 0;
    for (uint64_t index = 0; index < old_capacity; index++)
    {
        psql_bm25s_bm25v_score_cache_entry *entry = old_entries + index;

        if (!entry->occupied)
        {
            continue;
        }
        psql_bm25s_bm25v_score_cache_store(
            cache,
            entry->row,
            entry->value
        );
    }
    if (cache->count != old_count)
    {
        ereport(ERROR, (errmsg("BM25v score cache rehash mismatch")));
    }
    if (old_entries != NULL)
    {
        pfree(old_entries);
    }
}

static void
psql_bm25s_bm25v_score_cache_store(
    psql_bm25s_bm25v_score_cache *cache,
    uint64_t row,
    float value
)
{
    uint64_t mask;
    uint64_t slot;

    if (cache == NULL)
    {
        return;
    }
    if (cache->capacity == 0 || cache->count * 2 >= cache->capacity)
    {
        psql_bm25s_bm25v_score_cache_grow(cache);
    }
    mask = cache->capacity - 1;
    slot = psql_bm25s_bm25v_hash_u64(row) & mask;
    for (uint64_t probe = 0; probe < cache->capacity; probe++)
    {
        psql_bm25s_bm25v_score_cache_entry *entry =
            cache->entries + slot;

        if (!entry->occupied)
        {
            entry->occupied = true;
            entry->row = row;
            entry->value = value;
            cache->count++;
            return;
        }
        if (entry->row == row)
        {
            entry->value = value;
            return;
        }
        slot = (slot + 1) & mask;
    }
    ereport(ERROR, (errmsg("BM25v score cache is full")));
}

static void
psql_bm25s_bm25v_score_cache_finish(
    psql_bm25s_bm25v_score_cache *cache
)
{
    if (cache != NULL && cache->entries != NULL)
    {
        pfree(cache->entries);
        cache->entries = NULL;
        cache->count = 0;
        cache->capacity = 0;
    }
}

static bool
psql_bm25s_bm25v_row_set_seen_or_insert(
    uint64_t *slots,
    uint64_t slot_count,
    uint64_t row,
    bool allow_insert,
    bool *seen_out
)
{
    uint64_t mask;
    uint64_t slot;

    if (slots == NULL || slot_count == 0 || seen_out == NULL ||
        (slot_count & (slot_count - 1)) != 0 || row == UINT64_MAX)
    {
        return false;
    }
    mask = slot_count - 1;
    slot = psql_bm25s_bm25v_hash_u64(row) & mask;
    for (uint64_t probe = 0; probe < slot_count; probe++)
    {
        if (slots[slot] == row)
        {
            *seen_out = true;
            return true;
        }
        if (slots[slot] == UINT64_MAX)
        {
            *seen_out = false;
            if (allow_insert)
            {
                slots[slot] = row;
            }
            return true;
        }
        slot = (slot + 1) & mask;
    }
    return false;
}

static void
psql_bm25s_bm25v_collect_row_upper_field_term_stats(
    const psql_bm25s_bm25v_score_source *source,
    const uint64_t *rows,
    uint64_t row_count,
    psql_bm25s_bm25v_row_upper_prefetch_stats *stats
)
{
    if (stats == NULL || rows == NULL || row_count == 0)
    {
        return;
    }
    if (source == NULL ||
        source->lexical_row_query_mask == NULL ||
        !source->lexical_row_query_mask_complete)
    {
        stats->field_term_unknown_rows += row_count;
        return;
    }
    for (uint64_t option = 0;
         option < PSQL_BM25S_BM25V_FIELD_TERM_COMPACT_OPTION_COUNT;
         option++)
    {
        uint64_t block_rows =
            psql_bm25s_bm25v_field_term_compact_block_rows[option];
        uint64_t covered_position = 0;
        uint64_t current_block = UINT64_MAX;
        uint64_t current_mask = 0;

        for (uint64_t index = 0; index < row_count; index++)
        {
            uint64_t row = rows[index];
            uint64_t mask;
            uint64_t block;

            if (row >= source->lexical_row_query_mask_count)
            {
                continue;
            }
            mask = source->lexical_row_query_mask[row];
            if (mask == 0)
            {
                continue;
            }
            block = covered_position / block_rows;
            if (block != current_block)
            {
                if (current_mask != 0)
                {
                    stats->field_term_compact_label_block_refs[option] +=
                        psql_bm25s_bm25v_popcount_u64(current_mask);
                }
                stats->field_term_compact_payload_blocks[option]++;
                current_block = block;
                current_mask = 0;
            }
            current_mask |= mask;
            covered_position++;
        }
        if (current_mask != 0)
        {
            stats->field_term_compact_label_block_refs[option] +=
                psql_bm25s_bm25v_popcount_u64(current_mask);
        }
    }
    for (uint64_t index = 0; index < row_count; index++)
    {
        uint64_t row = rows[index];
        uint64_t mask;
        uint64_t label_hits;

        if (row >= source->lexical_row_query_mask_count)
        {
            stats->field_term_unknown_rows++;
            continue;
        }
        mask = source->lexical_row_query_mask[row];
        if (mask == 0)
        {
            stats->field_term_unmatched_rows++;
            continue;
        }
        label_hits = psql_bm25s_bm25v_popcount_u64(mask);
        stats->field_term_rows++;
        stats->field_term_label_hits += label_hits;
        stats->field_term_label_mask |= mask;
        if (label_hits > 1)
        {
            stats->field_term_multi_rows++;
        }
    }
}

static void
psql_bm25s_bm25v_select_field_term_compact_proto(
    const psql_bm25s_bm25v_row_upper_prefetch_stats *stats,
    uint64_t distinct_labels,
    uint64_t *block_rows_out,
    uint64_t *payload_blocks_out,
    uint64_t *label_block_refs_out,
    uint64_t *read_estimate_out,
    double *read_gain_out,
    double *storage_ratio_out
)
{
    uint64_t best_option = UINT64_MAX;
    double best_read_gain = 0.0;
    double best_storage_ratio = 0.0;

    if (stats == NULL || stats->field_term_rows == 0)
    {
        return;
    }
    for (uint64_t option = 0;
         option < PSQL_BM25S_BM25V_FIELD_TERM_COMPACT_OPTION_COUNT;
         option++)
    {
        uint64_t block_rows =
            psql_bm25s_bm25v_field_term_compact_block_rows[option];
        uint64_t payload_blocks =
            stats->field_term_compact_payload_blocks[option];
        uint64_t label_block_refs =
            stats->field_term_compact_label_block_refs[option];
        uint64_t bitmap_bytes =
            psql_bm25s_bm25v_div_ceil_u64(block_rows, UINT64_C(8));
        uint64_t block_ref_bytes =
            PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_REF_BYTES + bitmap_bytes;
        uint64_t read_estimate = distinct_labels + payload_blocks;
        double storage_bytes;
        double base_storage_bytes;
        double read_gain;
        double storage_ratio;
        double overread_ratio;

        if (payload_blocks == 0 || read_estimate == 0)
        {
            continue;
        }
        base_storage_bytes = (double) stats->field_term_rows *
            (double) PSQL_BM25S_BM25V_FIELD_TERM_ROW_UPPER_PAYLOAD_BYTES;
        storage_bytes = base_storage_bytes +
            (double) label_block_refs * (double) block_ref_bytes +
            (double) distinct_labels *
                (double) PSQL_BM25S_BM25V_FIELD_TERM_LABEL_HEADER_BYTES;
        storage_ratio = storage_bytes / base_storage_bytes;
        overread_ratio = (
            (double) payload_blocks * (double) block_rows -
            (double) stats->field_term_rows
        ) / (double) stats->field_term_rows;
        if (storage_ratio >
                PSQL_BM25S_BM25V_FIELD_TERM_COMPACT_MAX_STORAGE_RATIO ||
            overread_ratio >
                PSQL_BM25S_BM25V_FIELD_TERM_COMPACT_MAX_OVERREAD_RATIO)
        {
            continue;
        }
        read_gain = stats->range_reads > 0 ?
            (double) stats->range_reads / (double) read_estimate : 0.0;
        if (best_option == UINT64_MAX ||
            read_gain > best_read_gain ||
            (read_gain == best_read_gain &&
             storage_ratio < best_storage_ratio))
        {
            best_option = option;
            best_read_gain = read_gain;
            best_storage_ratio = storage_ratio;
        }
    }
    if (best_option == UINT64_MAX)
    {
        return;
    }
    *block_rows_out =
        psql_bm25s_bm25v_field_term_compact_block_rows[best_option];
    *payload_blocks_out =
        stats->field_term_compact_payload_blocks[best_option];
    *label_block_refs_out =
        stats->field_term_compact_label_block_refs[best_option];
    *read_estimate_out = distinct_labels + *payload_blocks_out;
    *read_gain_out = best_read_gain;
    *storage_ratio_out = best_storage_ratio;
}

static void
psql_bm25s_bm25v_row_list_append(
    uint64_t **rows,
    uint64_t *row_count,
    uint64_t *row_capacity,
    uint64_t row
)
{
    uint64_t row_bytes;

    if (*row_count == *row_capacity)
    {
        uint64_t new_capacity = *row_capacity == 0 ?
            UINT64_C(32) : *row_capacity * 2;

        if (new_capacity < *row_capacity ||
            !psql_bm25s_bm25v_mul_u64(
                new_capacity,
                sizeof(**rows),
                &row_bytes))
        {
            ereport(ERROR, (errmsg("BM25v row list overflows")));
        }
        *rows = *rows == NULL ?
            palloc(psql_bm25s_bm25v_alloc_size(
                row_bytes,
                "BM25v row list"
            )) :
            repalloc(
                *rows,
                psql_bm25s_bm25v_alloc_size(row_bytes, "BM25v row list")
            );
        *row_capacity = new_capacity;
    }
    (*rows)[(*row_count)++] = row;
}

static float
psql_bm25s_bm25v_score_source_vector_upper_l2(
    psql_bm25s_bm25v_score_source *source,
    uint64_t row
)
{
    uint64_t row_bytes;
    uint64_t code_offset;
    uint64_t error_bytes_offset;
    uint8_t error_bytes[sizeof(float)];
    float error;
    float approx;
    float lower;

    if (source->vector_weight == 0.0f)
    {
        return 0.0f;
    }
    if (source->kind != PSQL_BM25S_BM25V_SCORE_SOURCE_VECTOR_L2 &&
        source->kind != PSQL_BM25S_BM25V_SCORE_SOURCE_LEXICAL_ROW_VECTOR)
    {
        return source->vector_weight;
    }
    if (row >= source->score_count)
    {
        ereport(ERROR, (errmsg("BM25v vector upper row is out of range")));
    }
    if (!psql_bm25s_bm25v_mul_u64(
            row,
            source->code_bytes_per_record,
            &row_bytes) ||
        !psql_bm25s_bm25v_add_u64(source->codes_offset, row_bytes,
            &code_offset) ||
        !psql_bm25s_bm25v_mul_u64(row, sizeof(float), &error_bytes_offset) ||
        !psql_bm25s_bm25v_add_u64(
            source->errors_offset,
            error_bytes_offset,
            &error_bytes_offset))
    {
        ereport(ERROR, (errmsg("BM25v vector upper range overflows")));
    }
    psql_bm25s_bm25v_read_index_range(
        source->indexRelation,
        source->directory,
        error_bytes_offset,
        sizeof(error_bytes),
        error_bytes
    );
    error = psql_bm25s_bm25v_read_f32_le(error_bytes);
    if (!isfinite(error) || error < 0.0f)
    {
        ereport(ERROR, (errmsg("BM25v vector upper error is invalid")));
    }
    psql_bm25s_bm25v_read_index_range(
        source->indexRelation,
        source->directory,
        code_offset,
        source->code_bytes_per_record,
        source->row_code
    );
    approx = psql_bm25s_bm25v_l2_code(
        source->row_code,
        source->mins,
        source->steps,
        source->query,
        source->dimensions
    );
    lower = approx - error;
    if (lower < 0.0f)
    {
        lower = 0.0f;
    }
    return source->vector_weight *
        psql_bm25s_bm25v_fixed_vector_norm_l2(lower);
}

static void
psql_bm25s_bm25v_store_vector_upper_range_l2(
    psql_bm25s_bm25v_score_source *source,
    const uint64_t *rows,
    uint64_t row_count,
    psql_bm25s_bm25v_row_float_cache *vector_upper_cache,
    uint64_t *vector_upper_cache_misses,
    psql_bm25s_bm25v_row_upper_prefetch_stats *stats
)
{
    uint64_t first_row;
    uint64_t last_row;
    uint64_t span_rows;
    uint64_t row_bytes;
    uint64_t code_offset;
    uint64_t code_bytes;
    uint64_t error_offset;
    uint64_t error_bytes;
    uint8_t *codes;
    uint8_t *errors;

    if (row_count == 0)
    {
        return;
    }
    first_row = rows[0];
    last_row = rows[row_count - 1];
    if (last_row < first_row)
    {
        ereport(ERROR, (errmsg("BM25v row upper range is invalid")));
    }
    span_rows = last_row - first_row + 1;
    if (!psql_bm25s_bm25v_range_valid(
            source->score_count,
            first_row,
            span_rows))
    {
        ereport(ERROR, (errmsg("BM25v row upper range is out of bounds")));
    }
    if (!psql_bm25s_bm25v_mul_u64(
            first_row,
            source->code_bytes_per_record,
            &row_bytes) ||
        !psql_bm25s_bm25v_add_u64(source->codes_offset, row_bytes,
            &code_offset) ||
        !psql_bm25s_bm25v_mul_u64(
            span_rows,
            source->code_bytes_per_record,
            &code_bytes) ||
        !psql_bm25s_bm25v_mul_u64(first_row, sizeof(float), &error_offset) ||
        !psql_bm25s_bm25v_add_u64(source->errors_offset, error_offset,
            &error_offset) ||
        !psql_bm25s_bm25v_mul_u64(span_rows, sizeof(float), &error_bytes))
    {
        ereport(ERROR, (errmsg("BM25v row upper range overflows")));
    }
    codes = palloc(psql_bm25s_bm25v_alloc_size(
        code_bytes,
        "BM25v row upper code range"
    ));
    errors = palloc(psql_bm25s_bm25v_alloc_size(
        error_bytes,
        "BM25v row upper error range"
    ));
    psql_bm25s_bm25v_read_index_range(
        source->indexRelation,
        source->directory,
        code_offset,
        code_bytes,
        codes
    );
    psql_bm25s_bm25v_read_index_range(
        source->indexRelation,
        source->directory,
        error_offset,
        error_bytes,
        errors
    );
    if (stats != NULL)
    {
        stats->range_reads++;
        stats->range_read_rows += span_rows;
        stats->range_overread_rows += span_rows - row_count;
    }
    for (uint64_t index = 0; index < row_count; index++)
    {
        uint64_t row = rows[index];
        uint64_t offset_row = row - first_row;
        const uint8_t *row_code =
            codes + (offset_row * source->code_bytes_per_record);
        const uint8_t *row_error = errors + (offset_row * sizeof(float));
        float error = psql_bm25s_bm25v_read_f32_le(row_error);
        float approx;
        float lower;
        float row_vector_upper;

        if (!isfinite(error) || error < 0.0f)
        {
            ereport(ERROR, (errmsg("BM25v vector upper error is invalid")));
        }
        approx = psql_bm25s_bm25v_l2_code(
            row_code,
            source->mins,
            source->steps,
            source->query,
            source->dimensions
        );
        lower = approx - error;
        if (lower < 0.0f)
        {
            lower = 0.0f;
        }
        row_vector_upper = source->vector_weight *
            psql_bm25s_bm25v_fixed_vector_norm_l2(lower);
        psql_bm25s_bm25v_row_float_cache_store(
            vector_upper_cache,
            row,
            row_vector_upper
        );
        if (vector_upper_cache_misses != NULL)
        {
            (*vector_upper_cache_misses)++;
        }
    }
    pfree(errors);
    pfree(codes);
}

static void
psql_bm25s_bm25v_store_vector_upper_rows(
    psql_bm25s_bm25v_score_source *source,
    const uint64_t *rows,
    uint64_t row_count,
    psql_bm25s_bm25v_row_float_cache *vector_upper_cache,
    uint64_t *vector_upper_cache_misses,
    psql_bm25s_bm25v_row_upper_prefetch_stats *stats
)
{
    uint64_t start = 0;

    if (row_count == 0)
    {
        return;
    }
    if (source->kind != PSQL_BM25S_BM25V_SCORE_SOURCE_VECTOR_L2 &&
        source->kind != PSQL_BM25S_BM25V_SCORE_SOURCE_LEXICAL_ROW_VECTOR)
    {
        for (uint64_t index = 0; index < row_count; index++)
        {
            psql_bm25s_bm25v_row_float_cache_store(
                vector_upper_cache,
                rows[index],
                source->vector_weight
            );
            if (vector_upper_cache_misses != NULL)
            {
                (*vector_upper_cache_misses)++;
            }
        }
        return;
    }
    while (start < row_count)
    {
        uint64_t end = start + 1;
        uint64_t code_bytes;

        while (end < row_count)
        {
            uint64_t span_rows = rows[end] - rows[start] + 1;
            uint64_t useful_rows = end - start + 1;
            uint64_t max_span_rows;

            if (!psql_bm25s_bm25v_mul_u64(
                    useful_rows,
                    PSQL_BM25S_BM25V_ROW_UPPER_PREFETCH_MAX_SPAN_FACTOR,
                    &max_span_rows) ||
                span_rows > max_span_rows ||
                !psql_bm25s_bm25v_mul_u64(
                    span_rows,
                    source->code_bytes_per_record,
                    &code_bytes) ||
                code_bytes > PSQL_BM25S_BM25V_VECTOR_LEAF_BATCH_MAX_CODE_BYTES)
            {
                break;
            }
            end++;
        }
        psql_bm25s_bm25v_store_vector_upper_range_l2(
            source,
            rows + start,
            end - start,
            vector_upper_cache,
            vector_upper_cache_misses,
            stats
        );
        start = end;
    }
}

static bool
psql_bm25s_bm25v_predict_vector_upper_legacy_reads(
    const psql_bm25s_bm25v_score_source *source,
    const uint64_t *rows,
    uint64_t row_count,
    uint64_t *range_reads_out,
    uint64_t *read_rows_out
)
{
    uint64_t start = 0;
    uint64_t range_reads = 0;
    uint64_t read_rows = 0;

    if (source->kind != PSQL_BM25S_BM25V_SCORE_SOURCE_VECTOR_L2 &&
        source->kind != PSQL_BM25S_BM25V_SCORE_SOURCE_LEXICAL_ROW_VECTOR)
    {
        return false;
    }
    while (start < row_count)
    {
        uint64_t end = start + 1;

        while (end < row_count)
        {
            uint64_t span_rows = rows[end] - rows[start] + 1;
            uint64_t useful_rows = end - start + 1;
            uint64_t max_span_rows;
            uint64_t code_bytes;

            if (!psql_bm25s_bm25v_mul_u64(
                    useful_rows,
                    PSQL_BM25S_BM25V_ROW_UPPER_PREFETCH_MAX_SPAN_FACTOR,
                    &max_span_rows) ||
                span_rows > max_span_rows ||
                !psql_bm25s_bm25v_mul_u64(
                    span_rows,
                    source->code_bytes_per_record,
                    &code_bytes) ||
                code_bytes > PSQL_BM25S_BM25V_VECTOR_LEAF_BATCH_MAX_CODE_BYTES)
            {
                break;
            }
            end++;
        }
        if (!psql_bm25s_bm25v_add_u64(
                range_reads,
                UINT64_C(1),
                &range_reads))
        {
            return false;
        }
        if (!psql_bm25s_bm25v_add_u64(
                read_rows,
                rows[end - 1] - rows[start] + 1,
                &read_rows))
        {
            return false;
        }
        start = end;
    }
    *range_reads_out = range_reads;
    *read_rows_out = read_rows;
    return true;
}

static bool
psql_bm25s_bm25v_tail_vector_upper_row_offset(
    const psql_bm25s_bm25v_score_source *source,
    uint64_t row,
    uint64_t *row_offset_out
)
{
    uint64_t row_bytes;

    if (row >= source->score_count ||
        !psql_bm25s_bm25v_mul_u64(
            row,
            source->tail_vector_upper_row_record_bytes,
            &row_bytes) ||
        !psql_bm25s_bm25v_add_u64(
            source->tail_vector_upper_records_global_offset,
            row_bytes,
            row_offset_out))
    {
        return false;
    }
    return true;
}

static bool
psql_bm25s_bm25v_predict_tail_vector_upper_page_reads(
    const psql_bm25s_bm25v_score_source *source,
    const uint64_t *rows,
    uint64_t row_count,
    uint64_t *page_reads_out
)
{
    Size payload_capacity = psql_bm25s_bm25v_payload_capacity();
    uint64_t page_reads = 0;
    uint64_t previous_page = UINT64_MAX;

    for (uint64_t index = 0; index < row_count; index++)
    {
        uint64_t row_offset;
        uint64_t row_end;
        uint64_t first_page;
        uint64_t last_page;

        if (!psql_bm25s_bm25v_tail_vector_upper_row_offset(
                source,
                rows[index],
                &row_offset) ||
            !psql_bm25s_bm25v_add_u64(
                row_offset,
                source->tail_vector_upper_row_record_bytes - 1,
                &row_end))
        {
            return false;
        }
        first_page = row_offset / payload_capacity;
        last_page = row_end / payload_capacity;
        if (first_page != last_page)
        {
            uint64_t spanned_pages = last_page - first_page + 1;

            if (!psql_bm25s_bm25v_add_u64(
                    page_reads,
                    spanned_pages,
                    &page_reads))
            {
                return false;
            }
            previous_page = UINT64_MAX;
            continue;
        }
        if (first_page == previous_page)
        {
            continue;
        }
        if (!psql_bm25s_bm25v_add_u64(
                page_reads,
                UINT64_C(1),
                &page_reads))
        {
            return false;
        }
        previous_page = first_page;
    }
    *page_reads_out = page_reads;
    return true;
}

static bool
psql_bm25s_bm25v_should_use_tail_vector_upper_prefetch(
    const psql_bm25s_bm25v_score_source *source,
    const uint64_t *rows,
    uint64_t row_count
)
{
    uint64_t legacy_range_reads;
    uint64_t legacy_physical_reads;
    uint64_t legacy_read_rows;
    uint64_t legacy_row_bytes;
    uint64_t legacy_payload_bytes;
    uint64_t gather_payload_rows;
    uint64_t gather_payload_bytes;
    uint64_t tail_page_reads;
    uint64_t tail_payload_bytes;

    if (row_count == 0 ||
        (!source->has_tail_vector_upper_gather &&
         !source->has_tail_vector_upper))
    {
        return false;
    }
    if (!psql_bm25s_bm25v_predict_vector_upper_legacy_reads(
            source,
            rows,
            row_count,
            &legacy_range_reads,
            &legacy_read_rows))
    {
        return false;
    }
    if (!psql_bm25s_bm25v_add_u64(
            source->code_bytes_per_record,
            sizeof(float),
            &legacy_row_bytes) ||
        !psql_bm25s_bm25v_mul_u64(
            legacy_read_rows,
            legacy_row_bytes,
            &legacy_payload_bytes))
    {
        return false;
    }
    if (source->has_tail_vector_upper_gather)
    {
        if (!psql_bm25s_bm25v_add_u64(
                source->tail_vector_upper_gather_row_record_bytes,
                sizeof(uint64_t),
                &gather_payload_rows) ||
            !psql_bm25s_bm25v_mul_u64(
                row_count,
                gather_payload_rows,
                &gather_payload_bytes))
        {
            return false;
        }
        if (gather_payload_bytes < legacy_payload_bytes)
        {
            return true;
        }
    }
    if (!source->has_tail_vector_upper)
    {
        return false;
    }
    if (!psql_bm25s_bm25v_predict_tail_vector_upper_page_reads(
            source,
            rows,
            row_count,
            &tail_page_reads))
    {
        return false;
    }
    /*
     * The legacy row-upper reader performs two physical range reads per
     * logical span: one for PQ codes and one for row errors. BM25VU2 stores
     * both in a single page-local record, so compare against physical reads.
     */
    if (!psql_bm25s_bm25v_mul_u64(
            legacy_range_reads,
            UINT64_C(2),
            &legacy_physical_reads))
    {
        return false;
    }
    if (tail_page_reads > legacy_physical_reads)
    {
        return false;
    }
    /*
     * BM25VU2 carries a per-row header, so fewer rows alone is not enough.
     * Keep the existing range reader when the direct projection would move
     * more payload bytes.
     */
    if (!psql_bm25s_bm25v_mul_u64(
            row_count,
            source->tail_vector_upper_row_record_bytes,
            &tail_payload_bytes))
    {
        return false;
    }
    return tail_payload_bytes < legacy_payload_bytes;
}

static void
psql_bm25s_bm25v_store_tail_vector_upper_record_internal(
    psql_bm25s_bm25v_score_source *source,
    uint64_t row,
    const uint8_t *record,
    psql_bm25s_bm25v_row_float_cache *vector_upper_cache,
    uint64_t *vector_upper_cache_misses,
    bool count_cache_miss
)
{
    uint64_t row_id = psql_bm25s_bm25v_read_u64_le(record);
    uint32_t flags = psql_bm25s_bm25v_read_u32_le(record + 12);
    float error = psql_bm25s_bm25v_read_f32_le(record + 8);
    float approx;
    float lower;
    float row_vector_upper;

    if (row_id != row ||
        flags != PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_ROW_VALID ||
        !isfinite(error) ||
        error < 0.0f)
    {
        ereport(ERROR, (errmsg("BM25VU2 vector-upper row is corrupt")));
    }
    approx = psql_bm25s_bm25v_l2_code(
        record + PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_ROW_HEADER_BYTES,
        source->mins,
        source->steps,
        source->query,
        source->dimensions
    );
    lower = approx - error;
    if (lower < 0.0f)
    {
        lower = 0.0f;
    }
    row_vector_upper = source->vector_weight *
        psql_bm25s_bm25v_fixed_vector_norm_l2(lower);
    psql_bm25s_bm25v_row_float_cache_store(
        vector_upper_cache,
        row,
        row_vector_upper
    );
    if (count_cache_miss && vector_upper_cache_misses != NULL)
    {
        (*vector_upper_cache_misses)++;
    }
}

static void
psql_bm25s_bm25v_store_tail_vector_upper_record(
    psql_bm25s_bm25v_score_source *source,
    uint64_t row,
    const uint8_t *record,
    psql_bm25s_bm25v_row_float_cache *vector_upper_cache,
    uint64_t *vector_upper_cache_misses
)
{
    psql_bm25s_bm25v_store_tail_vector_upper_record_internal(
        source,
        row,
        record,
        vector_upper_cache,
        vector_upper_cache_misses,
        true
    );
}

static void
psql_bm25s_bm25v_store_tail_vector_upper_compact_record(
    psql_bm25s_bm25v_score_source *source,
    uint64_t row,
    const uint8_t *record,
    psql_bm25s_bm25v_row_float_cache *vector_upper_cache,
    uint64_t *vector_upper_cache_misses
)
{
    uint64_t row_id = psql_bm25s_bm25v_read_u64_le(record);
    uint32_t flags = psql_bm25s_bm25v_read_u32_le(record + 12);
    float row_vector_upper = psql_bm25s_bm25v_read_f32_le(record + 8);

    if (row_id != row ||
        row_id >= source->score_count ||
        flags != PSQL_BM25S_BM25V_TAIL_VECTOR_UPPER_ROW_VALID ||
        !isfinite(row_vector_upper) ||
        row_vector_upper < 0.0f)
    {
        ereport(ERROR, (errmsg("BM25VU4 vector-upper row is corrupt")));
    }
    psql_bm25s_bm25v_row_float_cache_store(
        vector_upper_cache,
        row,
        row_vector_upper
    );
    if (vector_upper_cache_misses != NULL)
    {
        (*vector_upper_cache_misses)++;
    }
}

static uint64_t
psql_bm25s_bm25v_store_tail_vector_upper_gather_page_extra_records(
    psql_bm25s_bm25v_score_source *source,
    uint64_t page_index_u64,
    uint64_t used_bytes,
    const uint8_t *payload_data,
    psql_bm25s_bm25v_row_float_cache *vector_upper_cache
)
{
    Size payload_capacity = psql_bm25s_bm25v_payload_capacity();
    uint64_t row_record_bytes =
        source->tail_vector_upper_gather_row_record_bytes;
    uint64_t records_offset =
        source->tail_vector_upper_gather_records_global_offset;
    uint64_t page_start;
    uint64_t page_end;
    uint64_t slot;
    uint64_t decoded = 0;

    if (vector_upper_cache == NULL || used_bytes == 0)
    {
        return 0;
    }
    if (!psql_bm25s_bm25v_mul_u64(
            page_index_u64,
            payload_capacity,
            &page_start) ||
        !psql_bm25s_bm25v_add_u64(page_start, used_bytes, &page_end))
    {
        ereport(ERROR, (errmsg("BM25VU3 page range overflows")));
    }
    if (page_end <= records_offset)
    {
        return 0;
    }
    if (page_start <= records_offset)
    {
        slot = 0;
    }
    else
    {
        uint64_t delta = page_start - records_offset;

        slot = delta / row_record_bytes;
        if ((delta % row_record_bytes) != 0)
        {
            slot++;
        }
    }

    while (slot < source->score_count)
    {
        uint64_t record_delta;
        uint64_t record_offset;
        uint64_t record_end;
        uint64_t page_offset;
        const uint8_t *record;
        uint64_t row_id;
        float cached;

        if (!psql_bm25s_bm25v_mul_u64(
                slot,
                row_record_bytes,
                &record_delta) ||
            !psql_bm25s_bm25v_add_u64(
                records_offset,
                record_delta,
                &record_offset) ||
            !psql_bm25s_bm25v_add_u64(
                record_offset,
                row_record_bytes,
                &record_end))
        {
            ereport(ERROR, (errmsg("BM25VU3 record range overflows")));
        }
        if (record_offset < page_start || record_end > page_end)
        {
            break;
        }
        page_offset = record_offset - page_start;
        if (page_offset + row_record_bytes > used_bytes)
        {
            break;
        }
        record = payload_data + page_offset;
        row_id = psql_bm25s_bm25v_read_u64_le(record);
        if (row_id >= source->score_count)
        {
            ereport(ERROR, (errmsg("BM25VU3 vector-upper row is corrupt")));
        }
        if (!psql_bm25s_bm25v_row_float_cache_lookup(
                vector_upper_cache,
                row_id,
                &cached))
        {
            psql_bm25s_bm25v_store_tail_vector_upper_record_internal(
                source,
                row_id,
                record,
                vector_upper_cache,
                NULL,
                false
            );
            decoded++;
        }
        slot++;
    }
    return decoded;
}

static bool
psql_bm25s_bm25v_tail_vector_upper_gather_map_offset(
    const psql_bm25s_bm25v_score_source *source,
    uint64_t row,
    uint64_t *map_offset_out
)
{
    uint64_t row_bytes;

    if (row >= source->score_count ||
        !psql_bm25s_bm25v_mul_u64(
            row,
            source->tail_vector_upper_gather_map_slot_bytes,
            &row_bytes) ||
        !psql_bm25s_bm25v_add_u64(
            source->tail_vector_upper_gather_map_global_offset,
            row_bytes,
            map_offset_out))
    {
        return false;
    }
    return true;
}

static uint32_t
psql_bm25s_bm25v_tail_vector_upper_gather_slot_bytes(uint64_t row_count)
{
    if (row_count <= (UINT64_C(1) << 16))
    {
        return 2;
    }
    if (row_count <= (UINT64_C(1) << 32))
    {
        return 4;
    }
    return 8;
}

static uint64_t
psql_bm25s_bm25v_tail_vector_upper_gather_read_slot(
    const psql_bm25s_bm25v_score_source *source,
    const uint8_t *ptr
)
{
    switch (source->tail_vector_upper_gather_map_slot_bytes)
    {
        case 2:
            return psql_bm25s_bm25v_read_u16_le(ptr);
        case 4:
            return psql_bm25s_bm25v_read_u32_le(ptr);
        case 8:
            return psql_bm25s_bm25v_read_u64_le(ptr);
        default:
            ereport(ERROR, (errmsg("unsupported BM25VU3 map slot width")));
            return 0;
    }
}

static bool
psql_bm25s_bm25v_tail_vector_upper_gather_record_offset(
    const psql_bm25s_bm25v_score_source *source,
    uint64_t slot,
    uint64_t *record_offset_out
)
{
    uint64_t slot_bytes;

    if (slot >= source->score_count ||
        !psql_bm25s_bm25v_mul_u64(
            slot,
            source->tail_vector_upper_gather_row_record_bytes,
            &slot_bytes) ||
        !psql_bm25s_bm25v_add_u64(
            source->tail_vector_upper_gather_records_global_offset,
            slot_bytes,
            record_offset_out))
    {
        return false;
    }
    return true;
}

static bool
psql_bm25s_bm25v_tail_vector_upper_compact_record_offset(
    uint64_t records_global_offset,
    uint64_t record_count,
    uint32_t row_record_bytes,
    uint64_t slot,
    uint64_t *record_offset_out
)
{
    uint64_t slot_bytes;

    if (slot >= record_count ||
        !psql_bm25s_bm25v_mul_u64(
            slot,
            row_record_bytes,
            &slot_bytes) ||
        !psql_bm25s_bm25v_add_u64(
            records_global_offset,
            slot_bytes,
            record_offset_out))
    {
        return false;
    }
    return true;
}

static void
psql_bm25s_bm25v_load_tail_vector_upper_gather_slots(
    psql_bm25s_bm25v_score_source *source,
    const uint64_t *rows,
    uint64_t row_count,
    psql_bm25s_bm25v_tail_vector_upper_gather_request *requests,
    psql_bm25s_bm25v_row_upper_prefetch_stats *stats
)
{
    Size payload_capacity = psql_bm25s_bm25v_payload_capacity();
    uint32_t slot_bytes = source->tail_vector_upper_gather_map_slot_bytes;
    uint64_t start = 0;

    while (start < row_count)
    {
        uint64_t first_offset;
        uint64_t first_page_u64;
        uint64_t end = start + 1;
        uint64_t page_used_bytes;
        const uint8_t *payload_data;

        if (!psql_bm25s_bm25v_tail_vector_upper_gather_map_offset(
                source,
                rows[start],
                &first_offset))
        {
            ereport(ERROR, (errmsg("BM25VU3 row-to-slot map is invalid")));
        }
        first_page_u64 = first_offset / payload_capacity;
        if (first_page_u64 > PG_UINT32_MAX)
        {
            ereport(ERROR, (errmsg("BM25VU3 row-to-slot map page is invalid")));
        }
        if ((first_offset % payload_capacity) + slot_bytes > payload_capacity)
        {
            uint8_t slot_data[sizeof(uint64_t)];
            uint64_t slot;
            uint64_t spanned_pages =
                ((first_offset + slot_bytes - 1) / payload_capacity) -
                first_page_u64 + 1;

            psql_bm25s_bm25v_read_index_range(
                source->indexRelation,
                source->directory,
                first_offset,
                slot_bytes,
                slot_data
            );
            slot = psql_bm25s_bm25v_tail_vector_upper_gather_read_slot(
                source,
                slot_data
            );
            if (slot >= source->score_count)
            {
                ereport(ERROR, (errmsg("BM25VU3 row-to-slot map is corrupt")));
            }
            requests[start].row = rows[start];
            requests[start].slot = slot;
            if (stats != NULL)
            {
                stats->range_reads += spanned_pages;
                stats->tail_vector_upper_gather_map_reads += spanned_pages;
            }
            start++;
            continue;
        }
        while (end < row_count)
        {
            uint64_t row_offset;

            if (!psql_bm25s_bm25v_tail_vector_upper_gather_map_offset(
                    source,
                    rows[end],
                    &row_offset) ||
                row_offset / payload_capacity != first_page_u64 ||
                (row_offset % payload_capacity) + slot_bytes >
                    payload_capacity)
            {
                break;
            }
            end++;
        }

        payload_data = psql_bm25s_bm25v_score_source_get_payload_page(
            source,
            first_page_u64,
            &page_used_bytes
        );
        for (uint64_t index = start; index < end; index++)
        {
            uint64_t row_offset;
            uint64_t page_offset;
            uint64_t slot;

            if (!psql_bm25s_bm25v_tail_vector_upper_gather_map_offset(
                    source,
                    rows[index],
                    &row_offset))
            {
                ereport(ERROR, (errmsg("BM25VU3 row-to-slot map is invalid")));
            }
            page_offset = row_offset % payload_capacity;
            if (page_offset + slot_bytes > page_used_bytes)
            {
                ereport(ERROR, (errmsg("BM25v payload range exceeds page")));
            }
            slot = psql_bm25s_bm25v_tail_vector_upper_gather_read_slot(
                source,
                payload_data + page_offset
            );
            if (slot >= source->score_count)
            {
                ereport(ERROR, (errmsg("BM25VU3 row-to-slot map is corrupt")));
            }
            requests[index].row = rows[index];
            requests[index].slot = slot;
        }
        if (stats != NULL)
        {
            stats->range_reads++;
            stats->tail_vector_upper_gather_map_reads++;
        }
        start = end;
    }
}

static void
psql_bm25s_bm25v_store_tail_vector_upper_gather_requests(
    psql_bm25s_bm25v_score_source *source,
    psql_bm25s_bm25v_tail_vector_upper_gather_request *requests,
    uint64_t request_count,
    psql_bm25s_bm25v_row_float_cache *vector_upper_cache,
    uint64_t *vector_upper_cache_misses,
    psql_bm25s_bm25v_row_upper_prefetch_stats *stats
)
{
    Size payload_capacity = psql_bm25s_bm25v_payload_capacity();
    uint64_t start = 0;

    if (request_count == 0)
    {
        return;
    }
    qsort(
        requests,
        request_count,
        sizeof(*requests),
        psql_bm25s_bm25v_tail_vector_upper_gather_request_cmp
    );

    while (start < request_count)
    {
        uint64_t first_offset;
        uint64_t first_end;
        uint64_t first_page_u64;
        uint64_t end = start + 1;
        uint64_t row_record_bytes =
            source->tail_vector_upper_gather_row_record_bytes;
        uint64_t page_used_bytes;
        const uint8_t *payload_data;

        if (!psql_bm25s_bm25v_tail_vector_upper_gather_record_offset(
                source,
                requests[start].slot,
                &first_offset) ||
            !psql_bm25s_bm25v_add_u64(
                first_offset,
                row_record_bytes - 1,
                &first_end))
        {
            ereport(ERROR, (errmsg("BM25VU3 vector-upper row is invalid")));
        }
        first_page_u64 = first_offset / payload_capacity;
        if (first_page_u64 > PG_UINT32_MAX)
        {
            ereport(ERROR, (errmsg("BM25VU3 vector-upper row page is invalid")));
        }
        if (first_end / payload_capacity != first_page_u64)
        {
            uint64_t spanned_pages =
                (first_end / payload_capacity) - first_page_u64 + 1;
            uint8_t *record = palloc(psql_bm25s_bm25v_alloc_size(
                row_record_bytes,
                "BM25VU3 vector-upper straddled row"
            ));

            psql_bm25s_bm25v_read_index_range(
                source->indexRelation,
                source->directory,
                first_offset,
                row_record_bytes,
                record
            );
            psql_bm25s_bm25v_store_tail_vector_upper_record(
                source,
                requests[start].row,
                record,
                vector_upper_cache,
                vector_upper_cache_misses
            );
            if (stats != NULL)
            {
                stats->range_reads += spanned_pages;
                stats->range_read_rows++;
                stats->tail_vector_upper_gather_record_reads += spanned_pages;
            }
            pfree(record);
            start++;
            continue;
        }

        while (end < request_count)
        {
            uint64_t row_offset;
            uint64_t row_end;

            if (!psql_bm25s_bm25v_tail_vector_upper_gather_record_offset(
                    source,
                    requests[end].slot,
                    &row_offset) ||
                !psql_bm25s_bm25v_add_u64(
                    row_offset,
                    row_record_bytes - 1,
                    &row_end) ||
                row_offset / payload_capacity != first_page_u64 ||
                row_end / payload_capacity != first_page_u64)
            {
                break;
            }
            end++;
        }

        payload_data = psql_bm25s_bm25v_score_source_get_payload_page(
            source,
            first_page_u64,
            &page_used_bytes
        );
        for (uint64_t index = start; index < end; index++)
        {
            uint64_t row_offset;
            uint64_t page_offset;

            if (!psql_bm25s_bm25v_tail_vector_upper_gather_record_offset(
                    source,
                    requests[index].slot,
                    &row_offset))
            {
                ereport(ERROR, (errmsg("BM25VU3 vector-upper row is invalid")));
            }
            page_offset = row_offset % payload_capacity;
            if (page_offset + row_record_bytes > page_used_bytes)
            {
                ereport(ERROR, (errmsg("BM25v payload range exceeds page")));
            }
            psql_bm25s_bm25v_store_tail_vector_upper_record(
                source,
                requests[index].row,
                payload_data + page_offset,
                vector_upper_cache,
                vector_upper_cache_misses
            );
        }
        {
            uint64_t extra_rows =
                psql_bm25s_bm25v_store_tail_vector_upper_gather_page_extra_records(
                    source,
                    first_page_u64,
                    page_used_bytes,
                    payload_data,
                    vector_upper_cache
                );

            if (stats != NULL)
            {
                stats->range_overread_rows += extra_rows;
                stats->range_read_rows += end - start + extra_rows;
            }
        }
        if (stats != NULL)
        {
            stats->range_reads++;
            stats->tail_vector_upper_gather_record_reads++;
        }
        start = end;
    }
}

static void
psql_bm25s_bm25v_store_tail_vector_upper_compact_requests(
    psql_bm25s_bm25v_score_source *source,
    psql_bm25s_bm25v_tail_vector_upper_gather_request *requests,
    uint64_t request_count,
    uint64_t records_global_offset,
    uint64_t record_count,
    uint32_t row_record_bytes,
    const char *section_label,
    psql_bm25s_bm25v_row_float_cache *vector_upper_cache,
    uint64_t *vector_upper_cache_misses,
    psql_bm25s_bm25v_row_upper_prefetch_stats *stats
)
{
    Size payload_capacity = psql_bm25s_bm25v_payload_capacity();
    uint64_t start = 0;

    if (request_count == 0)
    {
        return;
    }
    qsort(
        requests,
        request_count,
        sizeof(*requests),
        psql_bm25s_bm25v_tail_vector_upper_gather_request_cmp
    );

    while (start < request_count)
    {
        uint64_t first_offset;
        uint64_t first_end;
        uint64_t first_page_u64;
        uint64_t end = start + 1;
        uint64_t page_used_bytes;
        const uint8_t *payload_data;

        if (!psql_bm25s_bm25v_tail_vector_upper_compact_record_offset(
                records_global_offset,
                record_count,
                row_record_bytes,
                requests[start].slot,
                &first_offset) ||
            !psql_bm25s_bm25v_add_u64(
                first_offset,
                row_record_bytes - 1,
                &first_end))
        {
            ereport(
                ERROR,
                (errmsg("%s vector-upper row is invalid", section_label))
            );
        }
        first_page_u64 = first_offset / payload_capacity;
        if (first_page_u64 > PG_UINT32_MAX)
        {
            ereport(
                ERROR,
                (errmsg("%s vector-upper row page is invalid", section_label))
            );
        }
        if (first_end / payload_capacity != first_page_u64)
        {
            uint64_t spanned_pages =
                (first_end / payload_capacity) - first_page_u64 + 1;
            uint8_t *record = palloc(psql_bm25s_bm25v_alloc_size(
                row_record_bytes,
                "compact vector-upper straddled row"
            ));

            psql_bm25s_bm25v_read_index_range(
                source->indexRelation,
                source->directory,
                first_offset,
                row_record_bytes,
                record
            );
            psql_bm25s_bm25v_store_tail_vector_upper_compact_record(
                source,
                requests[start].row,
                record,
                vector_upper_cache,
                vector_upper_cache_misses
            );
            if (stats != NULL)
            {
                stats->range_reads += spanned_pages;
                stats->range_read_rows++;
                stats->tail_vector_upper_gather_record_reads += spanned_pages;
            }
            pfree(record);
            start++;
            continue;
        }

        while (end < request_count)
        {
            uint64_t row_offset;
            uint64_t row_end;

            if (!psql_bm25s_bm25v_tail_vector_upper_compact_record_offset(
                    records_global_offset,
                    record_count,
                    row_record_bytes,
                    requests[end].slot,
                    &row_offset) ||
                !psql_bm25s_bm25v_add_u64(
                    row_offset,
                    row_record_bytes - 1,
                    &row_end) ||
                row_offset / payload_capacity != first_page_u64 ||
                row_end / payload_capacity != first_page_u64)
            {
                break;
            }
            end++;
        }

        payload_data = psql_bm25s_bm25v_score_source_get_payload_page(
            source,
            first_page_u64,
            &page_used_bytes
        );
        for (uint64_t index = start; index < end; index++)
        {
            uint64_t row_offset;
            uint64_t page_offset;

            if (!psql_bm25s_bm25v_tail_vector_upper_compact_record_offset(
                    records_global_offset,
                    record_count,
                    row_record_bytes,
                    requests[index].slot,
                    &row_offset))
            {
                ereport(
                    ERROR,
                    (errmsg("%s vector-upper row is invalid", section_label))
                );
            }
            page_offset = row_offset % payload_capacity;
            if (page_offset + row_record_bytes > page_used_bytes)
            {
                ereport(ERROR, (errmsg("BM25v payload range exceeds page")));
            }
            psql_bm25s_bm25v_store_tail_vector_upper_compact_record(
                source,
                requests[index].row,
                payload_data + page_offset,
                vector_upper_cache,
                vector_upper_cache_misses
            );
        }
        if (stats != NULL)
        {
            stats->range_read_rows += end - start;
        }
        if (stats != NULL)
        {
            stats->range_reads++;
            stats->tail_vector_upper_gather_record_reads++;
        }
        start = end;
    }
}

static void
psql_bm25s_bm25v_store_tail_vector_upper_active_gather_requests(
    psql_bm25s_bm25v_score_source *source,
    psql_bm25s_bm25v_tail_vector_upper_gather_request *requests,
    uint64_t request_count,
    psql_bm25s_bm25v_row_float_cache *vector_upper_cache,
    uint64_t *vector_upper_cache_misses,
    psql_bm25s_bm25v_row_upper_prefetch_stats *stats
)
{
    psql_bm25s_bm25v_store_tail_vector_upper_compact_requests(
        source,
        requests,
        request_count,
        source->tail_vector_upper_active_gather_records_global_offset,
        source->tail_vector_upper_active_gather_record_count,
        source->tail_vector_upper_active_gather_row_record_bytes,
        "BM25VU4",
        vector_upper_cache,
        vector_upper_cache_misses,
        stats
    );
}

static void
psql_bm25s_bm25v_store_tail_vector_upper_compact_proof_requests(
    psql_bm25s_bm25v_score_source *source,
    psql_bm25s_bm25v_tail_vector_upper_gather_request *requests,
    uint64_t request_count,
    psql_bm25s_bm25v_row_float_cache *vector_upper_cache,
    uint64_t *vector_upper_cache_misses,
    psql_bm25s_bm25v_row_upper_prefetch_stats *stats
)
{
    psql_bm25s_bm25v_store_tail_vector_upper_compact_requests(
        source,
        requests,
        request_count,
        source->tail_vector_upper_compact_proof_records_global_offset,
        source->tail_vector_upper_compact_proof_record_count,
        source->tail_vector_upper_compact_proof_row_record_bytes,
        "BM25VU5",
        vector_upper_cache,
        vector_upper_cache_misses,
        stats
    );
}

static void
psql_bm25s_bm25v_store_tail_vector_upper_gather_rows(
    psql_bm25s_bm25v_score_source *source,
    const uint64_t *rows,
    uint64_t row_count,
    psql_bm25s_bm25v_row_float_cache *vector_upper_cache,
    uint64_t *vector_upper_cache_misses,
    psql_bm25s_bm25v_row_upper_prefetch_stats *stats
)
{
    uint64_t request_bytes;
    psql_bm25s_bm25v_tail_vector_upper_gather_request *requests;

    if (!psql_bm25s_bm25v_mul_u64(
            row_count,
            sizeof(*requests),
            &request_bytes))
    {
        ereport(ERROR, (errmsg("BM25VU3 request list overflows")));
    }
    requests = palloc(psql_bm25s_bm25v_alloc_size(
        request_bytes,
        "BM25VU3 request list"
    ));
    psql_bm25s_bm25v_load_tail_vector_upper_gather_slots(
        source,
        rows,
        row_count,
        requests,
        stats
    );
    psql_bm25s_bm25v_store_tail_vector_upper_gather_requests(
        source,
        requests,
        row_count,
        vector_upper_cache,
        vector_upper_cache_misses,
        stats
    );
    pfree(requests);
}

static void
psql_bm25s_bm25v_store_tail_vector_upper_rows(
    psql_bm25s_bm25v_score_source *source,
    const uint64_t *rows,
    uint64_t row_count,
    psql_bm25s_bm25v_row_float_cache *vector_upper_cache,
    uint64_t *vector_upper_cache_misses,
    psql_bm25s_bm25v_row_upper_prefetch_stats *stats
)
{
    Size payload_capacity = psql_bm25s_bm25v_payload_capacity();
    uint64_t start = 0;

    if (row_count == 0)
    {
        return;
    }
    if (source->has_tail_vector_upper_gather)
    {
        psql_bm25s_bm25v_store_tail_vector_upper_gather_rows(
            source,
            rows,
            row_count,
            vector_upper_cache,
            vector_upper_cache_misses,
            stats
        );
        return;
    }
    if (!source->has_tail_vector_upper)
    {
        ereport(ERROR, (errmsg("BM25VU2 vector-upper section is unavailable")));
    }
    while (start < row_count)
    {
        uint64_t first_offset;
        uint64_t first_end;
        uint64_t first_page_u64;
        uint64_t end = start + 1;
        uint64_t page_used_bytes;
        const uint8_t *payload_data;
        uint64_t row_record_bytes =
            source->tail_vector_upper_row_record_bytes;

        if (!psql_bm25s_bm25v_tail_vector_upper_row_offset(
                source,
                rows[start],
                &first_offset) ||
            !psql_bm25s_bm25v_add_u64(
                first_offset,
                row_record_bytes - 1,
                &first_end))
        {
            ereport(ERROR, (errmsg("BM25VU2 vector-upper row is invalid")));
        }
        first_page_u64 = first_offset / payload_capacity;
        if (first_page_u64 > PG_UINT32_MAX)
        {
            ereport(ERROR, (errmsg("BM25VU2 vector-upper row page is invalid")));
        }
        if (first_end / payload_capacity != first_page_u64)
        {
            uint64_t spanned_pages =
                (first_end / payload_capacity) - first_page_u64 + 1;
            uint8_t *record = palloc(psql_bm25s_bm25v_alloc_size(
                row_record_bytes,
                "BM25VU2 vector-upper straddled row"
            ));

            psql_bm25s_bm25v_read_index_range(
                source->indexRelation,
                source->directory,
                first_offset,
                row_record_bytes,
                record
            );
            psql_bm25s_bm25v_store_tail_vector_upper_record(
                source,
                rows[start],
                record,
                vector_upper_cache,
                vector_upper_cache_misses
            );
            if (stats != NULL)
            {
                stats->range_reads += spanned_pages;
                stats->range_read_rows++;
            }
            pfree(record);
            start++;
            continue;
        }

        while (end < row_count)
        {
            uint64_t row_offset;
            uint64_t row_end;

            if (!psql_bm25s_bm25v_tail_vector_upper_row_offset(
                    source,
                    rows[end],
                    &row_offset) ||
                !psql_bm25s_bm25v_add_u64(
                    row_offset,
                    row_record_bytes - 1,
                    &row_end) ||
                row_offset / payload_capacity != first_page_u64 ||
                row_end / payload_capacity != first_page_u64)
            {
                break;
            }
            end++;
        }

        payload_data = psql_bm25s_bm25v_score_source_get_payload_page(
            source,
            first_page_u64,
            &page_used_bytes
        );

        for (uint64_t index = start; index < end; index++)
        {
            uint64_t row_offset;
            uint64_t page_offset;

            if (!psql_bm25s_bm25v_tail_vector_upper_row_offset(
                    source,
                    rows[index],
                    &row_offset))
            {
                ereport(ERROR, (errmsg("BM25VU2 vector-upper row is invalid")));
            }
            page_offset = row_offset % payload_capacity;
            if (page_offset + row_record_bytes > page_used_bytes)
            {
                ereport(ERROR, (errmsg("BM25v payload range exceeds page")));
            }
            psql_bm25s_bm25v_store_tail_vector_upper_record(
                source,
                rows[index],
                payload_data + page_offset,
                vector_upper_cache,
                vector_upper_cache_misses
            );
        }
        if (stats != NULL)
        {
            stats->range_reads++;
            stats->range_read_rows += end - start;
        }
        start = end;
    }
}

static void
psql_bm25s_bm25v_prefetch_vector_upper_gather_slot_rows(
    psql_bm25s_bm25v_score_source *score_source,
    uint64_t *rows,
    uint64_t *slots,
    uint64_t row_count,
    psql_bm25s_bm25v_row_float_cache *vector_upper_cache,
    uint64_t *vector_upper_cache_hits,
    uint64_t *vector_upper_cache_misses,
    psql_bm25s_bm25v_row_upper_prefetch_stats *stats,
    bool collect_timing
)
{
    psql_bm25s_bm25v_tail_vector_upper_gather_request *requests;
    uint64_t request_bytes;
    uint64_t request_count = 0;
    instr_time phase_start;

    if (row_count == 0 || rows == NULL || slots == NULL ||
        vector_upper_cache == NULL)
    {
        return;
    }
    if (collect_timing)
    {
        INSTR_TIME_SET_CURRENT(phase_start);
    }
    if (stats != NULL)
    {
        uint64_t *stats_rows;
        uint64_t unique_count = 0;
        uint64_t span_rows;

        if (!psql_bm25s_bm25v_mul_u64(
                row_count,
                sizeof(*stats_rows),
                &request_bytes))
        {
            ereport(ERROR, (errmsg("BM25v stats row list overflows")));
        }
        stats_rows = palloc(psql_bm25s_bm25v_alloc_size(
            request_bytes,
            "BM25v vector-upper stats rows"
        ));
        memcpy(stats_rows, rows, (size_t) request_bytes);
        qsort(
            stats_rows,
            row_count,
            sizeof(*stats_rows),
            psql_bm25s_bm25v_u64_cmp
        );
        for (uint64_t index = 0; index < row_count; index++)
        {
            if (index == 0 || stats_rows[index] != stats_rows[index - 1])
            {
                stats_rows[unique_count++] = stats_rows[index];
            }
        }
        span_rows = stats_rows[unique_count - 1] - stats_rows[0];
        if (span_rows < UINT64_MAX)
        {
            span_rows++;
        }
        stats->batches++;
        stats->rows += row_count;
        stats->unique_rows += unique_count;
        stats->duplicate_rows += row_count - unique_count;
        stats->contiguous_ranges +=
            psql_bm25s_bm25v_sorted_u64_contiguous_ranges(
                stats_rows,
                unique_count
            );
        stats->span_rows += span_rows;
        psql_bm25s_bm25v_collect_row_upper_field_term_stats(
            score_source,
            stats_rows,
            unique_count,
            stats
        );
        pfree(stats_rows);
    }
    if (!psql_bm25s_bm25v_mul_u64(
            row_count,
            sizeof(*requests),
            &request_bytes))
    {
        ereport(ERROR, (errmsg("BM25VU3 request list overflows")));
    }
    requests = palloc(psql_bm25s_bm25v_alloc_size(
        request_bytes,
        "BM25VU3 direct request list"
    ));
    for (uint64_t index = 0; index < row_count; index++)
    {
        float row_vector_upper;

        if (psql_bm25s_bm25v_row_float_cache_lookup(
                vector_upper_cache,
                rows[index],
                &row_vector_upper))
        {
            if (vector_upper_cache_hits != NULL)
            {
                (*vector_upper_cache_hits)++;
            }
            continue;
        }
        requests[request_count++] =
            (psql_bm25s_bm25v_tail_vector_upper_gather_request) {
                .row = rows[index],
                .slot = slots[index],
            };
    }
    psql_bm25s_bm25v_store_tail_vector_upper_gather_requests(
        score_source,
        requests,
        request_count,
        vector_upper_cache,
        vector_upper_cache_misses,
        stats
    );
    pfree(requests);
    if (collect_timing && stats != NULL)
    {
        stats->elapsed_ms += psql_bm25s_bm25v_elapsed_ms(phase_start);
    }
}

static void
psql_bm25s_bm25v_prefetch_vector_upper_active_gather_slot_rows(
    psql_bm25s_bm25v_score_source *score_source,
    uint64_t *rows,
    uint64_t *slots,
    uint64_t row_count,
    psql_bm25s_bm25v_row_float_cache *vector_upper_cache,
    uint64_t *vector_upper_cache_hits,
    uint64_t *vector_upper_cache_misses,
    psql_bm25s_bm25v_row_upper_prefetch_stats *stats,
    bool collect_timing
)
{
    psql_bm25s_bm25v_tail_vector_upper_gather_request *requests;
    uint64_t request_bytes;
    uint64_t request_count = 0;
    instr_time phase_start;

    if (row_count == 0 || rows == NULL || slots == NULL ||
        vector_upper_cache == NULL)
    {
        return;
    }
    if (collect_timing)
    {
        INSTR_TIME_SET_CURRENT(phase_start);
    }
    if (stats != NULL)
    {
        uint64_t *stats_rows;
        uint64_t unique_count = 0;
        uint64_t span_rows;

        if (!psql_bm25s_bm25v_mul_u64(
                row_count,
                sizeof(*stats_rows),
                &request_bytes))
        {
            ereport(ERROR, (errmsg("BM25v stats row list overflows")));
        }
        stats_rows = palloc(psql_bm25s_bm25v_alloc_size(
            request_bytes,
            "BM25v active vector-upper stats rows"
        ));
        memcpy(stats_rows, rows, (size_t) request_bytes);
        qsort(
            stats_rows,
            row_count,
            sizeof(*stats_rows),
            psql_bm25s_bm25v_u64_cmp
        );
        for (uint64_t index = 0; index < row_count; index++)
        {
            if (index == 0 || stats_rows[index] != stats_rows[index - 1])
            {
                stats_rows[unique_count++] = stats_rows[index];
            }
        }
        span_rows = stats_rows[unique_count - 1] - stats_rows[0];
        if (span_rows < UINT64_MAX)
        {
            span_rows++;
        }
        stats->batches++;
        stats->rows += row_count;
        stats->unique_rows += unique_count;
        stats->duplicate_rows += row_count - unique_count;
        stats->contiguous_ranges +=
            psql_bm25s_bm25v_sorted_u64_contiguous_ranges(
                stats_rows,
                unique_count
            );
        stats->span_rows += span_rows;
        psql_bm25s_bm25v_collect_row_upper_field_term_stats(
            score_source,
            stats_rows,
            unique_count,
            stats
        );
        pfree(stats_rows);
    }
    if (!psql_bm25s_bm25v_mul_u64(
            row_count,
            sizeof(*requests),
            &request_bytes))
    {
        ereport(ERROR, (errmsg("BM25VU4 request list overflows")));
    }
    requests = palloc(psql_bm25s_bm25v_alloc_size(
        request_bytes,
        "BM25VU4 direct request list"
    ));
    for (uint64_t index = 0; index < row_count; index++)
    {
        float row_vector_upper;

        if (psql_bm25s_bm25v_row_float_cache_lookup(
                vector_upper_cache,
                rows[index],
                &row_vector_upper))
        {
            if (vector_upper_cache_hits != NULL)
            {
                (*vector_upper_cache_hits)++;
            }
            continue;
        }
        requests[request_count++] =
            (psql_bm25s_bm25v_tail_vector_upper_gather_request) {
                .row = rows[index],
                .slot = slots[index],
            };
    }
    psql_bm25s_bm25v_store_tail_vector_upper_active_gather_requests(
        score_source,
        requests,
        request_count,
        vector_upper_cache,
        vector_upper_cache_misses,
        stats
    );
    pfree(requests);
    if (collect_timing && stats != NULL)
    {
        stats->elapsed_ms += psql_bm25s_bm25v_elapsed_ms(phase_start);
    }
}

static void
psql_bm25s_bm25v_prefetch_vector_upper_compact_proof_slot_rows(
    psql_bm25s_bm25v_score_source *score_source,
    uint64_t *rows,
    uint64_t *slots,
    uint64_t row_count,
    psql_bm25s_bm25v_row_float_cache *vector_upper_cache,
    uint64_t *vector_upper_cache_hits,
    uint64_t *vector_upper_cache_misses,
    psql_bm25s_bm25v_row_upper_prefetch_stats *stats,
    bool collect_timing
)
{
    psql_bm25s_bm25v_tail_vector_upper_gather_request *requests;
    uint64_t request_bytes;
    uint64_t request_count = 0;
    instr_time phase_start;

    if (row_count == 0 || rows == NULL || slots == NULL ||
        vector_upper_cache == NULL)
    {
        return;
    }
    if (collect_timing)
    {
        INSTR_TIME_SET_CURRENT(phase_start);
    }
    if (stats != NULL)
    {
        uint64_t *stats_rows;
        uint64_t unique_count = 0;
        uint64_t span_rows;

        if (!psql_bm25s_bm25v_mul_u64(
                row_count,
                sizeof(*stats_rows),
                &request_bytes))
        {
            ereport(ERROR, (errmsg("BM25v stats row list overflows")));
        }
        stats_rows = palloc(psql_bm25s_bm25v_alloc_size(
            request_bytes,
            "BM25v compact-proof vector-upper stats rows"
        ));
        memcpy(stats_rows, rows, (size_t) request_bytes);
        qsort(
            stats_rows,
            row_count,
            sizeof(*stats_rows),
            psql_bm25s_bm25v_u64_cmp
        );
        for (uint64_t index = 0; index < row_count; index++)
        {
            if (index == 0 || stats_rows[index] != stats_rows[index - 1])
            {
                stats_rows[unique_count++] = stats_rows[index];
            }
        }
        span_rows = stats_rows[unique_count - 1] - stats_rows[0];
        if (span_rows < UINT64_MAX)
        {
            span_rows++;
        }
        stats->batches++;
        stats->rows += row_count;
        stats->unique_rows += unique_count;
        stats->duplicate_rows += row_count - unique_count;
        stats->contiguous_ranges +=
            psql_bm25s_bm25v_sorted_u64_contiguous_ranges(
                stats_rows,
                unique_count
            );
        stats->span_rows += span_rows;
        psql_bm25s_bm25v_collect_row_upper_field_term_stats(
            score_source,
            stats_rows,
            unique_count,
            stats
        );
        pfree(stats_rows);
    }
    if (!psql_bm25s_bm25v_mul_u64(
            row_count,
            sizeof(*requests),
            &request_bytes))
    {
        ereport(ERROR, (errmsg("BM25VU5 request list overflows")));
    }
    requests = palloc(psql_bm25s_bm25v_alloc_size(
        request_bytes,
        "BM25VU5 direct request list"
    ));
    for (uint64_t index = 0; index < row_count; index++)
    {
        float row_vector_upper;

        if (psql_bm25s_bm25v_row_float_cache_lookup(
                vector_upper_cache,
                rows[index],
                &row_vector_upper))
        {
            if (vector_upper_cache_hits != NULL)
            {
                (*vector_upper_cache_hits)++;
            }
            continue;
        }
        requests[request_count++] =
            (psql_bm25s_bm25v_tail_vector_upper_gather_request) {
                .row = rows[index],
                .slot = slots[index],
            };
    }
    psql_bm25s_bm25v_store_tail_vector_upper_compact_proof_requests(
        score_source,
        requests,
        request_count,
        vector_upper_cache,
        vector_upper_cache_misses,
        stats
    );
    pfree(requests);
    if (collect_timing && stats != NULL)
    {
        stats->elapsed_ms += psql_bm25s_bm25v_elapsed_ms(phase_start);
    }
}

static void
psql_bm25s_bm25v_prefetch_vector_upper_rows(
    psql_bm25s_bm25v_score_source *score_source,
    uint64_t *rows,
    uint64_t row_count,
    psql_bm25s_bm25v_row_float_cache *vector_upper_cache,
    uint64_t *vector_upper_cache_hits,
    uint64_t *vector_upper_cache_misses,
    psql_bm25s_bm25v_row_upper_prefetch_stats *stats,
    bool collect_timing,
    bool use_tail_vector_upper_prefetch
)
{
    uint64_t unique_count = 0;
    uint64_t missing_count = 0;
    instr_time phase_start;

    if (row_count == 0 || vector_upper_cache == NULL || rows == NULL)
    {
        return;
    }
    if (collect_timing)
    {
        INSTR_TIME_SET_CURRENT(phase_start);
    }
    qsort(rows, row_count, sizeof(*rows), psql_bm25s_bm25v_u64_cmp);
    for (uint64_t index = 0; index < row_count; index++)
    {
        if (index == 0 || rows[index] != rows[index - 1])
        {
            rows[unique_count++] = rows[index];
        }
    }
    if (stats != NULL)
    {
        uint64_t span_rows = rows[unique_count - 1] - rows[0];

        if (span_rows < UINT64_MAX)
        {
            span_rows++;
        }
        stats->batches++;
        stats->rows += row_count;
        stats->unique_rows += unique_count;
        stats->duplicate_rows += row_count - unique_count;
        stats->contiguous_ranges +=
            psql_bm25s_bm25v_sorted_u64_contiguous_ranges(
                rows,
                unique_count
            );
        stats->span_rows += span_rows;
        psql_bm25s_bm25v_collect_row_upper_field_term_stats(
            score_source,
            rows,
            unique_count,
            stats
        );
    }
    for (uint64_t index = 0; index < unique_count; index++)
    {
        float row_vector_upper;
        uint64_t row = rows[index];

        if (psql_bm25s_bm25v_row_float_cache_lookup(
                vector_upper_cache,
                row,
                &row_vector_upper))
        {
            if (vector_upper_cache_hits != NULL)
            {
                (*vector_upper_cache_hits)++;
            }
            continue;
        }
        rows[missing_count++] = row;
    }
    if (use_tail_vector_upper_prefetch &&
        psql_bm25s_bm25v_should_use_tail_vector_upper_prefetch(
            score_source,
            rows,
            missing_count))
    {
        psql_bm25s_bm25v_store_tail_vector_upper_rows(
            score_source,
            rows,
            missing_count,
            vector_upper_cache,
            vector_upper_cache_misses,
            stats
        );
    }
    else
    {
        psql_bm25s_bm25v_store_vector_upper_rows(
            score_source,
            rows,
            missing_count,
            vector_upper_cache,
            vector_upper_cache_misses,
            stats
        );
    }
    if (stats != NULL && collect_timing)
    {
        stats->elapsed_ms += psql_bm25s_bm25v_elapsed_ms(phase_start);
    }
}

static float *
psql_bm25s_bm25v_score_source_try_batch_vector_leaf(
    psql_bm25s_bm25v_score_source *source,
    uint64_t first_row,
    uint64_t row_count
)
{
    uint64_t row_bytes;
    uint64_t code_offset;
    uint64_t code_bytes;
    uint64_t score_bytes;
    uint8_t *codes;
    float *scores;

    if (row_count == 0 ||
        source->vector_weight == 0.0f ||
        source->vector_dense_scores != NULL ||
        source->has_full_vectors)
    {
        return NULL;
    }
    if (source->kind != PSQL_BM25S_BM25V_SCORE_SOURCE_VECTOR_L2 &&
        source->kind != PSQL_BM25S_BM25V_SCORE_SOURCE_LEXICAL_ROW_VECTOR)
    {
        return NULL;
    }
    if (!psql_bm25s_bm25v_range_valid(
            source->score_count,
            first_row,
            row_count))
    {
        ereport(ERROR, (errmsg("BM25v vector leaf row range is invalid")));
    }
    if (!psql_bm25s_bm25v_mul_u64(
            first_row,
            source->code_bytes_per_record,
            &row_bytes) ||
        !psql_bm25s_bm25v_mul_u64(
            row_count,
            source->code_bytes_per_record,
            &code_bytes) ||
        !psql_bm25s_bm25v_mul_u64(row_count, sizeof(float), &score_bytes) ||
        !psql_bm25s_bm25v_add_u64(source->codes_offset, row_bytes,
            &code_offset))
    {
        ereport(ERROR, (errmsg("BM25v vector leaf range overflows")));
    }
    if (code_bytes == 0 ||
        code_bytes > PSQL_BM25S_BM25V_VECTOR_LEAF_BATCH_MAX_CODE_BYTES)
    {
        return NULL;
    }

    codes = palloc(psql_bm25s_bm25v_alloc_size(
        code_bytes,
        "BM25v vector leaf codes"
    ));
    scores = palloc(psql_bm25s_bm25v_alloc_size(
        score_bytes,
        "BM25v vector leaf scores"
    ));
    psql_bm25s_bm25v_read_index_range(
        source->indexRelation,
        source->directory,
        code_offset,
        code_bytes,
        codes
    );
    for (uint64_t row = 0; row < row_count; row++)
    {
        const uint8_t *row_code = codes + (row * source->code_bytes_per_record);
        float distance = psql_bm25s_bm25v_l2_code(
            row_code,
            source->mins,
            source->steps,
            source->query,
            source->dimensions
        );

        scores[row] = source->vector_weight *
            psql_bm25s_bm25v_fixed_vector_norm_l2(distance);
    }
    pfree(codes);
    return scores;
}

static float
psql_bm25s_bm25v_score_source_lookup_lexical_row(
    psql_bm25s_bm25v_score_source *source,
    const psql_bm25s_bm25v_lexical_row_query_posting *query,
    uint64_t row
)
{
    uint64_t low = 0;
    uint64_t high = query->posting_count;

    (void) source;
    if (row > PG_UINT32_MAX)
    {
        return 0.0f;
    }
    while (low < high)
    {
        uint64_t mid = low + ((high - low) / 2);
        uint32_t row_id = query->row_ids[mid];

        if ((uint64_t) row_id < row)
        {
            low = mid + 1;
            continue;
        }
        if ((uint64_t) row_id > row)
        {
            high = mid;
            continue;
        }
        return query->field_weight * query->scores[mid];
    }
    return 0.0f;
}

static float
psql_bm25s_bm25v_score_source_lookup_lexical_row_component(
    psql_bm25s_bm25v_score_source *source,
    uint64_t row
)
{
    float raw_bm25 = 0.0f;

    if (source->lexical_row_dense_scores != NULL)
    {
        if (row >= source->lexical_row_dense_score_count)
        {
            ereport(ERROR, (errmsg("BM25v lexical row score is invalid")));
        }
        raw_bm25 = source->lexical_row_dense_scores[row];
    }
    else
    {
        for (int index = 0; index < source->lexical_row_query_count; index++)
        {
            raw_bm25 += psql_bm25s_bm25v_score_source_lookup_lexical_row(
                source,
                source->lexical_row_queries + index,
                row
            );
        }
    }
    return source->bm25_weight *
        psql_bm25s_bm25v_fixed_bm25_norm(raw_bm25, source->bm25_pivot);
}

static float
psql_bm25s_bm25v_score_source_combine_batched_vector(
    psql_bm25s_bm25v_score_source *source,
    uint64_t row,
    float vector_score
)
{
    if (source->kind == PSQL_BM25S_BM25V_SCORE_SOURCE_VECTOR_L2)
    {
        return vector_score;
    }
    if (source->kind == PSQL_BM25S_BM25V_SCORE_SOURCE_LEXICAL_ROW_VECTOR)
    {
        return psql_bm25s_bm25v_score_source_lookup_lexical_row_component(
            source,
            row
        ) + vector_score;
    }
    ereport(ERROR, (errmsg("unsupported BM25v batched vector score source")));
    return 0.0f;
}

static float
psql_bm25s_bm25v_score_source_lookup(
    psql_bm25s_bm25v_score_source *source,
    uint64_t row
)
{
    float score;

    if (row >= source->score_count)
    {
        ereport(ERROR, (errmsg("BM25v score source row is out of range")));
    }
    if (source->kind == PSQL_BM25S_BM25V_SCORE_SOURCE_ARRAY)
    {
        return source->array_scores[row];
    }
    if (source->kind == PSQL_BM25S_BM25V_SCORE_SOURCE_INDEX_TABLE)
    {
        Size payload_capacity = psql_bm25s_bm25v_payload_capacity();
        uint64_t row_bytes;
        uint64_t score_offset;
        uint64_t page_index;
        uint64_t page_offset;
        uint64_t page_used_bytes;
        const uint8_t *payload_page;

        if (!psql_bm25s_bm25v_mul_u64(row, sizeof(float), &row_bytes) ||
            !psql_bm25s_bm25v_add_u64(
                source->scores_global_offset,
                row_bytes,
                &score_offset))
        {
            ereport(ERROR, (errmsg("BM25v score source range overflows")));
        }
        page_index = score_offset / payload_capacity;
        page_offset = score_offset % payload_capacity;
        if (page_offset + sizeof(float) > payload_capacity)
        {
            psql_bm25s_bm25v_read_index_range(
                source->indexRelation,
                source->directory,
                score_offset,
                sizeof(score),
                &score
            );
            return score;
        }
        payload_page = psql_bm25s_bm25v_score_source_get_payload_page(
            source,
            page_index,
            &page_used_bytes
        );
        if (page_offset + sizeof(float) > page_used_bytes)
        {
            ereport(ERROR, (errmsg("BM25v score source range exceeds page")));
        }
        memcpy(&score, payload_page + page_offset, sizeof(score));
        return score;
    }
    if (source->kind == PSQL_BM25S_BM25V_SCORE_SOURCE_VECTOR_L2)
    {
        return psql_bm25s_bm25v_score_source_lookup_vector_l2(source, row);
    }
    if (source->kind == PSQL_BM25S_BM25V_SCORE_SOURCE_LEXICAL_ROW_VECTOR)
    {
        return psql_bm25s_bm25v_score_source_lookup_lexical_row_component(
            source,
            row
        ) +
            psql_bm25s_bm25v_score_source_lookup_vector_l2(source, row);
    }
    ereport(ERROR, (errmsg("unsupported BM25v score source kind")));
    return 0.0f;
}

static void
psql_bm25s_bm25v_score_source_lookup_components(
    psql_bm25s_bm25v_score_source *source,
    uint64_t row,
    float *bm25_score_out,
    float *vector_score_out
)
{
    if (row >= source->score_count)
    {
        ereport(ERROR, (errmsg("BM25v score source row is out of range")));
    }
    if (source->kind == PSQL_BM25S_BM25V_SCORE_SOURCE_VECTOR_L2)
    {
        *bm25_score_out = 0.0f;
        *vector_score_out =
            psql_bm25s_bm25v_score_source_lookup_vector_l2(source, row);
        return;
    }
    if (source->kind == PSQL_BM25S_BM25V_SCORE_SOURCE_LEXICAL_ROW_VECTOR)
    {
        *bm25_score_out =
            psql_bm25s_bm25v_score_source_lookup_lexical_row_component(
                source,
                row
            );
        *vector_score_out =
            psql_bm25s_bm25v_score_source_lookup_vector_l2(source, row);
        return;
    }
    *bm25_score_out = NAN;
    *vector_score_out = NAN;
}

static psql_bm25s_bm25v_source_order_item *
psql_bm25s_bm25v_build_exact_vector_source_order(
    psql_bm25s_bm25v_score_source *source,
    psql_bm25s_bm25v_doc_id_reader *doc_ids,
    uint64_t max_items,
    uint64_t *source_count_out,
    uint64_t *count_out
)
{
    psql_bm25s_bm25v_source_order_item *order;
    uint64_t order_limit;
    uint64_t order_bytes;
    size_t order_count = 0;
    uint64_t batch_records = 0;
    uint64_t batch_bytes = 0;
    uint8_t *batch = NULL;

    if (source->kind != PSQL_BM25S_BM25V_SCORE_SOURCE_VECTOR_L2 &&
        source->kind != PSQL_BM25S_BM25V_SCORE_SOURCE_LEXICAL_ROW_VECTOR)
    {
        ereport(ERROR, (errmsg("BM25v exact vector source requires vectors")));
    }
    *source_count_out = source->score_count;
    order_limit = Min(max_items, source->score_count);
    if (order_limit == 0)
    {
        *count_out = 0;
        return NULL;
    }
    if (!psql_bm25s_bm25v_mul_u64(
            order_limit,
            sizeof(*order),
            &order_bytes))
    {
        ereport(ERROR, (errmsg("BM25v exact vector source order overflows")));
    }
    order = palloc(psql_bm25s_bm25v_alloc_size(
        order_bytes,
        "BM25v exact vector source order"
    ));
    if (source->has_full_vectors &&
        source->full_vector_bytes_per_record > 0)
    {
        batch_records = PSQL_BM25S_BM25V_EXACT_VECTOR_BATCH_MAX_BYTES /
            source->full_vector_bytes_per_record;
        if (batch_records == 0)
        {
            batch_records = 1;
        }
        if (batch_records > source->score_count)
        {
            batch_records = source->score_count;
        }
        if (!psql_bm25s_bm25v_mul_u64(
                batch_records,
                source->full_vector_bytes_per_record,
                &batch_bytes))
        {
            ereport(
                ERROR,
                (errmsg("BM25v exact vector source batch overflows"))
            );
        }
        batch = palloc(psql_bm25s_bm25v_alloc_size(
            batch_bytes,
            "BM25v exact vector source batch"
        ));
    }
    for (uint64_t row_start = 0; row_start < source->score_count;)
    {
        uint64_t rows_available = source->score_count - row_start;
        uint64_t rows_in_batch = batch != NULL ?
            Min(batch_records, rows_available) : 1;
        uint64_t row_bytes;
        uint64_t vector_offset;
        uint64_t read_bytes;

        if (batch != NULL)
        {
            if (!psql_bm25s_bm25v_mul_u64(
                    row_start,
                    source->full_vector_bytes_per_record,
                    &row_bytes) ||
                !psql_bm25s_bm25v_add_u64(
                    source->full_vector_global_offset,
                    row_bytes,
                    &vector_offset) ||
                !psql_bm25s_bm25v_mul_u64(
                    rows_in_batch,
                    source->full_vector_bytes_per_record,
                    &read_bytes))
            {
                ereport(
                    ERROR,
                    (errmsg("BM25v exact vector source batch range overflows"))
                );
            }
            psql_bm25s_bm25v_read_index_range(
                source->indexRelation,
                source->directory,
                vector_offset,
                read_bytes,
                batch
            );
        }
        for (uint64_t offset = 0; offset < rows_in_batch; offset++)
        {
            uint64_t row = row_start + offset;
            float score;

            if (batch != NULL)
            {
                const uint8_t *row_vector = batch +
                    offset * source->full_vector_bytes_per_record;
                double squared = 0.0;

                for (uint32_t dim = 0; dim < source->dimensions; dim++)
                {
                    float value = psql_bm25s_bm25v_read_f32_le(
                        row_vector + (uint64_t) dim * sizeof(float)
                    );
                    double delta =
                        (double) value - (double) source->query[dim];

                    squared += delta * delta;
                }
                score = source->vector_weight *
                    psql_bm25s_bm25v_fixed_vector_norm_l2(sqrt(squared));
            }
            else
            {
                score = psql_bm25s_bm25v_score_source_lookup_vector_l2(
                    source,
                    row
                );
            }

            if (!isfinite(score))
            {
                continue;
            }
            psql_bm25s_bm25v_source_heap_offer(
                order,
                &order_count,
                (size_t) order_limit,
                (psql_bm25s_bm25v_source_order_item) {
                    .row = row,
                    .doc_id = psql_bm25s_bm25v_doc_id_reader_get(doc_ids, row),
                    .value = score,
                },
                false
            );
        }
        row_start += rows_in_batch;
    }
    if (batch != NULL)
    {
        pfree(batch);
    }
    qsort(
        order,
        order_count,
        sizeof(*order),
        psql_bm25s_bm25v_source_bm25_cmp
    );
    *count_out = order_count;
    return order;
}

static psql_bm25s_bm25v_source_order_item *
psql_bm25s_bm25v_build_scalar_bound_vector_source_order(
    psql_bm25s_bm25v_score_source *source,
    psql_bm25s_bm25v_doc_id_reader *doc_ids,
    uint64_t max_items,
    uint64_t *source_count_out,
    uint64_t *count_out,
    uint64_t *full_vector_reads_out
)
{
    psql_bm25s_bm25v_source_order_item *upper_heap;
    psql_bm25s_bm25v_source_order_item *order;
    size_t upper_count = 0;
    size_t order_count = 0;
    uint64_t order_limit;
    uint64_t order_bytes;
    uint64_t code_batch_records;
    uint64_t code_batch_bytes;
    uint64_t error_batch_bytes;
    uint8_t *codes;
    uint8_t *errors;
    float upper_gate;

    if (source->kind != PSQL_BM25S_BM25V_SCORE_SOURCE_VECTOR_L2 &&
        source->kind != PSQL_BM25S_BM25V_SCORE_SOURCE_LEXICAL_ROW_VECTOR)
    {
        ereport(ERROR, (errmsg("BM25v scalar-bound source requires vectors")));
    }
    if (!source->has_full_vectors)
    {
        psql_bm25s_bm25v_source_order_item *fallback =
            psql_bm25s_bm25v_build_exact_vector_source_order(
                source,
                doc_ids,
                max_items,
                source_count_out,
                count_out
            );

        *full_vector_reads_out = source->score_count;
        return fallback;
    }
    *source_count_out = source->score_count;
    *full_vector_reads_out = 0;
    order_limit = Min(max_items, source->score_count);
    if (order_limit == 0)
    {
        *count_out = 0;
        return NULL;
    }
    if (!psql_bm25s_bm25v_mul_u64(
            order_limit,
            sizeof(*order),
            &order_bytes))
    {
        ereport(ERROR, (errmsg("BM25v scalar-bound source order overflows")));
    }
    code_batch_records = PSQL_BM25S_BM25V_EXACT_VECTOR_BATCH_MAX_BYTES /
        (source->code_bytes_per_record + sizeof(float));
    if (code_batch_records == 0)
    {
        code_batch_records = 1;
    }
    code_batch_records = Min(code_batch_records, source->score_count);
    if (!psql_bm25s_bm25v_mul_u64(
            code_batch_records,
            source->code_bytes_per_record,
            &code_batch_bytes) ||
        !psql_bm25s_bm25v_mul_u64(
            code_batch_records,
            sizeof(float),
            &error_batch_bytes))
    {
        ereport(ERROR, (errmsg("BM25v scalar-bound batch overflows")));
    }
    upper_heap = palloc(psql_bm25s_bm25v_alloc_size(
        order_bytes,
        "BM25v scalar-bound upper heap"
    ));
    order = palloc(psql_bm25s_bm25v_alloc_size(
        order_bytes,
        "BM25v scalar-bound vector source order"
    ));
    codes = palloc(psql_bm25s_bm25v_alloc_size(
        code_batch_bytes,
        "BM25v scalar-bound code batch"
    ));
    errors = palloc(psql_bm25s_bm25v_alloc_size(
        error_batch_bytes,
        "BM25v scalar-bound error batch"
    ));

    for (uint64_t row_start = 0; row_start < source->score_count;)
    {
        uint64_t rows_available = source->score_count - row_start;
        uint64_t rows_in_batch = Min(code_batch_records, rows_available);
        uint64_t row_code_bytes;
        uint64_t code_offset;
        uint64_t code_bytes;
        uint64_t row_error_bytes;
        uint64_t error_offset;
        uint64_t error_bytes;

        if (!psql_bm25s_bm25v_mul_u64(
                row_start,
                source->code_bytes_per_record,
                &row_code_bytes) ||
            !psql_bm25s_bm25v_add_u64(
                source->codes_offset,
                row_code_bytes,
                &code_offset) ||
            !psql_bm25s_bm25v_mul_u64(
                rows_in_batch,
                source->code_bytes_per_record,
                &code_bytes) ||
            !psql_bm25s_bm25v_mul_u64(
                row_start,
                sizeof(float),
                &row_error_bytes) ||
            !psql_bm25s_bm25v_add_u64(
                source->errors_offset,
                row_error_bytes,
                &error_offset) ||
            !psql_bm25s_bm25v_mul_u64(
                rows_in_batch,
                sizeof(float),
                &error_bytes))
        {
            ereport(ERROR, (errmsg("BM25v scalar-bound range overflows")));
        }
        psql_bm25s_bm25v_read_index_range(
            source->indexRelation,
            source->directory,
            code_offset,
            code_bytes,
            codes
        );
        psql_bm25s_bm25v_read_index_range(
            source->indexRelation,
            source->directory,
            error_offset,
            error_bytes,
            errors
        );
        for (uint64_t offset = 0; offset < rows_in_batch; offset++)
        {
            uint64_t row = row_start + offset;
            const uint8_t *row_code =
                codes + (offset * source->code_bytes_per_record);
            const uint8_t *row_error = errors + (offset * sizeof(float));
            float error = psql_bm25s_bm25v_read_f32_le(row_error);
            float approx;
            float upper;

            if (!isfinite(error) || error < 0.0f)
            {
                ereport(ERROR, (errmsg("BM25v vector bound error is invalid")));
            }
            approx = psql_bm25s_bm25v_l2_code(
                row_code,
                source->mins,
                source->steps,
                source->query,
                source->dimensions
            );
            upper = approx + error;
            if (!isfinite(upper))
            {
                continue;
            }
            psql_bm25s_bm25v_source_heap_offer(
                upper_heap,
                &upper_count,
                (size_t) order_limit,
                (psql_bm25s_bm25v_source_order_item) {
                    .row = row,
                    .doc_id = row,
                    .value = upper,
                },
                true
            );
        }
        row_start += rows_in_batch;
    }
    if (upper_count == 0)
    {
        pfree(errors);
        pfree(codes);
        pfree(order);
        pfree(upper_heap);
        *count_out = 0;
        return NULL;
    }
    upper_gate = upper_heap[0].value + 1e-6f;

    for (uint64_t row_start = 0; row_start < source->score_count;)
    {
        uint64_t rows_available = source->score_count - row_start;
        uint64_t rows_in_batch = Min(code_batch_records, rows_available);
        uint64_t row_code_bytes;
        uint64_t code_offset;
        uint64_t code_bytes;
        uint64_t row_error_bytes;
        uint64_t error_offset;
        uint64_t error_bytes;

        if (!psql_bm25s_bm25v_mul_u64(
                row_start,
                source->code_bytes_per_record,
                &row_code_bytes) ||
            !psql_bm25s_bm25v_add_u64(
                source->codes_offset,
                row_code_bytes,
                &code_offset) ||
            !psql_bm25s_bm25v_mul_u64(
                rows_in_batch,
                source->code_bytes_per_record,
                &code_bytes) ||
            !psql_bm25s_bm25v_mul_u64(
                row_start,
                sizeof(float),
                &row_error_bytes) ||
            !psql_bm25s_bm25v_add_u64(
                source->errors_offset,
                row_error_bytes,
                &error_offset) ||
            !psql_bm25s_bm25v_mul_u64(
                rows_in_batch,
                sizeof(float),
                &error_bytes))
        {
            ereport(ERROR, (errmsg("BM25v scalar-bound range overflows")));
        }
        psql_bm25s_bm25v_read_index_range(
            source->indexRelation,
            source->directory,
            code_offset,
            code_bytes,
            codes
        );
        psql_bm25s_bm25v_read_index_range(
            source->indexRelation,
            source->directory,
            error_offset,
            error_bytes,
            errors
        );
        for (uint64_t offset = 0; offset < rows_in_batch; offset++)
        {
            uint64_t row = row_start + offset;
            const uint8_t *row_code =
                codes + (offset * source->code_bytes_per_record);
            const uint8_t *row_error = errors + (offset * sizeof(float));
            float error = psql_bm25s_bm25v_read_f32_le(row_error);
            float approx;
            float lower;
            float score;

            if (!isfinite(error) || error < 0.0f)
            {
                ereport(ERROR, (errmsg("BM25v vector bound error is invalid")));
            }
            approx = psql_bm25s_bm25v_l2_code(
                row_code,
                source->mins,
                source->steps,
                source->query,
                source->dimensions
            );
            lower = approx - error;
            if (lower < 0.0f)
            {
                lower = 0.0f;
            }
            if (lower > upper_gate)
            {
                continue;
            }
            score = psql_bm25s_bm25v_score_source_lookup_full_vector_l2(
                source,
                row
            );
            (*full_vector_reads_out)++;
            if (!isfinite(score))
            {
                continue;
            }
            psql_bm25s_bm25v_source_heap_offer(
                order,
                &order_count,
                (size_t) order_limit,
                (psql_bm25s_bm25v_source_order_item) {
                    .row = row,
                    .doc_id = psql_bm25s_bm25v_doc_id_reader_get(doc_ids, row),
                    .value = score,
                },
                false
            );
        }
        row_start += rows_in_batch;
    }
    pfree(errors);
    pfree(codes);
    pfree(upper_heap);
    qsort(
        order,
        order_count,
        sizeof(*order),
        psql_bm25s_bm25v_source_bm25_cmp
    );
    *count_out = order_count;
    return order;
}

static psql_bm25s_bm25v_source_order_item *
psql_bm25s_bm25v_build_rq_affine_vector_source_order(
    psql_bm25s_bm25v_score_source *source,
    psql_bm25s_bm25v_doc_id_reader *doc_ids,
    uint64_t max_items,
    uint64_t *source_count_out,
    uint64_t *count_out,
    uint64_t *full_vector_reads_out
)
{
    psql_bm25s_bm25v_source_order_item *upper_heap;
    psql_bm25s_bm25v_source_order_item *order;
    size_t upper_count = 0;
    size_t order_count = 0;
    uint64_t order_limit;
    uint64_t order_bytes;
    uint64_t batch_records;
    uint64_t code_batch_bytes;
    uint64_t scalar_batch_bytes;
    uint8_t *codes;
    uint8_t *mins;
    uint8_t *scales;
    uint8_t *errors;
    float upper_gate;
    bool use_affine_quant = source->has_vector_affine_quant;
    uint64_t mins_global_offset = use_affine_quant ?
        source->vector_affine_quant_mins_global_offset :
        source->vector_rq_mins_global_offset;
    uint64_t scales_global_offset = use_affine_quant ?
        source->vector_affine_quant_scales_global_offset :
        source->vector_rq_scales_global_offset;
    uint64_t errors_global_offset = use_affine_quant ?
        source->vector_affine_quant_errors_global_offset :
        source->vector_rq_errors_global_offset;
    uint64_t codes_global_offset = use_affine_quant ?
        source->vector_affine_quant_codes_global_offset :
        source->vector_rq_codes_global_offset;
    uint32_t code_bytes_per_record = use_affine_quant ?
        source->vector_affine_quant_code_bytes_per_record :
        source->vector_rq_code_bytes_per_record;
    uint32_t code_bits = use_affine_quant ?
        source->vector_affine_quant_code_bits :
        8;
    const char *label = use_affine_quant ? "affine quant" : "RQ-affine";

    if (source->kind != PSQL_BM25S_BM25V_SCORE_SOURCE_VECTOR_L2 &&
        source->kind != PSQL_BM25S_BM25V_SCORE_SOURCE_LEXICAL_ROW_VECTOR)
    {
        ereport(ERROR, (errmsg("BM25v RQ-affine source requires vectors")));
    }
    if ((!source->has_vector_affine_quant &&
         !source->has_vector_rq_affine) ||
        !source->has_full_vectors)
    {
        return psql_bm25s_bm25v_build_scalar_bound_vector_source_order(
            source,
            doc_ids,
            max_items,
            source_count_out,
            count_out,
            full_vector_reads_out
        );
    }
    *source_count_out = source->score_count;
    *full_vector_reads_out = 0;
    order_limit = Min(max_items, source->score_count);
    if (order_limit == 0)
    {
        *count_out = 0;
        return NULL;
    }
    if (!psql_bm25s_bm25v_mul_u64(
            order_limit,
            sizeof(*order),
            &order_bytes))
    {
        ereport(ERROR, (errmsg("BM25v affine vector source order overflows")));
    }
    batch_records = PSQL_BM25S_BM25V_EXACT_VECTOR_BATCH_MAX_BYTES /
        (code_bytes_per_record + 3 * sizeof(float));
    if (batch_records == 0)
    {
        batch_records = 1;
    }
    batch_records = Min(batch_records, source->score_count);
    if (!psql_bm25s_bm25v_mul_u64(
            batch_records,
            code_bytes_per_record,
            &code_batch_bytes) ||
        !psql_bm25s_bm25v_mul_u64(
            batch_records,
            sizeof(float),
            &scalar_batch_bytes))
    {
        ereport(ERROR, (errmsg("BM25v affine vector batch overflows")));
    }
    upper_heap = palloc(psql_bm25s_bm25v_alloc_size(
        order_bytes,
        "BM25v affine vector upper heap"
    ));
    order = palloc(psql_bm25s_bm25v_alloc_size(
        order_bytes,
        "BM25v affine vector source order"
    ));
    codes = palloc(psql_bm25s_bm25v_alloc_size(
        code_batch_bytes,
        "BM25v affine vector code batch"
    ));
    mins = palloc(psql_bm25s_bm25v_alloc_size(
        scalar_batch_bytes,
        "BM25v affine vector min batch"
    ));
    scales = palloc(psql_bm25s_bm25v_alloc_size(
        scalar_batch_bytes,
        "BM25v affine vector scale batch"
    ));
    errors = palloc(psql_bm25s_bm25v_alloc_size(
        scalar_batch_bytes,
        "BM25v affine vector error batch"
    ));

    for (uint64_t row_start = 0; row_start < source->score_count;)
    {
        uint64_t rows_available = source->score_count - row_start;
        uint64_t rows_in_batch = Min(batch_records, rows_available);
        uint64_t row_code_bytes;
        uint64_t code_offset;
        uint64_t code_bytes;
        uint64_t row_scalar_bytes;
        uint64_t min_offset;
        uint64_t scale_offset;
        uint64_t error_offset;
        uint64_t scalar_bytes;

        if (!psql_bm25s_bm25v_mul_u64(
                row_start,
                code_bytes_per_record,
                &row_code_bytes) ||
            !psql_bm25s_bm25v_add_u64(
                codes_global_offset,
                row_code_bytes,
                &code_offset) ||
            !psql_bm25s_bm25v_mul_u64(
                rows_in_batch,
                code_bytes_per_record,
                &code_bytes) ||
            !psql_bm25s_bm25v_mul_u64(
                row_start,
                sizeof(float),
                &row_scalar_bytes) ||
            !psql_bm25s_bm25v_add_u64(
                mins_global_offset,
                row_scalar_bytes,
                &min_offset) ||
            !psql_bm25s_bm25v_add_u64(
                scales_global_offset,
                row_scalar_bytes,
                &scale_offset) ||
            !psql_bm25s_bm25v_add_u64(
                errors_global_offset,
                row_scalar_bytes,
                &error_offset) ||
            !psql_bm25s_bm25v_mul_u64(
                rows_in_batch,
                sizeof(float),
                &scalar_bytes))
        {
            ereport(ERROR, (errmsg("BM25v affine vector range overflows")));
        }
        psql_bm25s_bm25v_read_index_range(
            source->indexRelation,
            source->directory,
            code_offset,
            code_bytes,
            codes
        );
        psql_bm25s_bm25v_read_index_range(
            source->indexRelation,
            source->directory,
            min_offset,
            scalar_bytes,
            mins
        );
        psql_bm25s_bm25v_read_index_range(
            source->indexRelation,
            source->directory,
            scale_offset,
            scalar_bytes,
            scales
        );
        psql_bm25s_bm25v_read_index_range(
            source->indexRelation,
            source->directory,
            error_offset,
            scalar_bytes,
            errors
        );
        for (uint64_t offset = 0; offset < rows_in_batch; offset++)
        {
            uint64_t row = row_start + offset;
            const uint8_t *row_code =
                codes + (offset * code_bytes_per_record);
            float row_min = psql_bm25s_bm25v_read_f32_le(
                mins + offset * sizeof(float)
            );
            float row_scale = psql_bm25s_bm25v_read_f32_le(
                scales + offset * sizeof(float)
            );
            float error = psql_bm25s_bm25v_read_f32_le(
                errors + offset * sizeof(float)
            );
            float approx;
            float upper;

            if (!isfinite(row_min) || !isfinite(row_scale) ||
                !isfinite(error) || row_scale < 0.0f || error < 0.0f)
            {
                ereport(
                    ERROR,
                    (errmsg("BM25v %s scalar is invalid", label))
                );
            }
            approx = use_affine_quant ?
                psql_bm25s_bm25v_l2_affine_quant_code(
                    row_code,
                    code_bits,
                    row_min,
                    row_scale,
                    source->query,
                    source->dimensions
                ) :
                psql_bm25s_bm25v_l2_rq_affine_code(
                    row_code,
                    row_min,
                    row_scale,
                    source->query,
                    source->dimensions
                );
            upper = approx + error;
            if (!isfinite(upper))
            {
                continue;
            }
            psql_bm25s_bm25v_source_heap_offer(
                upper_heap,
                &upper_count,
                (size_t) order_limit,
                (psql_bm25s_bm25v_source_order_item) {
                    .row = row,
                    .doc_id = row,
                    .value = upper,
                },
                true
            );
        }
        row_start += rows_in_batch;
    }
    if (upper_count == 0)
    {
        pfree(errors);
        pfree(scales);
        pfree(mins);
        pfree(codes);
        pfree(order);
        pfree(upper_heap);
        *count_out = 0;
        return NULL;
    }
    upper_gate = upper_heap[0].value + 1e-6f;

    for (uint64_t row_start = 0; row_start < source->score_count;)
    {
        uint64_t rows_available = source->score_count - row_start;
        uint64_t rows_in_batch = Min(batch_records, rows_available);
        uint64_t row_code_bytes;
        uint64_t code_offset;
        uint64_t code_bytes;
        uint64_t row_scalar_bytes;
        uint64_t min_offset;
        uint64_t scale_offset;
        uint64_t error_offset;
        uint64_t scalar_bytes;

        if (!psql_bm25s_bm25v_mul_u64(
                row_start,
                code_bytes_per_record,
                &row_code_bytes) ||
            !psql_bm25s_bm25v_add_u64(
                codes_global_offset,
                row_code_bytes,
                &code_offset) ||
            !psql_bm25s_bm25v_mul_u64(
                rows_in_batch,
                code_bytes_per_record,
                &code_bytes) ||
            !psql_bm25s_bm25v_mul_u64(
                row_start,
                sizeof(float),
                &row_scalar_bytes) ||
            !psql_bm25s_bm25v_add_u64(
                mins_global_offset,
                row_scalar_bytes,
                &min_offset) ||
            !psql_bm25s_bm25v_add_u64(
                scales_global_offset,
                row_scalar_bytes,
                &scale_offset) ||
            !psql_bm25s_bm25v_add_u64(
                errors_global_offset,
                row_scalar_bytes,
                &error_offset) ||
            !psql_bm25s_bm25v_mul_u64(
                rows_in_batch,
                sizeof(float),
                &scalar_bytes))
        {
            ereport(ERROR, (errmsg("BM25v affine vector range overflows")));
        }
        psql_bm25s_bm25v_read_index_range(
            source->indexRelation,
            source->directory,
            code_offset,
            code_bytes,
            codes
        );
        psql_bm25s_bm25v_read_index_range(
            source->indexRelation,
            source->directory,
            min_offset,
            scalar_bytes,
            mins
        );
        psql_bm25s_bm25v_read_index_range(
            source->indexRelation,
            source->directory,
            scale_offset,
            scalar_bytes,
            scales
        );
        psql_bm25s_bm25v_read_index_range(
            source->indexRelation,
            source->directory,
            error_offset,
            scalar_bytes,
            errors
        );
        for (uint64_t offset = 0; offset < rows_in_batch; offset++)
        {
            uint64_t row = row_start + offset;
            const uint8_t *row_code =
                codes + (offset * code_bytes_per_record);
            float row_min = psql_bm25s_bm25v_read_f32_le(
                mins + offset * sizeof(float)
            );
            float row_scale = psql_bm25s_bm25v_read_f32_le(
                scales + offset * sizeof(float)
            );
            float error = psql_bm25s_bm25v_read_f32_le(
                errors + offset * sizeof(float)
            );
            float approx;
            float lower;
            float score;

            if (!isfinite(row_min) || !isfinite(row_scale) ||
                !isfinite(error) || row_scale < 0.0f || error < 0.0f)
            {
                ereport(
                    ERROR,
                    (errmsg("BM25v %s scalar is invalid", label))
                );
            }
            approx = use_affine_quant ?
                psql_bm25s_bm25v_l2_affine_quant_code(
                    row_code,
                    code_bits,
                    row_min,
                    row_scale,
                    source->query,
                    source->dimensions
                ) :
                psql_bm25s_bm25v_l2_rq_affine_code(
                    row_code,
                    row_min,
                    row_scale,
                    source->query,
                    source->dimensions
                );
            lower = approx - error;
            if (lower < 0.0f)
            {
                lower = 0.0f;
            }
            if (lower > upper_gate)
            {
                continue;
            }
            score = psql_bm25s_bm25v_score_source_lookup_full_vector_l2(
                source,
                row
            );
            (*full_vector_reads_out)++;
            if (!isfinite(score))
            {
                continue;
            }
            psql_bm25s_bm25v_source_heap_offer(
                order,
                &order_count,
                (size_t) order_limit,
                (psql_bm25s_bm25v_source_order_item) {
                    .row = row,
                    .doc_id = psql_bm25s_bm25v_doc_id_reader_get(doc_ids, row),
                    .value = score,
                },
                false
            );
        }
        row_start += rows_in_batch;
    }
    pfree(errors);
    pfree(scales);
    pfree(mins);
    pfree(codes);
    pfree(upper_heap);
    qsort(
        order,
        order_count,
        sizeof(*order),
        psql_bm25s_bm25v_source_bm25_cmp
    );
    *count_out = order_count;
    return order;
}

static psql_bm25s_bm25v_source_order_item *
psql_bm25s_bm25v_build_bm25_source_order_sparse(
    psql_bm25s_bm25v_score_source *source,
    psql_bm25s_bm25v_doc_id_reader *doc_ids,
    uint64_t max_items,
    uint64_t *source_count_out,
    uint64_t *count_out
)
{
    psql_bm25s_bm25v_source_order_item *items;
    psql_bm25s_bm25v_source_order_item *order;
    uint64_t total_postings = 0;
    uint64_t item_count = 0;
    size_t order_count = 0;
    uint64_t item_bytes;
    uint64_t order_limit;
    uint64_t order_bytes;

    *source_count_out = 0;
    for (int query_index = 0;
         query_index < source->lexical_row_query_count;
         query_index++)
    {
        if (!psql_bm25s_bm25v_add_u64(
                total_postings,
                source->lexical_row_queries[query_index].posting_count,
                &total_postings))
        {
            ereport(ERROR, (errmsg("BM25v BM25 source postings overflow")));
        }
    }
    if (total_postings == 0)
    {
        *count_out = 0;
        return NULL;
    }
    if (!psql_bm25s_bm25v_mul_u64(
            total_postings,
            sizeof(*items),
            &item_bytes))
    {
        ereport(ERROR, (errmsg("BM25v BM25 source order overflows")));
    }
    items = palloc(psql_bm25s_bm25v_alloc_size(
        item_bytes,
        "BM25v BM25 source sparse order"
    ));
    for (int query_index = 0;
         query_index < source->lexical_row_query_count;
         query_index++)
    {
        psql_bm25s_bm25v_lexical_row_query_posting *query =
            source->lexical_row_queries + query_index;

        for (uint64_t posting = 0; posting < query->posting_count; posting++)
        {
            uint64_t row = query->row_ids[posting];

            items[item_count++] = (psql_bm25s_bm25v_source_order_item) {
                .row = row,
                .doc_id = psql_bm25s_bm25v_doc_id_reader_get(doc_ids, row),
                .value = query->field_weight * query->scores[posting],
            };
        }
    }
    qsort(
        items,
        item_count,
        sizeof(*items),
        psql_bm25s_bm25v_source_row_cmp
    );
    order_limit = Min(max_items, total_postings);
    if (order_limit == 0)
    {
        pfree(items);
        *count_out = 0;
        return NULL;
    }
    if (!psql_bm25s_bm25v_mul_u64(
            order_limit,
            sizeof(*order),
            &order_bytes))
    {
        pfree(items);
        ereport(ERROR, (errmsg("BM25v BM25 source order overflows")));
    }
    order = palloc(psql_bm25s_bm25v_alloc_size(
        order_bytes,
        "BM25v BM25 source order"
    ));
    for (uint64_t index = 0; index < item_count; index++)
    {
        uint64_t row = items[index].row;
        uint64_t doc_id = items[index].doc_id;
        float score = 0.0f;

        while (index < item_count && items[index].row == row)
        {
            score += items[index].value;
            index++;
        }
        index--;
        if (score > 0.0f)
        {
            (*source_count_out)++;
            psql_bm25s_bm25v_source_heap_offer(
                order,
                &order_count,
                (size_t) order_limit,
                (psql_bm25s_bm25v_source_order_item) {
                    .row = row,
                    .doc_id = doc_id,
                    .value = score,
                },
                false
            );
        }
    }
    pfree(items);
    if (order_count == 0)
    {
        pfree(order);
        *count_out = 0;
        return NULL;
    }
    qsort(
        order,
        order_count,
        sizeof(*order),
        psql_bm25s_bm25v_source_bm25_cmp
    );
    *count_out = order_count;
    return order;
}

static psql_bm25s_bm25v_source_order_item *
psql_bm25s_bm25v_build_bm25_source_order(
    psql_bm25s_bm25v_score_source *source,
    psql_bm25s_bm25v_doc_id_reader *doc_ids,
    uint64_t max_items,
    uint64_t *source_count_out,
    uint64_t *count_out
)
{
    psql_bm25s_bm25v_source_order_item *order;
    uint64_t count = 0;
    size_t order_count = 0;
    uint64_t order_limit;
    uint64_t order_bytes;
    uint64_t row_scan_count;

    *source_count_out = 0;
    if (source->lexical_row_dense_scores == NULL)
    {
        return psql_bm25s_bm25v_build_bm25_source_order_sparse(
            source,
            doc_ids,
            max_items,
            source_count_out,
            count_out
        );
    }
    if (source->lexical_row_touched_rows != NULL)
    {
        count = source->lexical_row_touched_row_count;
    }
    else
    {
        for (uint64_t row = 0;
            row < source->lexical_row_dense_score_count;
            row++)
        {
            if (source->lexical_row_dense_scores[row] > 0.0f)
            {
                count++;
            }
        }
    }
    if (count == 0)
    {
        *count_out = 0;
        return NULL;
    }
    *source_count_out = count;
    order_limit = Min(max_items, count);
    if (order_limit == 0)
    {
        *count_out = 0;
        return NULL;
    }
    if (!psql_bm25s_bm25v_mul_u64(
            order_limit,
            sizeof(*order),
            &order_bytes))
    {
        ereport(ERROR, (errmsg("BM25v BM25 source order overflows")));
    }
    order = palloc(psql_bm25s_bm25v_alloc_size(
        order_bytes,
        "BM25v BM25 source order"
    ));
    row_scan_count = source->lexical_row_touched_rows != NULL ?
        count : source->lexical_row_dense_score_count;
    for (uint64_t index = 0; index < row_scan_count; index++)
    {
        uint64_t row = source->lexical_row_touched_rows != NULL ?
            source->lexical_row_touched_rows[index] : index;

        if (source->lexical_row_dense_scores[row] > 0.0f)
        {
            if (source->lexical_row_block_upper_raw != NULL &&
                source->lexical_row_block_rows > 0 &&
                order_count == (size_t) order_limit)
            {
                uint64_t block_id = row / source->lexical_row_block_rows;

                if (block_id < source->lexical_row_block_count)
                {
                    float block_upper =
                        source->lexical_row_block_upper_raw[block_id];
                    float slack = FLT_EPSILON * 16.0f *
                        Max(1.0f, fabsf(block_upper));

                    source->lexical_block_upper_source_order_checked_rows++;
                    if (block_upper + slack < order[0].value)
                    {
                        source->lexical_block_upper_source_order_pruned_rows++;
                        continue;
                    }
                }
            }
            psql_bm25s_bm25v_source_heap_offer(
                order,
                &order_count,
                (size_t) order_limit,
                (psql_bm25s_bm25v_source_order_item) {
                    .row = row,
                    .doc_id =
                        psql_bm25s_bm25v_doc_id_reader_get(doc_ids, row),
                    .value = source->lexical_row_dense_scores[row],
                },
                false
            );
        }
    }
    qsort(
        order,
        order_count,
        sizeof(*order),
        psql_bm25s_bm25v_source_bm25_cmp
    );
    *count_out = order_count;
    return order;
}

static void
psql_bm25s_bm25v_ensure_bm25_source_order_prefix(
    psql_bm25s_bm25v_score_source *source,
    psql_bm25s_bm25v_doc_id_reader *doc_ids,
    uint64_t required_prefix,
    psql_bm25s_bm25v_source_order_item **bm25_order,
    uint64_t *bm25_source_count,
    uint64_t *bm25_order_count,
    uint64_t *bm25_touched_rows,
    double *bm25_source_ms,
    bool collect_timing
)
{
    instr_time source_start;

    if (*bm25_order_count >= *bm25_source_count ||
        required_prefix <= *bm25_order_count)
    {
        return;
    }
    if (*bm25_order != NULL)
    {
        pfree(*bm25_order);
        *bm25_order = NULL;
    }
    if (collect_timing)
    {
        INSTR_TIME_SET_CURRENT(source_start);
    }
    *bm25_order = psql_bm25s_bm25v_build_bm25_source_order(
        source,
        doc_ids,
        required_prefix,
        bm25_source_count,
        bm25_order_count
    );
    *bm25_touched_rows = source->lexical_row_touched_rows != NULL ?
        source->lexical_row_touched_row_count : *bm25_source_count;
    if (collect_timing)
    {
        *bm25_source_ms += psql_bm25s_bm25v_elapsed_ms(source_start);
    }
}

static void
psql_bm25s_bm25v_source_union_probe_free(
    psql_bm25s_bm25v_source_union_probe *probe
)
{
    if (probe == NULL)
    {
        return;
    }
    if (probe->candidates != NULL)
    {
        pfree(probe->candidates);
    }
    pfree(probe);
}

static bool
psql_bm25s_bm25v_source_union_bm25_bound_skippable(
    psql_bm25s_bm25v_score_source *score_source,
    const psql_bm25s_bm25v_source_order_item *bm25_order,
    uint64_t old_count,
    uint64_t new_count,
    float threshold,
    psql_bm25s_bm25v_score_cache *score_cache,
    uint64_t *score_evaluations,
    uint64_t *tail_rows,
    uint64_t *cheap_safe_rows,
    uint64_t *cheap_threat_rows,
    uint64_t *vector_safe_rows,
    psql_bm25s_bm25v_row_float_cache *vector_upper_cache,
    uint64_t *vector_upper_cache_hits,
    uint64_t *vector_upper_cache_misses,
    psql_bm25s_bm25v_row_upper_prefetch_stats *vector_upper_prefetch_stats,
    bool collect_timing,
    bool skip_vector_upper_prefetch,
    bool use_tail_vector_upper_prefetch,
    uint64_t *exact_safe_rows,
    uint64_t *exact_threat_rows
)
{
    float vector_upper;
    uint64_t *prefetch_rows = NULL;
    uint64_t *prefetch_slots = NULL;
    uint64_t *prefetch_active_slots = NULL;
    uint64_t *prefetch_compact_slots = NULL;
    uint64_t prefetch_row_count = 0;
    uint64_t prefetch_row_capacity = 0;
    uint64_t prefetch_slot_count = 0;
    uint64_t prefetch_slot_capacity = 0;
    uint64_t prefetch_active_slot_count = 0;
    uint64_t prefetch_active_slot_capacity = 0;
    uint64_t prefetch_compact_slot_count = 0;
    uint64_t prefetch_compact_slot_capacity = 0;
    bool can_use_compact_proof_slots;
    bool can_use_active_gather_slots;

    if (bm25_order == NULL || new_count <= old_count)
    {
        return false;
    }
    if (!isfinite(threshold))
    {
        return false;
    }
    if (!isfinite(score_source->bm25_weight) ||
        !isfinite(score_source->vector_weight))
    {
        return false;
    }
    vector_upper = score_source->vector_weight > 0.0f ?
        score_source->vector_weight : 0.0f;
    can_use_compact_proof_slots =
        use_tail_vector_upper_prefetch &&
        score_source->has_tail_vector_upper_compact_proof &&
        score_source->bm25_weight > 0.0f;
    can_use_active_gather_slots =
        use_tail_vector_upper_prefetch &&
        score_source->has_tail_vector_upper_active_gather &&
        score_source->bm25_weight > 0.0f;

    if (!skip_vector_upper_prefetch &&
        vector_upper_cache != NULL &&
        vector_upper > 0.0f)
    {
        for (uint64_t index = old_count;
             index < new_count &&
                prefetch_row_count <
                    PSQL_BM25S_BM25V_ROW_UPPER_PREFETCH_BATCH;
             index++)
        {
            uint64_t row = bm25_order[index].row;
            uint64_t compact_slot_for_row = UINT64_MAX;
            uint64_t active_slot_for_row = UINT64_MAX;
            float lexical_upper = score_source->bm25_weight *
                psql_bm25s_bm25v_fixed_bm25_norm(
                    bm25_order[index].value,
                    score_source->bm25_pivot
                );
            float fused_upper = lexical_upper + vector_upper;

            if (!isfinite(fused_upper))
            {
                if (prefetch_rows != NULL)
                {
                    pfree(prefetch_rows);
                }
                if (prefetch_slots != NULL)
                {
                    pfree(prefetch_slots);
                }
                if (prefetch_active_slots != NULL)
                {
                    pfree(prefetch_active_slots);
                }
                if (prefetch_compact_slots != NULL)
                {
                    pfree(prefetch_compact_slots);
                }
                return false;
            }
            if (fused_upper < threshold)
            {
                break;
            }
            if (score_cache == NULL || score_evaluations == NULL ||
                row >= score_source->score_count)
            {
                if (prefetch_rows != NULL)
                {
                    pfree(prefetch_rows);
                }
                if (prefetch_slots != NULL)
                {
                    pfree(prefetch_slots);
                }
                if (prefetch_active_slots != NULL)
                {
                    pfree(prefetch_active_slots);
                }
                if (prefetch_compact_slots != NULL)
                {
                    pfree(prefetch_compact_slots);
                }
                return false;
            }
            if (can_use_compact_proof_slots)
            {
                /*
                 * BM25VU5 is a compact BM25 source-order proof prefix.  It
                 * is exact only while this probe window stays inside the
                 * prefix; later rows safely fall back to VU4/VU3/VU2.
                 */
                if (index <
                    score_source
                    ->tail_vector_upper_compact_proof_record_count)
                {
                    compact_slot_for_row = index;
                }
                else
                {
                    can_use_compact_proof_slots = false;
                }
            }
            if (can_use_active_gather_slots)
            {
                /*
                 * BM25VU4 stores exactly the active lexical rows in BM25
                 * source order.  bm25_order has the same order, so the source
                 * index is also the active-gather slot.  Keep the query-mask
                 * table explain-only; production queries should not allocate
                 * it just to address VU4 records.
                 */
                if (index <
                    score_source
                    ->tail_vector_upper_active_gather_record_count)
                {
                    active_slot_for_row = index;
                }
                else
                {
                    can_use_active_gather_slots = false;
                }
            }
            if (!psql_bm25s_bm25v_score_cache_lookup(
                    score_cache,
                    row,
                    &fused_upper))
            {
                psql_bm25s_bm25v_row_list_append(
                    &prefetch_rows,
                    &prefetch_row_count,
                    &prefetch_row_capacity,
                    row
                );
                psql_bm25s_bm25v_row_list_append(
                    &prefetch_slots,
                    &prefetch_slot_count,
                    &prefetch_slot_capacity,
                    index
                );
                if (active_slot_for_row != UINT64_MAX)
                {
                    psql_bm25s_bm25v_row_list_append(
                        &prefetch_active_slots,
                        &prefetch_active_slot_count,
                        &prefetch_active_slot_capacity,
                        active_slot_for_row
                    );
                }
                if (compact_slot_for_row != UINT64_MAX)
                {
                    psql_bm25s_bm25v_row_list_append(
                        &prefetch_compact_slots,
                        &prefetch_compact_slot_count,
                        &prefetch_compact_slot_capacity,
                        compact_slot_for_row
                    );
                }
            }
        }
        if (use_tail_vector_upper_prefetch &&
            score_source->has_tail_vector_upper_compact_proof &&
            can_use_compact_proof_slots &&
            prefetch_compact_slot_count == prefetch_row_count)
        {
            psql_bm25s_bm25v_prefetch_vector_upper_compact_proof_slot_rows(
                score_source,
                prefetch_rows,
                prefetch_compact_slots,
                prefetch_row_count,
                vector_upper_cache,
                vector_upper_cache_hits,
                vector_upper_cache_misses,
                vector_upper_prefetch_stats,
                collect_timing
            );
        }
        else if (use_tail_vector_upper_prefetch &&
            score_source->has_tail_vector_upper_active_gather &&
            can_use_active_gather_slots &&
            prefetch_active_slot_count == prefetch_row_count)
        {
            psql_bm25s_bm25v_prefetch_vector_upper_active_gather_slot_rows(
                score_source,
                prefetch_rows,
                prefetch_active_slots,
                prefetch_row_count,
                vector_upper_cache,
                vector_upper_cache_hits,
                vector_upper_cache_misses,
                vector_upper_prefetch_stats,
                collect_timing
            );
        }
        else if (use_tail_vector_upper_prefetch &&
            score_source->has_tail_vector_upper_gather)
        {
            if (prefetch_slot_count != prefetch_row_count)
            {
                ereport(ERROR, (errmsg("BM25VU3 direct slot list mismatch")));
            }
            psql_bm25s_bm25v_prefetch_vector_upper_gather_slot_rows(
                score_source,
                prefetch_rows,
                prefetch_slots,
                prefetch_row_count,
                vector_upper_cache,
                vector_upper_cache_hits,
                vector_upper_cache_misses,
                vector_upper_prefetch_stats,
                collect_timing
            );
        }
        else
        {
            psql_bm25s_bm25v_prefetch_vector_upper_rows(
                score_source,
                prefetch_rows,
                prefetch_row_count,
                vector_upper_cache,
                vector_upper_cache_hits,
                vector_upper_cache_misses,
                vector_upper_prefetch_stats,
                collect_timing,
                use_tail_vector_upper_prefetch
            );
        }
        if (prefetch_rows != NULL)
        {
            pfree(prefetch_rows);
        }
        if (prefetch_slots != NULL)
        {
            pfree(prefetch_slots);
        }
        if (prefetch_active_slots != NULL)
        {
            pfree(prefetch_active_slots);
        }
        if (prefetch_compact_slots != NULL)
        {
            pfree(prefetch_compact_slots);
        }
    }

    for (uint64_t index = old_count; index < new_count; index++)
    {
        uint64_t remaining_tail_rows = new_count - index;
        float lexical_upper = score_source->bm25_weight *
            psql_bm25s_bm25v_fixed_bm25_norm(
                bm25_order[index].value,
                score_source->bm25_pivot
            );
        float fused_upper = lexical_upper + vector_upper;

        if (!isfinite(fused_upper))
        {
            return false;
        }
        if (fused_upper < threshold)
        {
            /*
             * BM25 order is descending and fixed_bm25_norm() is monotonic for
             * positive values, so the rest of this lexical tail cannot beat
             * the same threshold under the same max-vector upper bound.
             */
            if (tail_rows != NULL)
            {
                *tail_rows += remaining_tail_rows;
            }
            if (cheap_safe_rows != NULL)
            {
                *cheap_safe_rows += remaining_tail_rows;
            }
            return true;
        }
        if (fused_upper >= threshold)
        {
            uint64_t row = bm25_order[index].row;
            float row_vector_upper;
            float exact_score;

            if (cheap_threat_rows != NULL)
            {
                (*cheap_threat_rows)++;
            }
            if (tail_rows != NULL)
            {
                (*tail_rows)++;
            }
            if (score_cache == NULL || score_evaluations == NULL ||
                row >= score_source->score_count)
            {
                return false;
            }
            if (psql_bm25s_bm25v_score_cache_lookup(
                    score_cache,
                    row,
                    &exact_score))
            {
                if (!isfinite(exact_score) || exact_score >= threshold)
                {
                    if (exact_threat_rows != NULL)
                    {
                        (*exact_threat_rows)++;
                    }
                    return false;
                }
                if (exact_safe_rows != NULL)
                {
                    (*exact_safe_rows)++;
                }
                continue;
            }
            if (vector_upper_cache != NULL)
            {
                if (psql_bm25s_bm25v_row_float_cache_lookup(
                        vector_upper_cache,
                        row,
                        &row_vector_upper))
                {
                    /* Cached lookup. Stats were collected by ordered prefetch. */
                }
                else
                {
                    row_vector_upper =
                        psql_bm25s_bm25v_score_source_vector_upper_l2(
                            score_source,
                            row
                        );
                    psql_bm25s_bm25v_row_float_cache_store(
                        vector_upper_cache,
                        row,
                        row_vector_upper
                    );
                    if (vector_upper_cache_misses != NULL)
                    {
                        (*vector_upper_cache_misses)++;
                    }
                }
            }
            else
            {
                row_vector_upper =
                    psql_bm25s_bm25v_score_source_vector_upper_l2(
                        score_source,
                        row
                    );
            }
            fused_upper = lexical_upper + row_vector_upper;
            if (!isfinite(fused_upper))
            {
                return false;
            }
            if (fused_upper < threshold)
            {
                if (vector_safe_rows != NULL)
                {
                    (*vector_safe_rows)++;
                }
                continue;
            }
            exact_score = psql_bm25s_bm25v_score_source_lookup(
                score_source,
                row
            );
            psql_bm25s_bm25v_score_cache_store(score_cache, row, exact_score);
            (*score_evaluations)++;
            if (!isfinite(exact_score) || exact_score >= threshold)
            {
                if (exact_threat_rows != NULL)
                {
                    (*exact_threat_rows)++;
                }
                return false;
            }
            if (exact_safe_rows != NULL)
            {
                (*exact_safe_rows)++;
            }
        }
    }
    return true;
}

static bool
psql_bm25s_bm25v_source_union_vector_bound_skippable(
    psql_bm25s_bm25v_score_source *score_source,
    const psql_bm25s_bm25v_source_order_item *vector_order,
    uint64_t vector_order_count,
    uint64_t current_vector_count,
    uint64_t new_vector_count,
    const psql_bm25s_bm25v_source_order_item *bm25_order,
    uint64_t bm25_order_count,
    uint64_t current_bm25_count,
    const psql_bm25s_bm25v_source_union_probe *current_probe,
    uint8_t *seen,
    psql_bm25s_bm25v_score_cache *score_cache,
    uint64_t *score_evaluations,
    psql_bm25s_bm25v_row_float_cache *vector_upper_cache
)
{
    bool skippable = false;
    const psql_bm25s_bm25v_fused_candidate *worst;

    if (new_vector_count <= current_vector_count)
    {
        return true;
    }
    if (score_source == NULL || vector_order == NULL || seen == NULL ||
        score_cache == NULL || score_evaluations == NULL ||
        current_probe == NULL || current_probe->len == 0 ||
        current_probe->candidates == NULL)
    {
        return false;
    }
    if (!isfinite(current_probe->threshold))
    {
        return false;
    }
    if (new_vector_count > vector_order_count ||
        current_vector_count > vector_order_count ||
        current_bm25_count > bm25_order_count)
    {
        return false;
    }
    worst = current_probe->candidates + current_probe->len - 1;
    if (!isfinite(worst->score))
    {
        return false;
    }
    if (score_source->kind != PSQL_BM25S_BM25V_SCORE_SOURCE_VECTOR_L2 &&
        score_source->kind != PSQL_BM25S_BM25V_SCORE_SOURCE_LEXICAL_ROW_VECTOR)
    {
        return false;
    }
    if (current_bm25_count > 0 && bm25_order == NULL)
    {
        return false;
    }

    for (uint64_t index = 0; index < current_vector_count; index++)
    {
        uint64_t row = vector_order[index].row;

        if (row >= score_source->score_count)
        {
            goto cleanup;
        }
        seen[row] = 1;
    }
    for (uint64_t index = 0; index < current_bm25_count; index++)
    {
        uint64_t row = bm25_order[index].row;

        if (row >= score_source->score_count)
        {
            goto cleanup;
        }
        seen[row] = 1;
    }

    for (uint64_t index = 0; index < new_vector_count; index++)
    {
        uint64_t row = vector_order[index].row;
        float vector_upper;
        float lexical_score = 0.0f;
        float fused_upper;

        if (row >= score_source->score_count)
        {
            goto cleanup;
        }
        if (seen[row])
        {
            continue;
        }
        if (psql_bm25s_bm25v_score_cache_lookup(
                score_cache,
                row,
                &fused_upper))
        {
            if (isfinite(fused_upper) &&
                psql_bm25s_bm25v_score_item_better(
                    &(psql_bm25s_bm25v_score_heap_item) {
                        .score = fused_upper,
                        .doc_id = vector_order[index].doc_id,
                    },
                    &(psql_bm25s_bm25v_score_heap_item) {
                        .score = worst->score,
                        .doc_id = worst->doc_id,
                    }))
            {
                goto cleanup;
            }
            continue;
        }
        if (score_source->kind ==
            PSQL_BM25S_BM25V_SCORE_SOURCE_LEXICAL_ROW_VECTOR)
        {
            lexical_score =
                psql_bm25s_bm25v_score_source_lookup_lexical_row_component(
                    score_source,
                    row
                );
        }
        if (vector_upper_cache != NULL &&
            psql_bm25s_bm25v_row_float_cache_lookup(
                vector_upper_cache,
                row,
                &vector_upper))
        {
            /* Reuse a vector upper loaded by a previous BM25 tail proof. */
        }
        else
        {
            vector_upper =
                psql_bm25s_bm25v_score_source_vector_upper_l2(
                    score_source,
                    row
                );
            if (vector_upper_cache != NULL)
            {
                psql_bm25s_bm25v_row_float_cache_store(
                    vector_upper_cache,
                    row,
                    vector_upper
                );
            }
        }
        fused_upper = lexical_score + vector_upper;
        if (!isfinite(fused_upper))
        {
            goto cleanup;
        }
        if (psql_bm25s_bm25v_score_item_better(
                &(psql_bm25s_bm25v_score_heap_item) {
                    .score = fused_upper,
                    .doc_id = vector_order[index].doc_id,
                },
                &(psql_bm25s_bm25v_score_heap_item) {
                    .score = worst->score,
                    .doc_id = worst->doc_id,
                }))
        {
            fused_upper = psql_bm25s_bm25v_score_source_lookup(
                score_source,
                row
            );
            psql_bm25s_bm25v_score_cache_store(score_cache, row, fused_upper);
            (*score_evaluations)++;
            if (isfinite(fused_upper) &&
                psql_bm25s_bm25v_score_item_better(
                    &(psql_bm25s_bm25v_score_heap_item) {
                        .score = fused_upper,
                        .doc_id = vector_order[index].doc_id,
                    },
                    &(psql_bm25s_bm25v_score_heap_item) {
                        .score = worst->score,
                        .doc_id = worst->doc_id,
                    }))
            {
                goto cleanup;
            }
        }
    }
    skippable = true;

cleanup:
    for (uint64_t index = 0; index < current_vector_count; index++)
    {
        uint64_t row = vector_order[index].row;

        if (row < score_source->score_count)
        {
            seen[row] = 0;
        }
    }
    for (uint64_t index = 0; index < current_bm25_count; index++)
    {
        uint64_t row = bm25_order[index].row;

        if (row < score_source->score_count)
        {
            seen[row] = 0;
        }
    }
    return skippable;
}

static inline void
psql_bm25s_bm25v_source_union_probe_score_row(
    uint64_t row,
    uint64_t doc_id,
    psql_bm25s_bm25v_score_source *score_source,
    psql_bm25s_bm25v_score_cache *score_cache,
    uint64_t *score_evaluations,
    psql_bm25s_bm25v_row_float_cache *vector_upper_cache,
    psql_bm25s_bm25v_source_union_probe_bound_stats *bound_stats,
    bool collect_timing,
    psql_bm25s_bm25v_score_heap_item *topk,
    size_t *topk_count,
    size_t k_size
)
{
    float score;

    (void) vector_upper_cache;
    (void) bound_stats;
    (void) collect_timing;
    if (row >= score_source->score_count)
    {
        ereport(ERROR, (errmsg("BM25v source-union row is out of range")));
    }
    if (!psql_bm25s_bm25v_score_cache_lookup(score_cache, row, &score))
    {
        score = psql_bm25s_bm25v_score_source_lookup(
            score_source,
            row
        );
        psql_bm25s_bm25v_score_cache_store(score_cache, row, score);
        (*score_evaluations)++;
    }
    if (!isfinite(score))
    {
        return;
    }
    psql_bm25s_bm25v_score_heap_offer(
        topk,
        topk_count,
        k_size,
        (psql_bm25s_bm25v_score_heap_item) {
            .score = score,
            .doc_id = doc_id,
            .row = row,
        }
    );
}

static psql_bm25s_bm25v_source_union_probe *
psql_bm25s_bm25v_source_union_probe_run_counts(
    const psql_bm25s_bm25v_source_order_item *vector_order,
    uint64_t vector_count,
    const psql_bm25s_bm25v_source_order_item *bm25_order,
    uint64_t bm25_count,
    psql_bm25s_bm25v_score_source *score_source,
    uint8_t *seen,
    psql_bm25s_bm25v_score_cache *score_cache,
    uint64_t *score_evaluations,
    psql_bm25s_bm25v_row_float_cache *vector_upper_cache,
    psql_bm25s_bm25v_source_union_probe_bound_stats *bound_stats,
    bool collect_timing,
    int32 k
)
{
    psql_bm25s_bm25v_score_heap_item *topk;
    psql_bm25s_bm25v_source_union_probe *probe;
    uint64_t max_union_count;
    uint64_t row_count = 0;
    uint64_t topk_bytes;
    size_t topk_count = 0;
    size_t k_size = (size_t) k;

    if (k <= 0)
    {
        ereport(ERROR, (errmsg("k must be positive")));
    }
    if (!psql_bm25s_bm25v_add_u64(
            vector_count,
            bm25_count,
            &max_union_count) ||
        !psql_bm25s_bm25v_mul_u64(k_size, sizeof(*topk), &topk_bytes))
    {
        ereport(ERROR, (errmsg("BM25v source-union workspace overflows")));
    }
    if (max_union_count == 0)
    {
        probe = palloc0(sizeof(*probe));
        probe->threshold = -INFINITY;
        return probe;
    }
    topk = palloc0(psql_bm25s_bm25v_alloc_size(
        topk_bytes,
        "BM25v source-union top-k heap"
    ));
    for (uint64_t index = 0; index < vector_count; index++)
    {
        uint64_t row = vector_order[index].row;

        if (row >= score_source->score_count)
        {
            ereport(ERROR, (errmsg("BM25v vector source row is out of range")));
        }
        if (!seen[row])
        {
            seen[row] = 1;
            row_count++;
            psql_bm25s_bm25v_source_union_probe_score_row(
                row,
                vector_order[index].doc_id,
                score_source,
                score_cache,
                score_evaluations,
                vector_upper_cache,
                bound_stats,
                collect_timing,
                topk,
                &topk_count,
                k_size
            );
        }
    }
    for (uint64_t index = 0; index < bm25_count; index++)
    {
        uint64_t row = bm25_order[index].row;

        if (row >= score_source->score_count)
        {
            ereport(ERROR, (errmsg("BM25v BM25 source row is out of range")));
        }
        if (!seen[row])
        {
            seen[row] = 1;
            row_count++;
            psql_bm25s_bm25v_source_union_probe_score_row(
                row,
                bm25_order[index].doc_id,
                score_source,
                score_cache,
                score_evaluations,
                vector_upper_cache,
                bound_stats,
                collect_timing,
                topk,
                &topk_count,
                k_size
            );
        }
    }
    for (uint64_t index = 0; index < vector_count; index++)
    {
        seen[vector_order[index].row] = 0;
    }
    for (uint64_t index = 0; index < bm25_count; index++)
    {
        seen[bm25_order[index].row] = 0;
    }
    probe = palloc0(sizeof(*probe));
    probe->threshold = topk_count >= k_size ? topk[0].score : -INFINITY;
    /*
     * Keep exact_rerank_count as the final union candidate count.  The actual
     * concrete score work is tracked separately by exact_score_evaluations,
     * which may now be lower because safe upper-bound checks can skip rows.
     */
    probe->exact_rerank_count = row_count;
    probe->vector_candidate_count = vector_count;
    probe->bm25_candidate_count = bm25_count;
    probe->union_candidate_count = row_count;
    probe->len = topk_count;
    if (topk_count > 0)
    {
        probe->candidates = palloc(sizeof(*probe->candidates) * topk_count);
        for (size_t index = 0; index < topk_count; index++)
        {
            probe->candidates[index].doc_id = topk[index].doc_id;
            probe->candidates[index].row = topk[index].row;
            probe->candidates[index].score = topk[index].score;
            probe->candidates[index].bm25_score = NAN;
            probe->candidates[index].vector_score = NAN;
            probe->candidates[index].has_ctid = false;
        }
        qsort(
            probe->candidates,
            probe->len,
            sizeof(*probe->candidates),
            psql_bm25s_bm25v_fused_candidate_cmp
        );
    }
    pfree(topk);
    return probe;
}

static psql_bm25s_bm25v_source_union_probe *
psql_bm25s_bm25v_source_union_probe_extend_counts(
    const psql_bm25s_bm25v_source_union_probe *base_probe,
    const psql_bm25s_bm25v_source_order_item *vector_order,
    uint64_t vector_count,
    const psql_bm25s_bm25v_source_order_item *bm25_order,
    uint64_t bm25_count,
    psql_bm25s_bm25v_score_source *score_source,
    uint8_t *seen,
    psql_bm25s_bm25v_score_cache *score_cache,
    uint64_t *score_evaluations,
    psql_bm25s_bm25v_row_float_cache *vector_upper_cache,
    psql_bm25s_bm25v_source_union_probe_bound_stats *bound_stats,
    bool collect_timing,
    int32 k
)
{
    /*
     * Source-union V0 is a correctness gate.  Reusing a previous top-k heap
     * here is unsafe because the old probe stores only doc ids and scores,
     * not the concrete rows that produced them.  When a later prefix adds
     * rows, the same document can be scored again and appear twice in the
     * final heap.  Recompute the current prefix exactly; source reuse can be
     * reintroduced later with row identities in the probe state.
     */
    return psql_bm25s_bm25v_source_union_probe_run_counts(
        vector_order,
        vector_count,
        bm25_order,
        bm25_count,
        score_source,
        seen,
        score_cache,
        score_evaluations,
        vector_upper_cache,
        bound_stats,
        collect_timing,
        k
    );
}

static psql_bm25s_bm25v_source_union_probe *
psql_bm25s_bm25v_source_union_probe_run(
    const psql_bm25s_bm25v_source_order_item *vector_order,
    uint64_t vector_source_count,
    const psql_bm25s_bm25v_source_order_item *bm25_order,
    uint64_t bm25_source_count,
    psql_bm25s_bm25v_score_source *score_source,
    uint8_t *seen,
    psql_bm25s_bm25v_score_cache *score_cache,
    uint64_t *score_evaluations,
    psql_bm25s_bm25v_row_float_cache *vector_upper_cache,
    psql_bm25s_bm25v_source_union_probe_bound_stats *bound_stats,
    bool collect_timing,
    float vector_multiplier,
    float bm25_multiplier,
    int32 k
)
{
    return psql_bm25s_bm25v_source_union_probe_run_counts(
        vector_order,
        psql_bm25s_bm25v_source_prefix_count(
            k,
            vector_multiplier,
            vector_source_count
        ),
        bm25_order,
        psql_bm25s_bm25v_source_prefix_count(
            k,
            bm25_multiplier,
            bm25_source_count
        ),
        score_source,
        seen,
        score_cache,
        score_evaluations,
        vector_upper_cache,
        bound_stats,
        collect_timing,
        k
    );
}

static const char *
psql_bm25s_bm25v_choose_source_axis(
    const psql_bm25s_bm25v_source_union_probe *current,
    const psql_bm25s_bm25v_source_union_probe *vector_probe,
    const psql_bm25s_bm25v_source_union_probe *bm25_probe
)
{
    bool vector_changed = vector_probe != NULL &&
        !psql_bm25s_bm25v_source_signature_equal(current, vector_probe);
    bool bm25_changed = bm25_probe != NULL &&
        !psql_bm25s_bm25v_source_signature_equal(current, bm25_probe);

    if (!vector_changed && !bm25_changed)
    {
        return NULL;
    }
    if (vector_changed && !bm25_changed)
    {
        return "vector";
    }
    if (bm25_changed && !vector_changed)
    {
        return "bm25";
    }
    if (vector_probe == NULL || bm25_probe == NULL)
    {
        return vector_changed ? "vector" : "bm25";
    }
    {
        double vector_utility = psql_bm25s_bm25v_source_probe_utility(
            current,
            vector_probe
        );
        double bm25_utility = psql_bm25s_bm25v_source_probe_utility(
            current,
            bm25_probe
        );

        if (bm25_utility > vector_utility)
        {
            return "bm25";
        }
        if (vector_utility > bm25_utility)
        {
            return "vector";
        }
    }
    if (bm25_probe->threshold > vector_probe->threshold)
    {
        return "bm25";
    }
    if (vector_probe->threshold > bm25_probe->threshold)
    {
        return "vector";
    }
    return (
        bm25_probe->exact_rerank_count <= vector_probe->exact_rerank_count ?
        "bm25" :
        "vector"
    );
}

static float *
psql_bm25s_bm25v_read_lexical_node_upper(
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    const psql_bm25s_bm25v_segment_view *segment,
    char **query_terms,
    int query_term_count,
    char **field_names,
    float *field_weights,
    int field_count,
    float bm25_weight,
    float bm25_pivot,
    uint64_t node_count
)
{
    uint64_t lexical_upper_bytes;
    uint64_t lexical_upper_global_offset;
    uint64_t field_term_count;
    uint64_t posting_count;
    uint64_t labels_offset;
    uint64_t labels_bytes;
    uint64_t postings_offset;
    uint64_t node_upper_bytes;
    uint8_t *metadata;
    float *node_upper;
    char **field_prefixes;
    bool has_active_field = false;

    if (query_term_count < 0)
    {
        ereport(ERROR, (errmsg("query_terms length is invalid")));
    }
    if (field_count < 0)
    {
        ereport(ERROR, (errmsg("field_names length is invalid")));
    }
    if (!isfinite(bm25_weight))
    {
        ereport(ERROR, (errmsg("bm25_weight must be finite")));
    }
    if (bm25_weight < 0.0f)
    {
        ereport(ERROR, (errmsg("bm25_weight must be non-negative")));
    }
    for (int field_index = 0; field_index < field_count; field_index++)
    {
        if (field_names[field_index][0] == '\0')
        {
            ereport(ERROR, (errmsg("field_names cannot contain empty names")));
        }
        if (strchr(field_names[field_index], ':') != NULL)
        {
            ereport(ERROR, (errmsg("field_names cannot contain ':'")));
        }
        if (!isfinite(field_weights[field_index]))
        {
            ereport(ERROR, (errmsg("field_weights must be finite")));
        }
        if (field_weights[field_index] < 0.0f)
        {
            ereport(ERROR, (errmsg("field_weights must be non-negative")));
        }
        if (field_weights[field_index] > 0.0f)
        {
            has_active_field = true;
        }
    }
    if (!psql_bm25s_bm25v_mul_u64(
            node_count,
            sizeof(*node_upper),
            &node_upper_bytes))
    {
        ereport(ERROR, (errmsg("BM25v lexical node upper bytes overflow")));
    }

    node_upper = palloc0(psql_bm25s_bm25v_alloc_size(
        node_upper_bytes,
        "BM25v lexical node upper"
    ));
    if (bm25_weight == 0.0f || query_term_count == 0 ||
        field_count == 0 || !has_active_field)
    {
        return node_upper;
    }

    if (!psql_bm25s_bm25v_locate_index_shard_forest_section(
            indexRelation,
            directory,
            segment,
            PSQL_BM25S_BM25V_LEXICAL_UPPER_MAGIC,
            &lexical_upper_global_offset,
            &lexical_upper_bytes))
    {
        ereport(ERROR, (errmsg("BM25v generation has no BM25VL1 trailer")));
    }
    metadata = psql_bm25s_bm25v_read_index_range_alloc(
        indexRelation,
        directory,
        lexical_upper_global_offset,
        lexical_upper_bytes,
        "BM25v lexical upper metadata"
    );
    psql_bm25s_bm25v_validate_lexical_upper_metadata(
        metadata,
        0,
        lexical_upper_bytes,
        &field_term_count,
        &posting_count
    );
    (void) posting_count;
    labels_offset = psql_bm25s_bm25v_read_u64_le(metadata + 48);
    labels_bytes = psql_bm25s_bm25v_read_u64_le(metadata + 56);
    postings_offset = psql_bm25s_bm25v_read_u64_le(metadata + 64);
    field_prefixes = palloc0(sizeof(*field_prefixes) * (size_t) field_count);
    for (int field_index = 0; field_index < field_count; field_index++)
    {
        field_prefixes[field_index] = psprintf("%s:", field_names[field_index]);
    }
    for (int term_index = 0; term_index < query_term_count; term_index++)
    {
        for (int field_index = 0; field_index < field_count; field_index++)
        {
            psql_bm25s_bm25v_apply_lexical_upper_term(
                metadata,
                field_term_count,
                labels_offset,
                labels_bytes,
                postings_offset,
                field_prefixes[field_index],
                query_terms[term_index],
                field_weights[field_index],
                node_count,
                node_upper
            );
        }
    }
    for (uint64_t node = 0; node < node_count; node++)
    {
        node_upper[node] = bm25_weight * psql_bm25s_bm25v_fixed_bm25_norm(
            node_upper[node],
            bm25_pivot
        );
    }

    psql_bm25s_bm25v_free_cstrings(field_prefixes, field_count);
    pfree(metadata);
    return node_upper;
}

static void
psql_bm25s_bm25v_load_hivf_metadata(
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    const psql_bm25s_bm25v_segment_view *segment,
    const psql_bm25s_bm25v_shard_range *range,
    psql_bm25s_bm25v_loaded_hivf *hivf
)
{
    uint64_t global_offset;
    uint32_t version;
    uint32_t header_bytes;
    uint32_t node_bytes;
    uint64_t expected_child_ids_offset;
    uint64_t expected_leaf_rows_offset;
    uint64_t expected_centroids_offset;
    uint64_t centroid_bytes;
    uint64_t qbox_bytes = 0;
    uint64_t pivot_offset;
    uint64_t pivot_bytes;
    uint64_t pivot_ranges_offset;
    uint64_t pivot_range_bytes = 0;
    uint64_t expected_total_bytes;

    memset(hivf, 0, sizeof(*hivf));
    if (range->hivf_bytes == 0)
    {
        ereport(ERROR, (errmsg("BM25v shard has no hIVF metadata")));
    }
    if (!psql_bm25s_bm25v_range_valid(
            segment->shard_forest_metadata_bytes,
            range->hivf_offset,
            range->hivf_bytes) ||
        !psql_bm25s_bm25v_add_u64(
            segment->shard_forest_metadata_offset,
            range->hivf_offset,
            &global_offset))
    {
        ereport(ERROR, (errmsg("BM25v shard hIVF range is invalid")));
    }

    hivf->blob = psql_bm25s_bm25v_read_index_range_alloc(
        indexRelation,
        directory,
        global_offset,
        range->hivf_bytes,
        "fused shard hIVF metadata"
    );
    if (range->hivf_bytes < PSQL_BM25S_BM25V_HIVF_HEADER_BYTES ||
        memcmp(hivf->blob, PSQL_BM25S_BM25V_HIVF_MAGIC, 8) != 0)
    {
        ereport(ERROR, (errmsg("invalid BM25v fused hIVF metadata")));
    }

    version = psql_bm25s_bm25v_read_u32_le(hivf->blob + 8);
    header_bytes = psql_bm25s_bm25v_read_u32_le(hivf->blob + 12);
    node_bytes = psql_bm25s_bm25v_read_u32_le(hivf->blob + 16);
    hivf->node_count = psql_bm25s_bm25v_read_u32_le(hivf->blob + 20);
    hivf->child_count = psql_bm25s_bm25v_read_u32_le(hivf->blob + 24);
    hivf->leaf_row_count = psql_bm25s_bm25v_read_u32_le(hivf->blob + 28);
    hivf->dimensions = psql_bm25s_bm25v_read_u32_le(hivf->blob + 32);
    hivf->root_node_id = psql_bm25s_bm25v_read_u32_le(hivf->blob + 36);
    hivf->nodes_offset = psql_bm25s_bm25v_read_u64_le(hivf->blob + 40);
    hivf->child_ids_offset = psql_bm25s_bm25v_read_u64_le(hivf->blob + 48);
    hivf->leaf_rows_offset = psql_bm25s_bm25v_read_u64_le(hivf->blob + 56);
    hivf->centroids_offset = psql_bm25s_bm25v_read_u64_le(hivf->blob + 64);
    hivf->total_bytes = psql_bm25s_bm25v_read_u64_le(hivf->blob + 72);
    hivf->flags = psql_bm25s_bm25v_read_u32_le(hivf->blob + 80);

    if ((hivf->flags & ~UINT32_C(7)) != 0 ||
        version != PSQL_BM25S_BM25V_HIVF_VERSION ||
        header_bytes != PSQL_BM25S_BM25V_HIVF_HEADER_BYTES ||
        node_bytes != PSQL_BM25S_BM25V_HIVF_NODE_BYTES ||
        hivf->dimensions != segment->dimensions ||
        hivf->node_count == 0 ||
        hivf->root_node_id >= hivf->node_count ||
        hivf->total_bytes != range->hivf_bytes)
    {
        ereport(ERROR, (errmsg("unsupported BM25v fused hIVF metadata")));
    }
    if (!psql_bm25s_bm25v_mul_u64(
            hivf->node_count,
            PSQL_BM25S_BM25V_HIVF_NODE_BYTES,
            &expected_child_ids_offset) ||
        !psql_bm25s_bm25v_add_u64(
            PSQL_BM25S_BM25V_HIVF_HEADER_BYTES,
            expected_child_ids_offset,
            &expected_child_ids_offset) ||
        !psql_bm25s_bm25v_mul_u64(
            hivf->child_count,
            sizeof(uint32_t),
            &expected_leaf_rows_offset) ||
        !psql_bm25s_bm25v_add_u64(
            hivf->child_ids_offset,
            expected_leaf_rows_offset,
            &expected_leaf_rows_offset) ||
        !psql_bm25s_bm25v_mul_u64(
            hivf->leaf_row_count,
            sizeof(uint32_t),
            &expected_centroids_offset) ||
        !psql_bm25s_bm25v_add_u64(
            hivf->leaf_rows_offset,
            expected_centroids_offset,
            &expected_centroids_offset) ||
        !psql_bm25s_bm25v_mul_u64(
            hivf->node_count,
            segment->dimensions,
            &centroid_bytes) ||
        !psql_bm25s_bm25v_mul_u64(
            centroid_bytes,
            sizeof(float),
            &centroid_bytes))
    {
        ereport(ERROR, (errmsg("BM25v fused hIVF layout overflows")));
    }
    if (hivf->flags & PSQL_BM25S_BM25V_HIVF_FLAG_QUANTIZED_BOXES)
    {
        uint64_t qbox_code_bytes;

        if (!psql_bm25s_bm25v_mul_u64(
                hivf->node_count,
                segment->dimensions,
                &qbox_code_bytes) ||
            !psql_bm25s_bm25v_mul_u64(qbox_code_bytes, 2,
                &qbox_code_bytes) ||
            !psql_bm25s_bm25v_mul_u64(
                hivf->node_count,
                sizeof(float),
                &qbox_bytes) ||
            !psql_bm25s_bm25v_add_u64(
                qbox_code_bytes,
                qbox_bytes,
                &qbox_bytes))
        {
            ereport(ERROR, (errmsg("BM25v fused hIVF qbox overflows")));
        }
    }
    if (!psql_bm25s_bm25v_add_u64(
            hivf->centroids_offset,
            centroid_bytes,
            &pivot_offset) ||
        !psql_bm25s_bm25v_add_u64(
            pivot_offset,
            qbox_bytes,
            &pivot_offset) ||
        !psql_bm25s_bm25v_mul_u64(
            psql_bm25s_bm25v_read_u32_le(hivf->blob + 84),
            segment->dimensions,
            &pivot_bytes) ||
        !psql_bm25s_bm25v_mul_u64(pivot_bytes, sizeof(float),
            &pivot_bytes) ||
        !psql_bm25s_bm25v_add_u64(
            pivot_offset,
            pivot_bytes,
            &pivot_ranges_offset))
    {
        ereport(ERROR, (errmsg("BM25v fused hIVF pivot layout overflows")));
    }
    if (hivf->flags & PSQL_BM25S_BM25V_HIVF_FLAG_PIVOT_RANGES)
    {
        uint32_t pivot_count = psql_bm25s_bm25v_read_u32_le(hivf->blob + 84);

        if (!psql_bm25s_bm25v_mul_u64(
                hivf->node_count,
                pivot_count,
                &pivot_range_bytes) ||
            !psql_bm25s_bm25v_mul_u64(
                pivot_range_bytes,
                2 * sizeof(float),
                &pivot_range_bytes))
        {
            ereport(ERROR, (errmsg("BM25v fused hIVF pivot range overflows")));
        }
    }
    if (!psql_bm25s_bm25v_add_u64(
            pivot_ranges_offset,
            pivot_range_bytes,
            &expected_total_bytes))
    {
        ereport(ERROR, (errmsg("BM25v fused hIVF total overflows")));
    }
    if (hivf->nodes_offset != PSQL_BM25S_BM25V_HIVF_HEADER_BYTES ||
        hivf->child_ids_offset != expected_child_ids_offset ||
        hivf->leaf_rows_offset != expected_leaf_rows_offset ||
        hivf->centroids_offset != expected_centroids_offset ||
        expected_total_bytes != hivf->total_bytes)
    {
        ereport(ERROR, (errmsg("BM25v fused hIVF offsets are not canonical")));
    }
}

static void
psql_bm25s_bm25v_load_hivf_header(
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    const psql_bm25s_bm25v_segment_view *segment,
    const psql_bm25s_bm25v_shard_range *range,
    psql_bm25s_bm25v_loaded_hivf *hivf
)
{
    uint8_t header[PSQL_BM25S_BM25V_HIVF_HEADER_BYTES];
    uint64_t global_offset;
    uint32_t version;
    uint32_t header_bytes;
    uint32_t node_bytes;
    uint32_t pivot_count;
    uint64_t expected_child_ids_offset;
    uint64_t expected_leaf_rows_offset;
    uint64_t expected_centroids_offset;
    uint64_t centroid_bytes;
    uint64_t qbox_bytes = 0;
    uint64_t pivot_offset;
    uint64_t pivot_bytes;
    uint64_t pivot_ranges_offset;
    uint64_t pivot_range_bytes = 0;
    uint64_t expected_total_bytes;

    memset(hivf, 0, sizeof(*hivf));
    if (range->hivf_bytes == 0)
    {
        ereport(ERROR, (errmsg("BM25v shard has no hIVF metadata")));
    }
    if (!psql_bm25s_bm25v_range_valid(
            segment->shard_forest_metadata_bytes,
            range->hivf_offset,
            range->hivf_bytes) ||
        !psql_bm25s_bm25v_add_u64(
            segment->shard_forest_metadata_offset,
            range->hivf_offset,
            &global_offset))
    {
        ereport(ERROR, (errmsg("BM25v shard hIVF range is invalid")));
    }
    if (range->hivf_bytes < PSQL_BM25S_BM25V_HIVF_HEADER_BYTES)
    {
        ereport(ERROR, (errmsg("BM25v fused hIVF metadata is too small")));
    }

    psql_bm25s_bm25v_read_index_range(
        indexRelation,
        directory,
        global_offset,
        PSQL_BM25S_BM25V_HIVF_HEADER_BYTES,
        header
    );
    if (memcmp(header, PSQL_BM25S_BM25V_HIVF_MAGIC, 8) != 0)
    {
        ereport(ERROR, (errmsg("invalid BM25v fused hIVF metadata")));
    }

    version = psql_bm25s_bm25v_read_u32_le(header + 8);
    header_bytes = psql_bm25s_bm25v_read_u32_le(header + 12);
    node_bytes = psql_bm25s_bm25v_read_u32_le(header + 16);
    hivf->node_count = psql_bm25s_bm25v_read_u32_le(header + 20);
    hivf->child_count = psql_bm25s_bm25v_read_u32_le(header + 24);
    hivf->leaf_row_count = psql_bm25s_bm25v_read_u32_le(header + 28);
    hivf->dimensions = psql_bm25s_bm25v_read_u32_le(header + 32);
    hivf->root_node_id = psql_bm25s_bm25v_read_u32_le(header + 36);
    hivf->nodes_offset = psql_bm25s_bm25v_read_u64_le(header + 40);
    hivf->child_ids_offset = psql_bm25s_bm25v_read_u64_le(header + 48);
    hivf->leaf_rows_offset = psql_bm25s_bm25v_read_u64_le(header + 56);
    hivf->centroids_offset = psql_bm25s_bm25v_read_u64_le(header + 64);
    hivf->total_bytes = psql_bm25s_bm25v_read_u64_le(header + 72);
    hivf->flags = psql_bm25s_bm25v_read_u32_le(header + 80);
    pivot_count = psql_bm25s_bm25v_read_u32_le(header + 84);

    if ((hivf->flags & ~UINT32_C(7)) != 0 ||
        version != PSQL_BM25S_BM25V_HIVF_VERSION ||
        header_bytes != PSQL_BM25S_BM25V_HIVF_HEADER_BYTES ||
        node_bytes != PSQL_BM25S_BM25V_HIVF_NODE_BYTES ||
        hivf->dimensions != segment->dimensions ||
        hivf->node_count == 0 ||
        hivf->root_node_id >= hivf->node_count ||
        hivf->total_bytes != range->hivf_bytes)
    {
        ereport(ERROR, (errmsg("unsupported BM25v fused hIVF metadata")));
    }
    if (!psql_bm25s_bm25v_mul_u64(
            hivf->node_count,
            PSQL_BM25S_BM25V_HIVF_NODE_BYTES,
            &expected_child_ids_offset) ||
        !psql_bm25s_bm25v_add_u64(
            PSQL_BM25S_BM25V_HIVF_HEADER_BYTES,
            expected_child_ids_offset,
            &expected_child_ids_offset) ||
        !psql_bm25s_bm25v_mul_u64(
            hivf->child_count,
            sizeof(uint32_t),
            &expected_leaf_rows_offset) ||
        !psql_bm25s_bm25v_add_u64(
            hivf->child_ids_offset,
            expected_leaf_rows_offset,
            &expected_leaf_rows_offset) ||
        !psql_bm25s_bm25v_mul_u64(
            hivf->leaf_row_count,
            sizeof(uint32_t),
            &expected_centroids_offset) ||
        !psql_bm25s_bm25v_add_u64(
            hivf->leaf_rows_offset,
            expected_centroids_offset,
            &expected_centroids_offset) ||
        !psql_bm25s_bm25v_mul_u64(
            hivf->node_count,
            segment->dimensions,
            &centroid_bytes) ||
        !psql_bm25s_bm25v_mul_u64(
            centroid_bytes,
            sizeof(float),
            &centroid_bytes))
    {
        ereport(ERROR, (errmsg("BM25v fused hIVF layout overflows")));
    }
    if (hivf->flags & PSQL_BM25S_BM25V_HIVF_FLAG_QUANTIZED_BOXES)
    {
        uint64_t qbox_code_bytes;

        if (!psql_bm25s_bm25v_mul_u64(
                hivf->node_count,
                segment->dimensions,
                &qbox_code_bytes) ||
            !psql_bm25s_bm25v_mul_u64(
                qbox_code_bytes,
                2,
                &qbox_code_bytes) ||
            !psql_bm25s_bm25v_mul_u64(
                hivf->node_count,
                sizeof(float),
                &qbox_bytes) ||
            !psql_bm25s_bm25v_add_u64(
                qbox_code_bytes,
                qbox_bytes,
                &qbox_bytes))
        {
            ereport(ERROR, (errmsg("BM25v fused hIVF qbox overflows")));
        }
    }
    if (!psql_bm25s_bm25v_add_u64(
            hivf->centroids_offset,
            centroid_bytes,
            &pivot_offset) ||
        !psql_bm25s_bm25v_add_u64(
            pivot_offset,
            qbox_bytes,
            &pivot_offset) ||
        !psql_bm25s_bm25v_mul_u64(
            pivot_count,
            segment->dimensions,
            &pivot_bytes) ||
        !psql_bm25s_bm25v_mul_u64(
            pivot_bytes,
            sizeof(float),
            &pivot_bytes) ||
        !psql_bm25s_bm25v_add_u64(
            pivot_offset,
            pivot_bytes,
            &pivot_ranges_offset))
    {
        ereport(ERROR, (errmsg("BM25v fused hIVF pivot layout overflows")));
    }
    if (hivf->flags & PSQL_BM25S_BM25V_HIVF_FLAG_PIVOT_RANGES)
    {
        if (!psql_bm25s_bm25v_mul_u64(
                hivf->node_count,
                pivot_count,
                &pivot_range_bytes) ||
            !psql_bm25s_bm25v_mul_u64(
                pivot_range_bytes,
                2 * sizeof(float),
                &pivot_range_bytes))
        {
            ereport(ERROR, (errmsg("BM25v fused hIVF pivot range overflows")));
        }
    }
    if (!psql_bm25s_bm25v_add_u64(
            pivot_ranges_offset,
            pivot_range_bytes,
            &expected_total_bytes))
    {
        ereport(ERROR, (errmsg("BM25v fused hIVF total overflows")));
    }
    if (hivf->nodes_offset != PSQL_BM25S_BM25V_HIVF_HEADER_BYTES ||
        hivf->child_ids_offset != expected_child_ids_offset ||
        hivf->leaf_rows_offset != expected_leaf_rows_offset ||
        hivf->centroids_offset != expected_centroids_offset ||
        expected_total_bytes != hivf->total_bytes)
    {
        ereport(ERROR, (errmsg("BM25v fused hIVF offsets are not canonical")));
    }
}

static psql_bm25s_bm25v_loaded_shard *
psql_bm25s_bm25v_load_fused_shards(
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    psql_bm25s_bm25v_segment_view *segment,
    const float *query,
    char **query_labels,
    int query_label_count,
    bool load_hivf_blobs,
    uint64_t *shard_count_out,
    uint64_t *node_count_out
)
{
    psql_bm25s_bm25v_shard_ranges ranges;
    psql_bm25s_bm25v_loaded_shard *shards;
    uint64_t shard_count;
    uint64_t node_count = 0;
    uint64_t shards_bytes;
    bool eager_load_hivf_blobs;

    if (!psql_bm25s_bm25v_read_index_shard_ranges(
            indexRelation,
            directory,
            segment,
            query,
            segment->dimensions,
            query_labels,
            query_label_count,
            &ranges))
    {
        ereport(
            ERROR,
            (errmsg("BM25v fused query requires shard-forest metadata"))
        );
    }
    shard_count = ranges.count;
    eager_load_hivf_blobs =
        load_hivf_blobs &&
        shard_count > PSQL_BM25S_BM25V_FUSED_LAZY_SHARD_LIMIT;
    /*
     * Small shard forests benefit from loading only popped hIVF blobs. Larger
     * forests are faster with sequential eager preloading than with many
     * random per-pop payload reads.
     */
    if (!psql_bm25s_bm25v_mul_u64(
            shard_count,
            sizeof(*shards),
            &shards_bytes))
    {
        pfree(ranges.ranges);
        ereport(ERROR, (errmsg("BM25v fused shard metadata overflows")));
    }
    shards = palloc0(psql_bm25s_bm25v_alloc_size(
        shards_bytes,
        "fused shard metadata"
    ));
    for (uint64_t shard = 0; shard < shard_count; shard++)
    {
        shards[shard].range = ranges.ranges[shard];
        if (eager_load_hivf_blobs)
        {
            psql_bm25s_bm25v_load_hivf_metadata(
                indexRelation,
                directory,
                segment,
                &ranges.ranges[shard],
                &shards[shard].hivf
            );
        }
        else
        {
            psql_bm25s_bm25v_load_hivf_header(
                indexRelation,
                directory,
                segment,
                &ranges.ranges[shard],
                &shards[shard].hivf
            );
        }
        if (!psql_bm25s_bm25v_add_u64(
                node_count,
                shards[shard].hivf.node_count,
                &node_count))
        {
            psql_bm25s_bm25v_free_fused_shards(shards, shard + 1);
            pfree(ranges.ranges);
            ereport(ERROR, (errmsg("BM25v fused node count overflows")));
        }
    }
    pfree(ranges.ranges);

    *shard_count_out = shard_count;
    *node_count_out = node_count;
    return shards;
}

static void
psql_bm25s_bm25v_free_fused_shards(
    psql_bm25s_bm25v_loaded_shard *shards,
    uint64_t shard_count
)
{
    for (uint64_t shard = 0; shard < shard_count; shard++)
    {
        if (shards[shard].hivf.blob != NULL)
        {
            pfree(shards[shard].hivf.blob);
        }
    }
    pfree(shards);
}

static void
psql_bm25s_bm25v_ensure_fused_shard_hivf_loaded(
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    const psql_bm25s_bm25v_segment_view *segment,
    psql_bm25s_bm25v_loaded_shard *shard
)
{
    psql_bm25s_bm25v_loaded_hivf loaded;
    uint32_t expected_node_count = shard->hivf.node_count;
    uint32_t expected_root_node_id = shard->hivf.root_node_id;
    uint32_t expected_dimensions = shard->hivf.dimensions;
    uint64_t expected_total_bytes = shard->hivf.total_bytes;

    if (shard->hivf.blob != NULL)
    {
        return;
    }
    psql_bm25s_bm25v_load_hivf_metadata(
        indexRelation,
        directory,
        segment,
        &shard->range,
        &loaded
    );
    if (loaded.node_count != expected_node_count ||
        loaded.root_node_id != expected_root_node_id ||
        loaded.dimensions != expected_dimensions ||
        loaded.total_bytes != expected_total_bytes)
    {
        if (loaded.blob != NULL)
        {
            pfree(loaded.blob);
        }
        ereport(
            ERROR,
            (errmsg("BM25v fused hIVF header changed while loading"))
        );
    }
    shard->hivf = loaded;
}

static uint32_t
psql_bm25s_bm25v_loaded_leaf_row(
    const psql_bm25s_bm25v_loaded_hivf *hivf,
    const uint8_t *node,
    uint32_t offset
)
{
    uint32_t leaf_offset = psql_bm25s_bm25v_read_u32_le(node + 16);
    uint32_t row_count = psql_bm25s_bm25v_read_u32_le(node + 20);

    if (offset >= row_count)
    {
        ereport(ERROR, (errmsg("BM25v fused leaf row offset is invalid")));
    }
    if ((hivf->flags & PSQL_BM25S_BM25V_HIVF_FLAG_LEAF_CONTIGUOUS) != 0)
    {
        return leaf_offset + offset;
    }
    if (leaf_offset + offset >= hivf->leaf_row_count)
    {
        ereport(ERROR, (errmsg("BM25v fused leaf row id is out of range")));
    }
    return psql_bm25s_bm25v_read_u32_le(
        hivf->blob + hivf->leaf_rows_offset +
        ((uint64_t) (leaf_offset + offset) * sizeof(uint32_t))
    );
}

static psql_bm25s_bm25v_fused_result *
psql_bm25s_bm25v_scan_index_fused(
    Relation indexRelation,
    const psql_bm25s_bm25v_index_directory_page *directory,
    psql_bm25s_bm25v_segment_view *segment,
    const float *query,
    char **query_labels,
    int query_label_count,
    const float *node_bm25_upper,
    uint64_t node_upper_count,
    psql_bm25s_bm25v_score_source *score_source,
    float vector_weight,
    int32 k,
    bool collect_timing
)
{
    psql_bm25s_bm25v_loaded_shard *shards;
    psql_bm25s_bm25v_fused_frontier_item *frontier;
    psql_bm25s_bm25v_score_heap_item *topk;
    uint8_t *doc_ids;
    psql_bm25s_bm25v_fused_result *result;
    uint64_t shard_count;
    uint64_t actual_node_count;
    uint64_t node_upper_offset = 0;
    uint64_t serial = 0;
    size_t frontier_count = 0;
    size_t topk_count = 0;
    size_t k_size;
    uint64_t doc_id_bytes;
    uint64_t frontier_bytes;
    uint64_t topk_bytes;
    double scan_load_shards_ms;
    instr_time phase_start;
    instr_time frontier_start;

    if (k <= 0)
    {
        ereport(ERROR, (errmsg("k must be positive")));
    }
    k_size = (size_t) k;
    if (collect_timing)
    {
        INSTR_TIME_SET_CURRENT(phase_start);
    }
    shards = psql_bm25s_bm25v_load_fused_shards(
        indexRelation,
        directory,
        segment,
        query,
        query_labels,
        query_label_count,
        true,
        &shard_count,
        &actual_node_count
    );
    scan_load_shards_ms = collect_timing ?
        psql_bm25s_bm25v_elapsed_ms(phase_start) : 0.0;
    if (node_upper_count != actual_node_count)
    {
        psql_bm25s_bm25v_free_fused_shards(shards, shard_count);
        ereport(
            ERROR,
            (errmsg("node_bm25_upper length does not match BM25v hIVF nodes"))
        );
    }
    if (!psql_bm25s_bm25v_mul_u64(
            segment->base_records,
            sizeof(uint64_t),
            &doc_id_bytes))
    {
        psql_bm25s_bm25v_free_fused_shards(shards, shard_count);
        ereport(ERROR, (errmsg("BM25v doc id bytes overflow")));
    }
    doc_ids = psql_bm25s_bm25v_read_index_range_alloc(
        indexRelation,
        directory,
        segment->doc_ids_offset,
        doc_id_bytes,
        "fused doc ids"
    );
    if (!psql_bm25s_bm25v_mul_u64(
            actual_node_count,
            sizeof(*frontier),
            &frontier_bytes) ||
        !psql_bm25s_bm25v_mul_u64(
            k_size,
            sizeof(*topk),
            &topk_bytes))
    {
        pfree(doc_ids);
        psql_bm25s_bm25v_free_fused_shards(shards, shard_count);
        ereport(ERROR, (errmsg("BM25v fused workspace overflows")));
    }
    frontier = palloc0(psql_bm25s_bm25v_alloc_size(
        frontier_bytes,
        "fused frontier"
    ));
    topk = palloc0(psql_bm25s_bm25v_alloc_size(
        topk_bytes,
        "fused top-k heap"
    ));
    result = palloc0(sizeof(*result));
    result->generation_id = segment->generation_id;
    result->frontier_upper = -INFINITY;
    result->topk_threshold = -INFINITY;
    result->shards_total = shard_count;
    result->node_upper_count = actual_node_count;
    result->scan_load_shards_ms = scan_load_shards_ms;

    for (uint64_t shard = 0; shard < shard_count; shard++)
    {
        psql_bm25s_bm25v_loaded_hivf *hivf = &shards[shard].hivf;
        bool label_matched = shards[shard].range.query_label_match;

        if (label_matched)
        {
            result->query_label_matched_shards++;
        }
        else
        {
            result->query_label_unmatched_shards++;
        }
        if (hivf->blob != NULL)
        {
            result->hivf_shards_loaded++;
            if (label_matched)
            {
                result->query_label_matched_hivf_shards_loaded++;
            }
            else
            {
                result->query_label_unmatched_hivf_shards_loaded++;
            }
        }
        psql_bm25s_bm25v_fused_frontier_push(
            frontier,
            &frontier_count,
            (size_t) actual_node_count,
            psql_bm25s_bm25v_loaded_hivf_root_fused_item(
                hivf,
                &shards[shard].range,
                node_bm25_upper,
                node_upper_offset,
                vector_weight,
                shard,
                serial++
            )
        );
        node_upper_offset += hivf->node_count;
    }

    if (collect_timing)
    {
        INSTR_TIME_SET_CURRENT(frontier_start);
    }
    while (frontier_count > 0)
    {
        float threshold = topk_count >= k_size ? topk[0].score : -INFINITY;
        psql_bm25s_bm25v_fused_frontier_item item = frontier[0];
        psql_bm25s_bm25v_loaded_hivf *hivf;
        const uint8_t *node;
        uint32_t child_count;
        uint32_t leaf_count;
        uint32_t node_flags;
        uint32_t leaf_offset;
        bool leaf_rows_contiguous;
        float *batch_vector_scores;
        instr_time batch_lookup_start;

        if (topk_count >= k_size && item.upper < threshold)
        {
            result->frontier_upper = item.upper;
            result->topk_threshold = threshold;
            result->bound_certified = true;
            break;
        }
        item = psql_bm25s_bm25v_fused_frontier_pop(
            frontier,
            &frontier_count
        );
        if (shards[item.shard_index].hivf.blob == NULL)
        {
            bool label_matched =
                shards[item.shard_index].range.query_label_match;
            instr_time load_start;

            if (collect_timing)
            {
                INSTR_TIME_SET_CURRENT(load_start);
            }
            psql_bm25s_bm25v_ensure_fused_shard_hivf_loaded(
                indexRelation,
                directory,
                segment,
                &shards[item.shard_index]
            );
            if (collect_timing)
            {
                result->hivf_load_ms +=
                    psql_bm25s_bm25v_elapsed_ms(load_start);
            }
            result->hivf_shards_loaded++;
            if (label_matched)
            {
                result->query_label_matched_hivf_shards_loaded++;
            }
            else
            {
                result->query_label_unmatched_hivf_shards_loaded++;
            }
        }
        hivf = &shards[item.shard_index].hivf;
        node = psql_bm25s_bm25v_hivf_node_ptr(hivf, item.node_id);
        child_count = psql_bm25s_bm25v_read_u32_le(node + 12);
        leaf_count = psql_bm25s_bm25v_read_u32_le(node + 20);
        node_flags = psql_bm25s_bm25v_read_u32_le(node + 28);
        result->nodes_popped++;
        if (shards[item.shard_index].range.query_label_match)
        {
            result->query_label_matched_nodes_popped++;
        }
        else
        {
            result->query_label_unmatched_nodes_popped++;
        }
        result->popped_bm25_upper_sum += item.bm25_upper;
        result->popped_vector_upper_sum += item.vector_upper;
        if (item.bm25_upper >= item.vector_upper)
        {
            result->bm25_upper_dominant_nodes++;
        }
        else
        {
            result->vector_upper_dominant_nodes++;
        }

        if (child_count > 0)
        {
            uint32_t child_offset = psql_bm25s_bm25v_read_u32_le(node + 8);

            if ((uint64_t) child_offset + child_count > hivf->child_count)
            {
                ereport(ERROR, (errmsg("BM25v fused child range is invalid")));
            }
            for (uint32_t child = 0; child < child_count; child++)
            {
                uint32_t child_id = psql_bm25s_bm25v_read_u32_le(
                    hivf->blob + hivf->child_ids_offset +
                    ((uint64_t) (child_offset + child) * sizeof(uint32_t))
                );

                psql_bm25s_bm25v_fused_frontier_push(
                    frontier,
                    &frontier_count,
                    (size_t) actual_node_count,
                    psql_bm25s_bm25v_loaded_hivf_node_fused_item(
                        hivf,
                        child_id,
                        node_bm25_upper,
                        item.node_upper_offset,
                        vector_weight,
                        query,
                        item.shard_index,
                        serial++
                    )
                );
            }
            continue;
        }

        if ((node_flags & PSQL_BM25S_BM25V_HIVF_NODE_FLAG_LEAF) == 0)
        {
            ereport(ERROR, (errmsg("BM25v fused hIVF node is not a leaf")));
        }
        result->leaves_opened++;
        leaf_offset = psql_bm25s_bm25v_read_u32_le(node + 16);
        leaf_rows_contiguous =
            (hivf->flags & PSQL_BM25S_BM25V_HIVF_FLAG_LEAF_CONTIGUOUS) != 0;
        batch_vector_scores = NULL;
        if (leaf_rows_contiguous &&
            score_source->vector_dense_scores == NULL &&
            (score_source->kind == PSQL_BM25S_BM25V_SCORE_SOURCE_VECTOR_L2 ||
             score_source->kind ==
                PSQL_BM25S_BM25V_SCORE_SOURCE_LEXICAL_ROW_VECTOR))
        {
            if (collect_timing)
            {
                INSTR_TIME_SET_CURRENT(batch_lookup_start);
            }
            batch_vector_scores =
                psql_bm25s_bm25v_score_source_try_batch_vector_leaf(
                    score_source,
                    leaf_offset,
                    leaf_count
                );
            if (collect_timing)
            {
                result->score_lookup_ms +=
                    psql_bm25s_bm25v_elapsed_ms(batch_lookup_start);
            }
        }
        for (uint32_t offset = 0; offset < leaf_count; offset++)
        {
            uint32_t row = psql_bm25s_bm25v_loaded_leaf_row(
                hivf,
                node,
                offset
            );
            float score;
            uint64_t doc_id;
            instr_time lookup_start;

            if ((uint64_t) row >= segment->base_records)
            {
                ereport(ERROR, (errmsg("BM25v fused row id is out of range")));
            }
            result->score_lookups++;
            if (batch_vector_scores != NULL)
            {
                if (collect_timing)
                {
                    INSTR_TIME_SET_CURRENT(lookup_start);
                }
                score = psql_bm25s_bm25v_score_source_combine_batched_vector(
                    score_source,
                    row,
                    batch_vector_scores[offset]
                );
                if (collect_timing)
                {
                    result->score_lookup_ms +=
                        psql_bm25s_bm25v_elapsed_ms(lookup_start);
                }
            }
            else
            {
                if (collect_timing)
                {
                    INSTR_TIME_SET_CURRENT(lookup_start);
                }
                score = psql_bm25s_bm25v_score_source_lookup(
                    score_source,
                    row
                );
                if (collect_timing)
                {
                    result->score_lookup_ms +=
                        psql_bm25s_bm25v_elapsed_ms(lookup_start);
                }
            }
            if (!isfinite(score))
            {
                continue;
            }
            doc_id = psql_bm25s_bm25v_read_u64_le(
                doc_ids + (uint64_t) row * sizeof(uint64_t)
            );
            result->scored_records++;
            psql_bm25s_bm25v_score_heap_offer(
                topk,
                &topk_count,
                k_size,
                (psql_bm25s_bm25v_score_heap_item) {
                    .score = score,
                    .doc_id = doc_id,
                    .row = row,
                }
            );
        }
        if (batch_vector_scores != NULL)
        {
            pfree(batch_vector_scores);
        }
    }
    result->frontier_ms = collect_timing ?
        psql_bm25s_bm25v_elapsed_ms(frontier_start) : 0.0;

    if (topk_count == 0)
    {
        pfree(doc_ids);
        pfree(frontier);
        pfree(topk);
        psql_bm25s_bm25v_free_fused_shards(shards, shard_count);
        pfree(result);
        ereport(ERROR, (errmsg("BM25v fused query produced no candidates")));
    }
    if (frontier_count == 0)
    {
        result->frontier_upper = -INFINITY;
        result->topk_threshold = topk[0].score;
    }
    result->len = topk_count;
    result->candidates = palloc(sizeof(*result->candidates) * topk_count);
    for (size_t i = 0; i < topk_count; i++)
    {
        result->candidates[i].doc_id = topk[i].doc_id;
        result->candidates[i].row = topk[i].row;
        result->candidates[i].score = topk[i].score;
        result->candidates[i].bm25_score = NAN;
        result->candidates[i].vector_score = NAN;
        result->candidates[i].has_ctid = false;
    }
    qsort(
        result->candidates,
        result->len,
        sizeof(*result->candidates),
        psql_bm25s_bm25v_fused_candidate_cmp
    );

    pfree(doc_ids);
    pfree(frontier);
    pfree(topk);
    psql_bm25s_bm25v_free_fused_shards(shards, shard_count);
    return result;
}

static void
psql_bm25s_bm25v_set_fused_explain_source_values(
    Datum *values,
    const psql_bm25s_bm25v_fused_result *result
)
{
    double denominator = result->nodes_popped > 0 ?
        (double) result->nodes_popped : 1.0;

    values[13] = Float8GetDatum(result->popped_bm25_upper_sum / denominator);
    values[14] = Float8GetDatum(
        result->popped_vector_upper_sum / denominator
    );
    values[15] = Int64GetDatum(psql_bm25s_bm25v_i64(
        result->bm25_upper_dominant_nodes,
        "bm25_upper_dominant_nodes"
    ));
    values[16] = Int64GetDatum(psql_bm25s_bm25v_i64(
        result->vector_upper_dominant_nodes,
        "vector_upper_dominant_nodes"
    ));
    values[17] = Int64GetDatum(psql_bm25s_bm25v_i64(
        result->hivf_shards_loaded,
        "hivf_shards_loaded"
    ));
    values[18] = Int64GetDatum(psql_bm25s_bm25v_i64(
        result->query_label_matched_shards,
        "query_label_matched_shards"
    ));
    values[19] = Int64GetDatum(psql_bm25s_bm25v_i64(
        result->query_label_unmatched_shards,
        "query_label_unmatched_shards"
    ));
    values[20] = Int64GetDatum(psql_bm25s_bm25v_i64(
        result->query_label_matched_nodes_popped,
        "query_label_matched_nodes_popped"
    ));
    values[21] = Int64GetDatum(psql_bm25s_bm25v_i64(
        result->query_label_unmatched_nodes_popped,
        "query_label_unmatched_nodes_popped"
    ));
    values[22] = Int64GetDatum(psql_bm25s_bm25v_i64(
        result->query_label_matched_hivf_shards_loaded,
        "query_label_matched_hivf_shards_loaded"
    ));
    values[23] = Int64GetDatum(psql_bm25s_bm25v_i64(
        result->query_label_unmatched_hivf_shards_loaded,
        "query_label_unmatched_hivf_shards_loaded"
    ));
    values[24] = Float8GetDatum(result->preload_shards_ms);
    values[25] = Float8GetDatum(result->upper_source_ms);
    values[26] = Float8GetDatum(result->score_source_setup_ms);
    values[27] = Float8GetDatum(result->scan_load_shards_ms);
    values[28] = Float8GetDatum(result->frontier_ms);
    values[29] = Float8GetDatum(result->hivf_load_ms);
    values[30] = Float8GetDatum(result->score_lookup_ms);
}

PGDLLEXPORT Datum
psql_bm25s_bm25v_segment_inspect(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    psql_bm25s_bm25v_inspect_state *state;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        text *path_text = PG_GETARG_TEXT_PP(0);

        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);
        state = palloc0(sizeof(*state));
        state->segment = psql_bm25s_bm25v_read_segment(path_text);
        pfree(state->segment.data);
        state->segment.data = NULL;
        funcctx->user_fctx = state;

        if (get_call_result_type(fcinfo, NULL, &funcctx->tuple_desc) !=
            TYPEFUNC_COMPOSITE)
        {
            ereport(ERROR, (errmsg("could not resolve result record type")));
        }
        BlessTupleDesc(funcctx->tuple_desc);
        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();
    state = funcctx->user_fctx;
    if (!state->returned)
    {
        Datum values[21];
        bool nulls[21] = {false};
        HeapTuple tuple;
        psql_bm25s_bm25v_segment_view *segment = &state->segment;
        uint64_t code_payload_bytes = (
            segment->base_records * segment->code_bytes_per_record
        );
        uint64_t full_vector_bytes = (
            segment->base_records * segment->full_vector_bytes_per_record
        );

        values[0] = CStringGetTextDatum("bm25v_segment_v1");
        values[1] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->generation_id,
            "generation_id"
        ));
        values[2] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->base_records,
            "base_records"
        ));
        values[3] = Int32GetDatum((int32) segment->dimensions);
        values[4] = Int32GetDatum((int32) segment->levels);
        values[5] = Int32GetDatum((int32) segment->code_bytes_per_record);
        values[6] = Int32GetDatum((int32) segment->full_vector_bytes_per_record);
        values[7] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->total_bytes,
            "total_bytes"
        ));
        values[8] = Int64GetDatum(psql_bm25s_bm25v_i64(
            code_payload_bytes,
            "code_payload_bytes"
        ));
        values[9] = Int64GetDatum(psql_bm25s_bm25v_i64(
            full_vector_bytes,
            "full_vector_bytes"
        ));
        values[10] = Float8GetDatum(full_vector_bytes == 0 ? 0.0 :
            (double) segment->total_bytes / (double) full_vector_bytes);
        values[11] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->mins_offset,
            "mins_offset"
        ));
        values[12] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->steps_offset,
            "steps_offset"
        ));
        values[13] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->errors_offset,
            "errors_offset"
        ));
        values[14] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->doc_ids_offset,
            "doc_ids_offset"
        ));
        values[15] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->codes_offset,
            "codes_offset"
        ));
        values[16] = Int32GetDatum((int32) segment->block_size);
        values[17] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->block_count,
            "block_count"
        ));
        values[18] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->block_metadata_offset,
            "block_metadata_offset"
        ));
        values[19] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->block_metadata_bytes,
            "block_metadata_bytes"
        ));
        values[20] = Int32GetDatum((int32) segment->flags);

        state->returned = true;
        tuple = heap_form_tuple(funcctx->tuple_desc, values, nulls);
        SRF_RETURN_NEXT(funcctx, HeapTupleGetDatum(tuple));
    }

    pfree(state);
    funcctx->user_fctx = NULL;
    SRF_RETURN_DONE(funcctx);
}

PGDLLEXPORT Datum
psql_bm25s_bm25v_index_query_fused_lexical(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    psql_bm25s_bm25v_fused_result *result;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        Oid index_oid = PG_GETARG_OID(0);
        ArrayType *query_array = PG_GETARG_ARRAYTYPE_P(1);
        ArrayType *query_terms_array = PG_GETARG_ARRAYTYPE_P(2);
        ArrayType *field_names_array = PG_GETARG_ARRAYTYPE_P(3);
        ArrayType *field_weights_array = PG_GETARG_ARRAYTYPE_P(4);
        ArrayType *row_scores_array = PG_GETARG_ARRAYTYPE_P(5);
        float4 bm25_weight = PG_GETARG_FLOAT4(6);
        float4 vector_weight = PG_GETARG_FLOAT4(7);
        float4 bm25_pivot = PG_GETARG_FLOAT4(8);
        int32 k = PG_GETARG_INT32(9);

        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);
        result = psql_bm25s_bm25v_index_query_fused_lexical_result(
            index_oid,
            query_array,
            query_terms_array,
            field_names_array,
            field_weights_array,
            row_scores_array,
            PSQL_BM25S_BM25V_FUSED_SCORE_ARRAY,
            bm25_weight,
            vector_weight,
            bm25_pivot,
            k,
            false,
            NULL
        );
        funcctx->user_fctx = result;

        if (get_call_result_type(fcinfo, NULL, &funcctx->tuple_desc) !=
            TYPEFUNC_COMPOSITE)
        {
            ereport(ERROR, (errmsg("could not resolve result record type")));
        }
        BlessTupleDesc(funcctx->tuple_desc);
        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();
    result = funcctx->user_fctx;
    if (result->pos < result->len)
    {
        Datum values[7];
        bool nulls[7] = {false};
        HeapTuple tuple;
        size_t pos = result->pos++;

        if (pos > (size_t) PG_INT32_MAX)
        {
            ereport(ERROR, (errmsg("BM25v result rank exceeds int4 range")));
        }
        values[0] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->candidates[pos].doc_id,
            "doc_id"
        ));
        values[1] = Int32GetDatum((int32) pos + 1);
        values[2] = Float4GetDatum(result->candidates[pos].score);
        values[3] = Float4GetDatum(result->frontier_upper);
        values[4] = Float4GetDatum(result->topk_threshold);
        values[5] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->generation_id,
            "generation_id"
        ));
        tuple = heap_form_tuple(funcctx->tuple_desc, values, nulls);
        SRF_RETURN_NEXT(funcctx, HeapTupleGetDatum(tuple));
    }

    if (result->candidates != NULL)
    {
        pfree(result->candidates);
    }
    pfree(result);
    funcctx->user_fctx = NULL;
    SRF_RETURN_DONE(funcctx);
}

PGDLLEXPORT Datum
psql_bm25s_bm25v_index_query_fused_lexical_explain(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    psql_bm25s_bm25v_fused_state *state;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        Oid index_oid = PG_GETARG_OID(0);
        ArrayType *query_array = PG_GETARG_ARRAYTYPE_P(1);
        ArrayType *query_terms_array = PG_GETARG_ARRAYTYPE_P(2);
        ArrayType *field_names_array = PG_GETARG_ARRAYTYPE_P(3);
        ArrayType *field_weights_array = PG_GETARG_ARRAYTYPE_P(4);
        ArrayType *row_scores_array = PG_GETARG_ARRAYTYPE_P(5);
        float4 bm25_weight = PG_GETARG_FLOAT4(6);
        float4 vector_weight = PG_GETARG_FLOAT4(7);
        float4 bm25_pivot = PG_GETARG_FLOAT4(8);
        int32 k = PG_GETARG_INT32(9);
        uint32 payload_page_count = 0;
        psql_bm25s_bm25v_fused_result *result;

        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);
        result = psql_bm25s_bm25v_index_query_fused_lexical_result(
            index_oid,
            query_array,
            query_terms_array,
            field_names_array,
            field_weights_array,
            row_scores_array,
            PSQL_BM25S_BM25V_FUSED_SCORE_ARRAY,
            bm25_weight,
            vector_weight,
            bm25_pivot,
            k,
            true,
            &payload_page_count
        );
        state = palloc0(sizeof(*state));
        state->result = *result;
        state->payload_page_count = payload_page_count;
        state->path = "fused-frontier-lexical-upper";
        pfree(result);
        funcctx->user_fctx = state;

        if (get_call_result_type(fcinfo, NULL, &funcctx->tuple_desc) !=
            TYPEFUNC_COMPOSITE)
        {
            ereport(ERROR, (errmsg("could not resolve result record type")));
        }
        BlessTupleDesc(funcctx->tuple_desc);
        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();
    state = funcctx->user_fctx;
    if (!state->returned)
    {
        Datum values[31];
        bool nulls[31] = {false};
        HeapTuple tuple;
        psql_bm25s_bm25v_fused_result *result = &state->result;

        values[0] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->generation_id,
            "generation_id"
        ));
        values[1] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->scored_records,
            "scored_records"
        ));
        values[2] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->score_lookups,
            "score_lookups"
        ));
        values[3] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->nodes_popped,
            "nodes_popped"
        ));
        values[4] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->leaves_opened,
            "leaves_opened"
        ));
        values[5] = Float4GetDatum(result->frontier_upper);
        values[6] = Float4GetDatum(result->topk_threshold);
        values[7] = CStringGetTextDatum("index-relation");
        values[8] = CStringGetTextDatum(state->path);
        values[9] = CStringGetTextDatum(
            result->bound_certified ?
            "fused-bound-certified" : "all-nodes-scored"
        );
        values[10] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->shards_total,
            "shards_total"
        ));
        values[11] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->node_upper_count,
            "node_upper_count"
        ));
        values[12] = Int32GetDatum((int32) state->payload_page_count);
        psql_bm25s_bm25v_set_fused_explain_source_values(values, result);

        state->returned = true;
        tuple = heap_form_tuple(funcctx->tuple_desc, values, nulls);
        SRF_RETURN_NEXT(funcctx, HeapTupleGetDatum(tuple));
    }

    if (state->result.candidates != NULL)
    {
        pfree(state->result.candidates);
    }
    pfree(state);
    funcctx->user_fctx = NULL;
    SRF_RETURN_DONE(funcctx);
}

PGDLLEXPORT Datum
psql_bm25s_bm25v_index_query_fused_lexical_owned(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    psql_bm25s_bm25v_fused_result *result;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        Oid index_oid = PG_GETARG_OID(0);
        ArrayType *query_array = PG_GETARG_ARRAYTYPE_P(1);
        ArrayType *query_terms_array = PG_GETARG_ARRAYTYPE_P(2);
        ArrayType *field_names_array = PG_GETARG_ARRAYTYPE_P(3);
        ArrayType *field_weights_array = PG_GETARG_ARRAYTYPE_P(4);
        float4 bm25_weight = PG_GETARG_FLOAT4(5);
        float4 vector_weight = PG_GETARG_FLOAT4(6);
        float4 bm25_pivot = PG_GETARG_FLOAT4(7);
        int32 k = PG_GETARG_INT32(8);

        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);
        result = psql_bm25s_bm25v_index_query_fused_lexical_result(
            index_oid,
            query_array,
            query_terms_array,
            field_names_array,
            field_weights_array,
            NULL,
            PSQL_BM25S_BM25V_FUSED_SCORE_TABLE,
            bm25_weight,
            vector_weight,
            bm25_pivot,
            k,
            false,
            NULL
        );
        funcctx->user_fctx = result;

        if (get_call_result_type(fcinfo, NULL, &funcctx->tuple_desc) !=
            TYPEFUNC_COMPOSITE)
        {
            ereport(ERROR, (errmsg("could not resolve result record type")));
        }
        BlessTupleDesc(funcctx->tuple_desc);
        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();
    result = funcctx->user_fctx;
    if (result->pos < result->len)
    {
        Datum values[7];
        bool nulls[7] = {false};
        HeapTuple tuple;
        size_t pos = result->pos++;

        if (pos > (size_t) PG_INT32_MAX)
        {
            ereport(ERROR, (errmsg("BM25v result rank exceeds int4 range")));
        }
        values[0] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->candidates[pos].doc_id,
            "doc_id"
        ));
        values[1] = Int32GetDatum((int32) pos + 1);
        values[2] = Float4GetDatum(result->candidates[pos].score);
        values[3] = Float4GetDatum(result->frontier_upper);
        values[4] = Float4GetDatum(result->topk_threshold);
        values[5] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->generation_id,
            "generation_id"
        ));
        tuple = heap_form_tuple(funcctx->tuple_desc, values, nulls);
        SRF_RETURN_NEXT(funcctx, HeapTupleGetDatum(tuple));
    }

    if (result->candidates != NULL)
    {
        pfree(result->candidates);
    }
    pfree(result);
    funcctx->user_fctx = NULL;
    SRF_RETURN_DONE(funcctx);
}

PGDLLEXPORT Datum
psql_bm25s_bm25v_index_query_fused_lexical_owned_explain(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    psql_bm25s_bm25v_fused_state *state;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        Oid index_oid = PG_GETARG_OID(0);
        ArrayType *query_array = PG_GETARG_ARRAYTYPE_P(1);
        ArrayType *query_terms_array = PG_GETARG_ARRAYTYPE_P(2);
        ArrayType *field_names_array = PG_GETARG_ARRAYTYPE_P(3);
        ArrayType *field_weights_array = PG_GETARG_ARRAYTYPE_P(4);
        float4 bm25_weight = PG_GETARG_FLOAT4(5);
        float4 vector_weight = PG_GETARG_FLOAT4(6);
        float4 bm25_pivot = PG_GETARG_FLOAT4(7);
        int32 k = PG_GETARG_INT32(8);
        uint32 payload_page_count = 0;
        psql_bm25s_bm25v_fused_result *result;

        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);
        result = psql_bm25s_bm25v_index_query_fused_lexical_result(
            index_oid,
            query_array,
            query_terms_array,
            field_names_array,
            field_weights_array,
            NULL,
            PSQL_BM25S_BM25V_FUSED_SCORE_TABLE,
            bm25_weight,
            vector_weight,
            bm25_pivot,
            k,
            true,
            &payload_page_count
        );
        state = palloc0(sizeof(*state));
        state->result = *result;
        state->payload_page_count = payload_page_count;
        state->path = "fused-frontier-lexical-owned-score";
        pfree(result);
        funcctx->user_fctx = state;

        if (get_call_result_type(fcinfo, NULL, &funcctx->tuple_desc) !=
            TYPEFUNC_COMPOSITE)
        {
            ereport(ERROR, (errmsg("could not resolve result record type")));
        }
        BlessTupleDesc(funcctx->tuple_desc);
        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();
    state = funcctx->user_fctx;
    if (!state->returned)
    {
        Datum values[31];
        bool nulls[31] = {false};
        HeapTuple tuple;
        psql_bm25s_bm25v_fused_result *result = &state->result;

        values[0] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->generation_id,
            "generation_id"
        ));
        values[1] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->scored_records,
            "scored_records"
        ));
        values[2] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->score_lookups,
            "score_lookups"
        ));
        values[3] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->nodes_popped,
            "nodes_popped"
        ));
        values[4] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->leaves_opened,
            "leaves_opened"
        ));
        values[5] = Float4GetDatum(result->frontier_upper);
        values[6] = Float4GetDatum(result->topk_threshold);
        values[7] = CStringGetTextDatum("index-relation");
        values[8] = CStringGetTextDatum(state->path);
        values[9] = CStringGetTextDatum(
            result->bound_certified ?
            "fused-bound-certified" : "all-nodes-scored"
        );
        values[10] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->shards_total,
            "shards_total"
        ));
        values[11] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->node_upper_count,
            "node_upper_count"
        ));
        values[12] = Int32GetDatum((int32) state->payload_page_count);
        psql_bm25s_bm25v_set_fused_explain_source_values(values, result);

        state->returned = true;
        tuple = heap_form_tuple(funcctx->tuple_desc, values, nulls);
        SRF_RETURN_NEXT(funcctx, HeapTupleGetDatum(tuple));
    }

    if (state->result.candidates != NULL)
    {
        pfree(state->result.candidates);
    }
    pfree(state);
    funcctx->user_fctx = NULL;
    SRF_RETURN_DONE(funcctx);
}

PGDLLEXPORT Datum
psql_bm25s_bm25v_index_query_fused_lexical_row_owned(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    psql_bm25s_bm25v_fused_result *result;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        Oid index_oid = PG_GETARG_OID(0);
        ArrayType *query_array = PG_GETARG_ARRAYTYPE_P(1);
        ArrayType *query_terms_array = PG_GETARG_ARRAYTYPE_P(2);
        ArrayType *field_names_array = PG_GETARG_ARRAYTYPE_P(3);
        ArrayType *field_weights_array = PG_GETARG_ARRAYTYPE_P(4);
        float4 bm25_weight = PG_GETARG_FLOAT4(5);
        float4 vector_weight = PG_GETARG_FLOAT4(6);
        float4 bm25_pivot = PG_GETARG_FLOAT4(7);
        int32 k = PG_GETARG_INT32(8);

        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);
        result = psql_bm25s_bm25v_index_query_fused_lexical_result(
            index_oid,
            query_array,
            query_terms_array,
            field_names_array,
            field_weights_array,
            NULL,
            PSQL_BM25S_BM25V_FUSED_SCORE_LEXICAL_ROW_VECTOR,
            bm25_weight,
            vector_weight,
            bm25_pivot,
            k,
            false,
            NULL
        );
        funcctx->user_fctx = result;

        if (get_call_result_type(fcinfo, NULL, &funcctx->tuple_desc) !=
            TYPEFUNC_COMPOSITE)
        {
            ereport(ERROR, (errmsg("could not resolve result record type")));
        }
        BlessTupleDesc(funcctx->tuple_desc);
        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();
    result = funcctx->user_fctx;
    if (result->pos < result->len)
    {
        Datum values[6];
        bool nulls[6] = {false};
        HeapTuple tuple;
        size_t pos = result->pos++;

        if (pos > (size_t) PG_INT32_MAX)
        {
            ereport(ERROR, (errmsg("BM25v result rank exceeds int4 range")));
        }
        values[0] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->candidates[pos].doc_id,
            "doc_id"
        ));
        values[1] = Int32GetDatum((int32) pos + 1);
        values[2] = Float4GetDatum(result->candidates[pos].score);
        values[3] = Float4GetDatum(result->frontier_upper);
        values[4] = Float4GetDatum(result->topk_threshold);
        values[5] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->generation_id,
            "generation_id"
        ));
        tuple = heap_form_tuple(funcctx->tuple_desc, values, nulls);
        SRF_RETURN_NEXT(funcctx, HeapTupleGetDatum(tuple));
    }

    if (result->candidates != NULL)
    {
        pfree(result->candidates);
    }
    pfree(result);
    funcctx->user_fctx = NULL;
    SRF_RETURN_DONE(funcctx);
}

PGDLLEXPORT Datum
psql_bm25s_bm25v_index_query_fused_lexical_row_owned_explain(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    psql_bm25s_bm25v_fused_state *state;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        Oid index_oid = PG_GETARG_OID(0);
        ArrayType *query_array = PG_GETARG_ARRAYTYPE_P(1);
        ArrayType *query_terms_array = PG_GETARG_ARRAYTYPE_P(2);
        ArrayType *field_names_array = PG_GETARG_ARRAYTYPE_P(3);
        ArrayType *field_weights_array = PG_GETARG_ARRAYTYPE_P(4);
        float4 bm25_weight = PG_GETARG_FLOAT4(5);
        float4 vector_weight = PG_GETARG_FLOAT4(6);
        float4 bm25_pivot = PG_GETARG_FLOAT4(7);
        int32 k = PG_GETARG_INT32(8);
        uint32 payload_page_count = 0;
        psql_bm25s_bm25v_fused_result *result;

        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);
        result = psql_bm25s_bm25v_index_query_fused_lexical_result(
            index_oid,
            query_array,
            query_terms_array,
            field_names_array,
            field_weights_array,
            NULL,
            PSQL_BM25S_BM25V_FUSED_SCORE_LEXICAL_ROW_VECTOR,
            bm25_weight,
            vector_weight,
            bm25_pivot,
            k,
            true,
            &payload_page_count
        );
        state = palloc0(sizeof(*state));
        state->result = *result;
        state->payload_page_count = payload_page_count;
        state->path = "fused-frontier-lexical-row-owned-score";
        pfree(result);
        funcctx->user_fctx = state;

        if (get_call_result_type(fcinfo, NULL, &funcctx->tuple_desc) !=
            TYPEFUNC_COMPOSITE)
        {
            ereport(ERROR, (errmsg("could not resolve result record type")));
        }
        BlessTupleDesc(funcctx->tuple_desc);
        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();
    state = funcctx->user_fctx;
    if (!state->returned)
    {
        Datum values[31];
        bool nulls[31] = {false};
        HeapTuple tuple;
        psql_bm25s_bm25v_fused_result *result = &state->result;

        values[0] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->generation_id,
            "generation_id"
        ));
        values[1] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->scored_records,
            "scored_records"
        ));
        values[2] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->score_lookups,
            "score_lookups"
        ));
        values[3] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->nodes_popped,
            "nodes_popped"
        ));
        values[4] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->leaves_opened,
            "leaves_opened"
        ));
        values[5] = Float4GetDatum(result->frontier_upper);
        values[6] = Float4GetDatum(result->topk_threshold);
        values[7] = CStringGetTextDatum("index-relation");
        values[8] = CStringGetTextDatum(state->path);
        values[9] = CStringGetTextDatum(
            result->bound_certified ?
            "fused-bound-certified" : "all-nodes-scored"
        );
        values[10] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->shards_total,
            "shards_total"
        ));
        values[11] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->node_upper_count,
            "node_upper_count"
        ));
        values[12] = Int32GetDatum((int32) state->payload_page_count);
        psql_bm25s_bm25v_set_fused_explain_source_values(values, result);

        state->returned = true;
        tuple = heap_form_tuple(funcctx->tuple_desc, values, nulls);
        SRF_RETURN_NEXT(funcctx, HeapTupleGetDatum(tuple));
    }

    if (state->result.candidates != NULL)
    {
        pfree(state->result.candidates);
    }
    pfree(state);
    funcctx->user_fctx = NULL;
    SRF_RETURN_DONE(funcctx);
}

PGDLLEXPORT Datum
psql_bm25s_bm25v_index_query_fused_vector_owned(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    psql_bm25s_bm25v_fused_result *result;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        Oid index_oid = PG_GETARG_OID(0);
        ArrayType *query_array = PG_GETARG_ARRAYTYPE_P(1);
        float4 vector_weight = PG_GETARG_FLOAT4(2);
        int32 k = PG_GETARG_INT32(3);

        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);
        result = psql_bm25s_bm25v_index_query_fused_vector_result(
            index_oid,
            query_array,
            vector_weight,
            k,
            false,
            NULL
        );
        funcctx->user_fctx = result;

        if (get_call_result_type(fcinfo, NULL, &funcctx->tuple_desc) !=
            TYPEFUNC_COMPOSITE)
        {
            ereport(ERROR, (errmsg("could not resolve result record type")));
        }
        BlessTupleDesc(funcctx->tuple_desc);
        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();
    result = funcctx->user_fctx;
    if (result->pos < result->len)
    {
        Datum values[6];
        bool nulls[6] = {false};
        HeapTuple tuple;
        size_t pos = result->pos++;

        if (pos > (size_t) PG_INT32_MAX)
        {
            ereport(ERROR, (errmsg("BM25v result rank exceeds int4 range")));
        }
        values[0] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->candidates[pos].doc_id,
            "doc_id"
        ));
        values[1] = Int32GetDatum((int32) pos + 1);
        values[2] = Float4GetDatum(result->candidates[pos].score);
        values[3] = Float4GetDatum(result->frontier_upper);
        values[4] = Float4GetDatum(result->topk_threshold);
        values[5] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->generation_id,
            "generation_id"
        ));
        tuple = heap_form_tuple(funcctx->tuple_desc, values, nulls);
        SRF_RETURN_NEXT(funcctx, HeapTupleGetDatum(tuple));
    }

    if (result->candidates != NULL)
    {
        pfree(result->candidates);
    }
    pfree(result);
    funcctx->user_fctx = NULL;
    SRF_RETURN_DONE(funcctx);
}

PGDLLEXPORT Datum
psql_bm25s_bm25v_index_query_fused_vector_owned_explain(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    psql_bm25s_bm25v_fused_state *state;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        Oid index_oid = PG_GETARG_OID(0);
        ArrayType *query_array = PG_GETARG_ARRAYTYPE_P(1);
        float4 vector_weight = PG_GETARG_FLOAT4(2);
        int32 k = PG_GETARG_INT32(3);
        uint32 payload_page_count = 0;
        psql_bm25s_bm25v_fused_result *result;

        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);
        result = psql_bm25s_bm25v_index_query_fused_vector_result(
            index_oid,
            query_array,
            vector_weight,
            k,
            true,
            &payload_page_count
        );
        state = palloc0(sizeof(*state));
        state->result = *result;
        state->payload_page_count = payload_page_count;
        state->path = "fused-frontier-vector-owned-score";
        pfree(result);
        funcctx->user_fctx = state;

        if (get_call_result_type(fcinfo, NULL, &funcctx->tuple_desc) !=
            TYPEFUNC_COMPOSITE)
        {
            ereport(ERROR, (errmsg("could not resolve result record type")));
        }
        BlessTupleDesc(funcctx->tuple_desc);
        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();
    state = funcctx->user_fctx;
    if (!state->returned)
    {
        Datum values[31];
        bool nulls[31] = {false};
        HeapTuple tuple;
        psql_bm25s_bm25v_fused_result *result = &state->result;

        values[0] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->generation_id,
            "generation_id"
        ));
        values[1] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->scored_records,
            "scored_records"
        ));
        values[2] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->score_lookups,
            "score_lookups"
        ));
        values[3] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->nodes_popped,
            "nodes_popped"
        ));
        values[4] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->leaves_opened,
            "leaves_opened"
        ));
        values[5] = Float4GetDatum(result->frontier_upper);
        values[6] = Float4GetDatum(result->topk_threshold);
        values[7] = CStringGetTextDatum("index-relation");
        values[8] = CStringGetTextDatum(state->path);
        values[9] = CStringGetTextDatum(
            result->bound_certified ?
            "fused-bound-certified" : "all-nodes-scored"
        );
        values[10] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->shards_total,
            "shards_total"
        ));
        values[11] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->node_upper_count,
            "node_upper_count"
        ));
        values[12] = Int32GetDatum((int32) state->payload_page_count);
        psql_bm25s_bm25v_set_fused_explain_source_values(values, result);

        state->returned = true;
        tuple = heap_form_tuple(funcctx->tuple_desc, values, nulls);
        SRF_RETURN_NEXT(funcctx, HeapTupleGetDatum(tuple));
    }

    if (state->result.candidates != NULL)
    {
        pfree(state->result.candidates);
    }
    pfree(state);
    funcctx->user_fctx = NULL;
    SRF_RETURN_DONE(funcctx);
}

PGDLLEXPORT Datum
psql_bm25s_bm25v_segment_inspect_bytes(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    psql_bm25s_bm25v_inspect_state *state;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        bytea *segment_bytes = PG_GETARG_BYTEA_PP(0);

        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);
        state = palloc0(sizeof(*state));
        state->segment = psql_bm25s_bm25v_read_segment_bytes(segment_bytes);
        pfree(state->segment.data);
        state->segment.data = NULL;
        funcctx->user_fctx = state;

        if (get_call_result_type(fcinfo, NULL, &funcctx->tuple_desc) !=
            TYPEFUNC_COMPOSITE)
        {
            ereport(ERROR, (errmsg("could not resolve result record type")));
        }
        BlessTupleDesc(funcctx->tuple_desc);
        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();
    state = funcctx->user_fctx;
    if (!state->returned)
    {
        Datum values[21];
        bool nulls[21] = {false};
        HeapTuple tuple;
        psql_bm25s_bm25v_segment_view *segment = &state->segment;
        uint64_t code_payload_bytes = (
            segment->base_records * segment->code_bytes_per_record
        );
        uint64_t full_vector_bytes = (
            segment->base_records * segment->full_vector_bytes_per_record
        );

        values[0] = CStringGetTextDatum("bm25v_segment_v1");
        values[1] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->generation_id,
            "generation_id"
        ));
        values[2] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->base_records,
            "base_records"
        ));
        values[3] = Int32GetDatum((int32) segment->dimensions);
        values[4] = Int32GetDatum((int32) segment->levels);
        values[5] = Int32GetDatum((int32) segment->code_bytes_per_record);
        values[6] = Int32GetDatum((int32) segment->full_vector_bytes_per_record);
        values[7] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->total_bytes,
            "total_bytes"
        ));
        values[8] = Int64GetDatum(psql_bm25s_bm25v_i64(
            code_payload_bytes,
            "code_payload_bytes"
        ));
        values[9] = Int64GetDatum(psql_bm25s_bm25v_i64(
            full_vector_bytes,
            "full_vector_bytes"
        ));
        values[10] = Float8GetDatum(full_vector_bytes == 0 ? 0.0 :
            (double) segment->total_bytes / (double) full_vector_bytes);
        values[11] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->mins_offset,
            "mins_offset"
        ));
        values[12] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->steps_offset,
            "steps_offset"
        ));
        values[13] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->errors_offset,
            "errors_offset"
        ));
        values[14] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->doc_ids_offset,
            "doc_ids_offset"
        ));
        values[15] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->codes_offset,
            "codes_offset"
        ));
        values[16] = Int32GetDatum((int32) segment->block_size);
        values[17] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->block_count,
            "block_count"
        ));
        values[18] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->block_metadata_offset,
            "block_metadata_offset"
        ));
        values[19] = Int64GetDatum(psql_bm25s_bm25v_i64(
            segment->block_metadata_bytes,
            "block_metadata_bytes"
        ));
        values[20] = Int32GetDatum((int32) segment->flags);

        state->returned = true;
        tuple = heap_form_tuple(funcctx->tuple_desc, values, nulls);
        SRF_RETURN_NEXT(funcctx, HeapTupleGetDatum(tuple));
    }

    pfree(state);
    funcctx->user_fctx = NULL;
    SRF_RETURN_DONE(funcctx);
}

static HeapTuple
psql_bm25s_bm25v_layout_inspect_tuple(
    TupleDesc tuple_desc,
    const psql_bm25s_bm25v_layout_inspect_state *state
)
{
    Datum values[17];
    bool nulls[17] = {false};
    const psql_bm25s_bm25v_segment_view *segment = &state->segment;
    bool has_shard_forest =
        psql_bm25s_bm25v_has_shard_forest_metadata(segment);

    values[0] = CStringGetTextDatum("bm25v_shard_forest_metadata_v1");
    values[1] = Int64GetDatum(psql_bm25s_bm25v_i64(
        segment->generation_id,
        "generation_id"
    ));
    values[2] = BoolGetDatum(has_shard_forest);
    values[3] = Int64GetDatum(psql_bm25s_bm25v_i64(
        segment->shard_forest_metadata_offset,
        "shard_forest_metadata_offset"
    ));
    values[4] = Int64GetDatum(psql_bm25s_bm25v_i64(
        segment->shard_forest_metadata_bytes,
        "shard_forest_metadata_bytes"
    ));
    values[5] = Int64GetDatum(psql_bm25s_bm25v_i64(
        segment->shard_forest_shard_count,
        "shard_forest_shard_count"
    ));
    values[6] = Int64GetDatum(psql_bm25s_bm25v_i64(
        segment->base_records,
        "base_records"
    ));
    values[7] = Int64GetDatum(psql_bm25s_bm25v_i64(
        segment->shard_forest_labels_bytes,
        "shard_forest_labels_bytes"
    ));
    values[8] = Int64GetDatum(psql_bm25s_bm25v_i64(
        segment->shard_forest_layout_metadata_offset,
        "shard_forest_layout_metadata_offset"
    ));
    values[9] = Int64GetDatum(psql_bm25s_bm25v_i64(
        segment->shard_forest_layout_metadata_bytes,
        "shard_forest_layout_metadata_bytes"
    ));
    values[10] = Int64GetDatum(psql_bm25s_bm25v_i64(
        segment->shard_forest_hivf_blobs_offset,
        "shard_forest_hivf_blobs_offset"
    ));
    values[11] = Int64GetDatum(psql_bm25s_bm25v_i64(
        segment->shard_forest_total_shard_rows,
        "shard_forest_total_shard_rows"
    ));
    values[12] = Int64GetDatum(psql_bm25s_bm25v_i64(
        segment->shard_forest_lexical_upper_metadata_offset,
        "shard_forest_lexical_upper_metadata_offset"
    ));
    values[13] = Int64GetDatum(psql_bm25s_bm25v_i64(
        segment->shard_forest_lexical_upper_metadata_bytes,
        "shard_forest_lexical_upper_metadata_bytes"
    ));
    values[14] = Int64GetDatum(psql_bm25s_bm25v_i64(
        segment->shard_forest_lexical_upper_field_term_count,
        "shard_forest_lexical_upper_field_term_count"
    ));
    values[15] = Int64GetDatum(psql_bm25s_bm25v_i64(
        segment->shard_forest_lexical_upper_posting_count,
        "shard_forest_lexical_upper_posting_count"
    ));
    if (state->layout_metadata_json != NULL)
    {
        values[16] = CStringGetTextDatum(state->layout_metadata_json);
    }
    else
    {
        nulls[16] = true;
    }
    return heap_form_tuple(tuple_desc, values, nulls);
}

PGDLLEXPORT Datum
psql_bm25s_bm25v_segment_layout_inspect(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    psql_bm25s_bm25v_layout_inspect_state *state;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        text *path_text = PG_GETARG_TEXT_PP(0);

        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);
        state = palloc0(sizeof(*state));
        state->segment = psql_bm25s_bm25v_read_segment(path_text);
        state->layout_metadata_json =
            psql_bm25s_bm25v_copy_layout_metadata_json(&state->segment);
        pfree(state->segment.data);
        state->segment.data = NULL;
        funcctx->user_fctx = state;

        if (get_call_result_type(fcinfo, NULL, &funcctx->tuple_desc) !=
            TYPEFUNC_COMPOSITE)
        {
            ereport(ERROR, (errmsg("could not resolve result record type")));
        }
        BlessTupleDesc(funcctx->tuple_desc);
        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();
    state = funcctx->user_fctx;
    if (!state->returned)
    {
        HeapTuple tuple = psql_bm25s_bm25v_layout_inspect_tuple(
            funcctx->tuple_desc,
            state
        );

        state->returned = true;
        SRF_RETURN_NEXT(funcctx, HeapTupleGetDatum(tuple));
    }

    if (state->layout_metadata_json != NULL)
    {
        pfree(state->layout_metadata_json);
    }
    pfree(state);
    funcctx->user_fctx = NULL;
    SRF_RETURN_DONE(funcctx);
}

PGDLLEXPORT Datum
psql_bm25s_bm25v_segment_layout_inspect_bytes(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    psql_bm25s_bm25v_layout_inspect_state *state;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        bytea *segment_bytes = PG_GETARG_BYTEA_PP(0);

        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);
        state = palloc0(sizeof(*state));
        state->segment = psql_bm25s_bm25v_read_segment_bytes(segment_bytes);
        state->layout_metadata_json =
            psql_bm25s_bm25v_copy_layout_metadata_json(&state->segment);
        pfree(state->segment.data);
        state->segment.data = NULL;
        funcctx->user_fctx = state;

        if (get_call_result_type(fcinfo, NULL, &funcctx->tuple_desc) !=
            TYPEFUNC_COMPOSITE)
        {
            ereport(ERROR, (errmsg("could not resolve result record type")));
        }
        BlessTupleDesc(funcctx->tuple_desc);
        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();
    state = funcctx->user_fctx;
    if (!state->returned)
    {
        HeapTuple tuple = psql_bm25s_bm25v_layout_inspect_tuple(
            funcctx->tuple_desc,
            state
        );

        state->returned = true;
        SRF_RETURN_NEXT(funcctx, HeapTupleGetDatum(tuple));
    }

    if (state->layout_metadata_json != NULL)
    {
        pfree(state->layout_metadata_json);
    }
    pfree(state);
    funcctx->user_fctx = NULL;
    SRF_RETURN_DONE(funcctx);
}

PGDLLEXPORT Datum
psql_bm25s_bm25v_segment_query_l2(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    psql_bm25s_bm25v_query_result *result;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        text *path_text = PG_GETARG_TEXT_PP(0);
        ArrayType *query_array = PG_GETARG_ARRAYTYPE_P(1);
        int32 k = PG_GETARG_INT32(2);
        psql_bm25s_bm25v_segment_view segment;
        float *query;

        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);
        segment = psql_bm25s_bm25v_read_segment(path_text);
        query = psql_bm25s_bm25v_read_query_vector(
            query_array,
            segment.dimensions
        );
        result = psql_bm25s_bm25v_scan_l2(&segment, query, k);
        pfree(query);
        pfree(segment.data);
        funcctx->user_fctx = result;

        if (get_call_result_type(fcinfo, NULL, &funcctx->tuple_desc) !=
            TYPEFUNC_COMPOSITE)
        {
            ereport(ERROR, (errmsg("could not resolve result record type")));
        }
        BlessTupleDesc(funcctx->tuple_desc);
        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();
    result = funcctx->user_fctx;
    if (result->pos < result->len)
    {
        Datum values[5];
        bool nulls[5] = {false};
        HeapTuple tuple;
        size_t pos = result->pos++;

        if (pos > (size_t) PG_INT32_MAX)
        {
            ereport(ERROR, (errmsg("BM25v result rank exceeds int4 range")));
        }
        values[0] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->candidates[pos].doc_id,
            "doc_id"
        ));
        values[1] = Int32GetDatum((int32) pos + 1);
        values[2] = Float4GetDatum(result->candidates[pos].lower_bound);
        values[3] = Float4GetDatum(result->gate);
        values[4] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->generation_id,
            "generation_id"
        ));
        tuple = heap_form_tuple(funcctx->tuple_desc, values, nulls);
        SRF_RETURN_NEXT(funcctx, HeapTupleGetDatum(tuple));
    }

    if (result->candidates != NULL)
    {
        pfree(result->candidates);
    }
    pfree(result);
    funcctx->user_fctx = NULL;
    SRF_RETURN_DONE(funcctx);
}

PGDLLEXPORT Datum
psql_bm25s_bm25v_segment_query_l2_bytes(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    psql_bm25s_bm25v_query_result *result;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        bytea *segment_bytes = PG_GETARG_BYTEA_PP(0);
        ArrayType *query_array = PG_GETARG_ARRAYTYPE_P(1);
        int32 k = PG_GETARG_INT32(2);
        psql_bm25s_bm25v_segment_view segment;
        float *query;

        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);
        segment = psql_bm25s_bm25v_read_segment_bytes(segment_bytes);
        query = psql_bm25s_bm25v_read_query_vector(
            query_array,
            segment.dimensions
        );
        result = psql_bm25s_bm25v_scan_l2(&segment, query, k);
        pfree(query);
        pfree(segment.data);
        funcctx->user_fctx = result;

        if (get_call_result_type(fcinfo, NULL, &funcctx->tuple_desc) !=
            TYPEFUNC_COMPOSITE)
        {
            ereport(ERROR, (errmsg("could not resolve result record type")));
        }
        BlessTupleDesc(funcctx->tuple_desc);
        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();
    result = funcctx->user_fctx;
    if (result->pos < result->len)
    {
        Datum values[5];
        bool nulls[5] = {false};
        HeapTuple tuple;
        size_t pos = result->pos++;

        if (pos > (size_t) PG_INT32_MAX)
        {
            ereport(ERROR, (errmsg("BM25v result rank exceeds int4 range")));
        }
        values[0] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->candidates[pos].doc_id,
            "doc_id"
        ));
        values[1] = Int32GetDatum((int32) pos + 1);
        values[2] = Float4GetDatum(result->candidates[pos].lower_bound);
        values[3] = Float4GetDatum(result->gate);
        values[4] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->generation_id,
            "generation_id"
        ));
        tuple = heap_form_tuple(funcctx->tuple_desc, values, nulls);
        SRF_RETURN_NEXT(funcctx, HeapTupleGetDatum(tuple));
    }

    if (result->candidates != NULL)
    {
        pfree(result->candidates);
    }
    pfree(result);
    funcctx->user_fctx = NULL;
    SRF_RETURN_DONE(funcctx);
}

PGDLLEXPORT Datum
psql_bm25s_bm25v_segment_query_l2_explain(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    psql_bm25s_bm25v_explain_state *state;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        text *path_text = PG_GETARG_TEXT_PP(0);
        ArrayType *query_array = PG_GETARG_ARRAYTYPE_P(1);
        int32 k = PG_GETARG_INT32(2);
        psql_bm25s_bm25v_segment_view segment;
        float *query;
        psql_bm25s_bm25v_query_result *result;

        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);
        segment = psql_bm25s_bm25v_read_segment(path_text);
        query = psql_bm25s_bm25v_read_query_vector(
            query_array,
            segment.dimensions
        );
        result = psql_bm25s_bm25v_scan_l2(&segment, query, k);
        state = palloc0(sizeof(*state));
        state->result = *result;
        pfree(query);
        pfree(segment.data);
        pfree(result);
        funcctx->user_fctx = state;

        if (get_call_result_type(fcinfo, NULL, &funcctx->tuple_desc) !=
            TYPEFUNC_COMPOSITE)
        {
            ereport(ERROR, (errmsg("could not resolve result record type")));
        }
        BlessTupleDesc(funcctx->tuple_desc);
        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();
    state = funcctx->user_fctx;
    if (!state->returned)
    {
        Datum values[17];
        bool nulls[17] = {false};
        HeapTuple tuple;
        psql_bm25s_bm25v_query_result *result = &state->result;

        values[0] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->generation_id,
            "generation_id"
        ));
        values[1] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->scanned_records,
            "scanned_records"
        ));
        values[2] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->len,
            "candidate_records"
        ));
        values[3] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->compressed_bytes_scanned,
            "compressed_bytes_scanned"
        ));
        values[4] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->full_vector_bytes_rerank,
            "full_vector_bytes_rerank"
        ));
        values[5] = Float4GetDatum(result->gate);
        values[6] = CStringGetTextDatum("scalar");
        values[7] = CStringGetTextDatum("upper-lower-bound");
        values[8] = CStringGetTextDatum("full-segment-scan");
        values[9] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->blocks_total,
            "blocks_total"
        ));
        values[10] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->blocks_scanned,
            "blocks_scanned"
        ));
        values[11] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->blocks_skipped,
            "blocks_skipped"
        ));
        values[12] = Int32GetDatum((int32) result->block_size);

        state->returned = true;
        tuple = heap_form_tuple(funcctx->tuple_desc, values, nulls);
        SRF_RETURN_NEXT(funcctx, HeapTupleGetDatum(tuple));
    }

    if (state->result.candidates != NULL)
    {
        pfree(state->result.candidates);
    }
    pfree(state);
    funcctx->user_fctx = NULL;
    SRF_RETURN_DONE(funcctx);
}

PGDLLEXPORT Datum
psql_bm25s_bm25v_segment_query_l2_explain_bytes(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    psql_bm25s_bm25v_explain_state *state;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        bytea *segment_bytes = PG_GETARG_BYTEA_PP(0);
        ArrayType *query_array = PG_GETARG_ARRAYTYPE_P(1);
        int32 k = PG_GETARG_INT32(2);
        psql_bm25s_bm25v_segment_view segment;
        float *query;
        psql_bm25s_bm25v_query_result *result;

        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);
        segment = psql_bm25s_bm25v_read_segment_bytes(segment_bytes);
        query = psql_bm25s_bm25v_read_query_vector(
            query_array,
            segment.dimensions
        );
        result = psql_bm25s_bm25v_scan_l2(&segment, query, k);
        state = palloc0(sizeof(*state));
        state->result = *result;
        pfree(query);
        pfree(segment.data);
        pfree(result);
        funcctx->user_fctx = state;

        if (get_call_result_type(fcinfo, NULL, &funcctx->tuple_desc) !=
            TYPEFUNC_COMPOSITE)
        {
            ereport(ERROR, (errmsg("could not resolve result record type")));
        }
        BlessTupleDesc(funcctx->tuple_desc);
        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();
    state = funcctx->user_fctx;
    if (!state->returned)
    {
        Datum values[17];
        bool nulls[17] = {false};
        HeapTuple tuple;
        psql_bm25s_bm25v_query_result *result = &state->result;

        values[0] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->generation_id,
            "generation_id"
        ));
        values[1] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->scanned_records,
            "scanned_records"
        ));
        values[2] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->len,
            "candidate_records"
        ));
        values[3] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->compressed_bytes_scanned,
            "compressed_bytes_scanned"
        ));
        values[4] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->full_vector_bytes_rerank,
            "full_vector_bytes_rerank"
        ));
        values[5] = Float4GetDatum(result->gate);
        values[6] = CStringGetTextDatum("scalar");
        values[7] = CStringGetTextDatum("upper-lower-bound");
        values[8] = CStringGetTextDatum("full-segment-scan");
        values[9] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->blocks_total,
            "blocks_total"
        ));
        values[10] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->blocks_scanned,
            "blocks_scanned"
        ));
        values[11] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->blocks_skipped,
            "blocks_skipped"
        ));
        values[12] = Int32GetDatum((int32) result->block_size);

        state->returned = true;
        tuple = heap_form_tuple(funcctx->tuple_desc, values, nulls);
        SRF_RETURN_NEXT(funcctx, HeapTupleGetDatum(tuple));
    }

    if (state->result.candidates != NULL)
    {
        pfree(state->result.candidates);
    }
    pfree(state);
    funcctx->user_fctx = NULL;
    SRF_RETURN_DONE(funcctx);
}

static IndexBuildResult *
psql_bm25s_bm25v_ambuild(
    Relation heapRelation,
    Relation indexRelation,
    IndexInfo *indexInfo
)
{
    IndexBuildResult *result;

    (void) heapRelation;
    (void) indexInfo;

    psql_bm25s_bm25v_init_empty_index(indexRelation);
    result = palloc0(sizeof(*result));
    result->heap_tuples = 0.0;
    result->index_tuples = 0.0;
    return result;
}

static void
psql_bm25s_bm25v_ambuildempty(Relation indexRelation)
{
    psql_bm25s_bm25v_init_empty_index(indexRelation);
}

static bool
psql_bm25s_bm25v_aminsert(
    Relation indexRelation,
    Datum *values,
    bool *isnull,
    ItemPointer heap_tid,
    Relation heapRelation,
    IndexUniqueCheck checkUnique,
    bool indexUnchanged,
    IndexInfo *indexInfo
)
{
    (void) indexRelation;
    (void) values;
    (void) isnull;
    (void) heap_tid;
    (void) heapRelation;
    (void) checkUnique;
    (void) indexUnchanged;
    (void) indexInfo;
    return false;
}

static IndexBulkDeleteResult *
psql_bm25s_bm25v_ambulkdelete(
    IndexVacuumInfo *info,
    IndexBulkDeleteResult *stats,
    IndexBulkDeleteCallback callback,
    void *callback_state
)
{
    (void) callback;
    (void) callback_state;

    if (stats == NULL)
    {
        stats = palloc0(sizeof(*stats));
    }
    stats->num_pages = RelationGetNumberOfBlocks(info->index);
    stats->estimated_count = info->estimated_count;
    return stats;
}

static IndexBulkDeleteResult *
psql_bm25s_bm25v_amvacuumcleanup(
    IndexVacuumInfo *info,
    IndexBulkDeleteResult *stats
)
{
    if (stats == NULL)
    {
        stats = palloc0(sizeof(*stats));
    }
    stats->num_pages = RelationGetNumberOfBlocks(info->index);
    stats->estimated_count = info->estimated_count;
    return stats;
}

static bool
psql_bm25s_bm25v_amcanreturn(Relation indexRelation, int attno)
{
    (void) indexRelation;
    (void) attno;
    return false;
}

static void
psql_bm25s_bm25v_amcostestimate(
    PlannerInfo *root,
    IndexPath *path,
    double loop_count,
    Cost *indexStartupCost,
    Cost *indexTotalCost,
    Selectivity *indexSelectivity,
    double *indexCorrelation,
    double *indexPages
)
{
    GenericCosts costs = {0};

    genericcostestimate(root, path, loop_count, &costs);
    *indexStartupCost = costs.indexStartupCost;
    *indexTotalCost = costs.indexTotalCost;
    *indexSelectivity = costs.indexSelectivity;
    *indexCorrelation = costs.indexCorrelation;
    *indexPages = costs.numIndexPages;
}

static bool
psql_bm25s_bm25v_amvalidate(Oid opclassoid)
{
    (void) opclassoid;
    return true;
}

static IndexScanDesc
psql_bm25s_bm25v_ambeginscan(
    Relation indexRelation,
    int nkeys,
    int norderbys
)
{
    return RelationGetIndexScan(indexRelation, nkeys, norderbys);
}

static void
psql_bm25s_bm25v_amrescan(
    IndexScanDesc scan,
    ScanKey keys,
    int nkeys,
    ScanKey orderbys,
    int norderbys
)
{
    (void) scan;
    (void) keys;
    (void) nkeys;
    (void) orderbys;
    (void) norderbys;
}

static bool
psql_bm25s_bm25v_amgettuple(IndexScanDesc scan, ScanDirection direction)
{
    (void) scan;
    (void) direction;
    return false;
}

static int64
psql_bm25s_bm25v_amgetbitmap(IndexScanDesc scan, TIDBitmap *tbm)
{
    (void) scan;
    (void) tbm;
    return 0;
}

static void
psql_bm25s_bm25v_amendscan(IndexScanDesc scan)
{
    (void) scan;
}

PGDLLEXPORT Datum
psql_bm25s_bm25v_handler(PG_FUNCTION_ARGS)
{
    IndexAmRoutine *amroutine = makeNode(IndexAmRoutine);

    amroutine->amstrategies = 0;
    amroutine->amsupport = 0;
    amroutine->amoptsprocnum = 0;
    amroutine->amcanorder = false;
    amroutine->amcanorderbyop = false;
    amroutine->amcanbackward = false;
    amroutine->amcanunique = false;
    amroutine->amcanmulticol = false;
    amroutine->amoptionalkey = true;
    amroutine->amsearcharray = false;
    amroutine->amsearchnulls = false;
    amroutine->amstorage = true;
    amroutine->amclusterable = false;
    amroutine->ampredlocks = false;
    amroutine->amcanparallel = false;
    amroutine->amcanbuildparallel = false;
    amroutine->amcaninclude = false;
    amroutine->amusemaintenanceworkmem = false;
    amroutine->amsummarizing = false;
    amroutine->amparallelvacuumoptions = 0;
    amroutine->amkeytype = InvalidOid;

    amroutine->ambuild = psql_bm25s_bm25v_ambuild;
    amroutine->ambuildempty = psql_bm25s_bm25v_ambuildempty;
    amroutine->aminsert = psql_bm25s_bm25v_aminsert;
    amroutine->aminsertcleanup = NULL;
    amroutine->ambulkdelete = psql_bm25s_bm25v_ambulkdelete;
    amroutine->amvacuumcleanup = psql_bm25s_bm25v_amvacuumcleanup;
    amroutine->amcanreturn = psql_bm25s_bm25v_amcanreturn;
    amroutine->amcostestimate = psql_bm25s_bm25v_amcostestimate;
    amroutine->amoptions = NULL;
    amroutine->amproperty = NULL;
    amroutine->ambuildphasename = NULL;
    amroutine->amvalidate = psql_bm25s_bm25v_amvalidate;
    amroutine->amadjustmembers = NULL;
    amroutine->ambeginscan = psql_bm25s_bm25v_ambeginscan;
    amroutine->amrescan = psql_bm25s_bm25v_amrescan;
    amroutine->amgettuple = psql_bm25s_bm25v_amgettuple;
    amroutine->amgetbitmap = psql_bm25s_bm25v_amgetbitmap;
    amroutine->amendscan = psql_bm25s_bm25v_amendscan;
    amroutine->ammarkpos = NULL;
    amroutine->amrestrpos = NULL;
    amroutine->amestimateparallelscan = NULL;
    amroutine->aminitparallelscan = NULL;
    amroutine->amparallelrescan = NULL;

    PG_RETURN_POINTER(amroutine);
}

PGDLLEXPORT Datum
psql_bm25s_bm25v_index_publish(PG_FUNCTION_ARGS)
{
    Oid index_oid = PG_GETARG_OID(0);
    bytea *segment_bytes = PG_GETARG_BYTEA_PP(1);
    Relation indexRelation;
    BlockNumber directory_block;
    char *message;

    indexRelation = index_open(index_oid, ShareUpdateExclusiveLock);
    directory_block = psql_bm25s_bm25v_publish_segment(
        indexRelation,
        segment_bytes
    );
    index_close(indexRelation, ShareUpdateExclusiveLock);

    message = psprintf(
        "published BM25v generation directory block %u",
        directory_block
    );
    PG_RETURN_TEXT_P(cstring_to_text(message));
}

PGDLLEXPORT Datum
psql_bm25s_bm25v_index_compact(PG_FUNCTION_ARGS)
{
    Oid index_oid = PG_GETARG_OID(0);
    Relation indexRelation;
    int64 reclaimed_pages;

    indexRelation = index_open(index_oid, AccessExclusiveLock);
    reclaimed_pages = psql_bm25s_bm25v_compact_index(indexRelation);
    index_close(indexRelation, AccessExclusiveLock);

    PG_RETURN_INT64(reclaimed_pages);
}

PGDLLEXPORT Datum
psql_bm25s_bm25v_index_inspect(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    psql_bm25s_bm25v_index_inspect_state *state;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        Oid index_oid = PG_GETARG_OID(0);
        Relation indexRelation;

        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);
        state = palloc0(sizeof(*state));
        state->visible_directory_block = InvalidBlockNumber;
        indexRelation = index_open(index_oid, AccessShareLock);
        psql_bm25s_bm25v_require_index_relation(indexRelation);
        psql_bm25s_bm25v_read_meta(indexRelation, &state->meta);
        state->has_visible_generation = psql_bm25s_bm25v_visible_directory(
            indexRelation,
            &state->meta,
            &state->directory,
            &state->visible_directory_block
        );
        state->pages = RelationGetNumberOfBlocks(indexRelation);
        index_close(indexRelation, AccessShareLock);
        funcctx->user_fctx = state;

        if (get_call_result_type(fcinfo, NULL, &funcctx->tuple_desc) !=
            TYPEFUNC_COMPOSITE)
        {
            ereport(ERROR, (errmsg("could not resolve result record type")));
        }
        BlessTupleDesc(funcctx->tuple_desc);
        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();
    state = funcctx->user_fctx;
    if (!state->returned)
    {
        Datum values[16];
        bool nulls[16] = {false};
        HeapTuple tuple;

        values[0] = ObjectIdGetDatum(PG_GETARG_OID(0));
        values[1] = BoolGetDatum(state->has_visible_generation);
        values[2] = Int64GetDatum(psql_bm25s_bm25v_i64(
            state->meta.active_generation_id,
            "active_generation_id"
        ));
        if (BlockNumberIsValid(state->meta.active_directory_block))
        {
            values[3] = Int64GetDatum((int64) state->meta.active_directory_block);
        }
        else
        {
            nulls[3] = true;
        }
        values[4] = Int64GetDatum(psql_bm25s_bm25v_i64(
            state->meta.previous_generation_id,
            "previous_generation_id"
        ));
        if (BlockNumberIsValid(state->meta.previous_directory_block))
        {
            values[5] = Int64GetDatum(
                (int64) state->meta.previous_directory_block
            );
        }
        else
        {
            nulls[5] = true;
        }
        values[6] = Int64GetDatum(psql_bm25s_bm25v_i64(
            state->meta.newest_generation_id,
            "newest_generation_id"
        ));

        if (state->has_visible_generation)
        {
            values[7] = Int64GetDatum(psql_bm25s_bm25v_i64(
                state->directory.generation_id,
                "visible_generation_id"
            ));
            values[8] = Int64GetDatum((int64) state->visible_directory_block);
            values[9] = Int64GetDatum(psql_bm25s_bm25v_i64(
                state->directory.base_records,
                "base_records"
            ));
            values[10] = Int32GetDatum((int32) state->directory.dimensions);
            values[11] = Int32GetDatum((int32) state->directory.levels);
            values[12] = Int64GetDatum(psql_bm25s_bm25v_i64(
                state->directory.segment_total_bytes,
                "segment_total_bytes"
            ));
            values[13] = Int32GetDatum(
                (int32) state->directory.payload_page_count
            );
            values[14] = Int64GetDatum((int64) state->directory.publish_xid);
        }
        else
        {
            nulls[7] = true;
            nulls[8] = true;
            nulls[9] = true;
            nulls[10] = true;
            nulls[11] = true;
            nulls[12] = true;
            nulls[13] = true;
            nulls[14] = true;
        }
        values[15] = Int64GetDatum((int64) state->pages);

        state->returned = true;
        tuple = heap_form_tuple(funcctx->tuple_desc, values, nulls);
        SRF_RETURN_NEXT(funcctx, HeapTupleGetDatum(tuple));
    }

    pfree(state);
    funcctx->user_fctx = NULL;
    SRF_RETURN_DONE(funcctx);
}

PGDLLEXPORT Datum
psql_bm25s_bm25v_index_layout_inspect(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    psql_bm25s_bm25v_index_layout_inspect_state *state;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        Oid index_oid = PG_GETARG_OID(0);
        Relation indexRelation;
        psql_bm25s_bm25v_index_meta_page meta;
        psql_bm25s_bm25v_index_directory_page directory;
        BlockNumber directory_block = InvalidBlockNumber;

        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);
        state = palloc0(sizeof(*state));
        state->index_oid = index_oid;
        indexRelation = index_open(index_oid, AccessShareLock);
        psql_bm25s_bm25v_require_index_relation(indexRelation);
        psql_bm25s_bm25v_read_meta(indexRelation, &meta);
        state->has_visible_generation = psql_bm25s_bm25v_visible_directory(
            indexRelation,
            &meta,
            &directory,
            &directory_block
        );
        if (state->has_visible_generation)
        {
            size_t size = 0;
            uint8_t *data = psql_bm25s_bm25v_read_index_segment(
                indexRelation,
                &directory,
                &size
            );

            state->segment = psql_bm25s_bm25v_parse_segment(data, size);
            state->layout_metadata_json =
                psql_bm25s_bm25v_copy_layout_metadata_json(&state->segment);
            pfree(state->segment.data);
            state->segment.data = NULL;
        }
        index_close(indexRelation, AccessShareLock);
        funcctx->user_fctx = state;

        if (get_call_result_type(fcinfo, NULL, &funcctx->tuple_desc) !=
            TYPEFUNC_COMPOSITE)
        {
            ereport(ERROR, (errmsg("could not resolve result record type")));
        }
        BlessTupleDesc(funcctx->tuple_desc);
        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();
    state = funcctx->user_fctx;
    if (!state->returned)
    {
        Datum values[19];
        bool nulls[19] = {false};
        HeapTuple tuple;
        psql_bm25s_bm25v_segment_view *segment = &state->segment;

        values[0] = ObjectIdGetDatum(state->index_oid);
        values[1] = BoolGetDatum(state->has_visible_generation);
        if (state->has_visible_generation)
        {
            values[2] = CStringGetTextDatum(
                "bm25v_shard_forest_metadata_v1"
            );
            values[3] = Int64GetDatum(psql_bm25s_bm25v_i64(
                segment->generation_id,
                "generation_id"
            ));
            values[4] = BoolGetDatum(
                psql_bm25s_bm25v_has_shard_forest_metadata(segment)
            );
            values[5] = Int64GetDatum(psql_bm25s_bm25v_i64(
                segment->shard_forest_metadata_offset,
                "shard_forest_metadata_offset"
            ));
            values[6] = Int64GetDatum(psql_bm25s_bm25v_i64(
                segment->shard_forest_metadata_bytes,
                "shard_forest_metadata_bytes"
            ));
            values[7] = Int64GetDatum(psql_bm25s_bm25v_i64(
                segment->shard_forest_shard_count,
                "shard_forest_shard_count"
            ));
            values[8] = Int64GetDatum(psql_bm25s_bm25v_i64(
                segment->base_records,
                "base_records"
            ));
            values[9] = Int64GetDatum(psql_bm25s_bm25v_i64(
                segment->shard_forest_labels_bytes,
                "shard_forest_labels_bytes"
            ));
            values[10] = Int64GetDatum(psql_bm25s_bm25v_i64(
                segment->shard_forest_layout_metadata_offset,
                "shard_forest_layout_metadata_offset"
            ));
            values[11] = Int64GetDatum(psql_bm25s_bm25v_i64(
                segment->shard_forest_layout_metadata_bytes,
                "shard_forest_layout_metadata_bytes"
            ));
            values[12] = Int64GetDatum(psql_bm25s_bm25v_i64(
                segment->shard_forest_hivf_blobs_offset,
                "shard_forest_hivf_blobs_offset"
            ));
            values[13] = Int64GetDatum(psql_bm25s_bm25v_i64(
                segment->shard_forest_total_shard_rows,
                "shard_forest_total_shard_rows"
            ));
            values[14] = Int64GetDatum(psql_bm25s_bm25v_i64(
                segment->shard_forest_lexical_upper_metadata_offset,
                "shard_forest_lexical_upper_metadata_offset"
            ));
            values[15] = Int64GetDatum(psql_bm25s_bm25v_i64(
                segment->shard_forest_lexical_upper_metadata_bytes,
                "shard_forest_lexical_upper_metadata_bytes"
            ));
            values[16] = Int64GetDatum(psql_bm25s_bm25v_i64(
                segment->shard_forest_lexical_upper_field_term_count,
                "shard_forest_lexical_upper_field_term_count"
            ));
            values[17] = Int64GetDatum(psql_bm25s_bm25v_i64(
                segment->shard_forest_lexical_upper_posting_count,
                "shard_forest_lexical_upper_posting_count"
            ));
            if (state->layout_metadata_json != NULL)
            {
                values[18] = CStringGetTextDatum(
                    state->layout_metadata_json
                );
            }
            else
            {
                nulls[18] = true;
            }
        }
        else
        {
            for (int index = 2; index < 19; index++)
            {
                nulls[index] = true;
            }
        }

        state->returned = true;
        tuple = heap_form_tuple(funcctx->tuple_desc, values, nulls);
        SRF_RETURN_NEXT(funcctx, HeapTupleGetDatum(tuple));
    }

    if (state->layout_metadata_json != NULL)
    {
        pfree(state->layout_metadata_json);
    }
    pfree(state);
    funcctx->user_fctx = NULL;
    SRF_RETURN_DONE(funcctx);
}

PGDLLEXPORT Datum
psql_bm25s_bm25v_index_query_l2(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    psql_bm25s_bm25v_query_result *result;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        Oid index_oid = PG_GETARG_OID(0);
        ArrayType *query_array = PG_GETARG_ARRAYTYPE_P(1);
        int32 k = PG_GETARG_INT32(2);
        Relation indexRelation;
        psql_bm25s_bm25v_index_directory_page directory;
        psql_bm25s_bm25v_segment_view segment;
        float *query;

        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);
        indexRelation = index_open(index_oid, AccessShareLock);
        psql_bm25s_bm25v_require_index_relation(indexRelation);
        segment = psql_bm25s_bm25v_read_index_visible_segment_header(
            indexRelation,
            &directory
        );
        query = psql_bm25s_bm25v_read_query_vector(
            query_array,
            segment.dimensions
        );
        result = psql_bm25s_bm25v_scan_l2_index_stream(
            indexRelation,
            &directory,
            &segment,
            query,
            k,
            NULL,
            0
        );
        index_close(indexRelation, AccessShareLock);
        pfree(query);
        funcctx->user_fctx = result;

        if (get_call_result_type(fcinfo, NULL, &funcctx->tuple_desc) !=
            TYPEFUNC_COMPOSITE)
        {
            ereport(ERROR, (errmsg("could not resolve result record type")));
        }
        BlessTupleDesc(funcctx->tuple_desc);
        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();
    result = funcctx->user_fctx;
    if (result->pos < result->len)
    {
        Datum values[5];
        bool nulls[5] = {false};
        HeapTuple tuple;
        size_t pos = result->pos++;

        if (pos > (size_t) PG_INT32_MAX)
        {
            ereport(ERROR, (errmsg("BM25v result rank exceeds int4 range")));
        }
        values[0] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->candidates[pos].doc_id,
            "doc_id"
        ));
        values[1] = Int32GetDatum((int32) pos + 1);
        values[2] = Float4GetDatum(result->candidates[pos].lower_bound);
        values[3] = Float4GetDatum(result->gate);
        values[4] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->generation_id,
            "generation_id"
        ));
        tuple = heap_form_tuple(funcctx->tuple_desc, values, nulls);
        SRF_RETURN_NEXT(funcctx, HeapTupleGetDatum(tuple));
    }

    if (result->candidates != NULL)
    {
        pfree(result->candidates);
    }
    pfree(result);
    funcctx->user_fctx = NULL;
    SRF_RETURN_DONE(funcctx);
}

PGDLLEXPORT Datum
psql_bm25s_bm25v_index_query_l2_labels(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    psql_bm25s_bm25v_query_result *result;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        Oid index_oid = PG_GETARG_OID(0);
        ArrayType *query_array = PG_GETARG_ARRAYTYPE_P(1);
        ArrayType *labels_array = PG_GETARG_ARRAYTYPE_P(2);
        int32 k = PG_GETARG_INT32(3);
        Relation indexRelation;
        psql_bm25s_bm25v_index_directory_page directory;
        psql_bm25s_bm25v_segment_view segment;
        float *query;
        char **query_labels;
        int query_label_count = 0;

        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);
        indexRelation = index_open(index_oid, AccessShareLock);
        psql_bm25s_bm25v_require_index_relation(indexRelation);
        segment = psql_bm25s_bm25v_read_index_visible_segment_header(
            indexRelation,
            &directory
        );
        query = psql_bm25s_bm25v_read_query_vector(
            query_array,
            segment.dimensions
        );
        query_labels = psql_bm25s_bm25v_read_query_labels(
            labels_array,
            &query_label_count
        );
        result = psql_bm25s_bm25v_scan_l2_index_stream(
            indexRelation,
            &directory,
            &segment,
            query,
            k,
            query_labels,
            query_label_count
        );
        index_close(indexRelation, AccessShareLock);
        pfree(query);
        for (int i = 0; i < query_label_count; i++)
        {
            pfree(query_labels[i]);
        }
        if (query_labels != NULL)
        {
            pfree(query_labels);
        }
        funcctx->user_fctx = result;

        if (get_call_result_type(fcinfo, NULL, &funcctx->tuple_desc) !=
            TYPEFUNC_COMPOSITE)
        {
            ereport(ERROR, (errmsg("could not resolve result record type")));
        }
        BlessTupleDesc(funcctx->tuple_desc);
        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();
    result = funcctx->user_fctx;
    if (result->pos < result->len)
    {
        Datum values[5];
        bool nulls[5] = {false};
        HeapTuple tuple;
        size_t pos = result->pos++;

        if (pos > (size_t) PG_INT32_MAX)
        {
            ereport(ERROR, (errmsg("BM25v result rank exceeds int4 range")));
        }
        values[0] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->candidates[pos].doc_id,
            "doc_id"
        ));
        values[1] = Int32GetDatum((int32) pos + 1);
        values[2] = Float4GetDatum(result->candidates[pos].lower_bound);
        values[3] = Float4GetDatum(result->gate);
        values[4] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->generation_id,
            "generation_id"
        ));
        tuple = heap_form_tuple(funcctx->tuple_desc, values, nulls);
        SRF_RETURN_NEXT(funcctx, HeapTupleGetDatum(tuple));
    }

    if (result->candidates != NULL)
    {
        pfree(result->candidates);
    }
    pfree(result);
    funcctx->user_fctx = NULL;
    SRF_RETURN_DONE(funcctx);
}

PGDLLEXPORT Datum
psql_bm25s_bm25v_index_query_l2_explain(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    psql_bm25s_bm25v_index_explain_state *state;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        Oid index_oid = PG_GETARG_OID(0);
        ArrayType *query_array = PG_GETARG_ARRAYTYPE_P(1);
        int32 k = PG_GETARG_INT32(2);
        Relation indexRelation;
        psql_bm25s_bm25v_index_directory_page directory;
        psql_bm25s_bm25v_segment_view segment;
        psql_bm25s_bm25v_query_result *result;
        float *query;

        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);
        indexRelation = index_open(index_oid, AccessShareLock);
        psql_bm25s_bm25v_require_index_relation(indexRelation);
        segment = psql_bm25s_bm25v_read_index_visible_segment_header(
            indexRelation,
            &directory
        );
        query = psql_bm25s_bm25v_read_query_vector(
            query_array,
            segment.dimensions
        );
        result = psql_bm25s_bm25v_scan_l2_index_stream(
            indexRelation,
            &directory,
            &segment,
            query,
            k,
            NULL,
            0
        );
        state = palloc0(sizeof(*state));
        state->result = *result;
        state->payload_page_count = directory.payload_page_count;
        index_close(indexRelation, AccessShareLock);
        pfree(query);
        pfree(result);
        funcctx->user_fctx = state;

        if (get_call_result_type(fcinfo, NULL, &funcctx->tuple_desc) !=
            TYPEFUNC_COMPOSITE)
        {
            ereport(ERROR, (errmsg("could not resolve result record type")));
        }
        BlessTupleDesc(funcctx->tuple_desc);
        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();
    state = funcctx->user_fctx;
    if (!state->returned)
    {
        Datum values[18];
        bool nulls[18] = {false};
        HeapTuple tuple;
        psql_bm25s_bm25v_query_result *result = &state->result;

        values[0] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->generation_id,
            "generation_id"
        ));
        values[1] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->scanned_records,
            "scanned_records"
        ));
        values[2] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->len,
            "candidate_records"
        ));
        values[3] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->compressed_bytes_scanned,
            "compressed_bytes_scanned"
        ));
        values[4] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->full_vector_bytes_rerank,
            "full_vector_bytes_rerank"
        ));
        values[5] = Float4GetDatum(result->gate);
        values[6] = CStringGetTextDatum("index-relation");
        values[7] = CStringGetTextDatum("upper-lower-bound");
        if (result->shards_total > 0)
        {
            values[8] = CStringGetTextDatum(result->blocks_total > 0 ?
                "page-range-shard-layout-block-metadata-scan" :
                "page-range-shard-layout-streaming-scan");
        }
        else
        {
            values[8] = CStringGetTextDatum(result->blocks_total > 0 ?
                "page-range-block-metadata-scan" : "page-range-streaming-scan");
        }
        values[9] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->blocks_total,
            "blocks_total"
        ));
        values[10] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->blocks_scanned,
            "blocks_scanned"
        ));
        values[11] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->blocks_skipped,
            "blocks_skipped"
        ));
        values[12] = Int32GetDatum((int32) result->block_size);
        values[13] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->shards_total,
            "shards_total"
        ));
        values[14] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->shards_scanned,
            "shards_scanned"
        ));
        values[15] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->shards_skipped,
            "shards_skipped"
        ));
        values[16] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->shard_layout_metadata_bytes,
            "shard_layout_metadata_bytes"
        ));
        values[17] = Int32GetDatum((int32) state->payload_page_count);

        state->returned = true;
        tuple = heap_form_tuple(funcctx->tuple_desc, values, nulls);
        SRF_RETURN_NEXT(funcctx, HeapTupleGetDatum(tuple));
    }

    if (state->result.candidates != NULL)
    {
        pfree(state->result.candidates);
    }
    pfree(state);
    funcctx->user_fctx = NULL;
    SRF_RETURN_DONE(funcctx);
}

PGDLLEXPORT Datum
psql_bm25s_bm25v_index_query_l2_explain_labels(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    psql_bm25s_bm25v_index_explain_state *state;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        Oid index_oid = PG_GETARG_OID(0);
        ArrayType *query_array = PG_GETARG_ARRAYTYPE_P(1);
        ArrayType *labels_array = PG_GETARG_ARRAYTYPE_P(2);
        int32 k = PG_GETARG_INT32(3);
        Relation indexRelation;
        psql_bm25s_bm25v_index_directory_page directory;
        psql_bm25s_bm25v_segment_view segment;
        psql_bm25s_bm25v_query_result *result;
        float *query;
        char **query_labels;
        int query_label_count = 0;

        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);
        indexRelation = index_open(index_oid, AccessShareLock);
        psql_bm25s_bm25v_require_index_relation(indexRelation);
        segment = psql_bm25s_bm25v_read_index_visible_segment_header(
            indexRelation,
            &directory
        );
        query = psql_bm25s_bm25v_read_query_vector(
            query_array,
            segment.dimensions
        );
        query_labels = psql_bm25s_bm25v_read_query_labels(
            labels_array,
            &query_label_count
        );
        result = psql_bm25s_bm25v_scan_l2_index_stream(
            indexRelation,
            &directory,
            &segment,
            query,
            k,
            query_labels,
            query_label_count
        );
        state = palloc0(sizeof(*state));
        state->result = *result;
        state->payload_page_count = directory.payload_page_count;
        index_close(indexRelation, AccessShareLock);
        pfree(query);
        for (int i = 0; i < query_label_count; i++)
        {
            pfree(query_labels[i]);
        }
        if (query_labels != NULL)
        {
            pfree(query_labels);
        }
        pfree(result);
        funcctx->user_fctx = state;

        if (get_call_result_type(fcinfo, NULL, &funcctx->tuple_desc) !=
            TYPEFUNC_COMPOSITE)
        {
            ereport(ERROR, (errmsg("could not resolve result record type")));
        }
        BlessTupleDesc(funcctx->tuple_desc);
        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();
    state = funcctx->user_fctx;
    if (!state->returned)
    {
        Datum values[18];
        bool nulls[18] = {false};
        HeapTuple tuple;
        psql_bm25s_bm25v_query_result *result = &state->result;

        values[0] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->generation_id,
            "generation_id"
        ));
        values[1] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->scanned_records,
            "scanned_records"
        ));
        values[2] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->len,
            "candidate_records"
        ));
        values[3] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->compressed_bytes_scanned,
            "compressed_bytes_scanned"
        ));
        values[4] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->full_vector_bytes_rerank,
            "full_vector_bytes_rerank"
        ));
        values[5] = Float4GetDatum(result->gate);
        values[6] = CStringGetTextDatum("index-relation");
        values[7] = CStringGetTextDatum("upper-lower-bound");
        if (result->shards_total > 0)
        {
            values[8] = CStringGetTextDatum(result->blocks_total > 0 ?
                "page-range-shard-layout-block-metadata-scan" :
                "page-range-shard-layout-streaming-scan");
        }
        else
        {
            values[8] = CStringGetTextDatum(result->blocks_total > 0 ?
                "page-range-block-metadata-scan" : "page-range-streaming-scan");
        }
        values[9] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->blocks_total,
            "blocks_total"
        ));
        values[10] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->blocks_scanned,
            "blocks_scanned"
        ));
        values[11] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->blocks_skipped,
            "blocks_skipped"
        ));
        values[12] = Int32GetDatum((int32) result->block_size);
        values[13] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->shards_total,
            "shards_total"
        ));
        values[14] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->shards_scanned,
            "shards_scanned"
        ));
        values[15] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->shards_skipped,
            "shards_skipped"
        ));
        values[16] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->shard_layout_metadata_bytes,
            "shard_layout_metadata_bytes"
        ));
        values[17] = Int32GetDatum((int32) state->payload_page_count);

        state->returned = true;
        tuple = heap_form_tuple(funcctx->tuple_desc, values, nulls);
        SRF_RETURN_NEXT(funcctx, HeapTupleGetDatum(tuple));
    }

    if (state->result.candidates != NULL)
    {
        pfree(state->result.candidates);
    }
    pfree(state);
    funcctx->user_fctx = NULL;
    SRF_RETURN_DONE(funcctx);
}

static psql_bm25s_bm25v_fused_result *
psql_bm25s_bm25v_index_query_fused_lexical_result(
    Oid index_oid,
    ArrayType *query_array,
    ArrayType *query_terms_array,
    ArrayType *field_names_array,
    ArrayType *field_weights_array,
    ArrayType *row_scores_array,
    psql_bm25s_bm25v_fused_score_mode score_mode,
    float bm25_weight,
    float vector_weight,
    float bm25_pivot,
    int32 k,
    bool collect_timing,
    uint32 *payload_page_count_out
)
{
    Relation indexRelation;
    psql_bm25s_bm25v_index_directory_page directory;
    psql_bm25s_bm25v_segment_view segment;
    psql_bm25s_bm25v_loaded_shard *shards;
    psql_bm25s_bm25v_fused_result *result;
    uint64_t shard_count;
    uint64_t node_count;
    float *query;
    float *node_bm25_upper;
    float *row_scores;
    psql_bm25s_bm25v_score_source score_source;
    char **query_terms;
    char **field_names;
    char **query_labels;
    float *field_weights;
    int query_term_count = 0;
    int field_count = 0;
    int query_label_count = 0;
    double preload_shards_ms;
    double upper_source_ms;
    double score_source_setup_ms;
    instr_time phase_start;

    indexRelation = index_open(index_oid, AccessShareLock);
    psql_bm25s_bm25v_require_index_relation(indexRelation);
    segment = psql_bm25s_bm25v_read_index_visible_segment_header(
        indexRelation,
        &directory
    );
    query = psql_bm25s_bm25v_read_query_vector(
        query_array,
        segment.dimensions
    );
    query_terms = psql_bm25s_bm25v_read_query_labels(
        query_terms_array,
        &query_term_count
    );
    field_names = psql_bm25s_bm25v_read_text_array(
        field_names_array,
        "field_names",
        &field_count
    );
    field_weights = psql_bm25s_bm25v_read_real_array_exact(
        field_weights_array,
        (uint64_t) field_count,
        "field_weights"
    );
    query_labels = psql_bm25s_bm25v_build_field_term_query_labels(
        query_terms,
        query_term_count,
        field_names,
        field_weights,
        field_count,
        bm25_weight,
        &query_label_count
    );
    if (collect_timing)
    {
        INSTR_TIME_SET_CURRENT(phase_start);
    }
    shards = psql_bm25s_bm25v_load_fused_shards(
        indexRelation,
        &directory,
        &segment,
        query,
        query_labels,
        query_label_count,
        true,
        &shard_count,
        &node_count
    );
    preload_shards_ms = collect_timing ?
        psql_bm25s_bm25v_elapsed_ms(phase_start) : 0.0;
    psql_bm25s_bm25v_free_fused_shards(shards, shard_count);
    if (collect_timing)
    {
        INSTR_TIME_SET_CURRENT(phase_start);
    }
    node_bm25_upper = psql_bm25s_bm25v_read_lexical_node_upper(
        indexRelation,
        &directory,
        &segment,
        query_terms,
        query_term_count,
        field_names,
        field_weights,
        field_count,
        bm25_weight,
        bm25_pivot,
        node_count
    );
    upper_source_ms = collect_timing ?
        psql_bm25s_bm25v_elapsed_ms(phase_start) : 0.0;
    if (collect_timing)
    {
        INSTR_TIME_SET_CURRENT(phase_start);
    }
    if (score_mode == PSQL_BM25S_BM25V_FUSED_SCORE_TABLE)
    {
        row_scores = NULL;
        psql_bm25s_bm25v_score_source_init_index_table(
            &score_source,
            indexRelation,
            &directory,
            &segment
        );
    }
    else if (score_mode == PSQL_BM25S_BM25V_FUSED_SCORE_ARRAY)
    {
        row_scores = psql_bm25s_bm25v_read_real_array_exact(
            row_scores_array,
            segment.base_records,
            "row_scores"
        );
        psql_bm25s_bm25v_score_source_init_array(
            &score_source,
            row_scores,
            segment.base_records
        );
    }
    else if (score_mode == PSQL_BM25S_BM25V_FUSED_SCORE_LEXICAL_ROW_VECTOR)
    {
        row_scores = NULL;
        psql_bm25s_bm25v_score_source_init_lexical_row_vector(
            &score_source,
            indexRelation,
            &directory,
            &segment,
            query,
            query_terms,
            query_term_count,
            field_names,
            field_weights,
            field_count,
            bm25_weight,
            vector_weight,
            bm25_pivot,
            true,
            false,
            collect_timing
        );
    }
    else
    {
        ereport(ERROR, (errmsg("unsupported BM25v fused score mode")));
    }
    score_source_setup_ms = collect_timing ?
        psql_bm25s_bm25v_elapsed_ms(phase_start) : 0.0;
    result = psql_bm25s_bm25v_scan_index_fused(
        indexRelation,
        &directory,
        &segment,
        query,
        query_labels,
        query_label_count,
        node_bm25_upper,
        node_count,
        &score_source,
        vector_weight,
        k,
        collect_timing
    );
    result->preload_shards_ms = preload_shards_ms;
    result->upper_source_ms = upper_source_ms;
    result->score_source_setup_ms = score_source_setup_ms;
    if (payload_page_count_out != NULL)
    {
        *payload_page_count_out = directory.payload_page_count;
    }
    index_close(indexRelation, AccessShareLock);
    pfree(query);
    psql_bm25s_bm25v_free_cstrings(query_terms, query_term_count);
    psql_bm25s_bm25v_free_cstrings(field_names, field_count);
    psql_bm25s_bm25v_free_cstrings(query_labels, query_label_count);
    pfree(field_weights);
    pfree(node_bm25_upper);
    psql_bm25s_bm25v_score_source_finish(&score_source);
    if (row_scores != NULL)
    {
        pfree(row_scores);
    }
    return result;
}

static psql_bm25s_bm25v_fused_result *
psql_bm25s_bm25v_index_query_fused_vector_result(
    Oid index_oid,
    ArrayType *query_array,
    float vector_weight,
    int32 k,
    bool collect_timing,
    uint32 *payload_page_count_out
)
{
    Relation indexRelation;
    psql_bm25s_bm25v_index_directory_page directory;
    psql_bm25s_bm25v_segment_view segment;
    psql_bm25s_bm25v_loaded_shard *shards;
    psql_bm25s_bm25v_fused_result *result;
    uint64_t shard_count;
    uint64_t node_count;
    uint64_t node_upper_bytes;
    float *query;
    float *node_bm25_upper;
    psql_bm25s_bm25v_score_source score_source;
    double preload_shards_ms;
    double upper_source_ms;
    double score_source_setup_ms;
    instr_time phase_start;

    indexRelation = index_open(index_oid, AccessShareLock);
    psql_bm25s_bm25v_require_index_relation(indexRelation);
    segment = psql_bm25s_bm25v_read_index_visible_segment_header(
        indexRelation,
        &directory
    );
    query = psql_bm25s_bm25v_read_query_vector(
        query_array,
        segment.dimensions
    );
    if (collect_timing)
    {
        INSTR_TIME_SET_CURRENT(phase_start);
    }
    shards = psql_bm25s_bm25v_load_fused_shards(
        indexRelation,
        &directory,
        &segment,
        query,
        NULL,
        0,
        true,
        &shard_count,
        &node_count
    );
    preload_shards_ms = collect_timing ?
        psql_bm25s_bm25v_elapsed_ms(phase_start) : 0.0;
    psql_bm25s_bm25v_free_fused_shards(shards, shard_count);
    if (collect_timing)
    {
        INSTR_TIME_SET_CURRENT(phase_start);
    }
    if (!psql_bm25s_bm25v_mul_u64(
            node_count,
            sizeof(*node_bm25_upper),
            &node_upper_bytes))
    {
        ereport(ERROR, (errmsg("BM25v vector node upper bytes overflow")));
    }
    node_bm25_upper = palloc0(psql_bm25s_bm25v_alloc_size(
        node_upper_bytes,
        "BM25v vector node upper"
    ));
    upper_source_ms = collect_timing ?
        psql_bm25s_bm25v_elapsed_ms(phase_start) : 0.0;
    if (collect_timing)
    {
        INSTR_TIME_SET_CURRENT(phase_start);
    }
    psql_bm25s_bm25v_score_source_init_vector_l2(
        &score_source,
        indexRelation,
        &directory,
        &segment,
        query,
        vector_weight,
        false
    );
    score_source_setup_ms = collect_timing ?
        psql_bm25s_bm25v_elapsed_ms(phase_start) : 0.0;
    result = psql_bm25s_bm25v_scan_index_fused(
        indexRelation,
        &directory,
        &segment,
        query,
        NULL,
        0,
        node_bm25_upper,
        node_count,
        &score_source,
        vector_weight,
        k,
        collect_timing
    );
    result->preload_shards_ms = preload_shards_ms;
    result->upper_source_ms = upper_source_ms;
    result->score_source_setup_ms = score_source_setup_ms;
    if (payload_page_count_out != NULL)
    {
        *payload_page_count_out = directory.payload_page_count;
    }
    psql_bm25s_bm25v_score_source_finish(&score_source);
    index_close(indexRelation, AccessShareLock);
    pfree(node_bm25_upper);
    pfree(query);
    return result;
}

static psql_bm25s_bm25v_source_union_result *
psql_bm25s_bm25v_index_query_source_union_result(
    Oid index_oid,
    ArrayType *query_array,
    ArrayType *query_terms_array,
    ArrayType *field_names_array,
    ArrayType *field_weights_array,
    float bm25_weight,
    float vector_weight,
    float bm25_pivot,
    int32 k,
    float initial_multiplier,
    float max_multiplier,
    float growth,
    psql_bm25s_bm25v_source_union_scheduler scheduler,
    uint64_t stream_prefetch_row_cap_override,
    bytea *shard_forest_overlay_bytes,
    bool collect_timing,
    uint32 *payload_page_count_out
)
{
    Relation indexRelation;
    psql_bm25s_bm25v_index_directory_page directory;
    psql_bm25s_bm25v_segment_view segment;
    psql_bm25s_bm25v_score_source score_source;
    psql_bm25s_bm25v_source_union_result *result;
    psql_bm25s_bm25v_source_union_probe *final_probe;
    psql_bm25s_bm25v_source_order_item *vector_order = NULL;
    psql_bm25s_bm25v_source_order_item *bm25_order = NULL;
    psql_bm25s_bm25v_row_float_cache vector_upper_cache = {0};
    psql_bm25s_bm25v_row_upper_prefetch_stats vector_upper_prefetch_stats =
        {0};
    psql_bm25s_bm25v_field_term_block_stream_stats block_stream_stats = {0};
    psql_bm25s_bm25v_doc_id_reader doc_ids;
    uint8_t *seen;
    psql_bm25s_bm25v_score_cache score_cache = {0};
    float *query;
    char **query_terms;
    char **field_names;
    char **query_labels;
    float *field_weights;
    int query_term_count = 0;
    int field_count = 0;
    int query_label_count = 0;
    uint64_t seen_bytes;
    uint64_t vector_source_count = 0;
    uint64_t vector_order_count = 0;
    uint64_t vector_scanned_rows = 0;
    uint64_t vector_scan_ranges = 0;
    uint64_t vector_label_matched_ranges = 0;
    uint64_t bm25_source_count = 0;
    uint64_t bm25_order_count = 0;
    uint64_t bm25_touched_rows = 0;
    uint64_t vector_materialized_source_prefix;
    uint64_t bm25_materialized_source_prefix;
    uint64_t heap_tid_records_global_offset = 0;
    uint64_t score_evaluations = 0;
    uint64_t vector_probe_score_evaluations = 0;
    uint64_t bm25_probe_score_evaluations = 0;
    uint64_t bm25_bound_skippable_probes = 0;
    uint64_t bm25_bound_skippable_score_evaluations = 0;
    uint64_t bm25_bound_tail_rows = 0;
    uint64_t bm25_bound_cheap_safe_rows = 0;
    uint64_t bm25_bound_cheap_threat_rows = 0;
    uint64_t bm25_bound_vector_safe_rows = 0;
    uint64_t bm25_bound_exact_safe_rows = 0;
    uint64_t bm25_bound_exact_threat_rows = 0;
    uint64_t bm25_bound_vector_upper_cache_hits = 0;
    uint64_t bm25_bound_vector_upper_cache_misses = 0;
    psql_bm25s_bm25v_source_union_probe_bound_stats probe_bound_stats = {0};
    psql_bm25s_bm25v_source_union_probe_bound_stats *probe_bound_stats_ptr;
    uint64_t vector_discarded_probe_score_evaluations = 0;
    uint64_t bm25_discarded_probe_score_evaluations = 0;
    uint64_t expansions = 0;
    float current_vector_multiplier;
    float current_bm25_multiplier;
    float verify_vector_multiplier;
    float next_bm25_multiplier_override = 0.0f;
    const char *stop_reason = "adaptive_source_axis_max_budget";
    double vector_source_ms = 0.0;
    double bm25_source_ms = 0.0;
    double score_source_setup_ms = 0.0;
    double adaptive_ms = 0.0;
    bool use_exact_vector_source;
    bool verified_seed_scheduler = false;
    bool source_aware_scheduler = false;
    bool source_aware_half_vector_scheduler = false;
    bool source_aware_stream_prewarm = false;
    bool exact_eval_scheduler = false;
    bool exact_eval_preverify_bm25 = false;
    bool exact_eval_direct_fallback_bm25 = false;
    bool use_tail_vector_upper_prefetch = false;
    bool skip_adaptive_loop = false;
    bool use_scalar_bound_vector_source = false;
    bool use_rq_affine_vector_source = false;
    bool vector_upper_stream_prefetched = false;
    bool has_heap_tid_map = false;
    float exact_eval_verify_bm25_multiplier = 0.0f;
    uint64_t stream_prefetch_row_cap = 0;
    instr_time phase_start;
    instr_time source_start;
    psql_bm25s_bm25v_range_overlay previous_overlay;

    if (k <= 0)
    {
        ereport(ERROR, (errmsg("k must be positive")));
    }
    if (!isfinite(initial_multiplier) || initial_multiplier <= 0.0f ||
        !isfinite(max_multiplier) || max_multiplier <= 0.0f ||
        !isfinite(growth) || growth <= 1.0f)
    {
        ereport(
            ERROR,
            (errmsg("source-union multipliers must be finite and positive"))
        );
    }
    current_vector_multiplier = Max(initial_multiplier, 1.0f);
    current_bm25_multiplier = current_vector_multiplier;
    max_multiplier = Max(max_multiplier, current_vector_multiplier);
    growth = Max(growth, 1.01f);
    probe_bound_stats_ptr = collect_timing ? &probe_bound_stats : NULL;

    indexRelation = index_open(index_oid, AccessShareLock);
    psql_bm25s_bm25v_require_index_relation(indexRelation);
    segment = psql_bm25s_bm25v_read_index_visible_segment_header(
        indexRelation,
        &directory
    );
    previous_overlay = psql_bm25s_bm25v_overlay;
    query = psql_bm25s_bm25v_read_query_vector(
        query_array,
        segment.dimensions
    );
    query_terms = psql_bm25s_bm25v_read_query_labels(
        query_terms_array,
        &query_term_count
    );
    field_names = psql_bm25s_bm25v_read_text_array(
        field_names_array,
        "field_names",
        &field_count
    );
    field_weights = psql_bm25s_bm25v_read_real_array_exact(
        field_weights_array,
        (uint64_t) field_count,
        "field_weights"
    );
    query_labels = psql_bm25s_bm25v_build_field_term_query_labels(
        query_terms,
        query_term_count,
        field_names,
        field_weights,
        field_count,
        bm25_weight,
        &query_label_count
    );
    source_aware_scheduler = (
        scheduler ==
            PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_VERIFY ||
        scheduler ==
            PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_VERIFY_PQ ||
        scheduler ==
            PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_TAIL_PREFETCH ||
        scheduler ==
            PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_EXACT_EVAL ||
        scheduler ==
            PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_HALF_VECTOR ||
        scheduler ==
            PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_TAIL_VECTOR_UPPER ||
        scheduler ==
            PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_SCALAR_BOUND ||
        scheduler ==
            PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_RQ_AFFINE
    );
    source_aware_half_vector_scheduler =
        scheduler ==
            PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_HALF_VECTOR;
    exact_eval_scheduler =
        scheduler ==
            PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_VERIFY ||
        scheduler ==
            PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_EXACT_EVAL ||
        scheduler ==
            PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_HALF_VECTOR ||
        scheduler ==
            PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_TAIL_VECTOR_UPPER ||
        scheduler ==
            PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_SCALAR_BOUND ||
        scheduler ==
            PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_RQ_AFFINE;
    use_scalar_bound_vector_source =
        scheduler ==
            PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_SCALAR_BOUND;
    use_rq_affine_vector_source =
        scheduler ==
            PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_RQ_AFFINE;
    use_tail_vector_upper_prefetch =
        scheduler ==
            PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_TAIL_VECTOR_UPPER;
    source_aware_stream_prewarm =
        scheduler ==
            PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_VERIFY ||
        scheduler ==
            PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_VERIFY_PQ ||
        scheduler ==
            PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_EXACT_EVAL ||
        scheduler ==
            PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_HALF_VECTOR ||
        scheduler ==
            PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_SCALAR_BOUND ||
        scheduler ==
            PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_SOURCE_AWARE_RQ_AFFINE;
    verify_vector_multiplier = source_aware_half_vector_scheduler ?
        PSQL_BM25S_BM25V_SOURCE_UNION_SOURCE_AWARE_HALF_VECTOR_MULTIPLIER :
        source_aware_scheduler ?
        PSQL_BM25S_BM25V_SOURCE_UNION_SOURCE_AWARE_VERIFY_VECTOR_MULTIPLIER :
        PSQL_BM25S_BM25V_SOURCE_UNION_LEXICAL_BIASED_VERIFY_VECTOR_MULTIPLIER;
    verified_seed_scheduler = !exact_eval_scheduler && (
        scheduler ==
        PSQL_BM25S_BM25V_SOURCE_UNION_SCHEDULER_LEXICAL_BIASED_VERIFY ||
        source_aware_scheduler) &&
        bm25_weight > 0.0f &&
        vector_weight > 0.0f &&
        query_term_count > 0;
    if (verified_seed_scheduler)
    {
        current_vector_multiplier = 0.0f;
        current_bm25_multiplier = Max(
            initial_multiplier,
            source_aware_scheduler ?
                PSQL_BM25S_BM25V_SOURCE_UNION_SOURCE_AWARE_BM25_MULTIPLIER :
                PSQL_BM25S_BM25V_SOURCE_UNION_LEXICAL_BIASED_BM25_MULTIPLIER
        );
        max_multiplier = Max(max_multiplier, current_bm25_multiplier);
    }
    vector_materialized_source_prefix = verified_seed_scheduler ?
        0 :
        psql_bm25s_bm25v_source_prefix_count(
            k,
            Min(current_vector_multiplier * growth, max_multiplier),
            UINT64_MAX
        );
    bm25_materialized_source_prefix = psql_bm25s_bm25v_source_prefix_count(
        k,
        verified_seed_scheduler ?
            current_bm25_multiplier :
            Min(current_bm25_multiplier * growth, max_multiplier),
        UINT64_MAX
    );
    if (source_aware_stream_prewarm)
    {
        if (stream_prefetch_row_cap_override > 0)
        {
            stream_prefetch_row_cap = stream_prefetch_row_cap_override;
        }
        else if (bm25_materialized_source_prefix >
            PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_PREFETCH_MAX_ROWS / 4)
        {
            stream_prefetch_row_cap =
                PSQL_BM25S_BM25V_FIELD_TERM_BLOCK_STREAM_PREFETCH_MAX_ROWS;
        }
        else
        {
            stream_prefetch_row_cap = Max(
                UINT64_C(256),
                bm25_materialized_source_prefix * 8
            );
        }
    }
    if (!psql_bm25s_bm25v_mul_u64(
            segment.base_records,
            sizeof(uint8_t),
            &seen_bytes))
    {
        ereport(ERROR, (errmsg("BM25v source-union workspace overflows")));
    }
    psql_bm25s_bm25v_doc_id_reader_init(
        &doc_ids,
        indexRelation,
        &directory,
        segment.doc_ids_offset,
        segment.base_records
    );
    seen = palloc0(psql_bm25s_bm25v_alloc_size(
        seen_bytes,
        "BM25v source-union seen rows"
    ));

    if (shard_forest_overlay_bytes != NULL)
    {
        size_t overlay_size = VARSIZE_ANY_EXHDR(shard_forest_overlay_bytes);
        const uint8_t *overlay_data =
            (const uint8_t *) VARDATA_ANY(shard_forest_overlay_bytes);
        uint64_t metadata_bytes = (uint64_t) overlay_size;
        bool patch_overlay = false;
        bool section_overlay = false;
        uint64_t overlay_record_count = 0;
        uint64_t overlay_records_offset = 0;
        uint64_t overlay_payload_offset = 0;
        uint64_t overlay_virtual_bytes = 0;

        if (overlay_size == 0 || overlay_size > UINT64_MAX)
        {
            ereport(ERROR, (errmsg("BM25v shard overlay is empty")));
        }
        if (!psql_bm25s_bm25v_has_shard_forest_metadata(&segment))
        {
            ereport(
                ERROR,
                (errmsg("BM25v shard overlay requires base shard metadata"))
            );
        }
        if (overlay_size >= PSQL_BM25S_BM25V_OVERLAY_PATCH_HEADER_BYTES &&
            memcmp(
                overlay_data,
                PSQL_BM25S_BM25V_OVERLAY_PATCH_MAGIC,
                8) == 0)
        {
            uint32_t version = psql_bm25s_bm25v_read_u32_le(
                overlay_data + 8
            );
            uint32_t header_bytes = psql_bm25s_bm25v_read_u32_le(
                overlay_data + 12
            );
            uint32_t record_bytes = psql_bm25s_bm25v_read_u32_le(
                overlay_data + 16
            );
            uint32_t patch_count = psql_bm25s_bm25v_read_u32_le(
                overlay_data + 20
            );
            uint64_t records_offset = psql_bm25s_bm25v_read_u64_le(
                overlay_data + 32
            );
            uint64_t data_offset = psql_bm25s_bm25v_read_u64_le(
                overlay_data + 40
            );
            uint64_t total_bytes = psql_bm25s_bm25v_read_u64_le(
                overlay_data + 48
            );
            uint64_t records_bytes;

            metadata_bytes = psql_bm25s_bm25v_read_u64_le(overlay_data + 24);
            if (version != PSQL_BM25S_BM25V_OVERLAY_PATCH_VERSION ||
                header_bytes != PSQL_BM25S_BM25V_OVERLAY_PATCH_HEADER_BYTES ||
                record_bytes != PSQL_BM25S_BM25V_OVERLAY_PATCH_RECORD_BYTES ||
                records_offset != header_bytes ||
                data_offset < records_offset ||
                total_bytes != (uint64_t) overlay_size ||
                !psql_bm25s_bm25v_mul_u64(
                    patch_count,
                    record_bytes,
                    &records_bytes) ||
                !psql_bm25s_bm25v_range_valid(
                    (uint64_t) overlay_size,
                    records_offset,
                    records_bytes) ||
                data_offset != records_offset + records_bytes ||
                data_offset > (uint64_t) overlay_size)
            {
                ereport(ERROR, (errmsg("invalid BM25v shard overlay patch")));
            }
            for (uint32_t index = 0; index < patch_count; index++)
            {
                uint64_t record_offset = records_offset +
                    (uint64_t) index * record_bytes;
                uint64_t patch_offset =
                    psql_bm25s_bm25v_read_u64_le(
                        overlay_data + record_offset
                    );
                uint64_t patch_bytes =
                    psql_bm25s_bm25v_read_u64_le(
                        overlay_data + record_offset + 8
                    );
                uint64_t patch_data_offset =
                    psql_bm25s_bm25v_read_u64_le(
                        overlay_data + record_offset + 16
                    );

                if (!psql_bm25s_bm25v_range_valid(
                        metadata_bytes,
                        patch_offset,
                        patch_bytes) ||
                    !psql_bm25s_bm25v_range_valid(
                        (uint64_t) overlay_size,
                        patch_data_offset,
                        patch_bytes) ||
                    patch_data_offset < data_offset)
                {
                    ereport(
                        ERROR,
                        (errmsg("invalid BM25v shard overlay patch record"))
                    );
                }
            }
            patch_overlay = true;
            overlay_record_count = patch_count;
            overlay_records_offset = records_offset;
            overlay_payload_offset = data_offset;
        }
        else if (
            overlay_size >= PSQL_BM25S_BM25V_OVERLAY_SECTION_HEADER_BYTES &&
            memcmp(
                overlay_data,
                PSQL_BM25S_BM25V_OVERLAY_SECTION_MAGIC,
                8) == 0)
        {
            uint32_t version = psql_bm25s_bm25v_read_u32_le(
                overlay_data + 8
            );
            uint32_t header_bytes = psql_bm25s_bm25v_read_u32_le(
                overlay_data + 12
            );
            uint32_t record_bytes = psql_bm25s_bm25v_read_u32_le(
                overlay_data + 16
            );
            uint32_t section_count = psql_bm25s_bm25v_read_u32_le(
                overlay_data + 20
            );
            uint64_t records_offset = psql_bm25s_bm25v_read_u64_le(
                overlay_data + 24
            );
            uint64_t data_offset = psql_bm25s_bm25v_read_u64_le(
                overlay_data + 32
            );
            uint64_t total_bytes = psql_bm25s_bm25v_read_u64_le(
                overlay_data + 40
            );
            uint64_t records_bytes;

            if (version != PSQL_BM25S_BM25V_OVERLAY_SECTION_VERSION ||
                header_bytes !=
                    PSQL_BM25S_BM25V_OVERLAY_SECTION_HEADER_BYTES ||
                record_bytes !=
                    PSQL_BM25S_BM25V_OVERLAY_SECTION_RECORD_BYTES ||
                records_offset != header_bytes ||
                data_offset < records_offset ||
                total_bytes != (uint64_t) overlay_size ||
                !psql_bm25s_bm25v_mul_u64(
                    section_count,
                    record_bytes,
                    &records_bytes) ||
                !psql_bm25s_bm25v_range_valid(
                    (uint64_t) overlay_size,
                    records_offset,
                    records_bytes) ||
                data_offset != records_offset + records_bytes ||
                data_offset > (uint64_t) overlay_size)
            {
                ereport(ERROR, (errmsg("invalid BM25v shard section overlay")));
            }
            for (uint32_t index = 0; index < section_count; index++)
            {
                uint64_t record_offset = records_offset +
                    (uint64_t) index * record_bytes;
                uint64_t section_offset =
                    psql_bm25s_bm25v_read_u64_le(
                        overlay_data + record_offset + 8
                    );
                uint64_t section_bytes =
                    psql_bm25s_bm25v_read_u64_le(
                        overlay_data + record_offset + 16
                    );
                uint64_t section_data_offset =
                    psql_bm25s_bm25v_read_u64_le(
                        overlay_data + record_offset + 24
                    );
                uint64_t section_end;

                if (!psql_bm25s_bm25v_range_valid(
                        (uint64_t) overlay_size,
                        section_data_offset,
                        section_bytes) ||
                    section_data_offset < data_offset ||
                    !psql_bm25s_bm25v_add_u64(
                        section_offset,
                        section_bytes,
                        &section_end))
                {
                    ereport(
                        ERROR,
                        (errmsg("invalid BM25v shard section overlay record"))
                    );
                }
                overlay_virtual_bytes = Max(overlay_virtual_bytes, section_end);
            }
            section_overlay = true;
            overlay_record_count = section_count;
            overlay_records_offset = records_offset;
            overlay_payload_offset = data_offset;
            metadata_bytes = segment.shard_forest_metadata_bytes;
        }
        if (!section_overlay)
        {
            segment.shard_forest_metadata_bytes = metadata_bytes;
            segment.segment_metadata_bytes = metadata_bytes;
            if (!psql_bm25s_bm25v_add_u64(
                    segment.shard_forest_metadata_offset,
                    segment.shard_forest_metadata_bytes,
                    &segment.total_bytes))
            {
                ereport(ERROR, (errmsg("BM25v shard overlay size overflows")));
            }
        }
        psql_bm25s_bm25v_overlay.active = true;
        psql_bm25s_bm25v_overlay.patch = patch_overlay;
        psql_bm25s_bm25v_overlay.section = section_overlay;
        if (section_overlay)
        {
            psql_bm25s_bm25v_overlay.offset =
                segment.shard_forest_metadata_offset +
                segment.shard_forest_metadata_bytes;
            psql_bm25s_bm25v_overlay.bytes = overlay_virtual_bytes;
        }
        else
        {
            psql_bm25s_bm25v_overlay.offset =
                segment.shard_forest_metadata_offset;
            psql_bm25s_bm25v_overlay.bytes =
                segment.shard_forest_metadata_bytes;
        }
        psql_bm25s_bm25v_overlay.data = overlay_data;
        psql_bm25s_bm25v_overlay.data_bytes = (uint64_t) overlay_size;
        psql_bm25s_bm25v_overlay.record_count = overlay_record_count;
        psql_bm25s_bm25v_overlay.records_offset = overlay_records_offset;
        psql_bm25s_bm25v_overlay.payload_offset = overlay_payload_offset;
    }

    if (collect_timing)
    {
        INSTR_TIME_SET_CURRENT(phase_start);
    }
    psql_bm25s_bm25v_score_source_init_lexical_row_vector(
        &score_source,
        indexRelation,
        &directory,
        &segment,
        query,
        query_terms,
        query_term_count,
        field_names,
        field_weights,
        field_count,
        bm25_weight,
        vector_weight,
        bm25_pivot,
        false,
        true,
        collect_timing
    );
    if (use_tail_vector_upper_prefetch)
    {
        (void)
            psql_bm25s_bm25v_score_source_try_init_tail_vector_upper_compact_proof(
                &score_source,
                indexRelation,
                &directory,
                &segment
            );
        (void)
            psql_bm25s_bm25v_score_source_try_init_tail_vector_upper_active_gather(
                &score_source,
                indexRelation,
                &directory,
                &segment
            );
        (void)
            psql_bm25s_bm25v_score_source_try_init_tail_vector_upper_gather(
                &score_source,
                indexRelation,
                &directory,
                &segment
            );
        (void) psql_bm25s_bm25v_score_source_try_init_tail_vector_upper(
            &score_source,
            indexRelation,
            &directory,
            &segment
        );
    }
    score_source_setup_ms = collect_timing ?
        psql_bm25s_bm25v_elapsed_ms(phase_start) : 0.0;
    if (source_aware_stream_prewarm)
    {
        vector_upper_stream_prefetched =
            psql_bm25s_bm25v_decode_field_term_block_stream_query_stats(
                indexRelation,
                &directory,
                &segment,
                query_labels,
                query_label_count,
                &block_stream_stats,
                &score_source,
                &vector_upper_cache,
                &bm25_bound_vector_upper_cache_hits,
                &bm25_bound_vector_upper_cache_misses,
                &vector_upper_prefetch_stats,
                stream_prefetch_row_cap,
                true,
                stream_prefetch_row_cap_override > 0,
                collect_timing
            );
    }
    if (exact_eval_scheduler &&
        block_stream_stats.prefetch_over_cap > 0 &&
        block_stream_stats.prefetch_row_count == 0 &&
        block_stream_stats.matched_label_count >= 16 &&
        block_stream_stats.decoded_block_ref_count >= 3000 &&
        current_bm25_multiplier <
            PSQL_BM25S_BM25V_SOURCE_UNION_EXACT_EVAL_BM25_MULTIPLIER)
    {
        exact_eval_verify_bm25_multiplier = Min(
            PSQL_BM25S_BM25V_SOURCE_UNION_EXACT_EVAL_BM25_MULTIPLIER,
            max_multiplier
        );
        exact_eval_preverify_bm25 =
            exact_eval_verify_bm25_multiplier > current_bm25_multiplier;
        exact_eval_direct_fallback_bm25 =
            exact_eval_preverify_bm25 &&
            block_stream_stats.matched_label_count <=
                PSQL_BM25S_BM25V_SOURCE_UNION_EXACT_EVAL_DIRECT_FALLBACK_MAX_LABELS;
    }
    if (exact_eval_preverify_bm25 && bm25_weight > 0.0f)
    {
        uint64_t exact_eval_bm25_prefix =
            psql_bm25s_bm25v_source_prefix_count(
                k,
                exact_eval_verify_bm25_multiplier,
                UINT64_MAX
            );

        if (exact_eval_bm25_prefix > bm25_materialized_source_prefix)
        {
            bm25_materialized_source_prefix = exact_eval_bm25_prefix;
        }
    }
    use_exact_vector_source = exact_eval_scheduler && vector_weight > 0.0f;
    if (vector_weight > 0.0f && vector_materialized_source_prefix > 0)
    {
        if (collect_timing)
        {
            INSTR_TIME_SET_CURRENT(phase_start);
        }
        if (use_exact_vector_source)
        {
            if (use_rq_affine_vector_source)
            {
                vector_order =
                    psql_bm25s_bm25v_build_rq_affine_vector_source_order(
                        &score_source,
                        &doc_ids,
                        vector_materialized_source_prefix,
                        &vector_source_count,
                        &vector_order_count,
                        &vector_scanned_rows
                    );
            }
            else if (use_scalar_bound_vector_source)
            {
                vector_order =
                    psql_bm25s_bm25v_build_scalar_bound_vector_source_order(
                        &score_source,
                        &doc_ids,
                        vector_materialized_source_prefix,
                        &vector_source_count,
                        &vector_order_count,
                        &vector_scanned_rows
                    );
            }
            else
            {
                vector_order =
                    psql_bm25s_bm25v_build_exact_vector_source_order(
                        &score_source,
                        &doc_ids,
                        vector_materialized_source_prefix,
                        &vector_source_count,
                        &vector_order_count
                    );
                vector_scanned_rows = segment.base_records;
            }
            vector_scan_ranges = 0;
            vector_label_matched_ranges = 0;
        }
        else
        {
            vector_order = psql_bm25s_bm25v_build_vector_pq_order(
                indexRelation,
                &directory,
                &segment,
                query,
                query_labels,
                query_label_count,
                &doc_ids,
                vector_materialized_source_prefix,
                &vector_source_count,
                &vector_order_count,
                &vector_scanned_rows,
                &vector_scan_ranges,
                &vector_label_matched_ranges
            );
        }
        vector_source_ms = collect_timing ?
            psql_bm25s_bm25v_elapsed_ms(phase_start) : 0.0;
    }
    if (bm25_weight > 0.0f)
    {
        if (collect_timing)
        {
            INSTR_TIME_SET_CURRENT(phase_start);
        }
        bm25_order = psql_bm25s_bm25v_build_bm25_source_order(
            &score_source,
            &doc_ids,
            bm25_materialized_source_prefix,
            &bm25_source_count,
            &bm25_order_count
        );
        bm25_touched_rows = score_source.lexical_row_touched_rows != NULL ?
            score_source.lexical_row_touched_row_count : bm25_source_count;
        bm25_source_ms = collect_timing ?
            psql_bm25s_bm25v_elapsed_ms(phase_start) : 0.0;
    }
    if (collect_timing)
    {
        INSTR_TIME_SET_CURRENT(phase_start);
    }
    final_probe = psql_bm25s_bm25v_source_union_probe_run(
        vector_order,
        vector_order_count,
        bm25_order,
        bm25_order_count,
        &score_source,
        seen,
        &score_cache,
        &score_evaluations,
        &vector_upper_cache,
        probe_bound_stats_ptr,
        collect_timing,
        current_vector_multiplier,
        current_bm25_multiplier,
        k
    );
    expansions = 1;
    if (verified_seed_scheduler)
    {
        uint64_t required_prefix = psql_bm25s_bm25v_source_prefix_count(
            k,
            verify_vector_multiplier,
            UINT64_MAX
        );
        uint64_t vector_probe_prefix;
        uint64_t vector_probe_score_delta;
        uint64_t before_probe_score_evaluations;
        psql_bm25s_bm25v_source_union_probe *vector_probe = NULL;
        bool seed_signature_verified;

        if (vector_order_count < vector_source_count ||
            required_prefix > vector_order_count)
        {
            if (vector_order != NULL)
            {
                pfree(vector_order);
                vector_order = NULL;
            }
            if (collect_timing)
            {
                INSTR_TIME_SET_CURRENT(source_start);
            }
            if (use_exact_vector_source)
            {
                if (use_rq_affine_vector_source)
                {
                    vector_order =
                        psql_bm25s_bm25v_build_rq_affine_vector_source_order(
                            &score_source,
                            &doc_ids,
                            required_prefix,
                            &vector_source_count,
                            &vector_order_count,
                            &vector_scanned_rows
                        );
                }
                else if (use_scalar_bound_vector_source)
                {
                    vector_order =
                        psql_bm25s_bm25v_build_scalar_bound_vector_source_order(
                            &score_source,
                            &doc_ids,
                            required_prefix,
                            &vector_source_count,
                            &vector_order_count,
                            &vector_scanned_rows
                        );
                }
                else
                {
                    vector_order =
                        psql_bm25s_bm25v_build_exact_vector_source_order(
                            &score_source,
                            &doc_ids,
                            required_prefix,
                            &vector_source_count,
                            &vector_order_count
                        );
                    vector_scanned_rows = segment.base_records;
                }
                vector_scan_ranges = 0;
                vector_label_matched_ranges = 0;
            }
            else
            {
                vector_order = psql_bm25s_bm25v_build_vector_pq_order(
                    indexRelation,
                    &directory,
                    &segment,
                    query,
                    query_labels,
                    query_label_count,
                    &doc_ids,
                    required_prefix,
                    &vector_source_count,
                    &vector_order_count,
                    &vector_scanned_rows,
                    &vector_scan_ranges,
                    &vector_label_matched_ranges
                );
            }
            vector_source_ms += collect_timing ?
                psql_bm25s_bm25v_elapsed_ms(source_start) : 0.0;
        }
        vector_probe_prefix =
            psql_bm25s_bm25v_source_prefix_count(
                k,
                verify_vector_multiplier,
                vector_order_count
            );
        before_probe_score_evaluations = score_evaluations;
        seed_signature_verified =
            psql_bm25s_bm25v_source_union_vector_bound_skippable(
                &score_source,
                vector_order,
                vector_order_count,
                final_probe->vector_candidate_count,
                vector_probe_prefix,
                bm25_order,
                bm25_order_count,
                final_probe->bm25_candidate_count,
                final_probe,
                seen,
                &score_cache,
                &score_evaluations,
                &vector_upper_cache
            );
        vector_probe_score_delta =
            score_evaluations - before_probe_score_evaluations;
        vector_probe_score_evaluations += vector_probe_score_delta;
        if (!seed_signature_verified)
        {
            before_probe_score_evaluations = score_evaluations;
            vector_probe = psql_bm25s_bm25v_source_union_probe_extend_counts(
                final_probe,
                vector_order,
                vector_probe_prefix,
                bm25_order,
                final_probe->bm25_candidate_count,
                &score_source,
                seen,
                &score_cache,
                &score_evaluations,
                &vector_upper_cache,
                probe_bound_stats_ptr,
                collect_timing,
                k
            );
            vector_probe_score_delta =
                score_evaluations - before_probe_score_evaluations;
            vector_probe_score_evaluations += vector_probe_score_delta;
            expansions++;
            seed_signature_verified =
                psql_bm25s_bm25v_source_signature_equal(
                    final_probe,
                    vector_probe
                );
        }
        {
            float verify_bm25_multiplier = exact_eval_preverify_bm25 ?
                exact_eval_verify_bm25_multiplier :
                Min(current_bm25_multiplier * growth, max_multiplier);
            uint64_t verify_bm25_prefix = final_probe->bm25_candidate_count;
            bool bm25_tail_skippable = seed_signature_verified;

            if (seed_signature_verified &&
                verify_bm25_multiplier > current_bm25_multiplier &&
                bm25_weight > 0.0f)
            {
                uint64_t required_bm25_prefix =
                    psql_bm25s_bm25v_source_prefix_count(
                        k,
                        verify_bm25_multiplier,
                        UINT64_MAX
                    );
                uint64_t before_bound_score_evaluations;

                psql_bm25s_bm25v_ensure_bm25_source_order_prefix(
                    &score_source,
                    &doc_ids,
                    required_bm25_prefix,
                    &bm25_order,
                    &bm25_source_count,
                    &bm25_order_count,
                    &bm25_touched_rows,
                    &bm25_source_ms,
                    collect_timing
                );
                verify_bm25_prefix =
                    psql_bm25s_bm25v_source_prefix_count(
                        k,
                        verify_bm25_multiplier,
                        bm25_order_count
                    );
                before_bound_score_evaluations = score_evaluations;
                bm25_tail_skippable =
                    verify_bm25_prefix <= final_probe->bm25_candidate_count ||
                    psql_bm25s_bm25v_source_union_bm25_bound_skippable(
                        &score_source,
                        bm25_order,
                        final_probe->bm25_candidate_count,
                        verify_bm25_prefix,
                        final_probe->threshold,
                        &score_cache,
                        &score_evaluations,
                        &bm25_bound_tail_rows,
                        &bm25_bound_cheap_safe_rows,
                        &bm25_bound_cheap_threat_rows,
                        &bm25_bound_vector_safe_rows,
                        &vector_upper_cache,
                        &bm25_bound_vector_upper_cache_hits,
                        &bm25_bound_vector_upper_cache_misses,
                        &vector_upper_prefetch_stats,
                        collect_timing,
                        vector_upper_stream_prefetched,
                        use_tail_vector_upper_prefetch,
                        &bm25_bound_exact_safe_rows,
                        &bm25_bound_exact_threat_rows
                    );
                if (bm25_tail_skippable)
                {
                    bm25_bound_skippable_score_evaluations +=
                        score_evaluations - before_bound_score_evaluations;
                }
            }
            if (!bm25_tail_skippable &&
                source_aware_scheduler &&
                vector_probe == NULL)
            {
                before_probe_score_evaluations = score_evaluations;
                vector_probe =
                    psql_bm25s_bm25v_source_union_probe_extend_counts(
                        final_probe,
                        vector_order,
                        vector_probe_prefix,
                        bm25_order,
                        final_probe->bm25_candidate_count,
                        &score_source,
                        seen,
                        &score_cache,
                        &score_evaluations,
                        &vector_upper_cache,
                        probe_bound_stats_ptr,
                        collect_timing,
                        k
                    );
                vector_probe_score_delta +=
                    score_evaluations - before_probe_score_evaluations;
                vector_probe_score_evaluations +=
                    score_evaluations - before_probe_score_evaluations;
                expansions++;
                seed_signature_verified =
                    psql_bm25s_bm25v_source_signature_equal(
                        final_probe,
                        vector_probe
                    );
            }
            if (!bm25_tail_skippable &&
                !skip_adaptive_loop &&
                !seed_signature_verified &&
                source_aware_scheduler &&
                vector_probe != NULL &&
                vector_order_count > 0)
            {
                uint64_t half_vector_prefix =
                    psql_bm25s_bm25v_source_fractional_prefix_count(
                        k,
                        PSQL_BM25S_BM25V_SOURCE_UNION_SOURCE_AWARE_HALF_VECTOR_MULTIPLIER,
                        vector_order_count
                    );

                if (half_vector_prefix > 0 &&
                    half_vector_prefix < vector_probe->vector_candidate_count)
                {
                    uint64_t before_half_vector_score_evaluations =
                        score_evaluations;
                    uint64_t half_vector_score_delta;
                    psql_bm25s_bm25v_source_union_probe *half_vector_probe;
                    bool half_vector_accepted = false;

                    half_vector_probe =
                        psql_bm25s_bm25v_source_union_probe_extend_counts(
                            final_probe,
                            vector_order,
                            half_vector_prefix,
                            bm25_order,
                            final_probe->bm25_candidate_count,
                            &score_source,
                            seen,
                            &score_cache,
                            &score_evaluations,
                            &vector_upper_cache,
                            probe_bound_stats_ptr,
                            collect_timing,
                            k
                        );
                    half_vector_score_delta =
                        score_evaluations -
                        before_half_vector_score_evaluations;
                    vector_probe_score_evaluations += half_vector_score_delta;
                    expansions++;

                    bm25_tail_skippable =
                        psql_bm25s_bm25v_source_signature_equal(
                            half_vector_probe,
                            vector_probe
                        );
                    verify_bm25_multiplier = Min(
                        current_bm25_multiplier * growth,
                        max_multiplier
                    );
                    verify_bm25_prefix =
                        half_vector_probe->bm25_candidate_count;
                    if (bm25_tail_skippable &&
                        verify_bm25_multiplier > current_bm25_multiplier)
                    {
                        uint64_t required_bm25_prefix =
                            psql_bm25s_bm25v_source_prefix_count(
                                k,
                                verify_bm25_multiplier,
                                UINT64_MAX
                            );
                        uint64_t before_bound_score_evaluations;

                        psql_bm25s_bm25v_ensure_bm25_source_order_prefix(
                            &score_source,
                            &doc_ids,
                            required_bm25_prefix,
                            &bm25_order,
                            &bm25_source_count,
                            &bm25_order_count,
                            &bm25_touched_rows,
                            &bm25_source_ms,
                            collect_timing
                        );
                        verify_bm25_prefix =
                            psql_bm25s_bm25v_source_prefix_count(
                                k,
                                verify_bm25_multiplier,
                                bm25_order_count
                            );
                        before_bound_score_evaluations = score_evaluations;
                        bm25_tail_skippable =
                            verify_bm25_prefix <=
                                half_vector_probe->bm25_candidate_count ||
                            psql_bm25s_bm25v_source_union_bm25_bound_skippable(
                                &score_source,
                                bm25_order,
                                half_vector_probe->bm25_candidate_count,
                                verify_bm25_prefix,
                                half_vector_probe->threshold,
                                &score_cache,
                                &score_evaluations,
                                &bm25_bound_tail_rows,
                                &bm25_bound_cheap_safe_rows,
                                &bm25_bound_cheap_threat_rows,
                                &bm25_bound_vector_safe_rows,
                                &vector_upper_cache,
                                &bm25_bound_vector_upper_cache_hits,
                                &bm25_bound_vector_upper_cache_misses,
                                &vector_upper_prefetch_stats,
                                collect_timing,
                                vector_upper_stream_prefetched,
                                use_tail_vector_upper_prefetch,
                                &bm25_bound_exact_safe_rows,
                                &bm25_bound_exact_threat_rows
                            );
                        if (bm25_tail_skippable)
                        {
                            bm25_bound_skippable_score_evaluations +=
                                score_evaluations -
                                before_bound_score_evaluations;
                        }
                    }
                    if (bm25_tail_skippable)
                    {
                        if (verify_bm25_prefix >
                            half_vector_probe->bm25_candidate_count)
                        {
                            bm25_bound_skippable_probes++;
                        }
                        stop_reason =
                            "source_aware_half_vector_bm25_bound_verified";
                        vector_discarded_probe_score_evaluations +=
                            vector_probe_score_delta;
                        psql_bm25s_bm25v_source_union_probe_free(final_probe);
                        psql_bm25s_bm25v_source_union_probe_free(vector_probe);
                        final_probe = half_vector_probe;
                        current_vector_multiplier =
                            PSQL_BM25S_BM25V_SOURCE_UNION_SOURCE_AWARE_HALF_VECTOR_MULTIPLIER;
                        skip_adaptive_loop = true;
                        half_vector_accepted = true;
                    }
                    if (!half_vector_accepted)
                    {
                        vector_discarded_probe_score_evaluations +=
                            half_vector_score_delta;
                        psql_bm25s_bm25v_source_union_probe_free(
                            half_vector_probe
                        );
                    }
                }
            }
            if (skip_adaptive_loop)
            {
                /* The half-vector path already published a verified probe. */
            }
            else if (bm25_tail_skippable)
            {
                if (verify_bm25_prefix > final_probe->bm25_candidate_count)
                {
                    bm25_bound_skippable_probes++;
                }
                stop_reason = exact_eval_preverify_bm25 ?
                    "source_aware_exact_eval_preverify_bm25_bound_verified" :
                    source_aware_scheduler ?
                        "source_aware_vector_bm25_bound_verified" :
                        "lexical_biased_vector_bm25_bound_verified";
                vector_discarded_probe_score_evaluations +=
                    vector_probe_score_delta;
                psql_bm25s_bm25v_source_union_probe_free(vector_probe);
                skip_adaptive_loop = true;
            }
            else if (source_aware_scheduler)
            {
                /*
                 * Keep the cheap 2x lexical seed for ordinary queries, but
                 * retry with the 3x lexical-biased budget when the 2x BM25 tail
                 * produces an exact threat. This handles the common
                 * "almost lexical" tail without forcing every query to
                 * over-materialize BM25 source rows.
                 */
                float promoted_bm25_multiplier = Min(
                    Max(
                        exact_eval_direct_fallback_bm25 ?
                            exact_eval_verify_bm25_multiplier :
                            current_bm25_multiplier + 1.0f,
                        PSQL_BM25S_BM25V_SOURCE_UNION_LEXICAL_BIASED_BM25_MULTIPLIER
                    ),
                    max_multiplier
                );

                if (promoted_bm25_multiplier > current_bm25_multiplier)
                {
                    uint64_t promoted_bm25_prefix =
                        psql_bm25s_bm25v_source_prefix_count(
                            k,
                            promoted_bm25_multiplier,
                            UINT64_MAX
                        );
                    uint64_t promoted_vector_prefix =
                        psql_bm25s_bm25v_source_prefix_count(
                            k,
                            verify_vector_multiplier,
                            vector_order_count
                        );
                    uint64_t before_promoted_score_evaluations;
                    uint64_t promoted_vector_score_delta = 0;
                    psql_bm25s_bm25v_source_union_probe *promoted_final_probe;
                    psql_bm25s_bm25v_source_union_probe *promoted_vector_probe;

                    psql_bm25s_bm25v_ensure_bm25_source_order_prefix(
                        &score_source,
                        &doc_ids,
                        promoted_bm25_prefix,
                        &bm25_order,
                        &bm25_source_count,
                        &bm25_order_count,
                        &bm25_touched_rows,
                        &bm25_source_ms,
                        collect_timing
                    );
                    promoted_bm25_prefix =
                        psql_bm25s_bm25v_source_prefix_count(
                            k,
                            promoted_bm25_multiplier,
                            bm25_order_count
                        );
                    before_promoted_score_evaluations = score_evaluations;
                    promoted_final_probe =
                        psql_bm25s_bm25v_source_union_probe_run_counts(
                            NULL,
                            0,
                            bm25_order,
                            promoted_bm25_prefix,
                            &score_source,
                            seen,
                            &score_cache,
                            &score_evaluations,
                            &vector_upper_cache,
                            probe_bound_stats_ptr,
                            collect_timing,
                            k
                        );
                    bm25_probe_score_evaluations +=
                        score_evaluations - before_promoted_score_evaluations;
                    expansions++;
                    before_promoted_score_evaluations = score_evaluations;
                    promoted_vector_probe =
                        psql_bm25s_bm25v_source_union_probe_extend_counts(
                            promoted_final_probe,
                            vector_order,
                            promoted_vector_prefix,
                            bm25_order,
                            promoted_bm25_prefix,
                            &score_source,
                            seen,
                            &score_cache,
                            &score_evaluations,
                            &vector_upper_cache,
                            probe_bound_stats_ptr,
                            collect_timing,
                            k
                        );
                    promoted_vector_score_delta =
                        score_evaluations - before_promoted_score_evaluations;
                    vector_probe_score_evaluations +=
                        promoted_vector_score_delta;
                    expansions++;

                    verify_bm25_multiplier = Min(
                        promoted_bm25_multiplier * growth,
                        max_multiplier
                    );
                    verify_bm25_prefix =
                        promoted_final_probe->bm25_candidate_count;
                    bm25_tail_skippable =
                        psql_bm25s_bm25v_source_signature_equal(
                            promoted_final_probe,
                            promoted_vector_probe
                        );
                    if (bm25_tail_skippable &&
                        verify_bm25_multiplier > promoted_bm25_multiplier)
                    {
                        uint64_t required_bm25_prefix =
                            psql_bm25s_bm25v_source_prefix_count(
                                k,
                                verify_bm25_multiplier,
                                UINT64_MAX
                            );
                        uint64_t before_bound_score_evaluations;

                        psql_bm25s_bm25v_ensure_bm25_source_order_prefix(
                            &score_source,
                            &doc_ids,
                            required_bm25_prefix,
                            &bm25_order,
                            &bm25_source_count,
                            &bm25_order_count,
                            &bm25_touched_rows,
                            &bm25_source_ms,
                            collect_timing
                        );
                        verify_bm25_prefix =
                            psql_bm25s_bm25v_source_prefix_count(
                                k,
                                verify_bm25_multiplier,
                                bm25_order_count
                            );
                        before_bound_score_evaluations = score_evaluations;
                        bm25_tail_skippable =
                            verify_bm25_prefix <=
                                promoted_final_probe->bm25_candidate_count ||
                            psql_bm25s_bm25v_source_union_bm25_bound_skippable(
                                &score_source,
                                bm25_order,
                                promoted_final_probe->bm25_candidate_count,
                                verify_bm25_prefix,
                                promoted_final_probe->threshold,
                                &score_cache,
                                &score_evaluations,
                                &bm25_bound_tail_rows,
                                &bm25_bound_cheap_safe_rows,
                                &bm25_bound_cheap_threat_rows,
                                &bm25_bound_vector_safe_rows,
                                &vector_upper_cache,
                                &bm25_bound_vector_upper_cache_hits,
                                &bm25_bound_vector_upper_cache_misses,
                                &vector_upper_prefetch_stats,
                                collect_timing,
                                vector_upper_stream_prefetched,
                                use_tail_vector_upper_prefetch,
                                &bm25_bound_exact_safe_rows,
                                &bm25_bound_exact_threat_rows
                            );
                        if (bm25_tail_skippable)
                        {
                            bm25_bound_skippable_score_evaluations +=
                                score_evaluations -
                                before_bound_score_evaluations;
                        }
                    }
                    if (bm25_tail_skippable)
                    {
                        if (verify_bm25_prefix >
                            promoted_final_probe->bm25_candidate_count)
                        {
                            bm25_bound_skippable_probes++;
                        }
                        stop_reason = exact_eval_direct_fallback_bm25 ?
                            "source_aware_exact_eval_fallback_bm25_bound_verified" :
                            "source_aware_promoted_vector_bm25_bound_verified";
                        vector_discarded_probe_score_evaluations +=
                            vector_probe_score_delta +
                            promoted_vector_score_delta;
                        psql_bm25s_bm25v_source_union_probe_free(final_probe);
                        psql_bm25s_bm25v_source_union_probe_free(vector_probe);
                        psql_bm25s_bm25v_source_union_probe_free(
                            promoted_vector_probe
                        );
                        final_probe = promoted_final_probe;
                        current_bm25_multiplier = promoted_bm25_multiplier;
                        current_vector_multiplier = 0.0f;
                        skip_adaptive_loop = true;
                    }
                    else
                    {
                        float ladder_bm25_multiplier = Min(
                            promoted_bm25_multiplier + 1.0f,
                            max_multiplier
                        );
                        bool ladder_finished = false;

                        if (ladder_bm25_multiplier >
                            promoted_bm25_multiplier)
                        {
                            uint64_t ladder_bm25_prefix =
                                psql_bm25s_bm25v_source_prefix_count(
                                    k,
                                    ladder_bm25_multiplier,
                                    UINT64_MAX
                                );
                            uint64_t ladder_vector_prefix =
                                promoted_vector_prefix;
                            uint64_t before_ladder_score_evaluations;
                            uint64_t ladder_vector_score_delta = 0;
                            uint64_t ladder_verify_prefix;
                            psql_bm25s_bm25v_source_union_probe
                                *ladder_final_probe;
                            psql_bm25s_bm25v_source_union_probe
                                *ladder_vector_probe;
                            bool ladder_tail_skippable;

                            psql_bm25s_bm25v_ensure_bm25_source_order_prefix(
                                &score_source,
                                &doc_ids,
                                ladder_bm25_prefix,
                                &bm25_order,
                                &bm25_source_count,
                                &bm25_order_count,
                                &bm25_touched_rows,
                                &bm25_source_ms,
                                collect_timing
                            );
                            ladder_bm25_prefix =
                                psql_bm25s_bm25v_source_prefix_count(
                                    k,
                                    ladder_bm25_multiplier,
                                    bm25_order_count
                                );
                            before_ladder_score_evaluations =
                                score_evaluations;
                            ladder_final_probe =
                                psql_bm25s_bm25v_source_union_probe_run_counts(
                                    NULL,
                                    0,
                                    bm25_order,
                                    ladder_bm25_prefix,
                                    &score_source,
                                    seen,
                                    &score_cache,
                                    &score_evaluations,
                                    &vector_upper_cache,
                                    probe_bound_stats_ptr,
                                    collect_timing,
                                    k
                                );
                            bm25_probe_score_evaluations +=
                                score_evaluations -
                                before_ladder_score_evaluations;
                            expansions++;
                            before_ladder_score_evaluations =
                                score_evaluations;
                            ladder_vector_probe =
                                psql_bm25s_bm25v_source_union_probe_extend_counts(
                                    ladder_final_probe,
                                    vector_order,
                                    ladder_vector_prefix,
                                    bm25_order,
                                    ladder_bm25_prefix,
                                    &score_source,
                                    seen,
                                    &score_cache,
                                    &score_evaluations,
                                    &vector_upper_cache,
                                    probe_bound_stats_ptr,
                                    collect_timing,
                                    k
                                );
                            ladder_vector_score_delta =
                                score_evaluations -
                                before_ladder_score_evaluations;
                            vector_probe_score_evaluations +=
                                ladder_vector_score_delta;
                            expansions++;

                            verify_bm25_multiplier = Min(
                                ladder_bm25_multiplier * growth,
                                max_multiplier
                            );
                            ladder_verify_prefix =
                                ladder_final_probe->bm25_candidate_count;
                            ladder_tail_skippable =
                                psql_bm25s_bm25v_source_signature_equal(
                                    ladder_final_probe,
                                    ladder_vector_probe
                                );
                            if (ladder_tail_skippable &&
                                verify_bm25_multiplier >
                                ladder_bm25_multiplier)
                            {
                                uint64_t required_bm25_prefix =
                                    psql_bm25s_bm25v_source_prefix_count(
                                        k,
                                        verify_bm25_multiplier,
                                        UINT64_MAX
                                    );
                                uint64_t before_bound_score_evaluations;

                                psql_bm25s_bm25v_ensure_bm25_source_order_prefix(
                                    &score_source,
                                    &doc_ids,
                                    required_bm25_prefix,
                                    &bm25_order,
                                    &bm25_source_count,
                                    &bm25_order_count,
                                    &bm25_touched_rows,
                                    &bm25_source_ms,
                                    collect_timing
                                );
                                ladder_verify_prefix =
                                    psql_bm25s_bm25v_source_prefix_count(
                                        k,
                                        verify_bm25_multiplier,
                                        bm25_order_count
                                    );
                                before_bound_score_evaluations =
                                    score_evaluations;
                                ladder_tail_skippable =
                                    ladder_verify_prefix <=
                                        ladder_final_probe->
                                            bm25_candidate_count ||
                                    psql_bm25s_bm25v_source_union_bm25_bound_skippable(
                                        &score_source,
                                        bm25_order,
                                        ladder_final_probe->bm25_candidate_count,
                                        ladder_verify_prefix,
                                        ladder_final_probe->threshold,
                                        &score_cache,
                                        &score_evaluations,
                                        &bm25_bound_tail_rows,
                                        &bm25_bound_cheap_safe_rows,
                                        &bm25_bound_cheap_threat_rows,
                                        &bm25_bound_vector_safe_rows,
                                        &vector_upper_cache,
                                        &bm25_bound_vector_upper_cache_hits,
                                        &bm25_bound_vector_upper_cache_misses,
                                        &vector_upper_prefetch_stats,
                                        collect_timing,
                                        vector_upper_stream_prefetched,
                                        use_tail_vector_upper_prefetch,
                                        &bm25_bound_exact_safe_rows,
                                        &bm25_bound_exact_threat_rows
                                    );
                                if (ladder_tail_skippable)
                                {
                                    bm25_bound_skippable_score_evaluations +=
                                        score_evaluations -
                                        before_bound_score_evaluations;
                                }
                            }
                            if (ladder_tail_skippable)
                            {
                                if (ladder_verify_prefix >
                                    ladder_final_probe->bm25_candidate_count)
                                {
                                    bm25_bound_skippable_probes++;
                                }
                                stop_reason =
                                    "source_aware_ladder_vector_bm25_bound_verified";
                                vector_discarded_probe_score_evaluations +=
                                    vector_probe_score_delta +
                                    promoted_vector_score_delta +
                                    ladder_vector_score_delta;
                                psql_bm25s_bm25v_source_union_probe_free(
                                    final_probe
                                );
                                psql_bm25s_bm25v_source_union_probe_free(
                                    vector_probe
                                );
                                psql_bm25s_bm25v_source_union_probe_free(
                                    promoted_final_probe
                                );
                                psql_bm25s_bm25v_source_union_probe_free(
                                    promoted_vector_probe
                                );
                                psql_bm25s_bm25v_source_union_probe_free(
                                    ladder_vector_probe
                                );
                                final_probe = ladder_final_probe;
                                current_bm25_multiplier =
                                    ladder_bm25_multiplier;
                                current_vector_multiplier = 0.0f;
                                skip_adaptive_loop = true;
                                ladder_finished = true;
                            }
                            else
                            {
                                current_bm25_multiplier =
                                    ladder_bm25_multiplier;
                                current_vector_multiplier =
                                    verify_vector_multiplier;
                                next_bm25_multiplier_override = Min(
                                    current_bm25_multiplier + 1.0f,
                                    max_multiplier
                                );
                                vector_discarded_probe_score_evaluations +=
                                    vector_probe_score_delta +
                                    promoted_vector_score_delta;
                                psql_bm25s_bm25v_source_union_probe_free(
                                    final_probe
                                );
                                psql_bm25s_bm25v_source_union_probe_free(
                                    vector_probe
                                );
                                psql_bm25s_bm25v_source_union_probe_free(
                                    promoted_final_probe
                                );
                                psql_bm25s_bm25v_source_union_probe_free(
                                    promoted_vector_probe
                                );
                                psql_bm25s_bm25v_source_union_probe_free(
                                    ladder_final_probe
                                );
                                final_probe = ladder_vector_probe;
                                ladder_finished = true;
                            }
                        }
                        if (!ladder_finished)
                        {
                            current_bm25_multiplier =
                                promoted_bm25_multiplier;
                            current_vector_multiplier =
                                verify_vector_multiplier;
                            next_bm25_multiplier_override = Min(
                                current_bm25_multiplier + 1.0f,
                                max_multiplier
                            );
                            psql_bm25s_bm25v_source_union_probe_free(
                                final_probe
                            );
                            psql_bm25s_bm25v_source_union_probe_free(
                                vector_probe
                            );
                            psql_bm25s_bm25v_source_union_probe_free(
                                promoted_final_probe
                            );
                            final_probe = promoted_vector_probe;
                        }
                    }
                }
                else
                {
                    current_vector_multiplier =
                        verify_vector_multiplier;
                    next_bm25_multiplier_override = Min(
                        current_bm25_multiplier + 1.0f,
                        max_multiplier
                    );
                    psql_bm25s_bm25v_source_union_probe_free(final_probe);
                    final_probe = vector_probe;
                }
            }
            else
            {
                current_vector_multiplier =
                    verify_vector_multiplier;
                next_bm25_multiplier_override = Min(
                    current_bm25_multiplier + 1.0f,
                    max_multiplier
                );
                psql_bm25s_bm25v_source_union_probe_free(final_probe);
                final_probe = vector_probe;
            }
        }
    }
    while (!skip_adaptive_loop &&
           (current_vector_multiplier < max_multiplier ||
            current_bm25_multiplier < max_multiplier))
    {
        float next_vector_multiplier = Min(
            current_vector_multiplier * growth,
            max_multiplier
        );
        float next_bm25_multiplier = Min(
            next_bm25_multiplier_override > current_bm25_multiplier ?
                next_bm25_multiplier_override :
                current_bm25_multiplier * growth,
            max_multiplier
        );
        psql_bm25s_bm25v_source_union_probe *vector_probe = NULL;
        psql_bm25s_bm25v_source_union_probe *bm25_probe = NULL;
        uint64_t vector_probe_score_delta = 0;
        uint64_t bm25_probe_score_delta = 0;
        const char *chosen;

        next_bm25_multiplier_override = 0.0f;
        if (final_probe == NULL)
        {
            uint64_t before_recover_score_evaluations = score_evaluations;

            final_probe = psql_bm25s_bm25v_source_union_probe_run(
                vector_order,
                vector_order_count,
                bm25_order,
                bm25_order_count,
                &score_source,
                seen,
                &score_cache,
                &score_evaluations,
                &vector_upper_cache,
                probe_bound_stats_ptr,
                collect_timing,
                current_vector_multiplier,
                current_bm25_multiplier,
                k
            );
            vector_discarded_probe_score_evaluations +=
                score_evaluations - before_recover_score_evaluations;
            expansions++;
        }

        if (next_vector_multiplier > current_vector_multiplier)
        {
            uint64_t required_prefix =
                psql_bm25s_bm25v_source_prefix_count(
                    k,
                    next_vector_multiplier,
                    UINT64_MAX
                );
            uint64_t before_probe_score_evaluations;

            if (vector_weight > 0.0f &&
                vector_order_count < vector_source_count &&
                required_prefix > vector_order_count)
            {
                if (vector_order != NULL)
                {
                    pfree(vector_order);
                    vector_order = NULL;
                }
                if (collect_timing)
                {
                    INSTR_TIME_SET_CURRENT(source_start);
                }
                if (use_exact_vector_source)
                {
                    if (use_rq_affine_vector_source)
                    {
                        vector_order =
                            psql_bm25s_bm25v_build_rq_affine_vector_source_order(
                                &score_source,
                                &doc_ids,
                                required_prefix,
                                &vector_source_count,
                                &vector_order_count,
                                &vector_scanned_rows
                            );
                    }
                    else if (use_scalar_bound_vector_source)
                    {
                        vector_order =
                            psql_bm25s_bm25v_build_scalar_bound_vector_source_order(
                                &score_source,
                                &doc_ids,
                                required_prefix,
                                &vector_source_count,
                                &vector_order_count,
                                &vector_scanned_rows
                            );
                    }
                    else
                    {
                        vector_order =
                            psql_bm25s_bm25v_build_exact_vector_source_order(
                                &score_source,
                                &doc_ids,
                                required_prefix,
                                &vector_source_count,
                                &vector_order_count
                            );
                        vector_scanned_rows = segment.base_records;
                    }
                    vector_scan_ranges = 0;
                    vector_label_matched_ranges = 0;
                }
                else
                {
                    vector_order = psql_bm25s_bm25v_build_vector_pq_order(
                        indexRelation,
                        &directory,
                        &segment,
                        query,
                        query_labels,
                        query_label_count,
                        &doc_ids,
                        required_prefix,
                        &vector_source_count,
                        &vector_order_count,
                        &vector_scanned_rows,
                        &vector_scan_ranges,
                        &vector_label_matched_ranges
                    );
                }
                vector_source_ms += collect_timing ?
                    psql_bm25s_bm25v_elapsed_ms(source_start) : 0.0;
            }
            before_probe_score_evaluations = score_evaluations;
            vector_probe = psql_bm25s_bm25v_source_union_probe_extend_counts(
                final_probe,
                vector_order,
                psql_bm25s_bm25v_source_prefix_count(
                    k,
                    next_vector_multiplier,
                    vector_order_count
                ),
                bm25_order,
                final_probe->bm25_candidate_count,
                &score_source,
                seen,
                &score_cache,
                &score_evaluations,
                &vector_upper_cache,
                probe_bound_stats_ptr,
                collect_timing,
                k
            );
            vector_probe_score_delta =
                score_evaluations - before_probe_score_evaluations;
            vector_probe_score_evaluations += vector_probe_score_delta;
            expansions++;
        }
        if (next_bm25_multiplier > current_bm25_multiplier)
        {
            uint64_t required_prefix =
                psql_bm25s_bm25v_source_prefix_count(
                    k,
                    next_bm25_multiplier,
                    UINT64_MAX
                );
            uint64_t before_probe_score_evaluations;
            bool bm25_bound_skippable;

            if (bm25_weight > 0.0f)
            {
                psql_bm25s_bm25v_ensure_bm25_source_order_prefix(
                    &score_source,
                    &doc_ids,
                    required_prefix,
                    &bm25_order,
                    &bm25_source_count,
                    &bm25_order_count,
                    &bm25_touched_rows,
                    &bm25_source_ms,
                    collect_timing
                );
            }
            before_probe_score_evaluations = score_evaluations;
            bm25_bound_skippable =
                psql_bm25s_bm25v_source_union_bm25_bound_skippable(
                    &score_source,
                    bm25_order,
                    final_probe->bm25_candidate_count,
                    psql_bm25s_bm25v_source_prefix_count(
                        k,
                        next_bm25_multiplier,
                        bm25_order_count
                    ),
                    final_probe->threshold,
                    &score_cache,
                    &score_evaluations,
                    &bm25_bound_tail_rows,
                    &bm25_bound_cheap_safe_rows,
                    &bm25_bound_cheap_threat_rows,
                    &bm25_bound_vector_safe_rows,
                    &vector_upper_cache,
                    &bm25_bound_vector_upper_cache_hits,
                    &bm25_bound_vector_upper_cache_misses,
                    &vector_upper_prefetch_stats,
                    collect_timing,
                    vector_upper_stream_prefetched,
                    use_tail_vector_upper_prefetch,
                    &bm25_bound_exact_safe_rows,
                    &bm25_bound_exact_threat_rows
                );
            if (bm25_bound_skippable)
            {
                bm25_probe_score_delta =
                    score_evaluations - before_probe_score_evaluations;
                bm25_probe_score_evaluations += bm25_probe_score_delta;
                bm25_bound_skippable_probes++;
                bm25_bound_skippable_score_evaluations +=
                    bm25_probe_score_delta;
            }
            else
            {
                bm25_probe =
                    psql_bm25s_bm25v_source_union_probe_extend_counts(
                        final_probe,
                        vector_order,
                        final_probe->vector_candidate_count,
                        bm25_order,
                        psql_bm25s_bm25v_source_prefix_count(
                            k,
                            next_bm25_multiplier,
                            bm25_order_count
                        ),
                        &score_source,
                        seen,
                        &score_cache,
                        &score_evaluations,
                        &vector_upper_cache,
                        probe_bound_stats_ptr,
                        collect_timing,
                        k
                    );
                bm25_probe_score_delta =
                    score_evaluations - before_probe_score_evaluations;
                bm25_probe_score_evaluations += bm25_probe_score_delta;
            }
            expansions++;
        }
        chosen = psql_bm25s_bm25v_choose_source_axis(
            final_probe,
            vector_probe,
            bm25_probe
        );
        if (chosen == NULL)
        {
            chosen = psql_bm25s_bm25v_choose_stable_window_axis(
                final_probe,
                vector_probe,
                bm25_probe,
                k,
                vector_source_count,
                bm25_source_count
            );
        }
        if (chosen == NULL)
        {
            stop_reason = "adaptive_source_axis_stable";
            vector_discarded_probe_score_evaluations +=
                vector_probe_score_delta;
            bm25_discarded_probe_score_evaluations +=
                bm25_probe_score_delta;
            psql_bm25s_bm25v_source_union_probe_free(vector_probe);
            psql_bm25s_bm25v_source_union_probe_free(bm25_probe);
            break;
        }
        if (strcmp(chosen, "vector") == 0 && vector_probe != NULL)
        {
            current_vector_multiplier = next_vector_multiplier;
            bm25_discarded_probe_score_evaluations +=
                bm25_probe_score_delta;
            psql_bm25s_bm25v_source_union_probe_free(final_probe);
            final_probe = vector_probe;
            vector_probe = NULL;
        }
        else if (strcmp(chosen, "bm25") == 0 && bm25_probe != NULL)
        {
            current_bm25_multiplier = next_bm25_multiplier;
            vector_discarded_probe_score_evaluations +=
                vector_probe_score_delta;
            psql_bm25s_bm25v_source_union_probe_free(final_probe);
            final_probe = bm25_probe;
            bm25_probe = NULL;
        }
        else
        {
            vector_discarded_probe_score_evaluations +=
                vector_probe_score_delta;
            bm25_discarded_probe_score_evaluations +=
                bm25_probe_score_delta;
            psql_bm25s_bm25v_source_union_probe_free(vector_probe);
            psql_bm25s_bm25v_source_union_probe_free(bm25_probe);
            break;
        }
        psql_bm25s_bm25v_source_union_probe_free(vector_probe);
        psql_bm25s_bm25v_source_union_probe_free(bm25_probe);
    }
    adaptive_ms = collect_timing ?
        psql_bm25s_bm25v_elapsed_ms(phase_start) : 0.0;

    result = palloc0(sizeof(*result));
    result->generation_id = segment.generation_id;
    result->candidates = final_probe->candidates;
    result->len = final_probe->len;
    has_heap_tid_map = psql_bm25s_bm25v_locate_heap_tid_map_records(
        indexRelation,
        &directory,
        &segment,
        &heap_tid_records_global_offset
    );
    for (size_t index = 0; index < result->len; index++)
    {
        psql_bm25s_bm25v_score_source_lookup_components(
            &score_source,
            result->candidates[index].row,
            &result->candidates[index].bm25_score,
            &result->candidates[index].vector_score
        );
        if (has_heap_tid_map)
        {
            result->candidates[index].has_ctid =
                psql_bm25s_bm25v_read_heap_tid_map_row(
                    indexRelation,
                    &directory,
                    heap_tid_records_global_offset,
                    result->candidates[index].row,
                    &result->candidates[index].ctid
                );
        }
    }
    result->final_vector_multiplier = current_vector_multiplier;
    result->final_bm25_multiplier = current_bm25_multiplier;
    result->vector_source_count = vector_source_count;
    result->bm25_source_count = bm25_source_count;
    result->vector_order_count = vector_order_count;
    result->bm25_order_count = bm25_order_count;
    result->vector_scanned_rows = vector_scanned_rows;
    result->vector_scan_ranges = vector_scan_ranges;
    result->vector_label_matched_ranges = vector_label_matched_ranges;
    result->bm25_touched_rows = bm25_touched_rows;
    result->vector_candidate_count = final_probe->vector_candidate_count;
    result->bm25_candidate_count = final_probe->bm25_candidate_count;
    result->union_candidate_count = final_probe->union_candidate_count;
    result->exact_rerank_count = final_probe->exact_rerank_count;
    result->exact_score_evaluations = score_evaluations;
    result->vector_probe_score_evaluations = vector_probe_score_evaluations;
    result->bm25_probe_score_evaluations = bm25_probe_score_evaluations;
    result->bm25_bound_skippable_probes = bm25_bound_skippable_probes;
    result->bm25_bound_skippable_score_evaluations =
        bm25_bound_skippable_score_evaluations;
    result->bm25_bound_tail_rows = bm25_bound_tail_rows;
    result->bm25_bound_cheap_safe_rows = bm25_bound_cheap_safe_rows;
    result->bm25_bound_cheap_threat_rows = bm25_bound_cheap_threat_rows;
    result->bm25_bound_vector_safe_rows = bm25_bound_vector_safe_rows;
    result->bm25_bound_exact_safe_rows = bm25_bound_exact_safe_rows;
    result->bm25_bound_exact_threat_rows = bm25_bound_exact_threat_rows;
    result->bm25_bound_vector_upper_cache_hits =
        bm25_bound_vector_upper_cache_hits;
    result->bm25_bound_vector_upper_cache_misses =
        bm25_bound_vector_upper_cache_misses;
    result->bm25_bound_vector_upper_contiguous_ranges =
        psql_bm25s_bm25v_row_float_cache_contiguous_ranges(
            &vector_upper_cache
        );
    result->bm25_bound_vector_upper_prefetch_batches =
        vector_upper_prefetch_stats.batches;
    result->bm25_bound_vector_upper_prefetch_rows =
        vector_upper_prefetch_stats.rows;
    result->bm25_bound_vector_upper_prefetch_unique_rows =
        vector_upper_prefetch_stats.unique_rows;
    result->bm25_bound_vector_upper_prefetch_duplicate_rows =
        vector_upper_prefetch_stats.duplicate_rows;
    result->bm25_bound_vector_upper_prefetch_contiguous_ranges =
        vector_upper_prefetch_stats.contiguous_ranges;
    result->bm25_bound_vector_upper_prefetch_span_rows =
        vector_upper_prefetch_stats.span_rows;
    result->bm25_bound_vector_upper_prefetch_range_reads =
        vector_upper_prefetch_stats.range_reads;
    result->bm25_bound_vector_upper_prefetch_range_read_rows =
        vector_upper_prefetch_stats.range_read_rows;
    result->bm25_bound_vector_upper_prefetch_range_overread_rows =
        vector_upper_prefetch_stats.range_overread_rows;
    result->bm25_bound_vector_upper_prefetch_gather_map_reads =
        vector_upper_prefetch_stats.tail_vector_upper_gather_map_reads;
    result->bm25_bound_vector_upper_prefetch_gather_record_reads =
        vector_upper_prefetch_stats.tail_vector_upper_gather_record_reads;
    result->bm25_bound_vector_upper_prefetch_field_term_rows =
        vector_upper_prefetch_stats.field_term_rows;
    result->bm25_bound_vector_upper_prefetch_field_term_unknown_rows =
        vector_upper_prefetch_stats.field_term_unknown_rows;
    result->bm25_bound_vector_upper_prefetch_field_term_unmatched_rows =
        vector_upper_prefetch_stats.field_term_unmatched_rows;
    result->bm25_bound_vector_upper_prefetch_field_term_multi_rows =
        vector_upper_prefetch_stats.field_term_multi_rows;
    result->bm25_bound_vector_upper_prefetch_field_term_label_hits =
        vector_upper_prefetch_stats.field_term_label_hits;
    result->bm25_bound_vector_upper_prefetch_field_term_distinct_labels =
        psql_bm25s_bm25v_popcount_u64(
            vector_upper_prefetch_stats.field_term_label_mask
        );
    psql_bm25s_bm25v_select_field_term_compact_proto(
        &vector_upper_prefetch_stats,
        result->bm25_bound_vector_upper_prefetch_field_term_distinct_labels,
        &result->bm25_bound_vector_upper_prefetch_field_term_proto_block_rows,
        &result->bm25_bound_vector_upper_prefetch_field_term_proto_payload_blocks,
        &result->bm25_bound_vector_upper_prefetch_field_term_proto_label_blocks,
        &result->bm25_bound_vector_upper_prefetch_field_term_proto_read_estimate,
        &result->bm25_bound_vector_upper_prefetch_field_term_proto_read_gain,
        &result->bm25_bound_vector_upper_prefetch_field_term_proto_storage_ratio
    );
    result->bm25_bound_vector_upper_prefetch_field_term_stream_query_labels =
        block_stream_stats.query_label_count;
    result->bm25_bound_vector_upper_prefetch_field_term_stream_section_labels =
        block_stream_stats.section_label_count;
    result->bm25_bound_vector_upper_prefetch_field_term_stream_matched_labels =
        block_stream_stats.matched_label_count;
    result->bm25_bound_vector_upper_prefetch_field_term_stream_block_refs =
        block_stream_stats.block_ref_count;
    result->bm25_bound_vector_upper_prefetch_field_term_stream_decoded_refs =
        block_stream_stats.decoded_block_ref_count;
    result->bm25_bound_vector_upper_prefetch_field_term_stream_decoded_bytes =
        block_stream_stats.decoded_stream_bytes;
    result->bm25_bound_vector_upper_prefetch_field_term_stream_decode_ms =
        block_stream_stats.decode_ms;
    result->bm25_bound_vector_upper_prefetch_field_term_stream_prefetched =
        vector_upper_stream_prefetched ? 1 : 0;
    result->bm25_bound_vector_upper_prefetch_field_term_stream_row_cap =
        block_stream_stats.prefetch_row_cap;
    result->bm25_bound_vector_upper_prefetch_field_term_stream_rows =
        block_stream_stats.prefetch_row_count;
    result->bm25_bound_vector_upper_prefetch_field_term_stream_over_cap =
        block_stream_stats.prefetch_over_cap;
    result->bm25_bound_vector_upper_prefetch_ms =
        vector_upper_prefetch_stats.elapsed_ms;
    result->vector_discarded_probe_score_evaluations =
        vector_discarded_probe_score_evaluations;
    result->bm25_discarded_probe_score_evaluations =
        bm25_discarded_probe_score_evaluations;
    result->source_union_probe_bound_checked_rows =
        probe_bound_stats.checked_rows;
    result->source_union_probe_bound_skipped_rows =
        probe_bound_stats.skipped_rows;
    result->source_union_probe_bound_vector_upper_cache_hits =
        probe_bound_stats.vector_upper_cache_hits;
    result->source_union_probe_bound_vector_upper_cache_misses =
        probe_bound_stats.vector_upper_cache_misses;
    result->expansions = expansions;
    result->vector_source_ms = vector_source_ms;
    result->bm25_source_ms = bm25_source_ms;
    result->score_source_setup_ms = score_source_setup_ms;
    result->adaptive_ms = adaptive_ms;
    result->score_source_vector_setup_ms = score_source.vector_setup_ms;
    result->score_source_lexical_metadata_ms =
        score_source.lexical_metadata_ms;
    result->score_source_lexical_lookup_ms = score_source.lexical_lookup_ms;
    result->score_source_lexical_decode_ms = score_source.lexical_decode_ms;
    result->score_source_lexical_dense_build_ms =
        score_source.lexical_dense_build_ms;
    result->score_source_lexical_decode_alloc_ms =
        score_source.lexical_decode_alloc_ms;
    result->score_source_lexical_decode_payload_copy_ms =
        score_source.lexical_decode_payload_copy_ms;
    result->score_source_lexical_decode_posting_lists =
        score_source.lexical_decode_posting_lists;
    result->score_source_lexical_decode_postings =
        score_source.lexical_decode_postings;
    result->score_source_lexical_decode_payload_bytes =
        score_source.lexical_decode_payload_bytes;
    result->score_source_lexical_block_upper_enabled =
        score_source.has_lexical_row_block_upper ? 1 : 0;
    result->score_source_lexical_block_upper_block_rows =
        score_source.lexical_row_block_rows;
    result->score_source_lexical_block_upper_block_count =
        score_source.lexical_row_block_count;
    result->score_source_lexical_block_upper_matched_labels =
        score_source.lexical_block_upper_matched_labels;
    result->score_source_lexical_block_upper_refs =
        score_source.lexical_block_upper_refs;
    result->score_source_lexical_block_upper_distinct_blocks =
        score_source.lexical_block_upper_distinct_blocks;
    result->score_source_lexical_block_upper_source_order_checked_rows =
        score_source.lexical_block_upper_source_order_checked_rows;
    result->score_source_lexical_block_upper_source_order_pruned_rows =
        score_source.lexical_block_upper_source_order_pruned_rows;
    result->score_source_payload_cache_hits = score_source.payload_cache_hits;
    result->score_source_payload_cache_misses =
        score_source.payload_cache_misses;
    result->source_union_probe_bound_ms = probe_bound_stats.elapsed_ms;
    result->stop_reason = stop_reason;
    final_probe->candidates = NULL;
    psql_bm25s_bm25v_source_union_probe_free(final_probe);
    if (payload_page_count_out != NULL)
    {
        *payload_page_count_out = directory.payload_page_count;
    }
    if (vector_order != NULL)
    {
        pfree(vector_order);
    }
    if (bm25_order != NULL)
    {
        pfree(bm25_order);
    }
    pfree(seen);
    psql_bm25s_bm25v_doc_id_reader_finish(&doc_ids);
    psql_bm25s_bm25v_score_cache_finish(&score_cache);
    psql_bm25s_bm25v_row_float_cache_finish(&vector_upper_cache);
    psql_bm25s_bm25v_score_source_finish(&score_source);
    psql_bm25s_bm25v_free_cstrings(query_terms, query_term_count);
    psql_bm25s_bm25v_free_cstrings(field_names, field_count);
    psql_bm25s_bm25v_free_cstrings(query_labels, query_label_count);
    pfree(field_weights);
    pfree(query);
    psql_bm25s_bm25v_overlay = previous_overlay;
    index_close(indexRelation, AccessShareLock);
    return result;
}

PGDLLEXPORT Datum
psql_bm25s_bm25v_index_query_source_union(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    psql_bm25s_bm25v_source_union_result *result;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        Oid index_oid = PG_GETARG_OID(0);
        ArrayType *query_array = PG_GETARG_ARRAYTYPE_P(1);
        ArrayType *query_terms_array = PG_GETARG_ARRAYTYPE_P(2);
        ArrayType *field_names_array = PG_GETARG_ARRAYTYPE_P(3);
        ArrayType *field_weights_array = PG_GETARG_ARRAYTYPE_P(4);
        float4 bm25_weight = PG_GETARG_FLOAT4(5);
        float4 vector_weight = PG_GETARG_FLOAT4(6);
        float4 bm25_pivot = PG_GETARG_FLOAT4(7);
        int32 k = PG_GETARG_INT32(8);
        float4 initial_multiplier = PG_GETARG_FLOAT4(9);
        float4 max_multiplier = PG_GETARG_FLOAT4(10);
        float4 growth = PG_GETARG_FLOAT4(11);
        int64 stream_prefetch_row_cap_arg = (
            PG_NARGS() > 13 && !PG_ARGISNULL(13) ?
            PG_GETARG_INT64(13) :
            0
        );
        const char *scheduler_name = (
            PG_NARGS() > 12 && !PG_ARGISNULL(12) ?
            text_to_cstring(PG_GETARG_TEXT_PP(12)) :
            "adaptive_stable"
        );

        if (stream_prefetch_row_cap_arg < 0)
        {
            ereport(
                ERROR,
                (errmsg("stream_prefetch_row_cap must be non-negative"))
            );
        }
        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);
        result = psql_bm25s_bm25v_index_query_source_union_result(
            index_oid,
            query_array,
            query_terms_array,
            field_names_array,
            field_weights_array,
            bm25_weight,
            vector_weight,
            bm25_pivot,
            k,
            initial_multiplier,
            max_multiplier,
            growth,
            psql_bm25s_bm25v_source_union_scheduler_parse(scheduler_name),
            (uint64_t) stream_prefetch_row_cap_arg,
            NULL,
            false,
            NULL
        );
        funcctx->user_fctx = result;

        if (get_call_result_type(fcinfo, NULL, &funcctx->tuple_desc) !=
            TYPEFUNC_COMPOSITE)
        {
            ereport(ERROR, (errmsg("could not resolve result record type")));
        }
        BlessTupleDesc(funcctx->tuple_desc);
        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();
    result = funcctx->user_fctx;
    if (result->pos < result->len)
    {
        Datum values[7];
        bool nulls[7] = {false};
        HeapTuple tuple;
        size_t pos = result->pos++;

        if (pos > (size_t) PG_INT32_MAX)
        {
            ereport(ERROR, (errmsg("BM25v result rank exceeds int4 range")));
        }
        values[0] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->candidates[pos].doc_id,
            "doc_id"
        ));
        if (result->candidates[pos].has_ctid)
        {
            values[1] = PointerGetDatum(&result->candidates[pos].ctid);
        }
        else
        {
            nulls[1] = true;
        }
        values[2] = Int32GetDatum((int32) pos + 1);
        values[3] = Float4GetDatum(result->candidates[pos].score);
        if (isfinite(result->candidates[pos].bm25_score))
        {
            values[4] = Float4GetDatum(result->candidates[pos].bm25_score);
        }
        else
        {
            nulls[4] = true;
        }
        if (isfinite(result->candidates[pos].vector_score))
        {
            values[5] = Float4GetDatum(result->candidates[pos].vector_score);
        }
        else
        {
            nulls[5] = true;
        }
        values[6] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->generation_id,
            "generation_id"
        ));
        tuple = heap_form_tuple(funcctx->tuple_desc, values, nulls);
        SRF_RETURN_NEXT(funcctx, HeapTupleGetDatum(tuple));
    }

    if (result->candidates != NULL)
    {
        pfree(result->candidates);
    }
    pfree(result);
    funcctx->user_fctx = NULL;
    SRF_RETURN_DONE(funcctx);
}

PGDLLEXPORT Datum
psql_bm25s_bm25v_index_query_source_union_overlay(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    psql_bm25s_bm25v_source_union_result *result;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        Oid index_oid = PG_GETARG_OID(0);
        bytea *overlay_bytes = PG_GETARG_BYTEA_PP(1);
        ArrayType *query_array = PG_GETARG_ARRAYTYPE_P(2);
        ArrayType *query_terms_array = PG_GETARG_ARRAYTYPE_P(3);
        ArrayType *field_names_array = PG_GETARG_ARRAYTYPE_P(4);
        ArrayType *field_weights_array = PG_GETARG_ARRAYTYPE_P(5);
        float4 bm25_weight = PG_GETARG_FLOAT4(6);
        float4 vector_weight = PG_GETARG_FLOAT4(7);
        float4 bm25_pivot = PG_GETARG_FLOAT4(8);
        int32 k = PG_GETARG_INT32(9);
        float4 initial_multiplier = PG_GETARG_FLOAT4(10);
        float4 max_multiplier = PG_GETARG_FLOAT4(11);
        float4 growth = PG_GETARG_FLOAT4(12);
        int64 stream_prefetch_row_cap_arg = (
            PG_NARGS() > 14 && !PG_ARGISNULL(14) ?
            PG_GETARG_INT64(14) :
            0
        );
        const char *scheduler_name = (
            PG_NARGS() > 13 && !PG_ARGISNULL(13) ?
            text_to_cstring(PG_GETARG_TEXT_PP(13)) :
            "adaptive_stable"
        );

        if (stream_prefetch_row_cap_arg < 0)
        {
            ereport(
                ERROR,
                (errmsg("stream_prefetch_row_cap must be non-negative"))
            );
        }
        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);
        PG_TRY();
        {
            result = psql_bm25s_bm25v_index_query_source_union_result(
                index_oid,
                query_array,
                query_terms_array,
                field_names_array,
                field_weights_array,
                bm25_weight,
                vector_weight,
                bm25_pivot,
                k,
                initial_multiplier,
                max_multiplier,
                growth,
                psql_bm25s_bm25v_source_union_scheduler_parse(scheduler_name),
                (uint64_t) stream_prefetch_row_cap_arg,
                overlay_bytes,
                false,
                NULL
            );
        }
        PG_CATCH();
        {
            psql_bm25s_bm25v_overlay.active = false;
            MemoryContextSwitchTo(oldcontext);
            PG_RE_THROW();
        }
        PG_END_TRY();
        funcctx->user_fctx = result;

        if (get_call_result_type(fcinfo, NULL, &funcctx->tuple_desc) !=
            TYPEFUNC_COMPOSITE)
        {
            ereport(ERROR, (errmsg("could not resolve result record type")));
        }
        BlessTupleDesc(funcctx->tuple_desc);
        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();
    result = funcctx->user_fctx;
    if (result->pos < result->len)
    {
        Datum values[7];
        bool nulls[7] = {false};
        HeapTuple tuple;
        size_t pos = result->pos++;

        if (pos > (size_t) PG_INT32_MAX)
        {
            ereport(ERROR, (errmsg("BM25v result rank exceeds int4 range")));
        }
        values[0] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->candidates[pos].doc_id,
            "doc_id"
        ));
        if (result->candidates[pos].has_ctid)
        {
            values[1] = PointerGetDatum(&result->candidates[pos].ctid);
        }
        else
        {
            nulls[1] = true;
        }
        values[2] = Int32GetDatum((int32) pos + 1);
        values[3] = Float4GetDatum(result->candidates[pos].score);
        if (isfinite(result->candidates[pos].bm25_score))
        {
            values[4] = Float4GetDatum(result->candidates[pos].bm25_score);
        }
        else
        {
            nulls[4] = true;
        }
        if (isfinite(result->candidates[pos].vector_score))
        {
            values[5] = Float4GetDatum(result->candidates[pos].vector_score);
        }
        else
        {
            nulls[5] = true;
        }
        values[6] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->generation_id,
            "generation_id"
        ));
        tuple = heap_form_tuple(funcctx->tuple_desc, values, nulls);
        SRF_RETURN_NEXT(funcctx, HeapTupleGetDatum(tuple));
    }

    if (result->candidates != NULL)
    {
        pfree(result->candidates);
    }
    pfree(result);
    funcctx->user_fctx = NULL;
    SRF_RETURN_DONE(funcctx);
}

PGDLLEXPORT Datum
psql_bm25s_bm25v_index_query_source_union_explain(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    psql_bm25s_bm25v_source_union_state *state;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        Oid index_oid = PG_GETARG_OID(0);
        ArrayType *query_array = PG_GETARG_ARRAYTYPE_P(1);
        ArrayType *query_terms_array = PG_GETARG_ARRAYTYPE_P(2);
        ArrayType *field_names_array = PG_GETARG_ARRAYTYPE_P(3);
        ArrayType *field_weights_array = PG_GETARG_ARRAYTYPE_P(4);
        float4 bm25_weight = PG_GETARG_FLOAT4(5);
        float4 vector_weight = PG_GETARG_FLOAT4(6);
        float4 bm25_pivot = PG_GETARG_FLOAT4(7);
        int32 k = PG_GETARG_INT32(8);
        float4 initial_multiplier = PG_GETARG_FLOAT4(9);
        float4 max_multiplier = PG_GETARG_FLOAT4(10);
        float4 growth = PG_GETARG_FLOAT4(11);
        int64 stream_prefetch_row_cap_arg = (
            PG_NARGS() > 13 && !PG_ARGISNULL(13) ?
            PG_GETARG_INT64(13) :
            0
        );
        const char *scheduler_name = (
            PG_NARGS() > 12 && !PG_ARGISNULL(12) ?
            text_to_cstring(PG_GETARG_TEXT_PP(12)) :
            "adaptive_stable"
        );
        uint32 payload_page_count = 0;
        psql_bm25s_bm25v_source_union_result *result;

        if (stream_prefetch_row_cap_arg < 0)
        {
            ereport(
                ERROR,
                (errmsg("stream_prefetch_row_cap must be non-negative"))
            );
        }
        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);
        result = psql_bm25s_bm25v_index_query_source_union_result(
            index_oid,
            query_array,
            query_terms_array,
            field_names_array,
            field_weights_array,
            bm25_weight,
            vector_weight,
            bm25_pivot,
            k,
            initial_multiplier,
            max_multiplier,
            growth,
            psql_bm25s_bm25v_source_union_scheduler_parse(scheduler_name),
            (uint64_t) stream_prefetch_row_cap_arg,
            NULL,
            true,
            &payload_page_count
        );
        state = palloc0(sizeof(*state));
        state->result = *result;
        state->payload_page_count = payload_page_count;
        pfree(result);
        funcctx->user_fctx = state;

        if (get_call_result_type(fcinfo, NULL, &funcctx->tuple_desc) !=
            TYPEFUNC_COMPOSITE)
        {
            ereport(ERROR, (errmsg("could not resolve result record type")));
        }
        BlessTupleDesc(funcctx->tuple_desc);
        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();
    state = funcctx->user_fctx;
    if (!state->returned)
    {
        Datum values[99];
        bool nulls[99] = {false};
        HeapTuple tuple;
        psql_bm25s_bm25v_source_union_result *result = &state->result;

        values[0] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->generation_id,
            "generation_id"
        ));
        values[1] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->len,
            "result_count"
        ));
        values[2] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->exact_rerank_count,
            "exact_rerank_count"
        ));
        values[3] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->exact_score_evaluations,
            "exact_score_evaluations"
        ));
        values[4] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->vector_probe_score_evaluations,
            "vector_probe_score_evaluations"
        ));
        values[5] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_probe_score_evaluations,
            "bm25_probe_score_evaluations"
        ));
        values[6] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_skippable_probes,
            "bm25_bound_skippable_probes"
        ));
        values[7] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_skippable_score_evaluations,
            "bm25_bound_skippable_score_evaluations"
        ));
        values[8] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->expansions,
            "expansions"
        ));
        values[9] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->vector_source_count,
            "vector_source_count"
        ));
        values[10] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_source_count,
            "bm25_source_count"
        ));
        values[11] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->vector_order_count,
            "vector_order_count"
        ));
        values[12] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_order_count,
            "bm25_order_count"
        ));
        values[13] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->vector_scanned_rows,
            "vector_scanned_rows"
        ));
        values[14] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->vector_scan_ranges,
            "vector_scan_ranges"
        ));
        values[15] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->vector_label_matched_ranges,
            "vector_label_matched_ranges"
        ));
        values[16] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_touched_rows,
            "bm25_touched_rows"
        ));
        values[17] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->vector_candidate_count,
            "vector_candidate_count"
        ));
        values[18] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_candidate_count,
            "bm25_candidate_count"
        ));
        values[19] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->union_candidate_count,
            "union_candidate_count"
        ));
        values[20] = Float4GetDatum(result->final_vector_multiplier);
        values[21] = Float4GetDatum(result->final_bm25_multiplier);
        values[22] = CStringGetTextDatum(result->stop_reason);
        values[23] = Int32GetDatum((int32) state->payload_page_count);
        values[24] = Float8GetDatum(result->vector_source_ms);
        values[25] = Float8GetDatum(result->bm25_source_ms);
        values[26] = Float8GetDatum(result->score_source_setup_ms);
        values[27] = Float8GetDatum(result->adaptive_ms);
        values[28] = Float8GetDatum(result->score_source_vector_setup_ms);
        values[29] = Float8GetDatum(
            result->score_source_lexical_metadata_ms
        );
        values[30] = Float8GetDatum(result->score_source_lexical_lookup_ms);
        values[31] = Float8GetDatum(result->score_source_lexical_decode_ms);
        values[32] = Float8GetDatum(
            result->score_source_lexical_dense_build_ms
        );
        values[33] = Float8GetDatum(
            result->score_source_lexical_decode_alloc_ms
        );
        values[34] = Float8GetDatum(
            result->score_source_lexical_decode_payload_copy_ms
        );
        values[35] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->score_source_lexical_decode_posting_lists,
            "score_source_lexical_decode_posting_lists"
        ));
        values[36] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->score_source_lexical_decode_postings,
            "score_source_lexical_decode_postings"
        ));
        values[37] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->score_source_lexical_decode_payload_bytes,
            "score_source_lexical_decode_payload_bytes"
        ));
        values[38] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->score_source_payload_cache_hits,
            "score_source_payload_cache_hits"
        ));
        values[39] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->score_source_payload_cache_misses,
            "score_source_payload_cache_misses"
        ));
        values[40] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->vector_discarded_probe_score_evaluations,
            "vector_discarded_probe_score_evaluations"
        ));
        values[41] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_discarded_probe_score_evaluations,
            "bm25_discarded_probe_score_evaluations"
        ));
        values[42] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_tail_rows,
            "bm25_bound_tail_rows"
        ));
        values[43] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_cheap_safe_rows,
            "bm25_bound_cheap_safe_rows"
        ));
        values[44] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_cheap_threat_rows,
            "bm25_bound_cheap_threat_rows"
        ));
        values[45] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_safe_rows,
            "bm25_bound_vector_safe_rows"
        ));
        values[46] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_exact_safe_rows,
            "bm25_bound_exact_safe_rows"
        ));
        values[47] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_exact_threat_rows,
            "bm25_bound_exact_threat_rows"
        ));
        values[48] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_cache_hits,
            "bm25_bound_vector_upper_cache_hits"
        ));
        values[49] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_cache_misses,
            "bm25_bound_vector_upper_cache_misses"
        ));
        values[50] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_contiguous_ranges,
            "bm25_bound_vector_upper_contiguous_ranges"
        ));
        values[51] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_prefetch_batches,
            "bm25_bound_vector_upper_prefetch_batches"
        ));
        values[52] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_prefetch_rows,
            "bm25_bound_vector_upper_prefetch_rows"
        ));
        values[53] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_prefetch_unique_rows,
            "bm25_bound_vector_upper_prefetch_unique_rows"
        ));
        values[54] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_prefetch_duplicate_rows,
            "bm25_bound_vector_upper_prefetch_duplicate_rows"
        ));
        values[55] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_prefetch_contiguous_ranges,
            "bm25_bound_vector_upper_prefetch_contiguous_ranges"
        ));
        values[56] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_prefetch_span_rows,
            "bm25_bound_vector_upper_prefetch_span_rows"
        ));
        values[57] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_prefetch_range_reads,
            "bm25_bound_vector_upper_prefetch_range_reads"
        ));
        values[58] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_prefetch_range_read_rows,
            "bm25_bound_vector_upper_prefetch_range_read_rows"
        ));
        values[59] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_prefetch_range_overread_rows,
            "bm25_bound_vector_upper_prefetch_range_overread_rows"
        ));
        values[60] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_prefetch_field_term_rows,
            "bm25_bound_vector_upper_prefetch_field_term_rows"
        ));
        values[61] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_prefetch_field_term_unknown_rows,
            "bm25_bound_vector_upper_prefetch_field_term_unknown_rows"
        ));
        values[62] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_prefetch_field_term_unmatched_rows,
            "bm25_bound_vector_upper_prefetch_field_term_unmatched_rows"
        ));
        values[63] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_prefetch_field_term_multi_rows,
            "bm25_bound_vector_upper_prefetch_field_term_multi_rows"
        ));
        values[64] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_prefetch_field_term_label_hits,
            "bm25_bound_vector_upper_prefetch_field_term_label_hits"
        ));
        values[65] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_prefetch_field_term_distinct_labels,
            "bm25_bound_vector_upper_prefetch_field_term_distinct_labels"
        ));
        values[66] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_prefetch_field_term_proto_block_rows,
            "bm25_bound_vector_upper_prefetch_field_term_proto_block_rows"
        ));
        values[67] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_prefetch_field_term_proto_payload_blocks,
            "bm25_bound_vector_upper_prefetch_field_term_proto_payload_blocks"
        ));
        values[68] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_prefetch_field_term_proto_label_blocks,
            "bm25_bound_vector_upper_prefetch_field_term_proto_label_blocks"
        ));
        values[69] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_prefetch_field_term_proto_read_estimate,
            "bm25_bound_vector_upper_prefetch_field_term_proto_read_estimate"
        ));
        values[70] = Float8GetDatum(
            result->bm25_bound_vector_upper_prefetch_field_term_proto_read_gain
        );
        values[71] = Float8GetDatum(
            result->bm25_bound_vector_upper_prefetch_field_term_proto_storage_ratio
        );
        values[72] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_prefetch_field_term_stream_query_labels,
            "bm25_bound_vector_upper_prefetch_field_term_stream_query_labels"
        ));
        values[73] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_prefetch_field_term_stream_section_labels,
            "bm25_bound_vector_upper_prefetch_field_term_stream_section_labels"
        ));
        values[74] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_prefetch_field_term_stream_matched_labels,
            "bm25_bound_vector_upper_prefetch_field_term_stream_matched_labels"
        ));
        values[75] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_prefetch_field_term_stream_block_refs,
            "bm25_bound_vector_upper_prefetch_field_term_stream_block_refs"
        ));
        values[76] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_prefetch_field_term_stream_decoded_refs,
            "bm25_bound_vector_upper_prefetch_field_term_stream_decoded_refs"
        ));
        values[77] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_prefetch_field_term_stream_decoded_bytes,
            "bm25_bound_vector_upper_prefetch_field_term_stream_decoded_bytes"
        ));
        values[78] = Float8GetDatum(
            result->bm25_bound_vector_upper_prefetch_field_term_stream_decode_ms
        );
        values[79] = Float8GetDatum(
            result->bm25_bound_vector_upper_prefetch_ms
        );
        values[80] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_prefetch_field_term_stream_prefetched,
            "bm25_bound_vector_upper_prefetch_field_term_stream_prefetched"
        ));
        values[81] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_prefetch_field_term_stream_row_cap,
            "bm25_bound_vector_upper_prefetch_field_term_stream_row_cap"
        ));
        values[82] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_prefetch_field_term_stream_rows,
            "bm25_bound_vector_upper_prefetch_field_term_stream_rows"
        ));
        values[83] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_prefetch_field_term_stream_over_cap,
            "bm25_bound_vector_upper_prefetch_field_term_stream_over_cap"
        ));
        values[84] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_prefetch_gather_map_reads,
            "bm25_bound_vector_upper_prefetch_gather_map_reads"
        ));
        values[85] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->bm25_bound_vector_upper_prefetch_gather_record_reads,
            "bm25_bound_vector_upper_prefetch_gather_record_reads"
        ));
        values[86] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->source_union_probe_bound_checked_rows,
            "source_union_probe_bound_checked_rows"
        ));
        values[87] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->source_union_probe_bound_skipped_rows,
            "source_union_probe_bound_skipped_rows"
        ));
        values[88] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->source_union_probe_bound_vector_upper_cache_hits,
            "source_union_probe_bound_vector_upper_cache_hits"
        ));
        values[89] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->source_union_probe_bound_vector_upper_cache_misses,
            "source_union_probe_bound_vector_upper_cache_misses"
        ));
        values[90] = Float8GetDatum(result->source_union_probe_bound_ms);
        values[91] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->score_source_lexical_block_upper_enabled,
            "score_source_lexical_block_upper_enabled"
        ));
        values[92] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->score_source_lexical_block_upper_block_rows,
            "score_source_lexical_block_upper_block_rows"
        ));
        values[93] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->score_source_lexical_block_upper_block_count,
            "score_source_lexical_block_upper_block_count"
        ));
        values[94] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->score_source_lexical_block_upper_matched_labels,
            "score_source_lexical_block_upper_matched_labels"
        ));
        values[95] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->score_source_lexical_block_upper_refs,
            "score_source_lexical_block_upper_refs"
        ));
        values[96] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->score_source_lexical_block_upper_distinct_blocks,
            "score_source_lexical_block_upper_distinct_blocks"
        ));
        values[97] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->score_source_lexical_block_upper_source_order_checked_rows,
            "score_source_lexical_block_upper_source_order_checked_rows"
        ));
        values[98] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->score_source_lexical_block_upper_source_order_pruned_rows,
            "score_source_lexical_block_upper_source_order_pruned_rows"
        ));

        state->returned = true;
        tuple = heap_form_tuple(funcctx->tuple_desc, values, nulls);
        SRF_RETURN_NEXT(funcctx, HeapTupleGetDatum(tuple));
    }

    if (state->result.candidates != NULL)
    {
        pfree(state->result.candidates);
    }
    pfree(state);
    funcctx->user_fctx = NULL;
    SRF_RETURN_DONE(funcctx);
}

PGDLLEXPORT Datum
psql_bm25s_bm25v_index_query_fused(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    psql_bm25s_bm25v_fused_result *result;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        Oid index_oid = PG_GETARG_OID(0);
        ArrayType *query_array = PG_GETARG_ARRAYTYPE_P(1);
        ArrayType *node_upper_array = PG_GETARG_ARRAYTYPE_P(2);
        ArrayType *row_scores_array = PG_GETARG_ARRAYTYPE_P(3);
        float4 vector_weight = PG_GETARG_FLOAT4(4);
        int32 k = PG_GETARG_INT32(5);
        Relation indexRelation;
        psql_bm25s_bm25v_index_directory_page directory;
        psql_bm25s_bm25v_segment_view segment;
        psql_bm25s_bm25v_loaded_shard *shards;
        uint64_t shard_count;
        uint64_t node_count;
        float *query;
        float *node_bm25_upper;
        float *row_scores;
        psql_bm25s_bm25v_score_source score_source;
        double preload_shards_ms = 0.0;
        double upper_source_ms = 0.0;
        double score_source_setup_ms = 0.0;

        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);
        indexRelation = index_open(index_oid, AccessShareLock);
        psql_bm25s_bm25v_require_index_relation(indexRelation);
        segment = psql_bm25s_bm25v_read_index_visible_segment_header(
            indexRelation,
            &directory
        );
        query = psql_bm25s_bm25v_read_query_vector(
            query_array,
            segment.dimensions
        );
        /*
         * The fused diagnostic keeps query-local lexical upper metadata
         * outside the physical segment for now. Load the shard metadata once
         * here to validate the exact node count before reading the array.
         */
        shards = psql_bm25s_bm25v_load_fused_shards(
            indexRelation,
            &directory,
            &segment,
            query,
            NULL,
            0,
            true,
            &shard_count,
            &node_count
        );
        psql_bm25s_bm25v_free_fused_shards(shards, shard_count);
        node_bm25_upper = psql_bm25s_bm25v_read_real_array_exact(
            node_upper_array,
            node_count,
            "node_bm25_upper"
        );
        row_scores = psql_bm25s_bm25v_read_real_array_exact(
            row_scores_array,
            segment.base_records,
            "row_scores"
        );
        psql_bm25s_bm25v_score_source_init_array(
            &score_source,
            row_scores,
            segment.base_records
        );
        result = psql_bm25s_bm25v_scan_index_fused(
            indexRelation,
            &directory,
            &segment,
            query,
            NULL,
            0,
            node_bm25_upper,
            node_count,
            &score_source,
            vector_weight,
            k,
            false
        );
        result->preload_shards_ms = preload_shards_ms;
        result->upper_source_ms = upper_source_ms;
        result->score_source_setup_ms = score_source_setup_ms;
        index_close(indexRelation, AccessShareLock);
        pfree(query);
        pfree(node_bm25_upper);
        psql_bm25s_bm25v_score_source_finish(&score_source);
        pfree(row_scores);
        funcctx->user_fctx = result;

        if (get_call_result_type(fcinfo, NULL, &funcctx->tuple_desc) !=
            TYPEFUNC_COMPOSITE)
        {
            ereport(ERROR, (errmsg("could not resolve result record type")));
        }
        BlessTupleDesc(funcctx->tuple_desc);
        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();
    result = funcctx->user_fctx;
    if (result->pos < result->len)
    {
        Datum values[6];
        bool nulls[6] = {false};
        HeapTuple tuple;
        size_t pos = result->pos++;

        if (pos > (size_t) PG_INT32_MAX)
        {
            ereport(ERROR, (errmsg("BM25v result rank exceeds int4 range")));
        }
        values[0] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->candidates[pos].doc_id,
            "doc_id"
        ));
        values[1] = Int32GetDatum((int32) pos + 1);
        values[2] = Float4GetDatum(result->candidates[pos].score);
        values[3] = Float4GetDatum(result->frontier_upper);
        values[4] = Float4GetDatum(result->topk_threshold);
        values[5] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->generation_id,
            "generation_id"
        ));
        tuple = heap_form_tuple(funcctx->tuple_desc, values, nulls);
        SRF_RETURN_NEXT(funcctx, HeapTupleGetDatum(tuple));
    }

    if (result->candidates != NULL)
    {
        pfree(result->candidates);
    }
    pfree(result);
    funcctx->user_fctx = NULL;
    SRF_RETURN_DONE(funcctx);
}

PGDLLEXPORT Datum
psql_bm25s_bm25v_index_query_fused_explain(PG_FUNCTION_ARGS)
{
    FuncCallContext *funcctx;
    psql_bm25s_bm25v_fused_state *state;

    if (SRF_IS_FIRSTCALL())
    {
        MemoryContext oldcontext;
        Oid index_oid = PG_GETARG_OID(0);
        ArrayType *query_array = PG_GETARG_ARRAYTYPE_P(1);
        ArrayType *node_upper_array = PG_GETARG_ARRAYTYPE_P(2);
        ArrayType *row_scores_array = PG_GETARG_ARRAYTYPE_P(3);
        float4 vector_weight = PG_GETARG_FLOAT4(4);
        int32 k = PG_GETARG_INT32(5);
        Relation indexRelation;
        psql_bm25s_bm25v_index_directory_page directory;
        psql_bm25s_bm25v_segment_view segment;
        psql_bm25s_bm25v_loaded_shard *shards;
        psql_bm25s_bm25v_fused_result *result;
        uint64_t shard_count;
        uint64_t node_count;
        float *query;
        float *node_bm25_upper;
        float *row_scores;
        psql_bm25s_bm25v_score_source score_source;
        double preload_shards_ms;
        double upper_source_ms;
        double score_source_setup_ms;
        instr_time phase_start;

        funcctx = SRF_FIRSTCALL_INIT();
        oldcontext = MemoryContextSwitchTo(funcctx->multi_call_memory_ctx);
        indexRelation = index_open(index_oid, AccessShareLock);
        psql_bm25s_bm25v_require_index_relation(indexRelation);
        segment = psql_bm25s_bm25v_read_index_visible_segment_header(
            indexRelation,
            &directory
        );
        query = psql_bm25s_bm25v_read_query_vector(
            query_array,
            segment.dimensions
        );
        INSTR_TIME_SET_CURRENT(phase_start);
        shards = psql_bm25s_bm25v_load_fused_shards(
            indexRelation,
            &directory,
            &segment,
            query,
            NULL,
            0,
            true,
            &shard_count,
            &node_count
        );
        preload_shards_ms = psql_bm25s_bm25v_elapsed_ms(phase_start);
        psql_bm25s_bm25v_free_fused_shards(shards, shard_count);
        INSTR_TIME_SET_CURRENT(phase_start);
        node_bm25_upper = psql_bm25s_bm25v_read_real_array_exact(
            node_upper_array,
            node_count,
            "node_bm25_upper"
        );
        upper_source_ms = psql_bm25s_bm25v_elapsed_ms(phase_start);
        INSTR_TIME_SET_CURRENT(phase_start);
        row_scores = psql_bm25s_bm25v_read_real_array_exact(
            row_scores_array,
            segment.base_records,
            "row_scores"
        );
        psql_bm25s_bm25v_score_source_init_array(
            &score_source,
            row_scores,
            segment.base_records
        );
        score_source_setup_ms = psql_bm25s_bm25v_elapsed_ms(phase_start);
        result = psql_bm25s_bm25v_scan_index_fused(
            indexRelation,
            &directory,
            &segment,
            query,
            NULL,
            0,
            node_bm25_upper,
            node_count,
            &score_source,
            vector_weight,
            k,
            true
        );
        result->preload_shards_ms = preload_shards_ms;
        result->upper_source_ms = upper_source_ms;
        result->score_source_setup_ms = score_source_setup_ms;
        state = palloc0(sizeof(*state));
        state->result = *result;
        state->payload_page_count = directory.payload_page_count;
        state->path = "fused-frontier";
        index_close(indexRelation, AccessShareLock);
        pfree(query);
        pfree(node_bm25_upper);
        psql_bm25s_bm25v_score_source_finish(&score_source);
        pfree(row_scores);
        pfree(result);
        funcctx->user_fctx = state;

        if (get_call_result_type(fcinfo, NULL, &funcctx->tuple_desc) !=
            TYPEFUNC_COMPOSITE)
        {
            ereport(ERROR, (errmsg("could not resolve result record type")));
        }
        BlessTupleDesc(funcctx->tuple_desc);
        MemoryContextSwitchTo(oldcontext);
    }

    funcctx = SRF_PERCALL_SETUP();
    state = funcctx->user_fctx;
    if (!state->returned)
    {
        Datum values[31];
        bool nulls[31] = {false};
        HeapTuple tuple;
        psql_bm25s_bm25v_fused_result *result = &state->result;

        values[0] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->generation_id,
            "generation_id"
        ));
        values[1] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->scored_records,
            "scored_records"
        ));
        values[2] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->score_lookups,
            "score_lookups"
        ));
        values[3] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->nodes_popped,
            "nodes_popped"
        ));
        values[4] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->leaves_opened,
            "leaves_opened"
        ));
        values[5] = Float4GetDatum(result->frontier_upper);
        values[6] = Float4GetDatum(result->topk_threshold);
        values[7] = CStringGetTextDatum("index-relation");
        values[8] = CStringGetTextDatum(state->path);
        values[9] = CStringGetTextDatum(
            result->bound_certified ?
            "fused-bound-certified" : "all-nodes-scored"
        );
        values[10] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->shards_total,
            "shards_total"
        ));
        values[11] = Int64GetDatum(psql_bm25s_bm25v_i64(
            result->node_upper_count,
            "node_upper_count"
        ));
        values[12] = Int32GetDatum((int32) state->payload_page_count);
        psql_bm25s_bm25v_set_fused_explain_source_values(values, result);

        state->returned = true;
        tuple = heap_form_tuple(funcctx->tuple_desc, values, nulls);
        SRF_RETURN_NEXT(funcctx, HeapTupleGetDatum(tuple));
    }

    if (state->result.candidates != NULL)
    {
        pfree(state->result.candidates);
    }
    pfree(state);
    funcctx->user_fctx = NULL;
    SRF_RETURN_DONE(funcctx);
}
