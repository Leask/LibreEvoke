CREATE FUNCTION psql_bm25s_sae_block_max_query(
    payload bytea,
    query_filter text DEFAULT NULL,
    doc_tids tid[] DEFAULT NULL
)
RETURNS TABLE(
    query_id text,
    rank int4,
    ctid tid,
    doc_ord int4,
    document_id text,
    score float8,
    opened_blocks int4,
    opened_docs int4,
    scored_docs int4,
    block_entry_visits int8,
    block_entry_binary_steps int8,
    posting_slice_hits int8,
    decoded_postings int8,
    memory_bytes int8
)
AS 'MODULE_PATHNAME', 'psql_bm25s_sae_block_max_query'
LANGUAGE C STABLE PARALLEL SAFE;

COMMENT ON FUNCTION psql_bm25s_sae_block_max_query(bytea, text, tid[]) IS
'Experimental read-only SAE block-max payload traversal for native-index research.';

CREATE FUNCTION psql_bm25s_sae_block_max_query_generation(
    generation bytea,
    query_dims int4[],
    query_weights real[],
    k int4 DEFAULT 100,
    doc_tids tid[] DEFAULT NULL
)
RETURNS TABLE(
    rank int4,
    ctid tid,
    doc_ord int4,
    score float8,
    opened_blocks int4,
    opened_docs int4,
    scored_docs int4,
    block_entry_visits int8,
    block_entry_binary_steps int8,
    posting_slice_hits int8,
    decoded_postings int8,
    memory_bytes int8
)
AS 'MODULE_PATHNAME', 'psql_bm25s_sae_block_max_query_generation'
LANGUAGE C STABLE PARALLEL SAFE;

COMMENT ON FUNCTION psql_bm25s_sae_block_max_query_generation(
    bytea,
    int4[],
    real[],
    int4,
    tid[]
) IS
'Experimental compact read-only SAE generation traversal with runtime query dimensions.';

CREATE FUNCTION psql_bm25s_sae_candidate_rerank_generation(
    generation bytea,
    query_dims int4[],
    query_weights real[],
    k int4 DEFAULT 100,
    active_dims int4 DEFAULT 12,
    postings_per_dim int4 DEFAULT 32,
    doc_tids tid[] DEFAULT NULL
)
RETURNS TABLE(
    rank int4,
    ctid tid,
    doc_ord int4,
    score float8,
    selected_terms int4,
    candidate_docs int4,
    scored_docs int4,
    generator_entry_visits int8,
    generator_decoded_postings int8,
    candidate_postings int8,
    rerank_binary_steps int8,
    rerank_slice_hits int8,
    rerank_score_terms int8,
    rerank_doc_terms int8,
    memory_bytes int8
)
AS 'MODULE_PATHNAME', 'psql_bm25s_sae_candidate_rerank_generation'
LANGUAGE C STABLE PARALLEL SAFE;

COMMENT ON FUNCTION psql_bm25s_sae_candidate_rerank_generation(
    bytea,
    int4[],
    real[],
    int4,
    int4,
    int4,
    tid[]
) IS
'Experimental read-only SAE v4 impact-head candidate generation with exact doc-vector rerank.';

CREATE FUNCTION psql_bm25s_evidence_atom_query(
    generation bytea,
    query_atoms int4[],
    query_weights real[],
    k int4 DEFAULT 100,
    doc_tids tid[] DEFAULT NULL
)
RETURNS TABLE(
    rank int4,
    ctid tid,
    doc_ord int4,
    score float8,
    selected_terms int4,
    candidate_docs int4,
    scored_docs int4,
    generator_entry_visits int8,
    generator_decoded_postings int8,
    candidate_postings int8,
    rerank_binary_steps int8,
    rerank_slice_hits int8,
    rerank_score_terms int8,
    rerank_doc_terms int8,
    memory_bytes int8
)
AS 'MODULE_PATHNAME', 'psql_bm25s_evidence_atom_query'
LANGUAGE C STABLE PARALLEL SAFE;

COMMENT ON FUNCTION psql_bm25s_evidence_atom_query(
    bytea,
    int4[],
    real[],
    int4,
    tid[]
) IS
'Experimental read-only EATMH001 evidence-atom payload query with impact-head candidate generation and exact doc-row rerank.';

CREATE FUNCTION psql_bm25s_unified_payload_query(
    payload bytea,
    query_filter text DEFAULT NULL,
    doc_tids tid[] DEFAULT NULL
)
RETURNS TABLE(
    query_id text,
    rank int4,
    ctid tid,
    doc_ord int4,
    score float8,
    selected_sae_terms int4,
    bm25_terms int4,
    sae_candidate_docs int4,
    bm25_candidate_docs int4,
    candidate_overlap_docs int4,
    candidate_docs int4,
    scored_docs int4,
    sae_postings int8,
    bm25_postings int8,
    bm25_docs_touched int8,
    rerank_doc_terms int8,
    rerank_score_terms int8,
    memory_bytes int8
)
AS 'MODULE_PATHNAME', 'psql_bm25s_unified_payload_query'
LANGUAGE C STABLE PARALLEL SAFE;

COMMENT ON FUNCTION psql_bm25s_unified_payload_query(bytea, text, tid[]) IS
'Experimental read-only unified BM25+SAE payload query with shared candidate generation and doc-vector rerank.';

CREATE FUNCTION psql_bm25s_sae_generation_create_table(
    schema_name text,
    table_name text
)
RETURNS void
AS 'MODULE_PATHNAME', 'psql_bm25s_sae_generation_create_table'
LANGUAGE C VOLATILE;

COMMENT ON FUNCTION psql_bm25s_sae_generation_create_table(text, text) IS
'Create the experimental read-only SAE resident generation table contract.';

CREATE FUNCTION psql_bm25s_sae_generation_upsert(
    generation_table regclass,
    generation_id text,
    generation bytea,
    metadata jsonb DEFAULT '{}'::jsonb
)
RETURNS void
AS 'MODULE_PATHNAME', 'psql_bm25s_sae_generation_upsert'
LANGUAGE C VOLATILE;

COMMENT ON FUNCTION psql_bm25s_sae_generation_upsert(
    regclass,
    text,
    bytea,
    jsonb
) IS
'Insert or replace an experimental SAE resident generation payload.';

CREATE FUNCTION psql_bm25s_sae_generation_delete(
    generation_table regclass,
    generation_id text
)
RETURNS boolean
AS 'MODULE_PATHNAME', 'psql_bm25s_sae_generation_delete'
LANGUAGE C VOLATILE;

COMMENT ON FUNCTION psql_bm25s_sae_generation_delete(regclass, text) IS
'Delete an experimental SAE resident generation payload by id.';

CREATE FUNCTION psql_bm25s_sae_generation_list(
    generation_table regclass
)
RETURNS TABLE(
    generation_id text,
    generation_bytes int8,
    metadata jsonb,
    created_at timestamptz
)
AS 'MODULE_PATHNAME', 'psql_bm25s_sae_generation_list'
LANGUAGE C STABLE;

COMMENT ON FUNCTION psql_bm25s_sae_generation_list(regclass) IS
'List experimental SAE resident generations and metadata.';

CREATE FUNCTION psql_bm25s_sae_generation_cache_clear()
RETURNS void
AS 'MODULE_PATHNAME', 'psql_bm25s_sae_generation_cache_clear'
LANGUAGE C VOLATILE;

COMMENT ON FUNCTION psql_bm25s_sae_generation_cache_clear() IS
'Clear the backend-local parsed SAE/evidence generation cache.';

CREATE FUNCTION psql_bm25s_sae_generation_cache_state()
RETURNS TABLE(
    relation_oid oid,
    generation_id text,
    payload_kind text,
    revision text,
    memory_bytes int8,
    hits int8,
    doc_count int4
)
AS 'MODULE_PATHNAME', 'psql_bm25s_sae_generation_cache_state'
LANGUAGE C STABLE;

COMMENT ON FUNCTION psql_bm25s_sae_generation_cache_state() IS
'Inspect the backend-local parsed SAE/evidence generation cache.';

CREATE FUNCTION psql_bm25s_sae_block_max_query_generation_by_id(
    generation_table regclass,
    generation_id text,
    query_dims int4[],
    query_weights real[],
    k int4 DEFAULT 100,
    doc_tids tid[] DEFAULT NULL
)
RETURNS TABLE(
    rank int4,
    ctid tid,
    doc_ord int4,
    score float8,
    opened_blocks int4,
    opened_docs int4,
    scored_docs int4,
    block_entry_visits int8,
    block_entry_binary_steps int8,
    posting_slice_hits int8,
    decoded_postings int8,
    memory_bytes int8
)
AS 'MODULE_PATHNAME', 'psql_bm25s_sae_block_max_query_generation_by_id'
LANGUAGE C STABLE PARALLEL SAFE;

COMMENT ON FUNCTION psql_bm25s_sae_block_max_query_generation_by_id(
    regclass,
    text,
    int4[],
    real[],
    int4,
    tid[]
) IS
'Query an experimental SAE resident generation payload by id.';

CREATE FUNCTION psql_bm25s_sae_candidate_rerank_generation_by_id(
    generation_table regclass,
    generation_id text,
    query_dims int4[],
    query_weights real[],
    k int4 DEFAULT 100,
    active_dims int4 DEFAULT 12,
    postings_per_dim int4 DEFAULT 32,
    doc_tids tid[] DEFAULT NULL
)
RETURNS TABLE(
    rank int4,
    ctid tid,
    doc_ord int4,
    score float8,
    selected_terms int4,
    candidate_docs int4,
    scored_docs int4,
    generator_entry_visits int8,
    generator_decoded_postings int8,
    candidate_postings int8,
    rerank_binary_steps int8,
    rerank_slice_hits int8,
    rerank_score_terms int8,
    rerank_doc_terms int8,
    memory_bytes int8
)
AS 'MODULE_PATHNAME', 'psql_bm25s_sae_candidate_rerank_generation_by_id'
LANGUAGE C STABLE PARALLEL SAFE;

COMMENT ON FUNCTION psql_bm25s_sae_candidate_rerank_generation_by_id(
    regclass,
    text,
    int4[],
    real[],
    int4,
    int4,
    int4,
    tid[]
) IS
'Query an experimental SAE v4 candidate-rerank resident payload by id.';

CREATE FUNCTION psql_bm25s_evidence_atom_query_by_id(
    generation_table regclass,
    generation_id text,
    query_atoms int4[],
    query_weights real[],
    k int4 DEFAULT 100,
    doc_tids tid[] DEFAULT NULL
)
RETURNS TABLE(
    rank int4,
    ctid tid,
    doc_ord int4,
    score float8,
    selected_terms int4,
    candidate_docs int4,
    scored_docs int4,
    generator_entry_visits int8,
    generator_decoded_postings int8,
    candidate_postings int8,
    rerank_binary_steps int8,
    rerank_slice_hits int8,
    rerank_score_terms int8,
    rerank_doc_terms int8,
    memory_bytes int8
)
AS 'MODULE_PATHNAME', 'psql_bm25s_evidence_atom_query_by_id'
LANGUAGE C STABLE PARALLEL SAFE;

COMMENT ON FUNCTION psql_bm25s_evidence_atom_query_by_id(
    regclass,
    text,
    int4[],
    real[],
    int4,
    tid[]
) IS
'Query an experimental EATMH001 evidence-atom resident payload by id.';

CREATE FUNCTION psql_bm25s_unified_payload_query_by_id(
    generation_table regclass,
    generation_id text,
    query_filter text DEFAULT NULL,
    doc_tids tid[] DEFAULT NULL
)
RETURNS TABLE(
    query_id text,
    rank int4,
    ctid tid,
    doc_ord int4,
    score float8,
    selected_sae_terms int4,
    bm25_terms int4,
    sae_candidate_docs int4,
    bm25_candidate_docs int4,
    candidate_overlap_docs int4,
    candidate_docs int4,
    scored_docs int4,
    sae_postings int8,
    bm25_postings int8,
    bm25_docs_touched int8,
    rerank_doc_terms int8,
    rerank_score_terms int8,
    memory_bytes int8
)
AS 'MODULE_PATHNAME', 'psql_bm25s_unified_payload_query_by_id'
LANGUAGE C STABLE PARALLEL SAFE;

COMMENT ON FUNCTION psql_bm25s_unified_payload_query_by_id(
    regclass,
    text,
    text,
    tid[]
) IS
'Query an experimental unified BM25+SAE resident payload by id.';

CREATE FUNCTION psql_bm25s_sae_readonly_index_query(
    generation_table regclass,
    index_id text,
    query_dims int4[],
    query_weights real[],
    k int4 DEFAULT 100,
    doc_tids tid[] DEFAULT NULL
)
RETURNS TABLE(
    rank int4,
    ctid tid,
    doc_ord int4,
    score float8,
    opened_blocks int4,
    opened_docs int4,
    scored_docs int4,
    block_entry_visits int8,
    block_entry_binary_steps int8,
    posting_slice_hits int8,
    decoded_postings int8,
    memory_bytes int8
)
AS 'MODULE_PATHNAME', 'psql_bm25s_sae_block_max_query_generation_by_id'
LANGUAGE C STABLE PARALLEL SAFE;

COMMENT ON FUNCTION psql_bm25s_sae_readonly_index_query(
    regclass,
    text,
    int4[],
    real[],
    int4,
    tid[]
) IS
'Read-only native-index facade over an experimental SAE resident generation.';

CREATE FUNCTION psql_bm25s_sae_readonly_index_candidate_query(
    generation_table regclass,
    index_id text,
    query_dims int4[],
    query_weights real[],
    k int4 DEFAULT 100,
    active_dims int4 DEFAULT 12,
    postings_per_dim int4 DEFAULT 32,
    doc_tids tid[] DEFAULT NULL
)
RETURNS TABLE(
    rank int4,
    ctid tid,
    doc_ord int4,
    score float8,
    selected_terms int4,
    candidate_docs int4,
    scored_docs int4,
    generator_entry_visits int8,
    generator_decoded_postings int8,
    candidate_postings int8,
    rerank_binary_steps int8,
    rerank_slice_hits int8,
    rerank_score_terms int8,
    rerank_doc_terms int8,
    memory_bytes int8
)
AS 'MODULE_PATHNAME', 'psql_bm25s_sae_candidate_rerank_generation_by_id'
LANGUAGE C STABLE PARALLEL SAFE;

COMMENT ON FUNCTION psql_bm25s_sae_readonly_index_candidate_query(
    regclass,
    text,
    int4[],
    real[],
    int4,
    int4,
    int4,
    tid[]
) IS
'Read-only native-index facade over an experimental SAE v4 candidate-rerank generation.';
