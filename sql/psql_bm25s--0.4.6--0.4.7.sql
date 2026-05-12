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
