-- generated release upgrade

CREATE FUNCTION psql_bm25s_bm25v_query(
    index_name regclass,
    query_vector real[],
    query_terms text[],
    field_names text[],
    field_weights real[],
    bm25_weight real DEFAULT 1.0,
    vector_weight real DEFAULT 1.0,
    top_k int4 DEFAULT 100
)
RETURNS TABLE(
    doc_id int8,
    ctid tid,
    rank int4,
    score real,
    bm25_score real,
    vector_score real,
    generation_id int8
)
LANGUAGE SQL STABLE STRICT PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
    SELECT doc_id, ctid, rank, score, bm25_score, vector_score, generation_id
    FROM psql_bm25s_bm25v_index_query_source_union(
        $1,
        $2,
        $3,
        $4,
        $5,
        $6,
        $7,
        8.0,
        $8,
        1.0,
        64.0,
        2.0,
        'source_aware_verify_scalar_bound',
        0
    )
$$;

CREATE FUNCTION psql_bm25s_bm25v_explain(
    index_name regclass,
    query_vector real[],
    query_terms text[],
    field_names text[],
    field_weights real[],
    bm25_weight real DEFAULT 1.0,
    vector_weight real DEFAULT 1.0,
    top_k int4 DEFAULT 100
)
RETURNS jsonb
LANGUAGE SQL STABLE STRICT PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
    SELECT to_jsonb(explain_row)
    FROM psql_bm25s_bm25v_index_query_source_union_explain(
        $1,
        $2,
        $3,
        $4,
        $5,
        $6,
        $7,
        8.0,
        $8,
        1.0,
        64.0,
        2.0,
        'source_aware_verify_scalar_bound',
        0
    ) AS explain_row
$$;
