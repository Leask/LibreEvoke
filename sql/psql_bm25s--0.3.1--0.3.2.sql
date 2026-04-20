-- 0.3.2 adds the field-aware physical multicolumn retrieval surface
-- and makes user-facing search APIs consistently return hit rowsets.

DROP FUNCTION IF EXISTS psql_bm25s_search_fields(
    text[],
    regclass[],
    text,
    real[],
    int4,
    int4,
    real[],
    boolean,
    text[],
    boolean,
    boolean
);

DROP FUNCTION IF EXISTS psql_bm25s_search_fields(
    regclass[],
    text,
    real[],
    int4,
    int4,
    real[],
    boolean,
    text[],
    boolean,
    boolean
);

DROP FUNCTION IF EXISTS psql_bm25s_search_field_queries(
    psql_bm25s_field_query[],
    int4,
    int4,
    real[]
);

DROP FUNCTION IF EXISTS psql_bm25s_search_weighted_queries(
    psql_bm25s_weighted_query[],
    int4,
    int4,
    real[]
);

DROP FUNCTION IF EXISTS psql_bm25s_search_weighted_queries(
    psql_bm25s_weighted_query[],
    text,
    int4,
    int4,
    real[]
);

DO $$
BEGIN
    IF to_regtype('psql_bm25s_result') IS NOT NULL THEN
        EXECUTE $drop$
            DROP FUNCTION IF EXISTS psql_bm25s_fuse_results(
                psql_bm25s_result,
                real,
                psql_bm25s_result,
                real,
                int4
            )
        $drop$;
    END IF;
END;
$$;

DROP FUNCTION IF EXISTS psql_bm25s_search_result(
    psql_bm25s_prepared_query,
    int4,
    real[]
);

DROP FUNCTION IF EXISTS psql_bm25s_search_result(psql_bm25s_ranked_query);

DROP FUNCTION IF EXISTS psql_bm25s_search_result(
    regclass,
    text,
    int4,
    real[],
    boolean,
    text[],
    boolean,
    boolean
);

DROP FUNCTION IF EXISTS psql_bm25s_search(
    psql_bm25s_prepared_query,
    int4,
    real[]
);

DROP FUNCTION IF EXISTS psql_bm25s_search(psql_bm25s_ranked_query);

DROP FUNCTION IF EXISTS psql_bm25s_search(
    regclass,
    text,
    int4,
    real[],
    boolean,
    text[],
    boolean,
    boolean
);

DROP FUNCTION IF EXISTS psql_bm25s_hits(
    psql_bm25s_prepared_query,
    int4,
    real[]
);

DROP FUNCTION IF EXISTS psql_bm25s_hits(psql_bm25s_ranked_query);

DROP FUNCTION IF EXISTS psql_bm25s_hits(
    regclass,
    text,
    int4,
    real[],
    boolean,
    text[],
    boolean,
    boolean
);

DROP FUNCTION IF EXISTS psql_bm25s_query_hits(
    regclass,
    text,
    int4,
    real[],
    boolean,
    text[],
    boolean,
    boolean
);

DROP FUNCTION IF EXISTS psql_bm25s_search_prepared_query_result(
    psql_bm25s_prepared_query,
    int4,
    real[]
);

DROP FUNCTION IF EXISTS psql_bm25s_search_ids_result(
    regclass,
    int4[],
    int4,
    real[]
);

DROP FUNCTION IF EXISTS psql_bm25s_search_tokens_result(
    regclass,
    text[],
    int4,
    real[]
);

DROP FUNCTION IF EXISTS psql_bm25s_search_query_result(
    regclass,
    text,
    int4,
    real[]
);

DROP FUNCTION IF EXISTS psql_bm25s_search_query_result_cfg(
    regclass,
    text,
    int4,
    real[],
    boolean,
    text[],
    boolean,
    boolean
);

DROP TYPE IF EXISTS psql_bm25s_result;

DROP FUNCTION IF EXISTS psql_bm25s_match_query_tokens(
    text[],
    text,
    boolean,
    text[],
    boolean,
    boolean
);

DROP FUNCTION IF EXISTS psql_bm25s_match_query_tokens(
    varchar[],
    text,
    boolean,
    text[],
    boolean,
    boolean
);

DROP FUNCTION IF EXISTS psql_bm25s_score_query_tokens(
    text[],
    text,
    boolean,
    text[],
    boolean,
    boolean
);

DROP FUNCTION IF EXISTS psql_bm25s_score_query_tokens(
    varchar[],
    text,
    boolean,
    text[],
    boolean,
    boolean
);

DROP FUNCTION IF EXISTS psql_bm25s_search_query(
    regclass,
    text,
    int4,
    real[]
);

DROP FUNCTION IF EXISTS psql_bm25s_search_query_cfg(
    regclass,
    text,
    int4,
    real[],
    boolean,
    text[],
    boolean,
    boolean
);

CREATE FUNCTION psql_bm25s_search_query(
    index_name regclass,
    query_text text,
    k int4 DEFAULT 10,
    weight_mask real[] DEFAULT NULL,
    lowercase boolean DEFAULT NULL,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT NULL,
    fold_diacritics boolean DEFAULT NULL
)
RETURNS SETOF psql_bm25s_hit
AS 'MODULE_PATHNAME', 'psql_bm25s_search_query_cfg'
LANGUAGE C STABLE PARALLEL SAFE;

DROP FUNCTION IF EXISTS psql_bm25s_highlight_tokens(
    text[],
    text,
    text,
    text
);

DROP FUNCTION IF EXISTS psql_bm25s_highlight_tokens(
    varchar[],
    text,
    text,
    text
);

DROP FUNCTION IF EXISTS psql_bm25s_highlight_tokens(
    text,
    text,
    text,
    text
);

DROP FUNCTION IF EXISTS psql_bm25s_highlight_tokens(
    varchar,
    text,
    text,
    text
);

DROP FUNCTION IF EXISTS psql_bm25s_highlight_tokens_cfg(
    text[],
    text,
    text,
    text,
    boolean,
    text[],
    boolean,
    boolean
);

DROP FUNCTION IF EXISTS psql_bm25s_highlight_tokens_cfg(
    varchar[],
    text,
    text,
    text,
    boolean,
    text[],
    boolean,
    boolean
);

DROP FUNCTION IF EXISTS psql_bm25s_highlight_tokens_cfg(
    text,
    text,
    text,
    text,
    boolean,
    text[],
    boolean,
    boolean
);

DROP FUNCTION IF EXISTS psql_bm25s_highlight_tokens_cfg(
    varchar,
    text,
    text,
    text,
    boolean,
    text[],
    boolean,
    boolean
);

CREATE FUNCTION psql_bm25s_highlight_tokens(
    doc_tokens text[],
    query_text text,
    start_tag text DEFAULT '<b>',
    end_tag text DEFAULT '</b>',
    lowercase boolean DEFAULT false,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT false,
    fold_diacritics boolean DEFAULT false
)
RETURNS text
AS 'MODULE_PATHNAME', 'psql_bm25s_highlight_tokens_cfg'
LANGUAGE C IMMUTABLE PARALLEL SAFE;

CREATE FUNCTION psql_bm25s_highlight_tokens(
    doc_tokens varchar[],
    query_text text,
    start_tag text DEFAULT '<b>',
    end_tag text DEFAULT '</b>',
    lowercase boolean DEFAULT false,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT false,
    fold_diacritics boolean DEFAULT false
)
RETURNS text
AS 'MODULE_PATHNAME', 'psql_bm25s_highlight_tokens_cfg'
LANGUAGE C IMMUTABLE PARALLEL SAFE;

CREATE FUNCTION psql_bm25s_highlight_tokens(
    doc_text text,
    query_text text,
    start_tag text DEFAULT '<b>',
    end_tag text DEFAULT '</b>',
    lowercase boolean DEFAULT false,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT false,
    fold_diacritics boolean DEFAULT false
)
RETURNS text
LANGUAGE SQL IMMUTABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT psql_bm25s_highlight_tokens(
        psql_bm25s_tokenize_text($1, $5, $6, $7, $8),
        $2,
        $3,
        $4,
        $5,
        $6,
        $7,
        $8
    )
$$;

CREATE FUNCTION psql_bm25s_highlight_tokens(
    doc_text varchar,
    query_text text,
    start_tag text DEFAULT '<b>',
    end_tag text DEFAULT '</b>',
    lowercase boolean DEFAULT false,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT false,
    fold_diacritics boolean DEFAULT false
)
RETURNS text
LANGUAGE SQL IMMUTABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT psql_bm25s_highlight_tokens(
        psql_bm25s_tokenize_text($1::text, $5, $6, $7, $8),
        $2,
        $3,
        $4,
        $5,
        $6,
        $7,
        $8
    )
$$;

DROP FUNCTION IF EXISTS psql_bm25s_snippet_tokens(
    text[],
    text,
    int4,
    text,
    text
);

DROP FUNCTION IF EXISTS psql_bm25s_snippet_tokens(
    varchar[],
    text,
    int4,
    text,
    text
);

DROP FUNCTION IF EXISTS psql_bm25s_snippet_tokens(
    text,
    text,
    int4,
    text,
    text
);

DROP FUNCTION IF EXISTS psql_bm25s_snippet_tokens(
    varchar,
    text,
    int4,
    text,
    text
);

DROP FUNCTION IF EXISTS psql_bm25s_snippet_tokens_cfg(
    text[],
    text,
    int4,
    text,
    text,
    boolean,
    text[],
    boolean,
    boolean
);

DROP FUNCTION IF EXISTS psql_bm25s_snippet_tokens_cfg(
    varchar[],
    text,
    int4,
    text,
    text,
    boolean,
    text[],
    boolean,
    boolean
);

DROP FUNCTION IF EXISTS psql_bm25s_snippet_tokens_cfg(
    text,
    text,
    int4,
    text,
    text,
    boolean,
    text[],
    boolean,
    boolean
);

DROP FUNCTION IF EXISTS psql_bm25s_snippet_tokens_cfg(
    varchar,
    text,
    int4,
    text,
    text,
    boolean,
    text[],
    boolean,
    boolean
);

CREATE FUNCTION psql_bm25s_snippet_tokens(
    doc_tokens text[],
    query_text text,
    max_tokens int4 DEFAULT 24,
    start_tag text DEFAULT '<b>',
    end_tag text DEFAULT '</b>',
    lowercase boolean DEFAULT false,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT false,
    fold_diacritics boolean DEFAULT false
)
RETURNS text
AS 'MODULE_PATHNAME', 'psql_bm25s_snippet_tokens_cfg'
LANGUAGE C IMMUTABLE PARALLEL SAFE;

CREATE FUNCTION psql_bm25s_snippet_tokens(
    doc_tokens varchar[],
    query_text text,
    max_tokens int4 DEFAULT 24,
    start_tag text DEFAULT '<b>',
    end_tag text DEFAULT '</b>',
    lowercase boolean DEFAULT false,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT false,
    fold_diacritics boolean DEFAULT false
)
RETURNS text
AS 'MODULE_PATHNAME', 'psql_bm25s_snippet_tokens_cfg'
LANGUAGE C IMMUTABLE PARALLEL SAFE;

CREATE FUNCTION psql_bm25s_snippet_tokens(
    doc_text text,
    query_text text,
    max_tokens int4 DEFAULT 24,
    start_tag text DEFAULT '<b>',
    end_tag text DEFAULT '</b>',
    lowercase boolean DEFAULT false,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT false,
    fold_diacritics boolean DEFAULT false
)
RETURNS text
LANGUAGE SQL IMMUTABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT psql_bm25s_snippet_tokens(
        psql_bm25s_tokenize_text($1, $6, $7, $8, $9),
        $2,
        $3,
        $4,
        $5,
        $6,
        $7,
        $8,
        $9
    )
$$;

CREATE FUNCTION psql_bm25s_snippet_tokens(
    doc_text varchar,
    query_text text,
    max_tokens int4 DEFAULT 24,
    start_tag text DEFAULT '<b>',
    end_tag text DEFAULT '</b>',
    lowercase boolean DEFAULT false,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT false,
    fold_diacritics boolean DEFAULT false
)
RETURNS text
LANGUAGE SQL IMMUTABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT psql_bm25s_snippet_tokens(
        psql_bm25s_tokenize_text($1::text, $6, $7, $8, $9),
        $2,
        $3,
        $4,
        $5,
        $6,
        $7,
        $8,
        $9
    )
$$;

DROP FUNCTION IF EXISTS psql_bm25s_hybrid_fuse_candidates_sql_reference(
    psql_bm25s_hybrid_candidate[],
    int4,
    text,
    real,
    real
);

CREATE OR REPLACE FUNCTION psql_bm25s_hybrid_candidate(
    source_name text,
    ctid tid,
    raw_value real,
    source_rank int4,
    weight real DEFAULT 1.0,
    normalizer text DEFAULT 'identity',
    direction text DEFAULT 'higher_is_better'
)
RETURNS psql_bm25s_hybrid_candidate
LANGUAGE plpgsql IMMUTABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    normalized_normalizer text := lower(COALESCE($6, 'identity'));
    normalized_direction text := lower(COALESCE($7, 'higher_is_better'));
BEGIN
    IF normalized_normalizer NOT IN (
        'identity',
        'negative_distance',
        'inverse_distance',
        'minmax',
        'zscore',
        'rank'
    ) THEN
        RAISE EXCEPTION 'unsupported psql_bm25s hybrid normalizer: %',
            $6
            USING HINT = 'Use identity, negative_distance, inverse_distance, minmax, zscore, or rank.';
    END IF;
    IF normalized_direction NOT IN ('higher_is_better', 'lower_is_better') THEN
        RAISE EXCEPTION 'unsupported psql_bm25s hybrid direction: %',
            $7
            USING HINT = 'Use higher_is_better or lower_is_better.';
    END IF;
    RETURN ROW(
        COALESCE(NULLIF($1, ''), 'source'),
        $2,
        $3,
        $4,
        COALESCE($5, 1.0),
        normalized_normalizer,
        normalized_direction
    )::psql_bm25s_hybrid_candidate;
END;
$$;

DROP FUNCTION IF EXISTS psql_bm25s_hybrid_check_fusion(text);
DROP FUNCTION IF EXISTS psql_bm25s_hybrid_check_normalizer(text);
DROP FUNCTION IF EXISTS psql_bm25s_hybrid_check_direction(text);

DROP CAST IF EXISTS (psql_bm25s_index AS bytea);
DROP CAST IF EXISTS (bytea AS psql_bm25s_index);

DROP FUNCTION IF EXISTS psql_bm25s_describe(psql_bm25s_index);
DROP FUNCTION IF EXISTS psql_bm25s_index_value(regclass);
DROP FUNCTION IF EXISTS psql_bm25s_to_bytea(psql_bm25s_index);
DROP FUNCTION IF EXISTS psql_bm25s_from_bytea(bytea);
DROP FUNCTION IF EXISTS psql_bm25s_build_ids(
    jsonb,
    text,
    text,
    real,
    real,
    real,
    boolean
);
DROP FUNCTION IF EXISTS psql_bm25s_build_tokens(
    jsonb,
    text,
    text,
    real,
    real,
    real
);
DROP FUNCTION IF EXISTS psql_bm25s_num_docs(psql_bm25s_index);
DROP FUNCTION IF EXISTS psql_bm25s_vocab_size(psql_bm25s_index);
DROP FUNCTION IF EXISTS psql_bm25s_topk_ids(
    psql_bm25s_index,
    int4[],
    int4,
    boolean,
    real[]
);
DROP FUNCTION IF EXISTS psql_bm25s_topk_tokens(
    psql_bm25s_index,
    text[],
    int4,
    boolean,
    real[]
);

CREATE OR REPLACE FUNCTION psql_bm25s_fast_path_advice(index_name regclass)
RETURNS jsonb
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    WITH idx AS (
        SELECT
            am.amname AS access_method,
            i.indnatts AS indnatts,
            a.atttypid::regtype::text AS doc_type,
            EXISTS (
                SELECT 1
                FROM unnest(coalesce(idx.reloptions, ARRAY[]::text[])) AS opt
                WHERE opt = 'field_aware=true'
            ) AS field_aware
        FROM pg_class idx
        JOIN pg_index i
            ON i.indexrelid = idx.oid
        JOIN pg_am am
            ON am.oid = idx.relam
        LEFT JOIN pg_attribute a
            ON a.attrelid = idx.oid
           AND a.attnum = 1
           AND NOT a.attisdropped
        WHERE idx.oid = $1
    )
    SELECT CASE
        WHEN access_method <> 'psql_bm25s' THEN
            jsonb_build_object(
                'index_name', $1::text,
                'access_method', access_method,
                'doc_type', doc_type,
                'supports_plain_match', false,
                'supports_prepared_match', false,
                'supports_ordering', false,
                'supports_filtered_ranked', false,
                'canonical_api', NULL,
                'recommended_filter', NULL,
                'recommended_order', NULL,
                'notes', to_jsonb(ARRAY[
                    'Index does not use the psql_bm25s access method.'
                ]::text[])
            )
        WHEN indnatts > 1
            AND field_aware
            AND doc_type IN (
                'text[]',
                'character varying[]',
                'varchar[]',
                'text',
                'character varying',
                'varchar'
            ) THEN
            jsonb_build_object(
                'index_name', $1::text,
                'access_method', access_method,
                'doc_type', doc_type,
                'supports_plain_match', false,
                'supports_prepared_match', false,
                'supports_ordering', false,
                'supports_filtered_ranked', false,
                'canonical_api',
                    'psql_bm25s_search_field_tokens(index_name, query_tokens, field_names, weights, ...)',
                'recommended_filter', NULL,
                'recommended_order', NULL,
                'notes', to_jsonb(ARRAY[
                    'Field-aware physical indexes use field-scoped internal tokens.',
                    'Generic token and simple raw-query APIs search all fields with equal weight.',
                    'Use psql_bm25s_search_field_tokens(...) or psql_bm25s_search_fields_physical(...) for custom field weights.'
                ]::text[])
            )
        WHEN indnatts > 1
            AND doc_type IN ('text[]', 'character varying[]', 'varchar[]') THEN
            jsonb_build_object(
                'index_name', $1::text,
                'access_method', access_method,
                'doc_type', doc_type,
                'supports_plain_match', false,
                'supports_prepared_match', false,
                'supports_ordering', false,
                'supports_filtered_ranked', false,
                'canonical_api',
                    'psql_bm25s_search_tokens(index_name, query_tokens, ...)',
                'recommended_filter', NULL,
                'recommended_order', NULL,
                'notes', to_jsonb(ARRAY[
                    'Multicolumn fusion indexes use direct regclass retrieval APIs.',
                    '@@, @@@, and <=> are not exposed for multicolumn fusion indexes.',
                    'Use psql_bm25s_search_tokens(...) or psql_bm25s_search_query(...) for fused retrieval.'
                ]::text[])
            )
        WHEN indnatts > 1
            AND doc_type IN ('text', 'character varying', 'varchar') THEN
            jsonb_build_object(
                'index_name', $1::text,
                'access_method', access_method,
                'doc_type', doc_type,
                'supports_plain_match', false,
                'supports_prepared_match', false,
                'supports_ordering', false,
                'supports_filtered_ranked', false,
                'canonical_api',
                    'psql_bm25s_search_query(index_name, query_text, ...)',
                'recommended_filter', NULL,
                'recommended_order', NULL,
                'notes', to_jsonb(ARRAY[
                    'Scalar multicolumn fusion indexes use direct regclass retrieval APIs.',
                    '@@, @@@, and <=> are not exposed for multicolumn fusion indexes.',
                    'Each indexed scalar column is tokenized with the index text options before fusion.'
                ]::text[])
            )
        WHEN doc_type IN ('text[]', 'character varying[]', 'varchar[]') THEN
            jsonb_build_object(
                'index_name', $1::text,
                'access_method', access_method,
                'doc_type', doc_type,
                'supports_plain_match', true,
                'supports_prepared_match', true,
                'supports_ordering', true,
                'supports_filtered_ranked', true,
                'canonical_api',
                    'psql_bm25s_search_query(index_name, query_text, ...)',
                'recommended_filter',
                    'tokens @@@ psql_bm25s_query(index_name, query_text, ...)',
                'recommended_order',
                    'ORDER BY tokens <=> psql_bm25s_order_tokens(index_name, query_text, ...) ASC LIMIT k',
                'notes', to_jsonb(ARRAY[
                    '@@ is a boolean text predicate.',
                    '@@@ is the structured prepared-query predicate.',
                    '<=> aligns to BM25 ordering only when PostgreSQL uses a real psql_bm25s index scan.',
                    'For filtered ranked SQL, prefer @@@ plus psql_bm25s_order_tokens(index_name, query_text, ...).'
                ]::text[])
            )
        WHEN doc_type IN ('text', 'character varying', 'varchar') THEN
            jsonb_build_object(
                'index_name', $1::text,
                'access_method', access_method,
                'doc_type', doc_type,
                'supports_plain_match', true,
                'supports_prepared_match', true,
                'supports_ordering', true,
                'supports_filtered_ranked', true,
                'canonical_api',
                    'psql_bm25s_search_query(index_name, query_text, ...)',
                'recommended_filter',
                    'column @@@ psql_bm25s_query(index_name, query_text, ...)',
                'recommended_order',
                    'ORDER BY column <=> psql_bm25s_order_tokens(index_name, query_text, ...) ASC LIMIT k',
                'notes', to_jsonb(ARRAY[
                    '@@ is available for plain-text filtering on scalar text and varchar indexes.',
                    '@@@ is the structured prepared-query predicate and is preferred when text options matter.',
                    '<=> aligns to BM25 ordering only when PostgreSQL uses a real psql_bm25s index scan.',
                    'Outside a real index scan, scalar text and varchar operators use explicit query options, not hidden index reloptions.',
                    'psql_bm25s_query(index_name, ...) resolves omitted scalar text options from the named index reloptions.',
                    'When text options matter outside index scans, prefer psql_bm25s_match_query(...), psql_bm25s_score_query(...), or explicit psql_bm25s_query(...) and psql_bm25s_order_tokens(...).',
                    'Phrase and verified retrieval retokenize heap values with the index text options.'
                ]::text[])
            )
        WHEN doc_type IN ('integer[]', 'int4[]') THEN
            jsonb_build_object(
                'index_name', $1::text,
                'access_method', access_method,
                'doc_type', doc_type,
                'supports_plain_match', false,
                'supports_prepared_match', false,
                'supports_ordering', true,
                'supports_filtered_ranked', false,
                'canonical_api',
                    'psql_bm25s_search_ids(index_name, query_ids, ...)',
                'recommended_filter', NULL,
                'recommended_order',
                    'ORDER BY token_ids <=> query_ids ASC LIMIT k',
                'notes', to_jsonb(ARRAY[
                    'int4[] indexes only expose ordered retrieval through <=>.',
                    'No @@ or @@@ predicate operators are defined for int4[] indexes.',
                    'Use the ids rowset API for the clearest exact BM25 contract.'
                ]::text[])
            )
        ELSE
            jsonb_build_object(
                'index_name', $1::text,
                'access_method', access_method,
                'doc_type', doc_type,
                'supports_plain_match', false,
                'supports_prepared_match', false,
                'supports_ordering', false,
                'supports_filtered_ranked', false,
                'canonical_api', NULL,
                'recommended_filter', NULL,
                'recommended_order', NULL,
                'notes', to_jsonb(ARRAY[
                    'Unrecognized psql_bm25s index key type.'
                ]::text[])
            )
    END
    FROM idx
$$;

CREATE FUNCTION psql_bm25s_search_field_tokens(
    index_name regclass,
    query_tokens text[],
    field_names text[],
    weights real[] DEFAULT NULL,
    k int4 DEFAULT 10
)
RETURNS SETOF psql_bm25s_hit
AS 'MODULE_PATHNAME', 'psql_bm25s_search_field_tokens'
LANGUAGE C STABLE PARALLEL SAFE;

CREATE FUNCTION psql_bm25s_search_fields_physical(
    index_name regclass,
    query_text text,
    field_names text[],
    weights real[] DEFAULT NULL,
    k int4 DEFAULT 10
)
RETURNS SETOF psql_bm25s_hit
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT *
    FROM psql_bm25s_search_field_tokens(
        $1,
        psql_bm25s_order_tokens($1, $2),
        $3,
        $4,
        $5
    )
$$;

CREATE FUNCTION psql_bm25s_fuse_hits(
    left_hits psql_bm25s_hit[],
    left_weight real,
    right_hits psql_bm25s_hit[],
    right_weight real,
    k int4 DEFAULT NULL
)
RETURNS SETOF psql_bm25s_hit
LANGUAGE SQL IMMUTABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    WITH left_hits AS (
        SELECT
            (h).ctid AS ctid,
            (h).doc_id AS doc_id,
            (h).score::float8 * COALESCE($2, 1.0)::float8 AS score
        FROM unnest(COALESCE($1, ARRAY[]::psql_bm25s_hit[])) AS h
    ),
    right_hits AS (
        SELECT
            (h).ctid AS ctid,
            (h).doc_id AS doc_id,
            (h).score::float8 * COALESCE($4, 1.0)::float8 AS score
        FROM unnest(COALESCE($3, ARRAY[]::psql_bm25s_hit[])) AS h
    ),
    fused AS (
        SELECT
            ctid,
            MIN(doc_id) AS doc_id,
            SUM(score) AS score
        FROM (
            SELECT * FROM left_hits
            UNION ALL
            SELECT * FROM right_hits
        ) s
        GROUP BY ctid
    )
    SELECT ctid, doc_id, score::real
    FROM fused
    ORDER BY score DESC, ctid::text
    LIMIT COALESCE(
        $5,
        GREATEST(
            COALESCE(cardinality($1), 0),
            COALESCE(cardinality($3), 0)
        )
    )
$$;

CREATE FUNCTION psql_bm25s_fuse_hits(
    hits psql_bm25s_hit[],
    k int4 DEFAULT NULL
)
RETURNS SETOF psql_bm25s_hit
LANGUAGE SQL IMMUTABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT (h).ctid, (h).doc_id, (h).score
    FROM unnest(COALESCE($1, ARRAY[]::psql_bm25s_hit[])) AS h
    ORDER BY (h).score DESC, (h).ctid::text
    LIMIT COALESCE($2, COALESCE(cardinality($1), 0))
$$;

CREATE FUNCTION psql_bm25s_search_fields(
    field_names text[],
    index_names regclass[],
    query_text text,
    weights real[] DEFAULT NULL,
    k int4 DEFAULT 10,
    candidate_k int4 DEFAULT NULL,
    weight_mask real[] DEFAULT NULL,
    lowercase boolean DEFAULT NULL,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT NULL,
    fold_diacritics boolean DEFAULT NULL
)
RETURNS SETOF psql_bm25s_hit
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT *
    FROM psql_bm25s_search_field_queries(
        psql_bm25s_field_queries(
            $1,
            $2,
            $3,
            $4,
            $8,
            $9,
            $10,
            $11
        ),
        $5,
        $6,
        $7
    )
$$;

CREATE FUNCTION psql_bm25s_search_fields(
    index_names regclass[],
    query_text text,
    weights real[] DEFAULT NULL,
    k int4 DEFAULT 10,
    candidate_k int4 DEFAULT NULL,
    weight_mask real[] DEFAULT NULL,
    lowercase boolean DEFAULT NULL,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT NULL,
    fold_diacritics boolean DEFAULT NULL
)
RETURNS SETOF psql_bm25s_hit
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT *
    FROM psql_bm25s_search_weighted_queries(
        psql_bm25s_weighted_queries(
            $1,
            $2,
            $3,
            $7,
            $8,
            $9,
            $10
        ),
        $4,
        $5,
        $6
    )
$$;

CREATE FUNCTION psql_bm25s_search_field_queries(
    field_queries psql_bm25s_field_query[],
    k int4 DEFAULT 10,
    candidate_k int4 DEFAULT NULL,
    weight_mask real[] DEFAULT NULL
)
RETURNS SETOF psql_bm25s_hit
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT *
    FROM psql_bm25s_search_weighted_queries(
        COALESCE(
            ARRAY(
                SELECT (q).weighted_query
                FROM unnest(
                    COALESCE($1, ARRAY[]::psql_bm25s_field_query[])
                ) AS q
            ),
            ARRAY[]::psql_bm25s_weighted_query[]
        ),
        $2,
        $3,
        $4
    )
$$;

CREATE FUNCTION psql_bm25s_search_weighted_queries(
    weighted_queries psql_bm25s_weighted_query[],
    k int4 DEFAULT 10,
    candidate_k int4 DEFAULT NULL,
    weight_mask real[] DEFAULT NULL
)
RETURNS SETOF psql_bm25s_hit
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    WITH queries AS (
        SELECT
            (q).prepared_query AS prepared_query,
            COALESCE((q).weight, 1.0)::float8 AS weight
        FROM unnest(COALESCE($1, ARRAY[]::psql_bm25s_weighted_query[])) AS q
    ),
    hits AS (
        SELECT
            h.ctid,
            h.doc_id,
            h.score::float8 * q.weight AS score
        FROM queries q
        CROSS JOIN LATERAL psql_bm25s_search_prepared_query(
            q.prepared_query,
            COALESCE($3, $2),
            $4
        ) AS h
    ),
    fused AS (
        SELECT
            ctid,
            MIN(doc_id) AS doc_id,
            SUM(score) AS score
        FROM hits
        GROUP BY ctid
    )
    SELECT ctid, doc_id, score::real
    FROM fused
    ORDER BY score DESC, ctid::text
    LIMIT $2
$$;

CREATE FUNCTION psql_bm25s_search_weighted_queries(
    weighted_queries psql_bm25s_weighted_query[],
    query_text text,
    k int4 DEFAULT 10,
    candidate_k int4 DEFAULT NULL,
    weight_mask real[] DEFAULT NULL
)
RETURNS SETOF psql_bm25s_hit
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT *
    FROM psql_bm25s_search_weighted_queries(
        ARRAY(
            SELECT psql_bm25s_weighted_query(
                ((q).prepared_query).index_name,
                $2,
                (q).weight,
                ((q).prepared_query).lowercase,
                ((q).prepared_query).stopwords,
                ((q).prepared_query).stem_english,
                ((q).prepared_query).fold_diacritics
            )
            FROM unnest(
                COALESCE($1, ARRAY[]::psql_bm25s_weighted_query[])
            ) AS q
        ),
        $3,
        $4,
        $5
    )
$$;
