CREATE TYPE psql_bm25s_prepared_query AS (
    index_name regclass,
    query_text text,
    lowercase boolean,
    stopwords text[],
    stem_english boolean,
    fold_diacritics boolean
);

CREATE FUNCTION psql_bm25s_prepare_query(
    index_name regclass,
    query_text text,
    lowercase boolean DEFAULT false,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT false,
    fold_diacritics boolean DEFAULT false
)
RETURNS psql_bm25s_prepared_query
LANGUAGE SQL IMMUTABLE PARALLEL SAFE
AS $$
    SELECT ROW($1, $2, $3, $4, $5, $6)::psql_bm25s_prepared_query
$$;

CREATE FUNCTION psql_bm25s_query(
    index_name regclass,
    query_text text,
    lowercase boolean DEFAULT false,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT false,
    fold_diacritics boolean DEFAULT false
)
RETURNS psql_bm25s_prepared_query
LANGUAGE SQL IMMUTABLE PARALLEL SAFE
AS $$
    SELECT psql_bm25s_prepare_query($1, $2, $3, $4, $5, $6)
$$;

CREATE FUNCTION psql_bm25s_fast_path_advice(index_name regclass)
RETURNS jsonb
LANGUAGE SQL STABLE PARALLEL SAFE
AS $$
    WITH idx AS (
        SELECT
            am.amname AS access_method,
            a.atttypid::regtype::text AS doc_type
        FROM pg_class idx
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
        WHEN doc_type = 'text[]' THEN
            jsonb_build_object(
                'index_name', $1::text,
                'access_method', access_method,
                'doc_type', doc_type,
                'supports_plain_match', true,
                'supports_prepared_match', true,
                'supports_ordering', true,
                'supports_filtered_ranked', true,
                'canonical_api',
                    'psql_bm25s_search_result(index_name, query_text, ...)',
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
                    'psql_bm25s_search_ids_result(index_name, query_ids, ...)',
                'recommended_filter', NULL,
                'recommended_order',
                    'ORDER BY token_ids <=> query_ids ASC LIMIT k',
                'notes', to_jsonb(ARRAY[
                    'int4[] indexes only expose ordered retrieval through <=>.',
                    'No @@ or @@@ predicate operators are defined for int4[] indexes.',
                    'Use the ids result API for the clearest exact BM25 contract.'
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

CREATE FUNCTION psql_bm25s_search_prepared_query(
    prepared_query psql_bm25s_prepared_query,
    k int4 DEFAULT 10,
    weight_mask real[] DEFAULT NULL
)
RETURNS SETOF psql_bm25s_hit
LANGUAGE SQL STABLE PARALLEL SAFE
AS $$
    SELECT *
    FROM psql_bm25s_search_query_cfg(
        ($1).index_name,
        ($1).query_text,
        $2,
        $3,
        ($1).lowercase,
        ($1).stopwords,
        ($1).stem_english,
        ($1).fold_diacritics
    )
$$;

CREATE FUNCTION psql_bm25s_search(
    prepared_query psql_bm25s_prepared_query,
    k int4 DEFAULT 10,
    weight_mask real[] DEFAULT NULL
)
RETURNS SETOF psql_bm25s_hit
LANGUAGE SQL STABLE PARALLEL SAFE
AS $$
    SELECT *
    FROM psql_bm25s_search_prepared_query($1, $2, $3)
$$;

CREATE FUNCTION psql_bm25s_search(
    index_name regclass,
    query_text text,
    k int4 DEFAULT 10,
    weight_mask real[] DEFAULT NULL,
    lowercase boolean DEFAULT false,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT false,
    fold_diacritics boolean DEFAULT false
)
RETURNS SETOF psql_bm25s_hit
LANGUAGE SQL STABLE PARALLEL SAFE
AS $$
    SELECT *
    FROM psql_bm25s_query_hits($1, $2, $3, $4, $5, $6, $7, $8)
$$;

CREATE FUNCTION psql_bm25s_order_tokens(
    prepared_query psql_bm25s_prepared_query
)
RETURNS text[]
LANGUAGE SQL IMMUTABLE STRICT PARALLEL SAFE
AS $$
    SELECT psql_bm25s_tokenize_text(
        ($1).query_text,
        ($1).lowercase,
        ($1).stopwords,
        ($1).stem_english,
        ($1).fold_diacritics
    )
$$;

CREATE FUNCTION psql_bm25s_order_tokens(
    index_name regclass,
    query_text text,
    lowercase boolean DEFAULT false,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT false,
    fold_diacritics boolean DEFAULT false
)
RETURNS text[]
LANGUAGE SQL IMMUTABLE PARALLEL SAFE
AS $$
    SELECT psql_bm25s_order_tokens(
        psql_bm25s_query($1, $2, $3, $4, $5, $6)
    )
$$;

CREATE FUNCTION psql_bm25s_hits(
    prepared_query psql_bm25s_prepared_query,
    k int4 DEFAULT 10,
    weight_mask real[] DEFAULT NULL
)
RETURNS SETOF psql_bm25s_hit
LANGUAGE SQL STABLE PARALLEL SAFE
AS $$
    SELECT *
    FROM psql_bm25s_search_prepared_query($1, $2, $3)
$$;

CREATE FUNCTION psql_bm25s_hits(
    index_name regclass,
    query_text text,
    k int4 DEFAULT 10,
    weight_mask real[] DEFAULT NULL,
    lowercase boolean DEFAULT false,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT false,
    fold_diacritics boolean DEFAULT false
)
RETURNS SETOF psql_bm25s_hit
LANGUAGE SQL STABLE PARALLEL SAFE
AS $$
    SELECT *
    FROM psql_bm25s_query_hits($1, $2, $3, $4, $5, $6, $7, $8)
$$;

CREATE FUNCTION psql_bm25s_query_hits(
    index_name regclass,
    query_text text,
    k int4 DEFAULT 10,
    weight_mask real[] DEFAULT NULL,
    lowercase boolean DEFAULT false,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT false,
    fold_diacritics boolean DEFAULT false
)
RETURNS SETOF psql_bm25s_hit
LANGUAGE SQL STABLE PARALLEL SAFE
AS $$
    SELECT *
    FROM psql_bm25s_search_query_cfg(
        $1,
        $2,
        $3,
        $4,
        $5,
        $6,
        $7,
        $8
    )
$$;

CREATE FUNCTION psql_bm25s_search_prepared_query_result(
    prepared_query psql_bm25s_prepared_query,
    k int4 DEFAULT 10,
    weight_mask real[] DEFAULT NULL
)
RETURNS psql_bm25s_result
LANGUAGE SQL STABLE PARALLEL SAFE
AS $$
    SELECT psql_bm25s_search_query_result_cfg(
        ($1).index_name,
        ($1).query_text,
        $2,
        $3,
        ($1).lowercase,
        ($1).stopwords,
        ($1).stem_english,
        ($1).fold_diacritics
    )
$$;

CREATE FUNCTION psql_bm25s_search_result(
    prepared_query psql_bm25s_prepared_query,
    k int4 DEFAULT 10,
    weight_mask real[] DEFAULT NULL
)
RETURNS psql_bm25s_result
LANGUAGE SQL STABLE PARALLEL SAFE
AS $$
    SELECT psql_bm25s_search_prepared_query_result($1, $2, $3)
$$;

CREATE FUNCTION psql_bm25s_search_result(
    index_name regclass,
    query_text text,
    k int4 DEFAULT 10,
    weight_mask real[] DEFAULT NULL,
    lowercase boolean DEFAULT false,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT false,
    fold_diacritics boolean DEFAULT false
)
RETURNS psql_bm25s_result
LANGUAGE SQL STABLE PARALLEL SAFE
AS $$
    SELECT psql_bm25s_search_query_result_cfg(
        $1,
        $2,
        $3,
        $4,
        $5,
        $6,
        $7,
        $8
    )
$$;

CREATE FUNCTION psql_bm25s_match_prepared_query(
    doc_tokens text[],
    prepared_query psql_bm25s_prepared_query
)
RETURNS boolean
LANGUAGE SQL IMMUTABLE STRICT PARALLEL SAFE
AS $$
    SELECT psql_bm25s_match_query_tokens(
        $1,
        ($2).query_text,
        ($2).lowercase,
        ($2).stopwords,
        ($2).stem_english,
        ($2).fold_diacritics
    )
$$;

CREATE FUNCTION psql_bm25s_match_query(
    doc_tokens text[],
    index_name regclass,
    query_text text,
    lowercase boolean DEFAULT false,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT false,
    fold_diacritics boolean DEFAULT false
)
RETURNS boolean
LANGUAGE SQL IMMUTABLE PARALLEL SAFE
AS $$
    SELECT psql_bm25s_match_prepared_query(
        $1,
        psql_bm25s_query($2, $3, $4, $5, $6, $7)
    )
$$;

CREATE FUNCTION psql_bm25s_match_prepared_query_op(
    doc_tokens text[],
    prepared_query psql_bm25s_prepared_query
)
RETURNS boolean
AS 'MODULE_PATHNAME', 'psql_bm25s_match_prepared_query_op'
LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

CREATE OPERATOR @@@ (
    LEFTARG = text[],
    RIGHTARG = psql_bm25s_prepared_query,
    PROCEDURE = psql_bm25s_match_prepared_query_op
);

ALTER OPERATOR FAMILY psql_bm25s_text_array_ops USING psql_bm25s
    ADD OPERATOR 1 @@@ (text[], psql_bm25s_prepared_query);

CREATE FUNCTION psql_bm25s_score_query_tokens(
    doc_tokens text[],
    query_text text,
    lowercase boolean DEFAULT false,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT false,
    fold_diacritics boolean DEFAULT false
)
RETURNS float8
LANGUAGE SQL IMMUTABLE PARALLEL SAFE
AS $$
    WITH query_tokens AS (
        SELECT psql_bm25s_tokenize_text($2, $3, $4, $5, $6) AS tokens
    )
    SELECT CASE
        WHEN COALESCE(array_ndims($1), 0) <> 1 THEN 0::float8
        WHEN COALESCE(array_ndims(tokens), 0) <> 1 THEN 0::float8
        ELSE -psql_bm25s_score_tokens_op($1, tokens)
    END
    FROM query_tokens
$$;

CREATE FUNCTION psql_bm25s_score_prepared_query(
    doc_tokens text[],
    prepared_query psql_bm25s_prepared_query
)
RETURNS float8
LANGUAGE SQL IMMUTABLE STRICT PARALLEL SAFE
AS $$
    SELECT psql_bm25s_score_query_tokens(
        $1,
        ($2).query_text,
        ($2).lowercase,
        ($2).stopwords,
        ($2).stem_english,
        ($2).fold_diacritics
    )
$$;

CREATE FUNCTION psql_bm25s_score_query(
    doc_tokens text[],
    index_name regclass,
    query_text text,
    lowercase boolean DEFAULT false,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT false,
    fold_diacritics boolean DEFAULT false
)
RETURNS float8
LANGUAGE SQL IMMUTABLE PARALLEL SAFE
AS $$
    SELECT psql_bm25s_score_prepared_query(
        $1,
        psql_bm25s_query($2, $3, $4, $5, $6, $7)
    )
$$;
