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
