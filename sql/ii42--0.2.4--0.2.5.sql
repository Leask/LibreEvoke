DROP FUNCTION ii42_search(
    regclass,
    text,
    int4,
    real[],
    boolean,
    text[],
    boolean,
    boolean
);

DROP FUNCTION ii42_search(
    regclass,
    text,
    text[],
    real[],
    int4
);

CREATE FUNCTION ii42_search(index_name regclass, query_text text)
RETURNS real
AS 'MODULE_PATHNAME', 'ii42_search_marker'
LANGUAGE C VOLATILE STRICT PARALLEL UNSAFE
COST 1000000;

COMMENT ON FUNCTION ii42_search(regclass, text) IS
$ii42_comment$
Two-argument planner marker for natural II42 ranked SQL. It fails closed unless
a planner-native II42 CustomScan owns execution; it never performs row-local
scoring or falls back to a different ranking definition. Explicit-hit search
uses an overload with a required k argument.
$ii42_comment$;

CREATE FUNCTION ii42_search(
    index_name regclass,
    query_text text,
    k int4,
    weight_mask real[] DEFAULT NULL,
    lowercase boolean DEFAULT NULL,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT NULL,
    fold_diacritics boolean DEFAULT NULL
)
RETURNS SETOF ii42_result_hit
LANGUAGE SQL SECURITY DEFINER VOLATILE PARALLEL UNSAFE
ROWS 100
SET search_path FROM CURRENT
AS $$
    SELECT *
    FROM ii42_search_internal(
        $1,
        $2,
        NULL,
        NULL,
        $3,
        $4,
        $5,
        $6,
        $7,
        $8,
        NULL,
        NULL,
        NULL
    )
$$;

COMMENT ON FUNCTION ii42_search(
    regclass,
    text,
    int4,
    real[],
    boolean,
    text[],
    boolean,
    boolean
) IS
$ii42_comment$
Search an ii42 index with one string-first API. Ordinary indexes use exact
BM25 retrieval. Indexes created with sae=true use the model runtime and
unified-posting route, whose detailed result is projected to ii42_result_hit.
The k argument is required so two-argument ii42_search remains the unambiguous
planner-native scalar form.
$ii42_comment$;

CREATE FUNCTION ii42_search(
    index_name regclass,
    query_text text,
    field_names text[],
    field_weights real[],
    k int4
)
RETURNS SETOF ii42_result_hit
LANGUAGE SQL SECURITY DEFINER VOLATILE PARALLEL UNSAFE
ROWS 100
SET search_path FROM CURRENT
AS $$
    SELECT *
    FROM ii42_search_internal(
        $1,
        $2,
        $3,
        $4,
        $5,
        NULL,
        NULL,
        NULL,
        NULL,
        NULL,
        NULL,
        NULL,
        NULL
    )
$$;

COMMENT ON FUNCTION ii42_search(
    regclass,
    text,
    text[],
    real[],
    int4
) IS
$ii42_comment$
Search selected fields through the same ii42 product API. Field weights apply
to each complete lexical and semantic field contribution. The k argument is
required so the four-argument form remains the planner-native scalar search.
$ii42_comment$;

CREATE FUNCTION ii42_search(
    index_name regclass,
    query_text text,
    field_names text[],
    field_weights real[]
)
RETURNS real
AS 'MODULE_PATHNAME', 'ii42_search_marker'
LANGUAGE C VOLATILE PARALLEL UNSAFE
COST 1000000;

COMMENT ON FUNCTION ii42_search(regclass, text, text[], real[]) IS
$ii42_comment$
Four-argument planner marker for field-aware natural II42 ranked SQL. The
custom executor evaluates field expressions once per scan and uses the same
unified index root. Explicit-hit field search also requires k.
$ii42_comment$;
