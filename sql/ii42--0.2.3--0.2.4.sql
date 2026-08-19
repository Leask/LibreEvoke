-- ii42 0.2.3 -> 0.2.4
-- Publish the filtered top-k catalog and keep bounded
-- generation status semantics aligned with the current product contract.

CREATE OR REPLACE FUNCTION ii42_index_semantic_query_native_internal(
    index_name regclass,
    query_atoms int4[],
    query_weights real[],
    field_names text[],
    field_weights real[],
    k int4,
    expected_generation_signature text,
    allowed_doc_ids int4[] DEFAULT NULL,
    allowed_tids tid[] DEFAULT NULL,
    filters jsonb DEFAULT NULL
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
AS 'MODULE_PATHNAME', 'ii42_index_semantic_query_native_internal'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_index_semantic_query_native_internal(
    regclass,
    int4[],
    real[],
    text[],
    real[],
    int4,
    text,
    int4[],
    tid[],
    jsonb
) IS
'Internal scorer over one convergent mixed-extent posting snapshot, pinned to the runtime signature used to encode the query.';

CREATE OR REPLACE FUNCTION ii42_search_semantic_internal(
    index_name regclass,
    query_text text,
    k int4 DEFAULT 20,
    field_names text[] DEFAULT NULL,
    field_weights real[] DEFAULT NULL,
    allowed_doc_ids int4[] DEFAULT NULL,
    allowed_tids tid[] DEFAULT NULL,
    filters jsonb DEFAULT NULL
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
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    encoded jsonb;
    query_atoms int4[];
    query_weights real[];
    expected_generation_signature text;
    source_table regclass;
BEGIN
    IF k IS NULL OR k <= 0 THEN
        RAISE EXCEPTION 'ii42 semantic query k must be positive';
    END IF;
    IF NULLIF(query_text, '') IS NULL THEN
        RAISE EXCEPTION 'ii42 semantic query text must not be empty';
    END IF;
    encoded := ii42_encode_text_internal(index_name, query_text);
    SELECT array_agg(value::int4 ORDER BY ordinality)
    INTO query_atoms
    FROM jsonb_array_elements_text(encoded->'atoms')
        WITH ORDINALITY AS atom(value, ordinality);
    SELECT array_agg(value::real ORDER BY ordinality)
    INTO query_weights
    FROM jsonb_array_elements_text(encoded->'weights')
        WITH ORDINALITY AS weight(value, ordinality);
    expected_generation_signature := encoded->>'runtime_signature';
    IF NULLIF(expected_generation_signature, '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 query encoder did not return a generation signature';
    END IF;

    SELECT indrelid::regclass
    INTO source_table
    FROM pg_catalog.pg_index
    WHERE indexrelid = index_name::oid;
    IF source_table IS NULL THEN
        RAISE EXCEPTION 'ii42 indexed relation could not be resolved for %',
            index_name;
    END IF;
    RETURN QUERY EXECUTE format(
        'SELECT '
        || 'q.rank, q.ctid, q.doc_ord, q.score, q.selected_terms, '
        || 'q.candidate_docs, q.scored_docs, '
        || 'q.generator_entry_visits, q.generator_decoded_postings, '
        || 'q.candidate_postings, q.rerank_binary_steps, '
        || 'q.rerank_slice_hits, q.rerank_score_terms, '
        || 'q.rerank_doc_terms, q.memory_bytes '
        || 'FROM ii42_index_semantic_query_native_internal('
        || '$1, $2, $3, $4, $5, $6, $7, $8, $9, $10) AS q '
        || 'JOIN %s AS source ON source.ctid = q.ctid '
        || 'ORDER BY q.rank',
        source_table
    ) USING
        index_name,
        query_atoms,
        query_weights,
        field_names,
        field_weights,
        k,
        expected_generation_signature,
        allowed_doc_ids,
        allowed_tids,
        filters;
END;
$$;

COMMENT ON FUNCTION ii42_search_semantic_internal(
    regclass,
    text,
    int4,
    text[],
    real[],
    int4[],
    tid[],
    jsonb
) IS
$ii42_comment$
Internal model-backed executor for ii42_search. Encoding, unified posting payload,
document ordinals, and physical TIDs all come from the active ii42 index
generation. The checked page-native root is the sole scorer authority. Joining
the source relation by ctid filters rows deleted since the last eventual rebuild
without a separate identity or overlay lifecycle.
$ii42_comment$;

CREATE OR REPLACE FUNCTION ii42_search_internal(
    index_name regclass,
    query_text text,
    field_names text[],
    field_weights real[],
    k int4 DEFAULT 10,
    weight_mask real[] DEFAULT NULL,
    lowercase boolean DEFAULT NULL,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT NULL,
    fold_diacritics boolean DEFAULT NULL,
    allowed_doc_ids int4[] DEFAULT NULL,
    allowed_tids tid[] DEFAULT NULL,
    filters jsonb DEFAULT NULL
)
RETURNS SETOF ii42_result_hit
LANGUAGE plpgsql SECURITY DEFINER VOLATILE PARALLEL UNSAFE
ROWS 100
SET search_path FROM CURRENT
AS $$
DECLARE
    index_options jsonb;
    caller_name name;
    source_table regclass;
    source_row_security boolean := false;
    relation_kind "char";
    access_method name;
    sae_enabled boolean := false;
    field_aware boolean := false;
BEGIN
    SELECT
        relation.relkind,
        access_method.amname,
        indexed.indrelid::regclass,
        source.relrowsecurity
    INTO
        relation_kind,
        access_method,
        source_table,
        source_row_security
    FROM pg_catalog.pg_class AS relation
    LEFT JOIN pg_catalog.pg_am AS access_method
      ON access_method.oid = relation.relam
    LEFT JOIN pg_catalog.pg_index AS indexed
      ON indexed.indexrelid = relation.oid
    LEFT JOIN pg_catalog.pg_class AS source
      ON source.oid = indexed.indrelid
    WHERE relation.oid = index_name::oid;

    IF source_table IS NULL THEN
        RAISE EXCEPTION 'ii42 indexed relation could not be resolved for %',
            index_name;
    END IF;

    caller_name := NULLIF(
        pg_catalog.current_setting('role', true),
        'none'
    );
    caller_name := COALESCE(caller_name, session_user::name);
    IF NOT pg_catalog.has_table_privilege(
        caller_name,
        source_table,
        'SELECT'
    ) THEN
        RAISE EXCEPTION
            'permission denied for ii42 index %',
            index_name
            USING ERRCODE = 'insufficient_privilege',
                HINT = 'Grant SELECT on the indexed relation.';
    END IF;

    IF source_row_security THEN
        RAISE EXCEPTION
            'ii42 search does not support row-level security on relation %',
            source_table
            USING ERRCODE = 'feature_not_supported',
                DETAIL =
                    'Filtering an already ranked top-k result cannot preserve '
                    || 'correct row-level-security ranking semantics.',
                HINT =
                    'Use a non-RLS search table or a security-filtered '
                    || 'materialized search relation.';
    END IF;

    IF relation_kind = 'I' THEN
        IF access_method IS DISTINCT FROM 'ii42' THEN
            RAISE EXCEPTION
                'index % must use ii42 access method, got %',
                index_name,
                access_method;
        END IF;
        RAISE EXCEPTION
            'ii42 partitioned parent index % is not queryable', index_name
            USING ERRCODE = 'feature_not_supported',
                DETAIL =
                    'Child indexes have independent corpus statistics, '
                    || 'document ordinals, and physical TID spaces.',
                HINT =
                    'Use one unpartitioned search table for globally ranked '
                    || 'results. Child indexes remain independently queryable.';
    END IF;

    index_options := ii42_index_options(index_name);
    sae_enabled := COALESCE(
        (index_options->>'sae_enabled')::boolean,
        false
    );
    field_aware := COALESCE(
        (index_options->>'field_aware')::boolean,
        false
    );

    IF field_names IS NULL AND field_weights IS NOT NULL THEN
        RAISE EXCEPTION 'field weights require field names';
    END IF;
    IF field_names IS NOT NULL AND NOT field_aware THEN
        RAISE EXCEPTION
            'field-aware search requires field_aware=true on index %',
            index_name;
    END IF;
    IF field_names IS NOT NULL AND (
        weight_mask IS NOT NULL
        OR lowercase IS NOT NULL
        OR stopwords IS NOT NULL
        OR stem_english IS NOT NULL
        OR fold_diacritics IS NOT NULL
    ) THEN
        RAISE EXCEPTION
            'field-aware ii42_search does not accept query overrides'
            USING HINT =
                'Configure text normalization on the index; field weights '
                || 'apply to the complete lexical and semantic field score.';
    END IF;

    IF sae_enabled THEN
        IF weight_mask IS NOT NULL
            OR lowercase IS NOT NULL
            OR stopwords IS NOT NULL
            OR stem_english IS NOT NULL
            OR fold_diacritics IS NOT NULL THEN
            RAISE EXCEPTION
                'sae-enabled ii42_search does not accept BM25 query overrides'
                USING HINT =
                    'Configure normalization and weighting in the model '
                    || 'manifest and index scoring profile.';
        END IF;

        IF NOT COALESCE(
            (index_options->>'semantic_configuration_ready')::boolean,
            false
        ) THEN
            RAISE EXCEPTION 'ii42 SAE index % is not ready', index_name
                USING DETAIL = COALESCE(
                    index_options->>'semantic_configuration_error',
                    'default SAE model configuration is unavailable'
                ),
                HINT =
                    'Install the bundled milestone checkout or set model_path '
                    || 'on the index, then inspect ii42_index_status.';
        END IF;

        RETURN QUERY
        SELECT
            model_hit.ctid,
            model_hit.doc_ord AS doc_id,
            model_hit.score::real
        FROM ii42_search_semantic_internal(
            index_name,
            query_text,
            k,
            field_names,
            field_weights,
            allowed_doc_ids,
            allowed_tids,
            filters
        ) AS model_hit
        ORDER BY model_hit.rank;
        RETURN;
    END IF;

    IF allowed_doc_ids IS NOT NULL OR allowed_tids IS NOT NULL OR
        filters IS NOT NULL THEN
        RAISE EXCEPTION
            'filtered top-k currently requires sae=true'
            USING ERRCODE = 'feature_not_supported',
                HINT =
                    'Use an SAE-enabled unified index for predicate-defined '
                    || 'ranking.';
    END IF;

    IF field_names IS NOT NULL THEN
        RETURN QUERY
        SELECT *
        FROM ii42_field_aware_query(
            index_name,
            query_text,
            field_names,
            field_weights,
            k
        );
        RETURN;
    END IF;

    RETURN QUERY
    SELECT *
    FROM ii42_query(
        index_name,
        query_text,
        k,
        weight_mask,
        lowercase,
        stopwords,
        stem_english,
        fold_diacritics
    );
END;
$$;

CREATE OR REPLACE FUNCTION ii42_search(
    index_name regclass,
    query_text text,
    k int4 DEFAULT 10,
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

CREATE OR REPLACE FUNCTION ii42_search(
    index_name regclass,
    query_text text,
    field_names text[],
    field_weights real[] DEFAULT NULL,
    k int4 DEFAULT 10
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

CREATE OR REPLACE FUNCTION ii42_search(
    index_name regclass,
    query_text text,
    allowed_tids tid[],
    k int4 DEFAULT 10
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
        $4,
        NULL,
        NULL,
        NULL,
        NULL,
        NULL,
        CASE
            WHEN $3 IS NULL THEN ARRAY[]::int4[]
            ELSE NULL::int4[]
        END,
        $3,
        NULL
    )
$$;

CREATE OR REPLACE FUNCTION ii42_search(
    index_name regclass,
    query_text text,
    field_names text[],
    field_weights real[],
    allowed_tids tid[],
    k int4 DEFAULT 10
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
        $6,
        NULL,
        NULL,
        NULL,
        NULL,
        NULL,
        CASE
            WHEN $5 IS NULL THEN ARRAY[]::int4[]
            ELSE NULL::int4[]
        END,
        $5,
        NULL
    )
$$;

CREATE OR REPLACE FUNCTION ii42_search(
    index_name regclass,
    query_text text,
    filters jsonb,
    k int4 DEFAULT 10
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
        $4,
        NULL,
        NULL,
        NULL,
        NULL,
        NULL,
        NULL,
        NULL,
        COALESCE($3, 'null'::jsonb)
    )
$$;

CREATE OR REPLACE FUNCTION ii42_search(
    index_name regclass,
    query_text text,
    field_names text[],
    field_weights real[],
    filters jsonb,
    k int4 DEFAULT 10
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
        $6,
        NULL,
        NULL,
        NULL,
        NULL,
        NULL,
        NULL,
        NULL,
        COALESCE($5, 'null'::jsonb)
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
SAE normalization and weighting belong to the model manifest and scoring
profile; BM25-only query overrides are rejected instead of ignored. SAE
options never implicitly change an index type: sae=true is required.
$ii42_comment$;

COMMENT ON FUNCTION ii42_search(
    regclass,
    text,
    jsonb,
    int4
) IS
$ii42_comment$
Search an SAE-enabled unified index with structured predicate-defined top-k.
Filters are ANDed by column and support eq, in, overlap, ilike, ilike_any, and
range. PostgreSQL evaluates the metadata predicate under the current MVCC
snapshot; II42 then ranks only matching TIDs. No filter data, generation, or
worker lifecycle is created inside II42.
$ii42_comment$;

COMMENT ON FUNCTION ii42_search(
    regclass,
    text,
    text[],
    real[],
    jsonb,
    int4
) IS
$ii42_comment$
Apply structured predicate-defined top-k to an SAE-enabled field-aware index.
Field weights apply to the complete lexical and semantic field contribution;
the structured predicate defines the ranking universe before top-k selection.
$ii42_comment$;

COMMENT ON FUNCTION ii42_search(
    regclass,
    text,
    tid[],
    int4
) IS
$ii42_comment$
Search an SAE-enabled unified index while restricting the ranking competition
to the supplied heap TIDs. Membership is exact and ranking occurs inside the
subset, not globally before SQL filtering. Build the TID set in the same
statement and snapshot;
do not persist heap TIDs across table rewrites, VACUUM FULL, or CLUSTER.
$ii42_comment$;

COMMENT ON FUNCTION ii42_search(
    regclass,
    text,
    text[],
    real[],
    tid[],
    int4
) IS
$ii42_comment$
Search selected fields in an SAE-enabled field-aware index while ranking only
the supplied heap TIDs. Field weights apply to the complete lexical and
semantic contribution before predicate-defined subset top-k selection.
$ii42_comment$;

COMMENT ON FUNCTION ii42_search(
    regclass,
    text,
    text[],
    real[],
    int4
) IS
$ii42_comment$
Search selected fields through the same ii42 product API. For field-aware
indexes each weight multiplies the complete field contribution after lexical
BM25 and semantic SAE postings are accumulated. BM25-only and SAE-enabled
indexes therefore share the same field selection and weighting semantics.
$ii42_comment$;

CREATE OR REPLACE FUNCTION ii42_index_status(index_name regclass)
RETURNS jsonb
LANGUAGE plpgsql SECURITY DEFINER VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    details jsonb;
    generation jsonb;
    caller_name name;
    relation_kind "char";
    access_method name;
    source_table regclass;
    source_row_security boolean := false;
    partition_children jsonb;
    runtime_signature text;
    runtime_signature_error text;
    signature_matches boolean := true;
    index_valid boolean := false;
    index_ready boolean := false;
    query_ready boolean := false;
    blocker text := 'none';
BEGIN
    SELECT
        relation.relkind,
        access_method.amname,
        indexed.indrelid::regclass,
        source.relrowsecurity,
        indexed.indisvalid,
        indexed.indisready
    INTO
        relation_kind,
        access_method,
        source_table,
        source_row_security,
        index_valid,
        index_ready
    FROM pg_catalog.pg_class AS relation
    LEFT JOIN pg_catalog.pg_am AS access_method
      ON access_method.oid = relation.relam
    LEFT JOIN pg_catalog.pg_index AS indexed
      ON indexed.indexrelid = relation.oid
    LEFT JOIN pg_catalog.pg_class AS source
      ON source.oid = indexed.indrelid
    WHERE relation.oid = index_name::oid;

    IF relation_kind = 'I' THEN
        IF access_method IS DISTINCT FROM 'ii42' THEN
            RAISE EXCEPTION
                'index % must use ii42 access method, got %',
                index_name,
                access_method;
        END IF;
        caller_name := NULLIF(
            pg_catalog.current_setting('role', true),
            'none'
        );
        caller_name := COALESCE(caller_name, session_user::name);
        IF NOT pg_catalog.has_table_privilege(
            caller_name,
            source_table,
            'SELECT'
        ) THEN
            RAISE EXCEPTION 'permission denied for ii42 index %', index_name
                USING ERRCODE = 'insufficient_privilege',
                    HINT = 'Grant SELECT on the indexed relation.';
        END IF;
        IF source_row_security THEN
            RAISE EXCEPTION
                'ii42 search does not support row-level security on relation %',
                source_table
                USING ERRCODE = 'feature_not_supported',
                    DETAIL =
                        'Filtering an already ranked top-k result cannot '
                        || 'preserve correct row-level-security ranking '
                        || 'semantics.',
                    HINT =
                        'Use a non-RLS search table or a security-filtered '
                        || 'materialized search relation.';
        END IF;

        WITH RECURSIVE descendants AS (
            SELECT inheritance.inhrelid
            FROM pg_catalog.pg_inherits AS inheritance
            WHERE inheritance.inhparent = index_name::oid
            UNION ALL
            SELECT inheritance.inhrelid
            FROM descendants
            JOIN pg_catalog.pg_inherits AS inheritance
              ON inheritance.inhparent = descendants.inhrelid
        )
        SELECT COALESCE(
            jsonb_agg(
                jsonb_build_object(
                    'index_name', child.oid::regclass::text,
                    'source_table', child_index.indrelid::regclass::text,
                    'index_valid', child_index.indisvalid,
                    'index_ready', child_index.indisready
                )
                ORDER BY child.oid::regclass::text
            ) FILTER (WHERE child.relkind = 'i'),
            '[]'::jsonb
        )
        INTO partition_children
        FROM descendants
        JOIN pg_catalog.pg_class AS child
          ON child.oid = descendants.inhrelid
        LEFT JOIN pg_catalog.pg_index AS child_index
          ON child_index.indexrelid = child.oid;

        RETURN jsonb_build_object(
            'api_version', 'ii42_index_v1',
            'index_name', index_name::text,
            'index_type', 'partitioned_ii42_unsupported',
            'sae_enabled', NULL,
            'query_ready', false,
            'blocker', 'partitioned_parent_not_supported',
            'index_valid', index_valid,
            'index_ready', index_ready,
            'options', NULL,
            'details', jsonb_build_object(
                'partitioned_parent', true,
                'source_table', source_table::text,
                'child_indexes', partition_children
            ),
            'generation', NULL,
            'runtime_signature', NULL,
            'runtime_signature_matches', false,
            'status_error',
                'partitioned parent indexes do not own one globally ranked '
                || 'ii42 generation'
        );
    END IF;

    options := ii42_index_options(index_name);
    IF options->>'access_method' IS DISTINCT FROM 'ii42' THEN
        RAISE EXCEPTION
            'index % must use ii42 access method, got %',
            index_name,
            options->>'access_method';
    END IF;

    SELECT to_jsonb(detail_row)
    INTO details
    FROM ii42_index_details(index_name) AS detail_row;

    SELECT indisvalid, indisready
    INTO index_valid, index_ready
    FROM pg_catalog.pg_index
    WHERE indexrelid = index_name::oid;

    BEGIN
        generation := ii42_index_generation_status_internal(index_name);
    EXCEPTION WHEN others THEN
        generation := jsonb_build_object('error', SQLERRM);
    END;
    IF generation#>>'{layout,storage}' = 'convergent_segments' THEN
        -- Delta counters remain owned by this page-native generation snapshot.
        -- The separately collected details row may straddle worker publication.
        generation := generation || jsonb_build_object(
            'sealed_docs',
                COALESCE((generation->>'docs')::int8, 0),
            'docs_scope',
                'sealed_generation',
            'retirement_statistics',
                'vacuum_convergent'
        );
        details := details || jsonb_build_object(
            'docs', COALESCE((generation->>'docs')::int8, 0),
            'pending_writes',
                COALESCE((generation#>>'{delta,upserts}')::int8, 0),
            'pending_deletes',
                COALESCE((generation#>>'{delta,retirements}')::int8, 0),
            'delta_records',
                COALESCE((generation#>>'{delta,records}')::int8, 0),
            'delta_bytes',
                COALESCE((generation#>>'{delta,bytes}')::int8, 0)
        );
    END IF;
    runtime_signature := options->>'runtime_signature';
    runtime_signature_error := options->>'semantic_configuration_error';
    signature_matches := runtime_signature IS NOT NULL
        AND generation->>'contract_signature' IS NOT NULL
        AND runtime_signature = generation->>'contract_signature';

    IF COALESCE((options->>'sae_enabled')::boolean, false) THEN
        query_ready := index_valid
            AND index_ready
            AND COALESCE(
                (options->>'semantic_configuration_ready')::boolean,
                false
            )
            AND COALESCE((generation->>'valid')::boolean, false)
            AND COALESCE(
                (generation#>>'{posting,active}')::boolean,
                false
            )
            AND signature_matches;

        blocker := CASE
            WHEN NOT COALESCE(
                (options->>'semantic_configuration_ready')::boolean,
                false
            ) THEN 'semantic_configuration_unavailable'
            WHEN NOT index_valid OR NOT index_ready
                THEN 'physical_index_not_ready'
            WHEN generation ? 'error' THEN 'generation_status_unavailable'
            WHEN NOT COALESCE((generation->>'valid')::boolean, false)
                THEN 'generation_invalid'
            WHEN NOT COALESCE(
                (generation#>>'{posting,active}')::boolean,
                false
            )
                THEN 'unified_posting_not_ready'
            WHEN NOT signature_matches
                THEN 'runtime_generation_mismatch'
            WHEN NOT query_ready THEN 'semantic_index_not_ready'
            ELSE 'none'
        END;
    ELSE
        query_ready := index_valid
            AND index_ready
            AND COALESCE((generation->>'valid')::boolean, false)
            AND signature_matches;
        blocker := CASE
            WHEN runtime_signature_error IS NOT NULL
                THEN 'generation_contract_unavailable'
            WHEN NOT index_valid OR NOT index_ready
                THEN 'physical_index_not_ready'
            WHEN generation ? 'error' THEN 'generation_status_unavailable'
            WHEN NOT COALESCE((generation->>'valid')::boolean, false)
                THEN 'generation_invalid'
            WHEN NOT signature_matches
                THEN 'runtime_generation_mismatch'
            ELSE 'none'
        END;
    END IF;

    RETURN jsonb_build_object(
        'api_version', 'ii42_index_v1',
        'index_name', index_name::text,
        'index_type', options->>'index_type',
        'sae_enabled', COALESCE(
            (options->>'sae_enabled')::boolean,
            false
        ),
        'query_ready', query_ready,
        'blocker', blocker,
        'index_valid', index_valid,
        'index_ready', index_ready,
        'options', options,
        'details', details,
        'generation', generation,
        'runtime_signature', runtime_signature,
        'runtime_signature_matches', signature_matches,
        'model_artifacts_valid', NULL,
        'model_artifact_validation', CASE
            WHEN COALESCE((options->>'sae_enabled')::boolean, false)
                THEN 'explicit_audit_required'
            ELSE 'not_applicable'
        END,
        'status_error', COALESCE(
            generation->>'error',
            runtime_signature_error,
            options->>'semantic_configuration_error'
        )
    );
END;
$$;

CREATE OR REPLACE FUNCTION ii42_index_audit(index_name regclass)
RETURNS jsonb
LANGUAGE plpgsql SECURITY DEFINER VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    status jsonb;
    options jsonb;
    generation jsonb;
    generation_error text;
    artifact_validation_error text;
    artifacts_valid boolean;
    sae_enabled boolean := false;
BEGIN
    status := ii42_index_status(index_name);
    options := status->'options';
    sae_enabled := COALESCE(
        (options->>'sae_enabled')::boolean,
        false
    );

    BEGIN
        generation := ii42_index_generation_audit_internal(index_name);
    EXCEPTION WHEN others THEN
        generation_error := SQLERRM;
        generation := jsonb_build_object('error', generation_error);
    END;

    IF sae_enabled AND NULLIF(options->>'model_path', '') IS NOT NULL THEN
        BEGIN
            PERFORM ii42_index_checkout_validate_internal(
                options->>'model_path'
            );
            artifacts_valid := true;
        EXCEPTION WHEN others THEN
            artifacts_valid := false;
            artifact_validation_error := SQLERRM;
        END;
    END IF;

    RETURN jsonb_build_object(
        'api_version', 'ii42_index_audit_v1',
        'index_name', index_name::text,
        'passed',
            COALESCE((status->>'query_ready')::boolean, false)
            AND COALESCE((generation->>'valid')::boolean, false)
            AND generation_error IS NULL
            AND (
                NOT sae_enabled
                OR artifacts_valid IS TRUE
            ),
        'status', status,
        'generation', generation,
        'model_artifacts_valid', artifacts_valid,
        'model_artifact_error', artifact_validation_error,
        'audit_error', COALESCE(
            generation_error,
            artifact_validation_error
        )
    );
END;
$$;

COMMENT ON FUNCTION ii42_index_audit(regclass) IS
$ii42_comment$
Run the explicit relation-sized integrity audit for an ii42 index. This walks
the complete generation closure and, for SAE indexes, SHA-256 validates every
model artifact. Use ii42_index_status for bounded readiness polling.
$ii42_comment$;

COMMENT ON FUNCTION ii42_index_status(regclass) IS
$ii42_comment$
Inspect either bm25 or semantic through one product lifecycle API. The
generation object reports the primary identity/BM25 payload, unified posting
payload, and mutable delta section under one publication and rollback boundary.
$ii42_comment$;

REVOKE EXECUTE ON FUNCTION ii42_index_semantic_query_native_internal(
    regclass, int4[], real[], text[], real[], int4, text, int4[], tid[], jsonb
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_search_semantic_internal(
    regclass, text, int4, text[], real[], int4[], tid[], jsonb
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_search_internal(
    regclass, text, text[], real[], int4, real[], boolean, text[],
    boolean, boolean, int4[], tid[], jsonb
) FROM PUBLIC;

DROP FUNCTION IF EXISTS ii42_search_internal(
    regclass, text, text[], real[], int4, real[], boolean, text[],
    boolean, boolean, int4[], tid[]
);
DROP FUNCTION IF EXISTS ii42_search_semantic_internal(
    regclass, text, int4, text[], real[], int4[], tid[]
);
DROP FUNCTION IF EXISTS ii42_index_semantic_query_native_internal(
    regclass, int4[], real[], text[], real[], int4, text, int4[], tid[]
);

DROP FUNCTION IF EXISTS ii42_search_internal(
    regclass, text, text[], real[], int4, real[], boolean, text[],
    boolean, boolean
);
DROP FUNCTION IF EXISTS ii42_search_semantic_internal(
    regclass, text, int4, text[], real[]
);
DROP FUNCTION IF EXISTS ii42_index_semantic_query_native_internal(
    regclass, int4[], real[], text[], real[], int4, text
);

-- Keep fresh and upgraded 0.2.4 residency diagnostics identical.
CREATE OR REPLACE FUNCTION ii42_index_runtime_state_json(index_name regclass)
RETURNS jsonb
LANGUAGE sql STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    WITH state AS MATERIALIZED (
        SELECT ii42_index_runtime_state(index_name) AS raw_state
    )
    SELECT jsonb_build_object(
        'raw_state', raw_state,
        'cache_epoch',
            (regexp_match(raw_state, 'cache_epoch=([0-9]+)'))[1]::int8,
        'sae_enabled',
            (regexp_match(raw_state, 'sae_enabled=(true|false)'))[1]
                ::boolean,
        'generation', jsonb_build_object(
            'storage',
                (regexp_match(raw_state, 'storage=([^,]+)'))[1],
            'payload_health',
                (regexp_match(raw_state, 'payload_health=([^,]+)'))[1],
            'payload_health_reason',
                (
                    regexp_match(
                        raw_state,
                        'payload_health_reason=([^,]+)'
                    )
                )[1],
            'payload_expected_bytes',
                (
                    regexp_match(
                        raw_state,
                        'payload_expected_bytes=([0-9]+)'
                    )
                )[1]::int8,
            'payload_capacity_bytes',
                (
                    regexp_match(
                        raw_state,
                        'payload_capacity_bytes=([0-9]+)'
                    )
                )[1]::int8,
            'rebuild_required',
                (
                    regexp_match(raw_state, 'rebuild_required=(true|false)')
                )[1]::boolean,
            'rebuild_admitted',
                (
                    regexp_match(raw_state, 'rebuild_admitted=(true|false)')
                )[1]::boolean,
            'rebuild_builder',
                (regexp_match(raw_state, 'rebuild_builder=([^,]+)'))[1],
            'relation_blocks',
                (
                    regexp_match(raw_state, 'relation_blocks=([0-9]+)')
                )[1]::int8,
            'docs',
                (regexp_match(raw_state, 'docs=([0-9]+)'))[1]::int8,
            'auto_preload_priority',
                (
                    regexp_match(
                        raw_state,
                        'auto_preload_priority=([0-9]+)'
                    )
                )[1]::int4,
            'locator',
                (regexp_match(raw_state, 'locator=([^,)]+)'))[1]
        ),
        'shared_preload', jsonb_build_object(
            'configured_mb',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_configured_mb=([0-9]+)'
                    )
                )[1]::int4,
            'available',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_available=(true|false)'
                    )
                )[1]::boolean,
            'arena_size',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_arena_size=([0-9]+)'
                    )
                )[1]::int8,
            'used',
                (
                    regexp_match(raw_state, 'shared_preload_used=([0-9]+)')
                )[1]::int8,
            'free_bytes',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_free_bytes=([0-9]+)'
                    )
                )[1]::int8,
            'candidate_bytes',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_candidate_bytes=([0-9]+)'
                    )
                )[1]::int8,
            'registry',
                jsonb_build_object(
                    'entry_capacity',
                        (
                            regexp_match(
                                raw_state,
                                'shared_preload_entry_capacity=([0-9]+)'
                            )
                        )[1]::int4,
                    'hash_capacity',
                        (
                            regexp_match(
                                raw_state,
                                'shared_preload_hash_capacity=([0-9]+)'
                            )
                        )[1]::int4,
                    'test_fill',
                        (
                            regexp_match(
                                raw_state,
                                'shared_preload_test_registry_fill=([0-9]+)'
                            )
                        )[1]::int4
                ),
            'candidate_fits_empty',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_candidate_fits_empty=(true|false)'
                    )
                )[1]::boolean,
            'has_free_slot',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_has_free_slot=(true|false)'
                    )
                )[1]::boolean,
            'has_reusable_slot',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_has_reusable_slot=(true|false)'
                    )
                )[1]::boolean,
            'has_evictable_relation',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_has_evictable_relation=(true|false)'
                    )
                )[1]::boolean,
            'admission_state',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_admission_state=([^,]+)'
                    )
                )[1],
            'entries',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_entries=([0-9]+)'
                    )
                )[1]::int4,
            'ready_entries',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_ready_entries=([0-9]+)'
                    )
                )[1]::int4,
            'obsolete_entries',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_obsolete_entries=([0-9]+)'
                    )
                )[1]::int4,
            'reusable_entries',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_reusable_entries=([0-9]+)'
                    )
                )[1]::int4,
            'reusable_bytes',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_reusable_bytes=([0-9]+)'
                    )
                )[1]::int8,
            'resident_fold_bytes',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_resident_fold_bytes=([0-9]+)'
                    )
                )[1]::int8,
            'refcounted_entries',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_refcounted_entries=([0-9]+)'
                    )
                )[1]::int4,
            'unified_warm_entries',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_unified_warm_entries=([0-9]+)'
                    )
                )[1]::int4,
            'hot_fold_entries',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_hot_fold_entries=([0-9]+)'
                    )
                )[1]::int4,
            'resident_fold_entries',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_resident_fold_entries=([0-9]+)'
                    )
                )[1]::int4,
            'document_length_entries',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_document_length_entries=([0-9]+)'
                    )
                )[1]::int4,
            'document_tid_lookup_entries',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_document_tid_lookup_entries=([0-9]+)'
                    )
                )[1]::int4,
            'validated_page_entries',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_validated_page_entries=([0-9]+)'
                    )
                )[1]::int4,
            'hot_fold_current',
                (
                    regexp_match(
                        raw_state,
                        'shared_hot_fold_current=(true|false)'
                    )
                )[1]::boolean,
            'hot_fold_loading',
                (
                    regexp_match(
                        raw_state,
                        'shared_hot_fold_loading=(true|false)'
                    )
                )[1]::boolean,
            'resident_fold_current',
                (
                    regexp_match(
                        raw_state,
                        'shared_resident_fold_current=(true|false)'
                    )
                )[1]::boolean,
            'resident_fold_loading',
                (
                    regexp_match(
                        raw_state,
                        'shared_resident_fold_loading=(true|false)'
                    )
                )[1]::boolean,
            'resident',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_resident=(true|false)'
                    )
                )[1]::boolean,
            'loading',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_loading=(true|false)'
                    )
                )[1]::boolean,
            'relation_entry_evictions',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_relation_entry_evictions=([0-9]+)'
                    )
                )[1]::int8,
            'relation_entry_eviction_bytes',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_relation_entry_eviction_bytes=([0-9]+)'
                    )
                )[1]::int8,
            'access_clock',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_access_clock=([0-9]+)'
                    )
                )[1]::int8
        ),
        'maintenance', jsonb_build_object(
            'active_background_workers',
                (
                    regexp_match(
                        raw_state,
                        'active_background_workers=([0-9]+)'
                    )
                )[1]::int4,
            'active_preload_workers',
                (
                    regexp_match(
                        raw_state,
                        'active_preload_workers=([0-9]+)'
                    )
                )[1]::int4,
            'active_index_maintenance_workers',
                (
                    regexp_match(
                        raw_state,
                        'active_index_maintenance_workers=([0-9]+)'
                    )
                )[1]::int4,
            'pending_maintenance_worker_launches',
                (
                    regexp_match(
                        raw_state,
                        'pending_maintenance_worker_launches=([0-9]+)'
                    )
                )[1]::int4,
            'maintenance_cycle_age_ms',
                (
                    regexp_match(
                        raw_state,
                        'maintenance_cycle_age_ms=(-?[0-9]+)'
                    )
                )[1]::int8,
            'work_hint_sequence',
                (
                    regexp_match(
                        raw_state,
                        'work_hint_sequence=([0-9]+)'
                    )
                )[1]::int8,
            'work_hint_overflows',
                (
                    regexp_match(
                        raw_state,
                        'work_hint_overflows=([0-9]+)'
                    )
                )[1]::int8,
            'work_hints_consumed',
                (
                    regexp_match(
                        raw_state,
                        'work_hints_consumed=([0-9]+)'
                    )
                )[1]::int8,
            'pending_maintenance_hint_entries',
                (
                    regexp_match(
                        raw_state,
                        'pending_maintenance_hint_entries=([0-9]+)'
                    )
                )[1]::int4,
            'pending_preload_hint_entries',
                (
                    regexp_match(
                        raw_state,
                        'pending_preload_hint_entries=([0-9]+)'
                    )
                )[1]::int4,
            'maintenance_reconcile_age_ms',
                (
                    regexp_match(
                        raw_state,
                        'maintenance_reconcile_age_ms=(-?[0-9]+)'
                    )
                )[1]::int8,
            'preload_reconcile_age_ms',
                (
                    regexp_match(
                        raw_state,
                        'preload_reconcile_age_ms=(-?[0-9]+)'
                    )
                )[1]::int8,
            'maintenance_reconcile_requested',
                (
                    regexp_match(
                        raw_state,
                        'maintenance_reconcile_requested=(true|false)'
                    )
                )[1]::boolean,
            'preload_reconcile_requested',
                (
                    regexp_match(
                        raw_state,
                        'preload_reconcile_requested=(true|false)'
                    )
                )[1]::boolean,
            'maintenance_reconcile_running',
                (
                    regexp_match(
                        raw_state,
                        'maintenance_reconcile_running=(true|false)'
                    )
                )[1]::boolean,
            'preload_reconcile_running',
                (
                    regexp_match(
                        raw_state,
                        'preload_reconcile_running=(true|false)'
                    )
                )[1]::boolean,
            'maintenance_reconcile_count',
                (
                    regexp_match(
                        raw_state,
                        'maintenance_reconcile_count=([0-9]+)'
                    )
                )[1]::int8,
            'maintenance_reconcile_last_rows',
                (
                    regexp_match(
                        raw_state,
                        'maintenance_reconcile_last_rows=([0-9]+)'
                    )
                )[1]::int8,
            'maintenance_reconcile_last_duration_us',
                (
                    regexp_match(
                        raw_state,
                        'maintenance_reconcile_last_duration_us=([0-9]+)'
                    )
                )[1]::int8,
            'maintenance_reconcile_max_duration_us',
                (
                    regexp_match(
                        raw_state,
                        'maintenance_reconcile_max_duration_us=([0-9]+)'
                    )
                )[1]::int8,
            'maintenance_last_served_index_oid',
                (
                    regexp_match(
                        raw_state,
                        'maintenance_last_served_index_oid=([0-9]+)'
                    )
                )[1]::oid,
            'maintenance_service_count',
                (
                    regexp_match(
                        raw_state,
                        'maintenance_service_count=([0-9]+)'
                    )
                )[1]::int8,
            'preload_reconcile_count',
                (
                    regexp_match(
                        raw_state,
                        'preload_reconcile_count=([0-9]+)'
                    )
                )[1]::int8,
            'preload_reconcile_last_rows',
                (
                    regexp_match(
                        raw_state,
                        'preload_reconcile_last_rows=([0-9]+)'
                    )
                )[1]::int8,
            'preload_reconcile_last_duration_us',
                (
                    regexp_match(
                        raw_state,
                        'preload_reconcile_last_duration_us=([0-9]+)'
                    )
                )[1]::int8,
            'preload_reconcile_max_duration_us',
                (
                    regexp_match(
                        raw_state,
                        'preload_reconcile_max_duration_us=([0-9]+)'
                    )
                )[1]::int8
        ),
        'debt', jsonb_build_object(
            'pending_writes',
                (regexp_match(raw_state, 'pending_writes=([0-9]+)'))[1]
                    ::int8,
            'pending_deletes',
                (regexp_match(raw_state, 'pending_deletes=([0-9]+)'))[1]
                    ::int8,
            'pending_total',
                (
                    (regexp_match(raw_state, 'pending_writes=([0-9]+)'))[1]
                        ::int8
                    + (
                        regexp_match(
                            raw_state,
                            'pending_deletes=([0-9]+)'
                        )
                    )[1]::int8
                ),
            'delta_records',
                (regexp_match(raw_state, 'delta_records=([0-9]+)'))[1]
                    ::int8,
            'delta_bytes',
                (regexp_match(raw_state, 'delta_bytes=([0-9]+)'))[1]::int8,
            'counter_only',
                (
                    (
                        (regexp_match(
                            raw_state,
                            'pending_writes=([0-9]+)'
                        ))[1]::int8
                        + (
                            regexp_match(
                                raw_state,
                                'pending_deletes=([0-9]+)'
                            )
                        )[1]::int8
                    ) > 0
                    AND (
                        regexp_match(raw_state, 'delta_records=([0-9]+)')
                    )[1]::int8 = 0
                )
        )
    )
    FROM state;
$$;

COMMENT ON FUNCTION ii42_index_runtime_state_json(regclass) IS
'Return one-snapshot structured page-native generation and runtime diagnostics.';
