\set ON_ERROR_STOP on
SET statement_timeout = '60s';
SET ii42.test_disable_semantic_accelerator = off;
SET ii42.test_force_semantic_bmp = off;
SELECT set_config(
    'ii42.test_filtered_forward_route',
    :'forward_route',
    false
);
SET application_name = :'route';

DELETE FROM bench.cq3_full_results
WHERE route = current_setting('application_name');
DELETE FROM bench.cq3_full_hits
WHERE route = current_setting('application_name');

DO $do$
DECLARE
    filter_row record;
    attempt_index int4;
    started_at timestamptz;
    elapsed_ms float8;
    hit_count int4;
    backend_memory_bytes int8;
    backend_rss_bytes int8;
    trace_value jsonb;
BEGIN
    FOR filter_row IN
        SELECT name
        FROM bench.cq3_full_filter_sets
        ORDER BY name
    LOOP
        FOR attempt_index IN 1..5 LOOP
            started_at := clock_timestamp();
            SELECT count(*)::int4
            INTO hit_count
            FROM bench.cq3_full_query_vector AS query_vector
            CROSS JOIN bench.cq3_full_filter_sets AS filter_set
            CROSS JOIN LATERAL ii42_index_semantic_query_native_internal(
                'bench.pubmed_full_v2_idx'::regclass,
                query_vector.atoms,
                query_vector.weights,
                ARRAY['title', 'abstract']::text[],
                ARRAY[1.0, 1.0]::real[],
                50,
                query_vector.signature,
                NULL,
                filter_set.tids,
                NULL
            ) AS hit
            WHERE filter_set.name = filter_row.name;
            elapsed_ms := 1000 * extract(
                epoch FROM clock_timestamp() - started_at
            );
            trace_value := ii42_query_trace_internal();
            SELECT sum(total_bytes)::int8
            INTO backend_memory_bytes
            FROM pg_backend_memory_contexts;
            SELECT rss.value[1]::int8 * 1024
            INTO backend_rss_bytes
            FROM regexp_match(
                pg_read_file('/proc/self/status'),
                'VmRSS:[[:space:]]+([0-9]+) kB'
            ) AS rss(value);
            IF backend_rss_bytes IS NULL THEN
                RAISE EXCEPTION 'could not read backend VmRSS';
            END IF;
            INSERT INTO bench.cq3_full_results(
                route,
                filter_name,
                attempt,
                elapsed_ms,
                hit_count,
                backend_memory_bytes,
                backend_rss_bytes,
                trace
            )
            VALUES (
                current_setting('application_name'),
                filter_row.name,
                attempt_index,
                elapsed_ms,
                hit_count,
                backend_memory_bytes,
                backend_rss_bytes,
                trace_value
            );
        END LOOP;
    END LOOP;
END
$do$;

INSERT INTO bench.cq3_full_hits(route, filter_name, rank, doc_ord, score)
SELECT
    current_setting('application_name'),
    filter_set.name,
    hit.rank,
    hit.doc_ord,
    hit.score
FROM bench.cq3_full_query_vector AS query_vector
CROSS JOIN bench.cq3_full_filter_sets AS filter_set
CROSS JOIN LATERAL ii42_index_semantic_query_native_internal(
    'bench.pubmed_full_v2_idx'::regclass,
    query_vector.atoms,
    query_vector.weights,
    ARRAY['title', 'abstract']::text[],
    ARRAY[1.0, 1.0]::real[],
    50,
    query_vector.signature,
    NULL,
    filter_set.tids,
    NULL
) AS hit;

WITH route_summary AS (
    SELECT
        route,
        filter_name,
        count(*) AS attempts,
        bool_and(hit_count = 50) AS topk_complete,
        array_agg(DISTINCT trace->>'query_route') AS query_routes,
        round(
            percentile_cont(0.5) WITHIN GROUP (
                ORDER BY elapsed_ms
            )::numeric,
            3
        ) AS p50_ms,
        round(
            percentile_cont(0.95) WITHIN GROUP (
                ORDER BY elapsed_ms
            )::numeric,
            3
        ) AS p95_ms,
        max((trace->>'accelerator_forward_bytes')::int8) AS forward_bytes,
        max((trace->>'accelerator_forward_postings_examined')::int8)
            AS forward_postings,
        max((trace->>'ranked_prefix_probe_attempts')::int4)
            AS prefix_attempts,
        max((trace->>'ranked_prefix_probe_documents_examined')::int8)
            AS prefix_documents,
        max((trace->>'ranked_prefix_probe_postings_examined')::int8)
            AS prefix_postings,
        max((trace->>'ranked_prefix_probe_memory_bytes')::int8)
            AS prefix_memory_bytes,
        max((trace->>'semantic_bmp_ref_reads')::int8) AS bound_refs,
        max((trace->>'semantic_bmp_postings_examined')::int8)
            AS semantic_postings,
        max((trace->>'documents_examined')::int8) AS documents_examined,
        max((trace->>'memory_bytes')::int8) AS memory_bytes,
        max((trace->>'semantic_accelerator_query_bytes')::int8)
            AS accelerator_query_bytes,
        max((trace->>'accelerator_owned_index_bytes')::int8)
            AS owned_index_bytes,
        max((trace->>'accelerator_membership_bytes')::int8)
            AS membership_bytes,
        max((trace->>'accelerator_candidate_scratch_bytes')::int8)
            AS candidate_scratch_bytes,
        max((trace->>'accelerator_forward_scratch_bytes')::int8)
            AS forward_scratch_bytes,
        max((trace->>'accelerator_residual_scratch_bytes')::int8)
            AS residual_scratch_bytes,
        max((trace->>'semantic_bmp_query_bytes')::int8)
            AS semantic_bmp_query_bytes,
        min(backend_rss_bytes) AS minimum_backend_rss_bytes,
        max(backend_rss_bytes) AS maximum_backend_rss_bytes
    FROM bench.cq3_full_results
    WHERE route = current_setting('application_name')
    GROUP BY route, filter_name
), compared AS (
    SELECT
        normal.filter_name,
        count(*) AS normal_hits,
        count(exact.doc_ord) AS shared_hits
    FROM bench.cq3_full_hits AS normal
    LEFT JOIN bench.cq3_full_hits AS exact
      ON exact.route = :'candidate_route'
     AND exact.filter_name = normal.filter_name
     AND exact.doc_ord = normal.doc_ord
    WHERE normal.route = current_setting('application_name')
    GROUP BY normal.filter_name
), overlap_summary AS (
    SELECT
        filter_name,
        normal_hits,
        shared_hits,
        round(shared_hits::numeric / NULLIF(normal_hits, 0), 6) AS overlap
    FROM compared
)
SELECT json_build_object(
    'suite', 'cq3_normal_route_probe',
    'route', current_setting('application_name'),
    'forward_route', current_setting('ii42.test_filtered_forward_route'),
    'candidate_route', :'candidate_route',
    'summaries', (
        SELECT json_agg(route_summary ORDER BY filter_name)
        FROM route_summary
    ),
    'overlap', (
        SELECT json_agg(overlap_summary ORDER BY filter_name)
        FROM overlap_summary
    )
);
