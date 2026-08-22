\set ON_ERROR_STOP on
SET statement_timeout = '10min';

DO $preflight$
DECLARE
    index_persistence "char";
    heap_persistence "char";
    index_valid bool;
    index_ready bool;
    index_live bool;
    generation_status jsonb;
BEGIN
    SELECT
        index_relation.relpersistence,
        heap_relation.relpersistence,
        index_catalog.indisvalid,
        index_catalog.indisready,
        index_catalog.indislive,
        ii42_index_generation_status_internal(
            index_relation.oid
        )::jsonb
    INTO
        index_persistence,
        heap_persistence,
        index_valid,
        index_ready,
        index_live,
        generation_status
    FROM pg_class AS index_relation
    JOIN pg_index AS index_catalog
      ON index_catalog.indexrelid = index_relation.oid
    JOIN pg_class AS heap_relation
      ON heap_relation.oid = index_catalog.indrelid
    WHERE index_relation.oid = 'bench.pubmed_full_v2_idx'::regclass;

    IF index_persistence <> 'p' OR heap_persistence <> 'p' THEN
        RAISE EXCEPTION
            'CQ-3 qualification requires a permanent heap and index';
    END IF;
    IF NOT index_valid OR NOT index_ready OR NOT index_live THEN
        RAISE EXCEPTION 'CQ-3 qualification index is not query-ready';
    END IF;
    IF NOT coalesce((generation_status->>'valid')::bool, false) OR
       coalesce((generation_status->>'docs')::int8, 0) <= 0 OR
       coalesce(
           (generation_status#>>'{primary,segment_count}')::int8,
           0
       ) <= 0 OR
       coalesce(
           (generation_status#>>'{posting,record_count}')::int8,
           0
       ) <= 0 THEN
        RAISE EXCEPTION
            'CQ-3 qualification root is empty or invalid: %',
            generation_status;
    END IF;
END
$preflight$;

DROP TABLE IF EXISTS bench.cq3_full_filter_sets;
DROP TABLE IF EXISTS bench.cq3_full_query_vector;
DROP TABLE IF EXISTS bench.cq3_full_root_identity;
DROP TABLE IF EXISTS bench.cq3_full_results;
DROP TABLE IF EXISTS bench.cq3_full_hits;

CREATE TABLE bench.cq3_full_filter_sets(
    name text PRIMARY KEY,
    tids tid[]
);
WITH aggregated AS (
    SELECT
        array_agg(ctid ORDER BY ctid) FILTER (
            WHERE mod(pmid, 161) = 0
        ) AS p006,
        array_agg(ctid ORDER BY ctid) FILTER (
            WHERE mod(pmid, 10) = 0
        ) AS p100,
        array_agg(ctid ORDER BY ctid) FILTER (
            WHERE mod(pmid, 2) = 0
        ) AS p500
    FROM bench.pubmed_full
)
INSERT INTO bench.cq3_full_filter_sets(name, tids)
SELECT filter_set.name, filter_set.tids
FROM aggregated
CROSS JOIN LATERAL (
    VALUES
        ('p006', aggregated.p006),
        ('p100', aggregated.p100),
        ('p500', aggregated.p500)
) AS filter_set(name, tids);

INSERT INTO bench.cq3_full_filter_sets(name, tids)
VALUES ('unfiltered', NULL);

CREATE TABLE bench.cq3_full_query_vector AS
WITH encoded AS MATERIALIZED (
    SELECT ii42_encode_text_internal(
        'bench.pubmed_full_v2_idx'::regclass,
        'cancer immunotherapy biomarkers'
    ) AS value
)
SELECT
    ARRAY(
        SELECT atom.value::int4
        FROM jsonb_array_elements_text(encoded.value->'atoms')
            WITH ORDINALITY AS atom(value, ordinality)
        ORDER BY atom.ordinality
    ) AS atoms,
    ARRAY(
        SELECT weight.value::real
        FROM jsonb_array_elements_text(encoded.value->'weights')
            WITH ORDINALITY AS weight(value, ordinality)
        ORDER BY weight.ordinality
    ) AS weights,
    encoded.value->>'runtime_signature' AS signature
FROM encoded;

CREATE TABLE bench.cq3_full_results(
    route text NOT NULL,
    filter_name text NOT NULL,
    attempt int4 NOT NULL,
    elapsed_ms float8 NOT NULL,
    hit_count int4 NOT NULL,
    backend_memory_bytes int8 NOT NULL,
    backend_rss_bytes int8 NOT NULL,
    trace jsonb NOT NULL
);
CREATE TABLE bench.cq3_full_root_identity(
    route text NOT NULL,
    checkpoint text NOT NULL,
    identity jsonb NOT NULL,
    PRIMARY KEY (route, checkpoint)
);
CREATE TABLE bench.cq3_full_hits(
    route text NOT NULL,
    filter_name text NOT NULL,
    rank int4 NOT NULL,
    doc_ord int4 NOT NULL,
    score float8 NOT NULL
);

SELECT name, cardinality(tids) AS allowed_documents
FROM bench.cq3_full_filter_sets
ORDER BY name;
SELECT cardinality(atoms) AS atoms, signature
FROM bench.cq3_full_query_vector;
