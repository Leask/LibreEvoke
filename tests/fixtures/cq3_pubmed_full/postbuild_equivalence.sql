\set ON_ERROR_STOP on

\if :{?baseline_index}
\else
    \set baseline_index bench.pubmed_full_v2_idx
\endif
\if :{?candidate_index}
\else
    \set candidate_index bench.pubmed_full_cq3e_streamed_idx
\endif

SET statement_timeout = '30min';
SET ii42.test_disable_semantic_accelerator = on;

CREATE TEMP TABLE cq3e_queries(query text PRIMARY KEY);
INSERT INTO cq3e_queries(query) VALUES
    ('cancer immunotherapy survival'),
    ('gene expression biomarker'),
    ('cardiovascular disease prevention'),
    ('machine learning clinical diagnosis'),
    ('public health intervention');

CREATE TEMP TABLE cq3e_hits AS
SELECT
    queries.query,
    'old'::text AS root,
    hit.rank_position,
    hit.doc_id,
    hit.score
FROM cq3e_queries AS queries
CROSS JOIN LATERAL ii42_search(
    :'baseline_index'::regclass,
    queries.query,
    100
) WITH ORDINALITY AS hit(ctid, doc_id, score, rank_position)
UNION ALL
SELECT
    queries.query,
    'new'::text AS root,
    hit.rank_position,
    hit.doc_id,
    hit.score
FROM cq3e_queries AS queries
CROSS JOIN LATERAL ii42_search(
    :'candidate_index'::regclass,
    queries.query,
    100
) WITH ORDINALITY AS hit(ctid, doc_id, score, rank_position);

WITH old_hits AS (
    SELECT query, rank_position, doc_id, score
    FROM cq3e_hits
    WHERE root = 'old'
), new_hits AS (
    SELECT query, rank_position, doc_id, score
    FROM cq3e_hits
    WHERE root = 'new'
), membership AS (
    SELECT
        coalesce(old_hits.query, new_hits.query) AS query,
        count(*) FILTER (WHERE old_hits.doc_id IS NOT NULL) AS old_count,
        count(*) FILTER (WHERE new_hits.doc_id IS NOT NULL) AS new_count,
        count(*) FILTER (
            WHERE old_hits.doc_id IS NULL
               OR new_hits.doc_id IS NULL
        ) AS membership_diff
    FROM old_hits
    FULL JOIN new_hits USING (query, doc_id)
    GROUP BY coalesce(old_hits.query, new_hits.query)
), ranked AS (
    SELECT
        coalesce(old_hits.query, new_hits.query) AS query,
        count(*) FILTER (
            WHERE old_hits.rank_position IS NULL
               OR new_hits.rank_position IS NULL
               OR old_hits.doc_id <> new_hits.doc_id
        ) AS rank_identity_diff,
        count(*) FILTER (
            WHERE old_hits.rank_position IS NOT NULL
              AND new_hits.rank_position IS NOT NULL
              AND pg_catalog.float4send(old_hits.score)
                  <> pg_catalog.float4send(new_hits.score)
        ) AS score_bit_diff
    FROM old_hits
    FULL JOIN new_hits USING (query, rank_position)
    GROUP BY coalesce(old_hits.query, new_hits.query)
), comparison AS (
    SELECT
        membership.query,
        membership.old_count,
        membership.new_count,
        membership.membership_diff,
        ranked.rank_identity_diff,
        ranked.score_bit_diff
    FROM membership
    JOIN ranked USING (query)
)
SELECT *
FROM comparison
ORDER BY query;

WITH old_hits AS (
    SELECT query, rank_position, doc_id, score
    FROM cq3e_hits
    WHERE root = 'old'
), new_hits AS (
    SELECT query, rank_position, doc_id, score
    FROM cq3e_hits
    WHERE root = 'new'
), membership AS (
    SELECT
        coalesce(old_hits.query, new_hits.query) AS query,
        count(*) FILTER (WHERE old_hits.doc_id IS NOT NULL) AS old_count,
        count(*) FILTER (WHERE new_hits.doc_id IS NOT NULL) AS new_count,
        count(*) FILTER (
            WHERE old_hits.doc_id IS NULL
               OR new_hits.doc_id IS NULL
        ) AS membership_diff
    FROM old_hits
    FULL JOIN new_hits USING (query, doc_id)
    GROUP BY coalesce(old_hits.query, new_hits.query)
), ranked AS (
    SELECT
        coalesce(old_hits.query, new_hits.query) AS query,
        count(*) FILTER (
            WHERE old_hits.rank_position IS NULL
               OR new_hits.rank_position IS NULL
               OR old_hits.doc_id <> new_hits.doc_id
        ) AS rank_identity_diff,
        count(*) FILTER (
            WHERE old_hits.rank_position IS NOT NULL
              AND new_hits.rank_position IS NOT NULL
              AND pg_catalog.float4send(old_hits.score)
                  <> pg_catalog.float4send(new_hits.score)
        ) AS score_bit_diff
    FROM old_hits
    FULL JOIN new_hits USING (query, rank_position)
    GROUP BY coalesce(old_hits.query, new_hits.query)
), comparison AS (
    SELECT
        membership.query,
        membership.old_count,
        membership.new_count,
        membership.membership_diff,
        ranked.rank_identity_diff,
        ranked.score_bit_diff
    FROM membership
    JOIN ranked USING (query)
)
SELECT
    count(*) = 5 AND bool_and(
        old_count = 100 AND
        new_count = 100 AND
        membership_diff = 0 AND
        rank_identity_diff = 0 AND
        score_bit_diff = 0
    ) AS equivalence_ok
FROM comparison
\gset
\if :equivalence_ok
\else
    DO $failure$
    BEGIN
        RAISE EXCEPTION
            'CQ-3E qualification failed: old/new ranked results differ';
    END
    $failure$;
\endif

SELECT
    query,
    root,
    count(*) AS hit_count,
    md5(string_agg(
        rank_position::text || ':' || doc_id::text || ':' ||
            encode(pg_catalog.float4send(score), 'hex'),
        ',' ORDER BY rank_position
    )) AS ranked_result_digest
FROM cq3e_hits
GROUP BY query, root
ORDER BY query, root;
