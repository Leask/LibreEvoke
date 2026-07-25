\set ECHO none

CREATE EXTENSION ii42;

CREATE TABLE evidence_resident_generations (
    generation_id text PRIMARY KEY,
    generation bytea NOT NULL
);

INSERT INTO evidence_resident_generations VALUES (
    'synthetic-v1',
    public.ii42_evidence_atom_build_compact_generation(
        4,
        6,
        3,
        ARRAY[0,2,3,4,6,7,9]::int4[],
        ARRAY[0,1,0,1,0,1,2,0,1]::int4[],
        ARRAY[1.0,0.5,0.8,2.0,1.0,1.0,3.0,0.2,0.3]::real[],
        ARRAY[0,4,8,9]::int4[],
        ARRAY[0,3,1,5,2,3,0,5,4]::int4[],
        ARRAY[1.0,1.0,0.8,0.2,2.0,1.0,0.5,0.3,3.0]::real[]
    )
);

CREATE TEMP TABLE evidence_resident_reference AS
SELECT rank, doc_ord, score
FROM public.ii42_evidence_atom_query(
    (
        SELECT generation
        FROM evidence_resident_generations
        WHERE generation_id = 'synthetic-v1'
    ),
    ARRAY[0,1]::int4[],
    ARRAY[1.0,1.0]::real[],
    3,
    ARRAY[
        '(0,1)'::tid,
        '(0,2)'::tid,
        '(0,3)'::tid,
        '(0,4)'::tid,
        '(0,5)'::tid,
        '(0,6)'::tid
    ]
);

CREATE TEMP TABLE evidence_resident_warm AS
SELECT rank, doc_ord, score
FROM public.ii42_evidence_atom_query_by_id(
    'evidence_resident_generations'::regclass,
    'synthetic-v1',
    ARRAY[0,1]::int4[],
    ARRAY[1.0,1.0]::real[],
    3,
    ARRAY[
        '(0,1)'::tid,
        '(0,2)'::tid,
        '(0,3)'::tid,
        '(0,4)'::tid,
        '(0,5)'::tid,
        '(0,6)'::tid
    ]
);

CREATE TEMP TABLE evidence_resident_result AS
SELECT rank, doc_ord, score, memory_bytes
FROM public.ii42_evidence_atom_query_by_id(
    'evidence_resident_generations'::regclass,
    'synthetic-v1',
    ARRAY[0,1]::int4[],
    ARRAY[1.0,1.0]::real[],
    3,
    ARRAY[
        '(0,1)'::tid,
        '(0,2)'::tid,
        '(0,3)'::tid,
        '(0,4)'::tid,
        '(0,5)'::tid,
        '(0,6)'::tid
    ]
);

COPY (
    SELECT
        current_setting('ii42.shared_generation_cache_size') = '64MB' AND
        (
            SELECT array_agg(doc_ord ORDER BY rank)
            FROM evidence_resident_result
        ) = ARRAY[2,3,0] AND
        (
            SELECT min(memory_bytes)
            FROM evidence_resident_result
        ) = (
            SELECT octet_length(generation)
            FROM evidence_resident_generations
            WHERE generation_id = 'synthetic-v1'
        ) AND
        NOT EXISTS (
            (SELECT rank, doc_ord, score
             FROM evidence_resident_reference
             EXCEPT ALL
             SELECT rank, doc_ord, score
             FROM evidence_resident_result)
            UNION ALL
            (SELECT rank, doc_ord, score
             FROM evidence_resident_result
             EXCEPT ALL
             SELECT rank, doc_ord, score
             FROM evidence_resident_reference)
        ) AS resident_matches_reference
) TO STDOUT;

CREATE TEMP TABLE evidence_resident_hidden_reference AS
SELECT rank, doc_ord, score
FROM public.ii42_evidence_atom_query(
    (
        SELECT generation
        FROM evidence_resident_generations
        WHERE generation_id = 'synthetic-v1'
    ),
    ARRAY[0,1]::int4[],
    ARRAY[1.0,1.0]::real[],
    3,
    ARRAY[
        '(0,1)'::tid,
        '(0,2)'::tid,
        NULL::tid,
        '(0,4)'::tid,
        '(0,5)'::tid,
        '(0,6)'::tid
    ]
);

CREATE TEMP TABLE evidence_resident_hidden_result AS
SELECT rank, doc_ord, score
FROM public.ii42_evidence_atom_query_by_id(
    'evidence_resident_generations'::regclass,
    'synthetic-v1',
    ARRAY[0,1]::int4[],
    ARRAY[1.0,1.0]::real[],
    3,
    ARRAY[
        '(0,1)'::tid,
        '(0,2)'::tid,
        NULL::tid,
        '(0,4)'::tid,
        '(0,5)'::tid,
        '(0,6)'::tid
    ]
);

COPY (
    SELECT
        (
            SELECT array_agg(doc_ord ORDER BY rank)
            FROM evidence_resident_hidden_result
        ) = ARRAY[3,0,1] AND
        NOT EXISTS (
            (SELECT * FROM evidence_resident_hidden_reference
             EXCEPT ALL
             SELECT * FROM evidence_resident_hidden_result)
            UNION ALL
            (SELECT * FROM evidence_resident_hidden_result
             EXCEPT ALL
             SELECT * FROM evidence_resident_hidden_reference)
        ) AS resident_skips_hidden_reference
) TO STDOUT;

WITH payload AS (
    SELECT
        ARRAY(
            SELECT i
            FROM generate_series(0, 10000) AS i
            ORDER BY i
        )::int4[] AS doc_starts,
        ARRAY(
            SELECT 0
            FROM generate_series(0, 9999) AS i
            ORDER BY i
        )::int4[] AS doc_atom_ids,
        ARRAY(
            SELECT (
                mod(i::bigint * 1103515245 + 12345, 2147483647)
                    ::double precision / 2147483647.0
            )::real
            FROM generate_series(0, 9999) AS i
            ORDER BY i
        )::real[] AS impacts,
        ARRAY[0,10000]::int4[] AS head_starts,
        ARRAY(
            SELECT i
            FROM generate_series(0, 9999) AS i
            ORDER BY i
        )::int4[] AS head_doc_ords
)
INSERT INTO evidence_resident_generations
SELECT
    'synthetic-random-10000',
    public.ii42_evidence_atom_build_compact_generation(
        10000,
        10000,
        1,
        doc_starts,
        doc_atom_ids,
        impacts,
        head_starts,
        head_doc_ords,
        impacts
    )
FROM payload;

CREATE TEMP TABLE evidence_resident_random_inputs AS
SELECT ARRAY(
    SELECT format('(%s,%s)', i / 200, i % 200 + 1)::tid
    FROM generate_series(0, 9999) AS i
    ORDER BY i
) AS doc_tids;

CREATE TEMP TABLE evidence_resident_random_reference AS
SELECT rank, doc_ord, score
FROM public.ii42_evidence_atom_query(
    (
        SELECT generation
        FROM evidence_resident_generations
        WHERE generation_id = 'synthetic-random-10000'
    ),
    ARRAY[0]::int4[],
    ARRAY[1.0]::real[],
    100,
    (SELECT doc_tids FROM evidence_resident_random_inputs)
);

CREATE TEMP TABLE evidence_resident_random_warm AS
SELECT rank, doc_ord, score
FROM public.ii42_evidence_atom_query_by_id(
    'evidence_resident_generations'::regclass,
    'synthetic-random-10000',
    ARRAY[0]::int4[],
    ARRAY[1.0]::real[],
    100,
    (SELECT doc_tids FROM evidence_resident_random_inputs)
);

CREATE TEMP TABLE evidence_resident_random_result AS
SELECT rank, doc_ord, score, memory_bytes
FROM public.ii42_evidence_atom_query_by_id(
    'evidence_resident_generations'::regclass,
    'synthetic-random-10000',
    ARRAY[0]::int4[],
    ARRAY[1.0]::real[],
    100,
    (SELECT doc_tids FROM evidence_resident_random_inputs)
);

COPY (
    SELECT
        (
            SELECT count(*)
            FROM evidence_resident_random_result
        ) = 100 AND
        (
            SELECT min(memory_bytes)
            FROM evidence_resident_random_result
        ) = (
            SELECT octet_length(generation)
            FROM evidence_resident_generations
            WHERE generation_id = 'synthetic-random-10000'
        ) AND
        NOT EXISTS (
            (SELECT rank, doc_ord, score
             FROM evidence_resident_random_reference
             EXCEPT ALL
             SELECT rank, doc_ord, score
             FROM evidence_resident_random_result)
            UNION ALL
            (SELECT rank, doc_ord, score
             FROM evidence_resident_random_result
             EXCEPT ALL
             SELECT rank, doc_ord, score
             FROM evidence_resident_random_reference)
        ) AS random_resident_matches_reference
) TO STDOUT;

\set ECHO all
