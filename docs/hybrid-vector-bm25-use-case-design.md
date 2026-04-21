# Hybrid Vector/BM25 Search Use-Case Design

This document records the first concrete use-case design for hybrid
Vector/BM25 retrieval in the current Commons deployment.

The goal is not to describe every possible hybrid strategy. The goal is to
describe the workload we actually have, the shape of the current data, and the
first design that is both operationally realistic and easy to validate.

## Current Database Layout

The live retrieval design currently centers on three corpora:

1. `commons.data_arxiv`
2. `commons.data_pubmed`
3. `commons.data_policy_ca`

There is also one policy-specific chunk table:

- `commons.data_policy_ca_chunks`

And one shared content chunk table:

- `commons.sys_chunks`

The serving pattern is:

- the main table is responsible for finding the right documents
- chunk content is responsible for giving the answer stage enough detail
- BM25 handles exact lexical relevance
- vector similarity handles semantic recall

## Rough Scale

The current live corpus scale on `elm` is approximately:

- `commons.data_arxiv`: about `2.85M` rows
- `commons.data_pubmed`: about `7.06M` rows
- `commons.data_policy_ca`: about `766K` rows
- `commons.data_policy_ca_chunks`: about `4.38M` rows
- `commons.sys_chunks`: about `42K` rows

These numbers matter because a design that is acceptable on a small dataset
can be completely wrong once candidate generation reaches the million-row
range.

## Key Search Fields

### arXiv

`commons.data_arxiv` currently exposes the important retrieval fields:

- `title text`
- `abstract text`
- `authors text[]`
- `categories text[]`
- `organizations text`
- `vector halfvec`

Active retrieval indexes:

- `data_arxiv__title_abstract__field_aware_bm25_idx`
- `data_arxiv__vector__vchord_idx`

Supporting filter indexes include:

- `data_arxiv__categories__gin_idx`
- `data_arxiv__organizations__trgm_idx`

### PubMed

`commons.data_pubmed` currently exposes:

- `title text`
- `abstract text`
- `authors text[]`
- `journal_title citext`
- `categories text[]`
- `vector halfvec`

Active retrieval indexes:

- `data_pubmed__title_abstract__field_aware_bm25_idx`
- `data_pubmed__vector__vchord_idx`

### California policy

`commons.data_policy_ca` currently exposes:

- `title text`
- `description text`

Active retrieval index:

- `data_policy_ca__title_description__field_aware_bm25_idx`

`commons.data_policy_ca_chunks` currently exposes:

- `policy_ca_doc_id uuid`
- `content text`
- `vector halfvec(256)`

Active retrieval indexes:

- `data_policy_ca_chunks__content__bm25_idx`
- `data_policy_ca_chunks__vector__vchord_idx`

## The Query We Actually Need

The real workload is not:

- pure BM25
- pure vector top-k
- or filter-only search

The real query shape is:

1. apply some relational constraints
2. retrieve semantically relevant candidates using vector search
3. retrieve lexically exact candidates using BM25
4. rank once using a fused score
5. return the final top-k rows from the main serving table

Typical filters include:

- `authors`
- `journal_title`
- `categories`
- time ranges
- source-specific metadata such as `organizations`

The key product requirement is that vector should remain the primary relevance
signal. BM25 is important, but BM25 is not the dominant ranking source for
these AI retrieval workloads.

## Why Planner-Driven Single-SQL Is Not Enough

A naive query shape often looks like this:

```sql
SELECT *
FROM docs
WHERE ...
ORDER BY vector <-> query_vector
LIMIT k;
```

That shape leaves too much to the PostgreSQL planner.

For this workload, that is dangerous because:

- the planner may choose a filter-first path
- the vector ANN index may not be used
- the result may become an exact rerank over a small filtered set
- the product intent of vector-first retrieval is lost

This is acceptable for some analytical queries. It is not the right default
for our serving path.

## Why Single-Source Candidate Generation Is Not Enough

A first reaction is often:

- fetch `LIMIT 1000` from vector
- apply filters
- then rerank

That is still not good enough.

If the filter is hard:

- `1000` may be too small
- the post-filter set may be empty or too thin

If the filter is weak:

- `1000` may be wasteful

If BM25 is not consulted at all:

- lexically precise hits may disappear

So the correct first design is not "vector only, then filter". It is a pooled
candidate design.

## V1 Candidate Strategy

The first design uses two candidate sources:

1. vector candidates
2. BM25 candidates

Then:

3. union the document identities
4. apply relational filters on the pooled candidates
5. compute the final hybrid score once
6. return final top-k

This has three immediate benefits:

- vector retains an explicit candidate path
- BM25 can recover exact lexical hits
- filters operate on a much smaller working set than the whole table

The first SQL prototype keeps candidate budgets fixed only because that makes
validation easier. Adaptive expansion is the natural next step.

## Why Raw L2 Should Not Be Added To BM25

In the current Commons embedding path, query vectors are:

- prefixed with `query: `
- truncated to 256 dimensions
- L2-normalized

Under that setup, the vectors lie on the unit sphere. For unit vectors:

```text
||u - v||^2 = 2 - 2 cos(u, v)
cos(u, v) = 1 - (l2^2 / 2)
```

That means the current L2 distance is really a monotonic transform of cosine
similarity. It is not an arbitrary Euclidean magnitude.

So:

- `l2` is lower-is-better
- BM25 is higher-is-better
- direct addition is meaningless

The first correction is to map L2 back into a cosine-like similarity space.

## Why Raw BM25 Should Not Be Treated As Global

BM25 raw score is meaningful inside one query result set, but it is not
globally calibrated across queries.

Different queries produce different score ranges because of:

- token rarity
- query length
- field hit structure
- query normalization options

So a score-fusion design should treat BM25 as a query-local signal unless a
stronger calibration layer is introduced.

## V1 Score Formula

The first design uses:

```text
vector_sim = clamp(1 - (l2^2 / 2), 0, 1)
bm25_norm = bm25_score / max_bm25_score_in_pool
hybrid_score = sqrt(vector_sim) + 0.6 * bm25_norm
```

This has a deliberate bias:

- vector remains the primary relevance signal
- BM25 acts as a lexical precision boost
- a document can still rank from strong semantic evidence alone
- BM25 helps exact terminology without overwhelming semantic relevance

The `sqrt(vector_sim)` transform is intentionally mild. It widens separation
between stronger semantic hits while keeping the score easy to inspect.

## Why Pool-Local BM25 Normalization

The normalization denominator is the maximum BM25 score in the filtered
candidate pool, not the maximum BM25 score in the original unfiltered BM25
candidate set.

That matters because the final ranking is over the filtered pool. If
normalization is computed before filtering, the scale can be set by rows that
are not even eligible for the final answer.

So the more correct V1 semantics are:

- generate candidates
- filter pooled candidates
- normalize BM25 across the rows that still matter
- compute the hybrid score once

## arXiv Validation

The first validation target was `commons.data_arxiv`.

This corpus is a good first target because:

- its main serving table already has both BM25 and vector indexes
- the BM25 index is not stale
- the main filter columns already have supporting indexes
- relevance is easy to inspect manually

The first test used:

- seed vector from `2311.03739`
- BM25 query text `automated proof synthesis rust`
- field-aware BM25 weights:
  - `title = 2.0`
  - `abstract = 1.0`
- relational filters:
  - `categories @> ARRAY['cs.AI']`
  - `organizations ILIKE '%microsoft research%'`

Observed top results were semantically correct:

1. `2311.03739` `Leveraging Large Language Models for Automated Proof Synthesis in Rust`
2. `2409.13082` `AutoVerus: Automated Proof Generation for Rust Code`
3. `2410.15756` `Automated Proof Generation for Rust Code via Self-Evolution`

This is exactly the kind of mixed lexical/semantic neighborhood we want.

## Efficiency Notes From The First Run

Two execution details matter:

1. the vector candidate branch must use an external query vector constant
2. PostgreSQL JIT can dominate total latency for this query shape

When the vector branch was written in a way that let planner treat the query
vector as a row-derived expression, the engine fell back to a table scan on
the vector side. That shape is not acceptable for production use.

Once the query vector was supplied as a constant client variable, the vector
branch correctly used `data_arxiv__vector__vchord_idx`.

Measured on the corrected shape:

- with JIT on: about `1.88s`
- with `jit = off`: about `163 ms`

That means the retrieval design itself is already in a useful latency range.
The long version was mostly PostgreSQL JIT overhead, not candidate generation
or score fusion cost.

## What This V1 Solves

This design solves the first practical problem:

- one request
- explicit vector path
- explicit BM25 path
- pooled candidates
- relational filters
- final fused top-k ordering

It gives us a concrete baseline for:

- result quality review
- candidate budget tuning
- score-shape review
- later API design

## Reference SQL Prototype

The current arXiv prototype is intentionally explicit. It keeps vector
candidates, BM25 candidates, pooled identities, filter application, and final
score computation visible in one statement.

The query expects a client-side `psql` variable named `query_vector`.

```sql
WITH params AS (
    SELECT
        'automated proof synthesis rust'::text AS bm25_query,
        ARRAY['title', 'abstract']::text[] AS field_names,
        ARRAY[2.0, 1.0]::real[] AS field_weights,
        300::int4 AS vector_candidate_k,
        300::int4 AS bm25_candidate_k,
        20::int4 AS final_k
),
vector_candidates AS (
    SELECT
        a.ctid,
        a.id,
        (a.vector <-> (:'query_vector')::halfvec(256))::real AS distance
    FROM commons.data_arxiv AS a
    CROSS JOIN params AS p
    WHERE a.vector IS NOT NULL
    ORDER BY a.vector <-> (:'query_vector')::halfvec(256)
    LIMIT (
        SELECT vector_candidate_k
        FROM params
    )
),
bm25_hits AS (
    SELECT h.ctid, h.score
    FROM params AS p
    CROSS JOIN LATERAL psql_bm25s_field_aware_query(
        'commons.data_arxiv__title_abstract__field_aware_bm25_idx'::regclass,
        p.bm25_query,
        p.field_names,
        p.field_weights,
        p.bm25_candidate_k
    ) AS h
),
bm25_candidates AS (
    SELECT
        a.ctid,
        a.id,
        h.score
    FROM bm25_hits AS h
    JOIN commons.data_arxiv AS a
      ON a.ctid = h.ctid
),
candidate_pool AS (
    SELECT ctid, id
    FROM vector_candidates
    UNION
    SELECT ctid, id
    FROM bm25_candidates
),
filtered_docs AS (
    SELECT
        a.ctid,
        a.id,
        a.title,
        a.categories,
        a.organizations
    FROM candidate_pool AS p
    JOIN commons.data_arxiv AS a
      ON a.id = p.id
    WHERE a.categories @> ARRAY['cs.AI']::text[]
      AND a.organizations ILIKE '%microsoft research%'
),
pool_max AS (
    SELECT COALESCE(MAX(b.score), 0.0::real) AS max_bm25_score
    FROM filtered_docs AS d
    LEFT JOIN bm25_candidates AS b
      ON b.id = d.id
),
scored AS (
    SELECT
        d.id,
        d.title,
        d.categories,
        d.organizations,
        v.distance,
        b.score AS bm25_score,
        GREATEST(
            0.0::double precision,
            1.0::double precision
                - ((v.distance::double precision * v.distance::double precision)
                / 2.0::double precision)
        ) AS vector_sim,
        CASE
            WHEN m.max_bm25_score > 0.0::real
                THEN b.score / m.max_bm25_score
            ELSE 0.0::real
        END AS bm25_norm
    FROM filtered_docs AS d
    LEFT JOIN vector_candidates AS v
      ON v.id = d.id
    LEFT JOIN bm25_candidates AS b
      ON b.id = d.id
    CROSS JOIN pool_max AS m
)
SELECT
    s.id,
    s.title,
    s.distance,
    s.bm25_score,
    s.vector_sim,
    s.bm25_norm,
    (
        COALESCE(SQRT(s.vector_sim), 0.0::double precision)
        + 0.6::double precision
            * COALESCE(s.bm25_norm::double precision, 0.0::double precision)
    ) AS hybrid_score
FROM scored AS s
ORDER BY hybrid_score DESC, s.id
LIMIT (
    SELECT final_k
    FROM params
);
```

Suggested `psql` session shape:

```sql
\set query_vector [0.1,0.2,...]
SET LOCAL jit = off;
SET LOCAL vchordrq.probes = 100;
```

## What This V1 Does Not Solve Yet

This is still an initial serving design. It does not yet solve:

- adaptive candidate expansion
- global BM25 calibration
- dynamic weighting by query class
- planner-independent packaged SQL helpers
- extension-level formal API for this exact retrieval shape

Those are later steps. They should be built on top of a validated use case,
not invented before we have one.

## Related Files

- [Hybrid Vector/BM25 Search](hybrid-search.md)
- [Hybrid Fusion Engine](hybrid-fusion-engine.md)
