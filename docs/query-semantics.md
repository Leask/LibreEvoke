# Query Semantics

## Canonical Retrieval

Applications search every II-42 index through:

```sql
SELECT *
FROM ii42_search(
    'docs_body_idx'::regclass,
    'query text',
    20
);
```

The stored `sae` option selects exact BM25 or unified lexical/semantic scoring.
Applications do not select a scorer. Semantic-enabled mutation is
eventual-only, but queries always use the current checked page-native root and
snapshot-visible linked L0.

`ii42_search(...)` returns `ctid`, index-local `doc_id`, and `score`. Join by
`ctid` inside the same statement:

```sql
SELECT d.id, d.body, hit.score
FROM ii42_search('docs_body_idx'::regclass, 'query text', 20) AS hit
JOIN docs AS d ON d.ctid = hit.ctid
ORDER BY hit.score DESC, d.id;
```

`doc_id` is an internal slot and may change after rebuild. It is not a durable
application identifier.

## BM25 Semantics

BM25 scores come from the selected `method`, `idf_method`, `k1`, `b`, and
`delta` index contract. Omitted query normalization arguments inherit scalar
text index options. Explicit overrides are useful for diagnostics but should
not silently differ from indexing policy.

The extension-owner exact support functions are:

- `ii42_query_ids(...)` for `int4[]`;
- `ii42_query_tokens(...)` for text token arrays;
- `ii42_query(...)` for raw text.

They are revoked from `PUBLIC`, reject semantic-enabled indexes, and exist for
regression/benchmark isolation rather than application routing.

## Semantic Semantics

For `sae = true`, one query encoder emits weighted atoms defined by the model
checkout. Lexical and semantic postings contribute to one score accumulator
and one top-k result. There is no ANN query or post-retrieval fusion stage.

On `field_aware = true` indexes, lexical and semantic atoms are namespaced per
field. The ordinary `ii42_search(index, query, k)` overload searches every
field with weight `1.0`; the field-aware overload selects fields and computes
`sum(field_weight * (field_BM25 + field_SAE))`. Both forms traverse the same
physical posting index and use the same accumulator.

BM25-only query overrides and `weight_mask` are rejected. Query encoding,
document encoding, atom identity, normalization, and scoring profile must share
the same validated contract. A mismatch makes `ii42_index_status(...)`
non-ready and search fails closed.

A newly committed semantic row may initially have lexical evidence only. This
is a valid progressive state, not a second index. Shared workers later append
semantic completion for the same document version.

## MVCC And Freshness

Returned rows follow the statement snapshot:

- aborted and rolled-back writes are invisible;
- committed upserts are visible according to the selected consistency policy;
- superseded and deleted heap tuples cannot be returned;
- `VACUUM (INDEX_CLEANUP ON)` supplies exact dead-TID retirement so corpus
  statistics and reusable storage converge.

One search statement pins its root and heap snapshot while maintenance
publishes a new descendant. A later statement sees the then-current committed
root and visible L0 frontier. Query execution never mixes roots within one
statement.

II-42 does not retain a historical ranking root for every transaction
snapshot. Two statements in one long `REPEATABLE READ` transaction therefore
keep identical heap visibility but may use different current index roots and
corpus statistics after concurrent commits. That can change scores or top-k
membership, but snapshot-invisible tuple versions are still rejected. An
application that requires ranking to remain fixed across statements must
materialize the first statement's results.

## Ordering And Ties

`ii42_search(...)` returns the index top-k. When joining or presenting results,
add an explicit deterministic secondary key:

```sql
ORDER BY hit.score DESC, source.id
```

Do not assume `ctid` or `doc_id` is stable across `VACUUM FULL`, table rewrite,
or `REINDEX`.

## PostgreSQL Operators

### `@@`

For `text[]` and `varchar[]`, `document @@ 'query text'` is a boolean
document-match predicate. It does not carry the corpus-level top-k score.

PostgreSQL already defines `text @@ text`; II-42 does not overload that raw
scalar shape. Owner diagnostics can use the prepared-query `@@@` surface.

### `<=>`

`ORDER BY value <=> query ASC LIMIT k` is the planner-visible BM25 ordering
surface. It has full index ranking semantics only when PostgreSQL selects a
real `ii42` index scan. A scalar evaluation outside that scan is a local
distance calculation, not a corpus retrieval oracle.

These operators are BM25-specific and do not dispatch to semantic scoring.

## Prepared Diagnostics And Product Composition

Prepared-query and ranked-query helpers are owner-only diagnostics. The public
`ii42_search(...)` overload provides custom field weighting inside one
field-aware index. Fusion and hybrid helpers are public composition APIs above
one or more independently queried indexes. Neither category changes a source
index's page-native scorer or lifecycle.

- prepared values bind normalization and index context;
- ranked values bundle prepared input, order tokens, `k`, and optional mask;
- field-aware search varies whole-field weights inside one BM25 or SAE index;
- fusion/hybrid APIs combine already retrieved candidate rows.

Application code should use `ii42_search(...)` for one index. Use fusion or
hybrid composition only when the application deliberately combines multiple
II-42 indexes or an II-42 source with another retrieval engine.

## Weight Masks

In BM25 diagnostics, `weight_mask` is defined over the pinned root's document
slot domain. Slots introduced later in linked L0 have no valid mask entry and
are omitted until a descendant root exposes a maskable domain. Current
retirements still apply.

Semantic-enabled search does not accept `weight_mask`.

## Filtering

SAE-enabled indexes support exact filtered top-k over a TID set. Build the set
from the indexed table in the same statement and snapshot, then pass it to the
`tid[]` overload:

```sql
WITH allowed AS MATERIALIZED (
    SELECT COALESCE(array_agg(ctid), ARRAY[]::tid[]) AS tids
    FROM docs
    WHERE publish_date >= DATE '2026-01-01'
      AND category = 'cs.LG'
)
SELECT source.id, source.body, hit.score
FROM allowed
CROSS JOIN LATERAL ii42_search(
    'docs_body_idx'::regclass,
    'graph retrieval',
    allowed.tids,
    20
) AS hit
JOIN docs AS source ON source.ctid = hit.ctid
ORDER BY hit.score DESC, source.id;
```

The scorer accumulates only documents in `allowed.tids`, so `k` is selected
inside the filtered corpus rather than globally and then reduced by `WHERE`.
This first filtered contract is intended for selective predicates and
document-local chunk search. Query memory is proportional to the TID array
plus a bounded decision cache, never corpus cardinality. Very broad sets still
pay to materialize their TIDs; persistent scope postings are a later same-index
optimization, not a separate lifecycle.

For an SAE-enabled field-aware index, use the overload with field names,
weights, TIDs, and `k`. The field weights are applied before subset top-k.

Heap TIDs are statement-local physical identities. Do not cache them across
`VACUUM FULL`, `CLUSTER`, table rewrites, or similar physical rewrites. A null
or empty TID set returns no rows; use the ordinary overload for unfiltered
search. Pure BM25 filtered top-k is not exposed by this beta contract.

Row-level security is unsupported. Filtering an already ranked top-k result
cannot guarantee complete or non-leaking RLS semantics. Use a non-RLS search
table or a policy-filtered materialized search relation.

Partitioned parent indexes are also unsupported for global ranking. Each child
owns independent corpus statistics, document slots, and TID space.

## Readiness And Failure

Before serving traffic:

```sql
SELECT ii42_index_status('docs_body_idx'::regclass);
```

Search fails closed for invalid physical roots, incompatible reloptions,
missing semantic runtime, model/artifact mismatch, unsupported source shapes,
RLS, or partitioned-parent use. It never falls back from semantic scoring to a
different BM25-only route.

`ii42_index_drop(...)` removes the same index authority queried above.

See [API Reference](api-reference.md), [Index Policy](index-policy.md), and
[Semantic Query API](examples/semantic-query-api.md).
