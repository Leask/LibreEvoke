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

SAE-enabled indexes support exact structured filtered top-k. Pass a JSON
predicate to the same `ii42_search(...)` product entry point:

```sql
SELECT source.id, source.body, hit.score
FROM ii42_search(
    'docs_body_idx'::regclass,
    'graph retrieval',
    jsonb_build_object(
        'publish_date', jsonb_build_object(
            'range', jsonb_build_object('gte', '2026-01-01')
        ),
        'categories', jsonb_build_object(
            'overlap', jsonb_build_array('cs.LG')
        )
    ),
    20
) AS hit
JOIN docs AS source ON source.ctid = hit.ctid
ORDER BY hit.score DESC, source.id;
```

Supported operations are:

| Operation | JSON shape | Typical use |
| --- | --- | --- |
| `eq` | `{"document_id":{"eq":"..."}}` | document-local chunks, jurisdiction |
| `in` | `{"journal":{"in":["A","B"]}}` | finite scopes |
| `overlap` | `{"categories":{"overlap":["cs.LG"]}}` | PostgreSQL array metadata |
| `ilike` | `{"journal":{"ilike":"%Lancet%"}}` | one text pattern |
| `ilike_any` | `{"organizations":{"ilike_any":["%NVIDIA%","%Google%"]}}` | OR-list of text patterns |
| `range` | `{"publish_date":{"range":{"gte":"2026-01-01"}}}` | date or numeric bounds |

Columns are ANDed. Values are converted through the indexed table's actual row
type, so applications do not pass SQL fragments or type names. Unknown columns,
unknown operations, malformed values, and unsupported operand types fail
closed. `ilike` and `ilike_any` accept PostgreSQL ILIKE patterns on string
columns; on string-array columns they match individual elements. An empty
`in`, `overlap`, or `ilike_any` set returns no rows. Collection operands are
limited to 4,096 values so an application cannot accidentally turn one search
call into an unbounded JSON expansion.

The metadata predicate runs through PostgreSQL under the same statement
snapshot. Add ordinary metadata indexes where selectivity warrants them, for
example B-tree on `document_id`/date, GIN on exact category arrays, and
trigram/expression indexes for selective ILIKE predicates. Those indexes remain
PostgreSQL-owned and do not create a second II42 generation or worker.
The resolver fetches TIDs in bounded SPI batches and stores one compact 64-bit
key per match; it does not build a SQL `tid[]` value.

For the Commons access patterns, use the following physical metadata indexes:

| Scope | Filter | PostgreSQL index |
| --- | --- | --- |
| chunks in one document | `document_id` / `policy_ca_doc_id` `eq` | B-tree |
| publication window | `publish_date` `range` | B-tree or BRIN |
| partial-date interval overlap | `date_start` `lte` plus `date_end` `gte` | B-tree on both normalized bounds |
| exact category membership | `categories` `overlap` | GIN array index |
| fuzzy journal or organization | scalar `ilike` / `ilike_any` | `pg_trgm` GIN/GiST or an indexed normalized expression |

Fuzzy matching over array elements is exact but cannot use an ordinary array
GIN index. Prefer exact `overlap`; if fuzzy array matching is a frequent
requirement, expose a normalized scalar/generated metadata column with a
trigram index. This remains table metadata, not an II42 side index.
Likewise, expression-heavy partial dates should be normalized into start/end
metadata columns so two ordinary range predicates remain planner-visible.

On a converged root with a current resident fold, membership reuses that
shared fold's slot-to-TID table instead of reopening document-COW pages. A
linked L0 or cache miss keeps the same exact result and falls back to the
page-native document directory. This is one read hierarchy, not another
filter lifecycle.

If the metadata predicate matches `M` rows, the resolver stores `8 * M` bytes
of TID keys and sorts them in place in `O(M log M)` time. PostgreSQL metadata
index access precedes that step. The posting scorer then performs exact cached
membership probes while traversing the normal query postings. This shape is
deliberately optimized for `M << corpus_size`; it does not claim that a broad
filter is cheaper than an unfiltered search.

The scorer accumulates only matching documents, so `k` is selected inside the
filtered corpus rather than globally and then reduced by `WHERE`. This is
intended for selective predicates and document-local chunk search. Very broad
filters still pay to enumerate their matching TIDs and should be benchmarked;
use the ordinary unfiltered overload when the predicate covers the corpus.

For an SAE-enabled field-aware index, use the overload with field names,
weights, filters, and `k`. Field weights are applied before subset top-k.

The `tid[]` overload remains available when an application already owns an
exact statement-local set. It has identical ranking semantics but exposes
physical row identities directly.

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
