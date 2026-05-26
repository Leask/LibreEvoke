# BM25v Design

Status: working design document

Branch: `bm25v`

Research plan: [BM25v_Research_Plan.md](BM25v_Research_Plan.md)

Research report: [BM25v_Research_Report.md](BM25v_Research_Report.md)

Benchmark/oracle guide: [BM25v_Benchmark_Guide.md](../../../BM25v_Benchmark_Guide.md)

V1 status: [BM25v_V1_Status.md](BM25v_V1_Status.md)

Short-term phase 6 report: [BM25v_Phase6_Report.md](BM25v_Phase6_Report.md)

Engine exploration closeout:
[BM25v_Engine_Exploration_Closeout.md](BM25v_Engine_Exploration_Closeout.md)

Next tail-aware physical-source plan:
[BM25v_Tail_Aware_Physical_Source_Plan.md](BM25v_Tail_Aware_Physical_Source_Plan.md)

PostgreSQL-facing prototype plan:
[BM25v_PostgreSQL_Prototype.md](BM25v_PostgreSQL_Prototype.md)

PostgreSQL storage plan:
[BM25v_PostgreSQL_Storage.md](BM25v_PostgreSQL_Storage.md)

Index-relation storage design:
[BM25v_Index_Relation_Storage.md](../../../BM25v_Index_Relation_Storage.md)

Pre-productization report:
[BM25v_PreProductization_Report.md](BM25v_PreProductization_Report.md)

Deep engine exploration report:
[BM25v_Deep_Engine_Exploration_Report.md](BM25v_Deep_Engine_Exploration_Report.md)

Milestone 2 planning:
[BM25v_Milestone2_Planning.md](BM25v_Milestone2_Planning.md)

Milestone 2 phase 1 report:
[BM25v_Milestone2_Phase1_Report.md](BM25v_Milestone2_Phase1_Report.md)

Milestone 2 phase 2 report:
[BM25v_Milestone2_Phase2_Report.md](BM25v_Milestone2_Phase2_Report.md)

Milestone 2 phase 3 report:
[BM25v_Milestone2_Phase3_Report.md](BM25v_Milestone2_Phase3_Report.md)

Milestone 2 phase 4 report:
[BM25v_Milestone2_Phase4_Report.md](BM25v_Milestone2_Phase4_Report.md)

## Purpose

BM25v is an exploratory next-generation PostgreSQL index design for RAG
workloads that need lexical BM25 ranking and dense vector ranking in the same
query path.

The goal is not to add another SQL-level hybrid helper. The goal is to explore
a new physical index engine that can share document metadata, maintenance
state, cache state, candidate generation, score calibration, and top-k ranking
across sparse lexical evidence and dense vector evidence.

The expected user-facing result is a single index scan that can answer queries
like:

```sql
SELECT *
FROM documents
WHERE published_at >= DATE '2022-01-01'
  AND published_at < DATE '2024-01-01'
ORDER BY documents <=> bm25v_query(
    vector => '[...]',
    fields => ARRAY[
        bm25v_field('title', 'how to use a computer', 2.0),
        bm25v_field('body', 'how to use a computer hahaha', 1.8)
    ],
    vector_weight => 1.0
)
LIMIT 20;
```

## Background

`psql_bm25s` has already proven that PostgreSQL can host fast BM25-family
retrieval with field-aware indexes, mutable-index policies, shared cache work,
and C-backed hybrid fusion helpers.

VectorChord has shown that high-performance vector retrieval can also live
inside PostgreSQL with strong memory and storage efficiency.

The current hybrid model is still late fusion:

1. Generate vector candidates from a vector index.
2. Generate BM25 candidates from one or more BM25 indexes.
3. Merge candidates.
4. Normalize scores.
5. Sort the candidate pool by fused score.

That model is useful and deployable, but it duplicates work:

- separate document-id mappings;
- separate visibility handling;
- separate delta and maintenance state;
- separate cache warmup;
- separate candidate windows;
- SQL-level materialization and sorting;
- manual candidate-budget tuning.

BM25v explores whether a single physical index can remove most of that waste.

## Prior Art And Differentiation

The first research pass found that most strong production hybrid systems are
still candidate-window systems. Vespa, Weaviate, Chroma, TopK-style hybrid
interfaces, and VectorChord hybrid SQL examples all offer practical ways to
combine sparse and dense evidence, but they still require some combination of
`targetHits`, probe count, rerank count, candidate budget, or SQL-side pool
size.

BM25v should not compete by adding another candidate-window API. It should
compete by making candidate expansion adaptive and internal.

The most relevant prior art falls into these groups:

- Block-Max WAND and MaxScore show how exact sparse top-k can skip work only
  when safe upper bounds prove the skipped block cannot enter the result set.
- VBase shows that database systems can avoid guessing vector `k` by exposing
  adaptive traversal instead of a fixed top-k black box.
- VectorChord shows the current bar for PostgreSQL vector engineering:
  compressed storage, recall measurement, prewarm, prefilter tradeoffs, and
  high-fidelity rerank.
- SPLADE, HI2, learned sparse retrieval, ColBERT, PLAID, and WARP show that
  semantic evidence can be represented as sparse, centroid, or multi-vector
  evidence, but they also show why lossy accelerators must not silently become
  the final ranking truth.

The design implication is concrete:

```text
BM25v V1 should be an exact internal-fusion executor, not a full AM.
BM25v V2 should add adaptive frontier expansion.
BM25v V3 should add certified fused bounds.
Only after that should BM25v become a PostgreSQL physical index AM.
```

This ordering reduces risk. A full AM without a proven ranking and benchmark
contract would make the hardest part harder to debug.

The first Phase 1 Python prototype is exact but intentionally conservative:
with current minmax score fusion it needs one pass to collect global raw-score
ranges and a second pass to maintain the final top-k heap. This confirms that
normalization is not just an API detail. Before moving V1 into C, BM25v must
choose between making the two-pass exact executor cheap enough or introducing
a score normalization contract that can support single-pass streaming top-k
without changing ranking semantics unexpectedly.

A first fixed-normalization experiment confirms that this is a real semantic
risk: one-pass execution returns to roughly the materializing oracle latency on
the FiQA slice, but recall against the current minmax exact oracle drops to
`0.824`. Fixed normalization can remain an approximate or candidate-generation
experiment, but it should not replace the default exact ranking contract
without an explicit product-level decision.

A buffered exact experiment gives the better V1 shape: score each filtered row
once, buffer raw BM25/vector components, compute minmax ranges from that
buffer, then stream the final heap. On the same FiQA slice this keeps exact
recall and returns to roughly materializing-oracle latency. The C prototype
should therefore focus on a compact raw-score buffer and heap, not on fixed
normalization as the default path. The benchmark harness now reports the raw
buffer, top-k heap, and total estimated workspace bytes for this executor so
Phase 1 can reject designs that merely move SQL materialization into a larger
private C allocation. The same harness can mark queries that exceed an
advisory buffered workspace budget; a future C executor should use the same
signal to choose between exact buffered execution, spilling, or a controlled
non-exact mode instead of silently allocating unbounded memory.

## Non-Goals

BM25v should not replace the existing `psql_bm25s` BM25 index.

BM25v should not make `psql_bm25s` depend on VectorChord or `pgvector` in the
core path.

BM25v should not begin as a fully general vector database. The first target is
RAG-style top-k retrieval where lexical and semantic evidence are both useful.

BM25v should not promise exact real-time BM25 semantics under heavy write load.
The natural consistency model is an immutable base plus mutable deltas and
background convergence.

## Design Thesis

The important shift is from "two independent indexes plus fusion" to one
segment-oriented sparse+dense index with certified top-k semantics:

- one document layer;
- one visibility and delete layer;
- one segment generation model;
- one maintenance pipeline;
- one shared cache model;
- one query planner surface;
- one fused top-k executor.

The central rule is:

```text
freshness may be eventual; final ranking for the searched generation must be
exact, certifiable, or explicitly bounded.
```

BM25v should not sacrifice final ranking quality by replacing dense vector
distance with a coarse semantic approximation. Semantic codebooks, quantized
routing, HNSW, IVF, PQ, or other approximate structures are acceleration
layers. They help discover promising regions and estimate upper bounds. They
are not the final ranking truth.

The final ranking truth is:

- exact or high-fidelity BM25 from the indexed generation;
- exact or high-fidelity vector distance from stored vector payloads;
- an explicit, inspectable fusion formula;
- adaptive candidate expansion until the top-k frontier is safe.

This makes BM25v different from ordinary late hybrid search. The query does not
use fixed candidate windows as a correctness boundary. It uses adaptive
frontiers and fused upper bounds to decide when enough of the index has been
searched.

Later versions can add deeper joint pruning, where lexical, semantic, vector,
and metadata upper bounds are combined before scanning expensive blocks.

## Correctness Contract

BM25v should separate freshness from ranking correctness.

Freshness is allowed to be eventual:

- the latest writes may live in bounded deltas;
- newly written rows may temporarily be absent from the optimized base
  generation, depending on consistency policy;
- background maintenance eventually publishes a new generation.

Ranking correctness is not allowed to silently degrade for the generation that
is actually searched:

- all returned final scores must be computed from exact scoring inputs or from
  documented high-fidelity representations;
- approximate accelerators may only affect how the executor searches, not how
  final score is computed;
- if the executor cannot prove that the current top-k is safe, it must expand
  the search frontier, report an approximate mode, or fail according to policy.

The default target should be:

```text
eventual freshness + certified final top-k within the selected generation
```

Approximate top-k can be offered later as an explicit latency mode, but it
should not be the default semantic contract.

## Physical Layout

BM25v should be segment-based.

Each segment is immutable after publication. New writes go to a small mutable
delta segment. Background maintenance compacts delta segments into new immutable
base segments and publishes a new generation.

### Shared Document Layer

The document layer owns:

- internal dense document id;
- PostgreSQL TID mapping;
- delete bitmap;
- visibility metadata needed for index scan recheck;
- optional external id;
- field metadata;
- chunk metadata when a row contains multiple searchable chunks.

This layer is shared by lexical and vector evidence.

### Lexical Layer

The lexical layer owns:

- term dictionary;
- field-aware postings;
- document length statistics;
- per-field average length;
- document frequency;
- impact-ordered postings or block-max postings;
- optional stopword/stemming/tokenizer metadata.

The target executor should support WAND or MaxScore-style pruning for BM25
queries.

### Vector Layer

The vector layer owns:

- exact vector payload or a documented high-fidelity representation used for
  final reranking;
- HNSW, IVF, PQ, RaBitQ-style, or another ANN structure;
- segment-local vector centroids or graph metadata;
- distance metric metadata;
- optional quantized residuals.

The core `psql_bm25s` extension should not hard-depend on a specific external
vector extension for BM25v. If VectorChord integration is used, it should be an
optional backend or compatibility target, not a mandatory dependency.

### Semantic Codebook Layer

The semantic codebook layer is an accelerator, not the source of final ranking
truth.

It discretizes dense vector space into semantic codes that can be stored in
postings-like structures:

```text
embedding(doc)
=> sem:coarse:C18492
=> sem:pq:0:12
=> sem:pq:1:203
=> sem:pq:2:87
```

At query time:

```text
embedding(query)
=> weighted semantic codes
=> semantic postings frontier
=> cheap candidate and upper-bound signals
```

The semantic codebook can reduce search cost by giving the executor cheap
semantic evidence that behaves like sparse postings:

- it can share document ids with lexical postings;
- it can support impact-style scoring;
- it can maintain code-level document frequency;
- it can expose block-level semantic upper bounds;
- it can feed adaptive candidate expansion.

However, semantic codebook scores must not replace exact vector distance in the
final ranking. They are allowed to:

- route the query to promising vector regions;
- add cheap semantic candidates;
- estimate fused upper bounds;
- decide which segment or block to explore next.

They are not allowed to:

- be the only vector signal in final ranking;
- silently drop candidates when the top-k boundary is not certified;
- hide quantization loss from diagnostics.

The initial codebook should be frozen per index generation:

- one embedding model id;
- one vector dimension;
- one metric;
- one coarse centroid table;
- one optional PQ table;
- one calibration profile.

Changing the embedding model or codebook should require a rebuild or a new
generation family.

### Calibration Layer

The calibration layer owns per-segment and global score statistics:

- BM25 score histograms;
- vector distance histograms;
- percentile tables;
- confidence thresholds;
- optional query-family calibration profiles.

This layer is required because raw BM25 scores and vector distances are not on
the same scale. A useful fused index must make normalization explicit and
stable.

## Query Execution

BM25v should execute queries in stages.

### V1: Internal Fusion With Exact Rerank

V1 can keep lexical and vector candidate generation separate inside the index:

1. Parse query into lexical clauses, vector clauses, filters, and weights.
2. Generate lexical candidates and lexical upper bounds from BM25 postings.
3. Generate dense candidates and dense upper bounds from the vector layer.
4. Generate cheap semantic candidates and semantic upper bounds from codebook
   postings if present.
5. Merge candidates by internal docid.
6. Compute exact BM25 and exact vector scores for the current rerank frontier.
7. Normalize exact scores with explicit calibration.
8. Apply fused score.
9. Expand frontiers until top-k is certified or policy allows approximation.
10. Return top-k TIDs.

This is still internally related to late fusion, but it removes SQL-level
materialization and fixed candidate windows from the correctness boundary.

### Certified Top-K Loop

The executor should maintain:

- a current exact top-k heap;
- lexical frontier state;
- vector frontier state;
- semantic-code frontier state;
- per-segment or per-block fused upper bounds.

The loop is:

```text
while not certified:
    choose the most promising frontier to expand
    add new candidates
    exact-rerank newly admitted candidates
    update top-k threshold
    update unsearched fused upper bounds
    stop when every unsearched bound is below the top-k threshold
```

The certification condition is:

```text
max_unsearched_fused_upper_bound <= current_top_k_min_score
```

This is the main design target. It lets BM25v maximize query efficiency without
accepting silent ranking loss.

### V2: Segment-Level Certified Pruning

V2 should add safe fused upper bounds:

```text
upper_bound(segment_or_block) =
    text_weight * bm25_upper_bound +
    vector_weight * vector_upper_bound +
    semantic_weight * semantic_code_upper_bound +
    metadata_weight * metadata_upper_bound
```

If the upper bound is below the current top-k heap threshold, the executor can
skip that segment or block.

This is the first version that becomes a genuinely new sparse+dense index,
rather than a better integrated fusion engine. The upper bound must be safe for
the configured score model. If it is not safe, it can guide scheduling but
cannot certify pruning.

### V3: Block-Level Joint Pruning

V3 should push the same idea below segments:

- lexical block max;
- vector cell or graph neighborhood bound;
- filter selectivity hints;
- field-aware upper bounds;
- learned or observed confidence bounds.

The goal is to avoid scanning vector neighborhoods or postings blocks that
cannot enter final top-k after fusion.

Learned bounds are only valid when they are conservative. Non-conservative
learned estimates can be useful for scheduling, but they cannot be used to
prove that a block is safe to skip.

## Score Model

The score model must be explicit and inspectable.

Example:

```text
final_score =
    vector_weight * vector_confidence * vector_normalized_similarity +
    bm25_weight * bm25_confidence * bm25_normalized_score +
    recency_weight * recency_score +
    custom_weight * custom_score
```

The default normalization should not require users to hand-tune raw scales.

Required normalization options:

- RRF-style rank fusion for safest default behavior;
- percentile normalization for comparable bounded scores;
- sigmoid or logistic normalization for vector distances;
- min/max normalization for diagnostics and small controlled datasets.

Required debug output:

- raw vector distance or similarity;
- vector normalized score;
- vector confidence;
- semantic codebook candidates and quantization error summary when used;
- raw BM25 score;
- BM25 normalized score;
- BM25 confidence;
- final fused score;
- per-field BM25 contribution.

Score computation for final hits must use exact scoring inputs. Approximate
scores can appear in diagnostics as routing or bound estimates, but they should
not be labeled as final score.

## Consistency And Maintenance

BM25v should be designed around immutable generations.

### Realtime

Realtime mode should be supported only where the update cost is bounded.

For large mutable RAG workloads, realtime is not the default target. Exact
realtime fusion across BM25 statistics and vector graph updates is expensive
and can create write amplification.

### Eventual

Eventual consistency should be the primary mode:

- writes append to a mutable delta;
- queries use a stable base generation plus bounded delta according to policy;
- background maintenance compacts deltas;
- generation publish is atomic;
- failed compaction is safely discarded;
- stale results are allowed only within documented policy bounds.

This matches large knowledge-base workloads where immediate perfect BM25/vector
freshness is less important than stable query latency and safe convergence.

Eventual consistency should not mean approximate final ranking. It means the
searchable generation may lag behind the newest writes. Within the selected
generation, final ranking should still follow the certified top-k contract.

### Manual

Manual mode should exist for benchmarks, bulk load, and controlled operations:

- writes record lightweight debt;
- no automatic background maintenance;
- queries can report stale state;
- explicit refresh or rebuild produces a clean generation.

## PostgreSQL Integration

BM25v should be implemented as a PostgreSQL index access method only after the
query model is stable.

Likely integration points:

- custom reloptions for consistency, normalization, and vector backend;
- `amgettuple` or `amgetbitmap` depending on ordering support;
- custom operator class for `ORDER BY <=> bm25v_query(...)`;
- optional support functions for structured query construction;
- catalog-visible diagnostics for generation, debt, and cache state.

Planner support must be conservative. BM25v should not pretend it can satisfy
ordinary scalar predicates unless the index can really use them for pruning.

## SQL Surface Sketch

Possible index definition:

```sql
CREATE INDEX docs_bm25v_idx
ON documents
USING bm25v (
    title,
    body,
    embedding
)
WITH (
    consistency = 'eventual',
    tokenizer = 'lucene',
    vector_metric = 'cosine',
    normalization = 'percentile'
);
```

Possible query:

```sql
SELECT id, title
FROM documents
WHERE published_at >= DATE '2022-01-01'
  AND published_at < DATE '2024-01-01'
ORDER BY documents <=> bm25v_query(
    vector => $1,
    vector_weight => 1.0,
    fields => ARRAY[
        bm25v_field('title', 'computer architecture', 2.0),
        bm25v_field('body', 'computer architecture', 1.0)
    ]
)
LIMIT 20;
```

Possible diagnostics:

```sql
SELECT *
FROM bm25v_explain(
    'docs_bm25v_idx'::regclass,
    bm25v_query(...)
);
```

## Benchmark Harness

BM25v should not proceed without a benchmark harness from day one.

The detailed benchmark and oracle contract is defined in
[BM25v_Benchmark_Guide.md](../../../BM25v_Benchmark_Guide.md). The key point is that
BM25v needs a correctness oracle before it needs a new physical index.

Required baselines:

- current `psql_bm25s` BM25 top-k;
- current vector top-k through VectorChord or `pgvector`;
- current SQL-level hybrid fusion;
- C-backed hybrid fusion helper;
- BM25v V1 internal fusion;
- BM25v V2 joint pruning.

Required datasets:

- medium local dataset for fast iteration;
- arXiv-scale dataset;
- PubMed-scale dataset;
- at least one write-heavy knowledge-base workload.

Required metrics:

- p50/p95/p99 latency;
- memory per PostgreSQL backend;
- shared memory usage;
- warm backend versus cold backend latency;
- candidate recall against large-window hybrid baseline;
- certification rate;
- frontier expansion count;
- exact rerank count;
- false-prune count, which must be zero for certified mode;
- final top-k overlap;
- update throughput;
- maintenance convergence time;
- index size;
- build time.

## Risks

### Complexity Risk

This is a new physical engine, not a small extension of the current API.

Risk mitigation:

- keep BM25v separate from stable `psql_bm25s`;
- ship V1 as internal fusion before attempting joint pruning;
- keep the benchmark harness mandatory.

### Correctness Risk

Vector ANN is approximate and BM25 can be exact or stale depending on policy.
The fused result needs a clear contract.

Risk mitigation:

- expose consistency mode;
- expose debug score components;
- keep approximate accelerators out of final score;
- compare against exact or very large-window baselines;
- track certification failures;
- document recall-oriented behavior only for explicit approximate modes.

### Codebook Risk

Semantic codebooks are lossy. If they are treated as the ranking truth, BM25v
will be less accurate than a high-quality vector index.

Risk mitigation:

- treat codebooks as acceleration only;
- use exact vector rerank for final hits;
- expose quantization diagnostics;
- freeze codebooks per generation;
- rebuild when the embedding model changes.

### Maintenance Risk

BM25 statistics and vector graph updates have different maintenance needs.

Risk mitigation:

- immutable segments;
- background compaction;
- bounded deltas;
- generationed publish.

### Dependency Risk

Hard-depending on a specific vector extension can make deployment fragile.

Risk mitigation:

- define a vector backend interface;
- support an internal minimal backend for tests;
- optionally integrate VectorChord when present.

## Phased Plan

### Phase 0: Benchmark And Oracle

- Finalize this document.
- Add exact brute-force oracle for small and medium data.
- Establish current BM25, VectorChord or `pgvector`, SQL hybrid, and C-fusion
  baselines.
- Define correctness, recall, certification, latency, memory, and maintenance
  metrics.
- Capture raw score components for later calibration work.

### Phase 1: Internal Fusion Prototype

- Build a prototype that owns shared docid mapping.
- Reuse existing BM25 scoring code.
- Add a minimal vector candidate source with exact rerank.
- Fuse inside C.
- Compare against current SQL hybrid.
- Record exact rerank counts and top-k overlap.
- Do not expose `USING bm25v` yet.

### Phase 2: Adaptive Frontier Expansion

- Replace fixed lexical/vector candidate budgets with internal frontiers.
- Track lexical, dense, semantic-code, and exact-rerank frontier state.
- Expand the most promising frontier until the result is stable enough for the
  selected mode.
- Compare adaptive behavior against fixed-window baselines.

The current harness starts this phase with an oracle-guided adaptive-window
prototype. It is not a production algorithm because it uses the exact oracle to
know when expansion has recovered the true top-k. Its purpose is narrower:
measure how far fixed windows must expand on each workload before BM25v invests
in real frontier state and certified bounds.

The next harness layer adds a stable-top-k stop rule that does not inspect the
oracle. It is still not certified, but it is production-shaped: expand the
lexical/vector windows until the top-k remains unchanged across configured
rounds, then measure the remaining miss rate against the oracle.

The first certified harness layer uses source-frontier bounds. For a current
candidate window, it looks at the next unseen BM25 raw score and next unseen
vector raw score, maps them through the same normalization ranges, and combines
them into a fused upper bound. The executor can stop only when that bound is
strictly below the current top-k threshold. The strict comparison preserves
deterministic tie ordering; equal-score ties still require expansion.

The prototype now builds per-query frontier state once: filtered count, source
rankings, source directions, and normalization ranges. This is still an oracle
harness rather than an index AM, but it matches the intended executor shape
better than repeatedly rebuilding source rankings for every expansion.

Every certified stop must be checked against the exact oracle during benchmark
development. The harness reports `certification_failure_count`, and the smoke
tests exercise the source-frontier-bound certificate across multiple
deterministic seeds. A non-zero certification failure is a correctness bug, not
an acceptable recall tradeoff.

At the current Phase 2 checkpoint, the harness has three useful comparisons:
fixed candidate windows show recall loss, buffered exact fusion shows the full
frontier correctness baseline and workspace cost, and source-frontier-bound
adaptive windows show a certified path that can score fewer candidates while
still matching the oracle. Phase 3 extends this into block-shaped certificates
that are closer to metadata a real index can maintain cheaply.

### Phase 3: Certified Fused Bounds

- Add lexical block-max bounds.
- Add vector bounds where the backend can provide conservative bounds.
- Add semantic-code bounds only when they are conservative.
- Add metadata/filter bounds when they are safe.
- Stop only when every unsearched fused upper bound is below the current
  top-k threshold.
- Verify zero false pruning in certified mode.
- Add explain output showing expanded, reranked, and skipped regions.

The current harness now includes a Phase 3 block-bound executor prototype. It
partitions filtered rows into fixed-size blocks, computes a conservative fused
upper bound for each block from block-local BM25 and vector raw-score bounds,
and exact-reranks blocks in descending upper-bound order. The executor stops
only when the next unsearched block bound is strictly below the current top-k
threshold. Equal-score boundaries are not pruned.

This remains an oracle harness because it computes query-global normalization
ranges before block scoring. That is acceptable for this phase: the objective is
to verify the block-certificate contract, not to claim final index-AM cost. The
next production design step is to replace those harness ranges with generation,
segment, or block-maintained safe metadata.

At the current Phase 3 checkpoint, the block-bound executor reports exact
quality and zero certification failures on the deterministic 2k synthetic
fixture. It scores fewer documents than the buffered full-frontier executor, but
the Python prototype is still slower because it builds block metadata at query
time. The result is a correctness milestone, not a performance claim.

The same certificate path has also been checked on local standard fixtures:
BEIR SciFact, FiQA, SCIDOCS, and Quora with BGE-M3 embeddings plus a GIST1M 5k
vector-only slice. The recorded runs report zero certification failures. The
vector-only GIST slice shows stronger block pruning, but the query-time Python
metadata build still dominates latency.

The harness now also has a fixed-normalization block metadata executor. This is
separate from the minmax exact contract. It uses monotonic score transforms
(`score/(score+pivot)` for BM25 and metric-specific vector transforms), so
block upper bounds no longer need query-global min/max ranges. Lexical bounds
come from block-maintained term-max metadata. Vector bounds are pluggable:
`exact-scan` is the tight oracle fallback, while `l2-centroid-radius` is a
safe metadata-only L2 bound.

The first result is useful but not final. The fixed-normalization executor
certifies exact results relative to the fixed-normalization oracle and can
avoid the minmax range pass. On the 2k synthetic fixture, its top-k is also very
close to the minmax oracle (`0.98` mean recall). On SciFact+BGE-M3, fixed
normalization diverges more from minmax (`0.792` mean recall), so this cannot
be silently promoted to the default ranking contract. On GIST1M, coarse L2
metadata is safe but too loose to prune: centroid/radius, AABB, pivot ranges,
subvector balls, and naive per-block cells all certify only after scoring every
row at useful block sizes. The only block-cell case that pruned strongly was
effectively doc-level, which is not a useful segment summary.

The follow-up block-bound matrix makes this negative result stronger. On the
GIST1M 5k slice, exact per-block vector scanning can skip blocks, but compact
metadata summaries skip none of them across sequential, smaller-block, and
`l2-clustered` probes. A first IVF/codebook cell-gate prototype is a better
direction: it keeps exact L2 top-k by scanning cells in lower-bound order and
skipping cells whose lower bound is worse than the current top-k distance.
However, a single centroid/radius codebook layer is still too loose: nearest
assignment skips cells but leaves large cells, while balanced assignment keeps
cell sizes small and destroys lower-bound tightness. The next codebook design
therefore needs residual/PQ-style within-cell bounds or a multi-level codebook,
not just page-shaped block metadata.

The first hierarchical IVF probe confirms the multi-level part of that
direction but also shows its limit. A 32-way, 3-level tree on GIST1M 5k keeps
exact L2 top-k and zero certification failures while reducing exact-scored
documents to about `77.5%`. That is a real improvement over flat codebook
cells, but not enough by itself for million-scale retrieval. The next credible
design is hierarchical scheduling plus residual or product-quantized bounds
inside visited subtrees.

The next combined probe validates that split. Hierarchical IVF plus the
existing scalar-quantized document gate keeps exact L2 top-k and zero
certification failures while bounding about `3874 / 5000` documents with
compressed codes and exact-reranking about `13 / 5000` full vectors on the
best GIST1M 5k run. That makes the V1 physical target clearer:

- codebook/tree metadata decides which compressed-code regions to open;
- scalar/PQ-style document bounds decide which rows need full-vector rerank;
- exact vector distance remains the final ranking source.

The first product-quantized exact-gate probe changes the wording above: PQ is
not automatically a good exact bound. A subvector centroid code plus one
subvector residual norm is safe, but too loose on GIST1M. It cuts compressed
scan bytes aggressively, yet still exact-reranks most full vectors. For the
exact V1 path, scalar per-dimension quantization remains the stronger bound.
PQ should be treated as either an approximate ANN candidate source or a future
residual-bound design that stores tighter per-subspace error certificates.

The first credible vector-bound candidate is scalar quantization with a stored
per-vector reconstruction error. For L2, each compressed vector gives a safe
per-document lower bound:

```text
lower_distance = max(0, distance(query, reconstructed_vector) - error)
```

The executor scans cheap compressed bounds, exact-reranks candidates until the
next lower bound is worse than the current top-k distance, and then stops with
a certificate. On the local GIST1M fixtures this reduced exact full-vector
rerank work from all rows to about `13 / 5000` on the 5k slice and about
`15.8 / 20000` on the 20k slice, with zero certification failures. This is the
first Phase 3 result strong enough to become the next physical-design input.

There are two executor shapes:

- lower-bound sorted execution is the tight oracle prototype. It exact-reranks
  the fewest rows, but it sorts all lower bounds and should not be treated as
  the production hot path.
- upper-bound gate execution is the production-shaped prototype. It makes one
  compressed-code pass to find the k-th smallest safe upper bound, then a
  second compressed-code pass to exact-rerank rows whose lower bound can still
  beat that gate. On GIST1M it exact-reranked about `19 / 5000` rows and
  `27.8 / 20000` rows with zero certification failures.
- packed-code upper-bound gate execution is the current physical-layout
  prototype. It stores one byte per dimension in the Python harness, scans the
  code plus per-dimension scale metadata, and produces the same candidate set
  and certificate as the reconstructed upper-gate path. On GIST1M 5k it scans
  about `9.6MB` of compressed codes per query and reranks about `73KB` of
  full vectors; on GIST1M 20k it scans about `38.4MB` of compressed codes and
  reranks about `107KB` of full vectors. Python latency is worse because byte
  iteration is interpreted; the physical design target is packed
  quantized-code memory bandwidth and SIMD/codegen, not Python speed.
- the native packed-code scan microbenchmark validates that target on the
  local Apple Silicon development host. At the 20k x 960 shape it scans the
  same two-pass `38.4MB` compressed-code budget across all five loaded GIST1M
  queries from one serialized segment in about `32.89ms` with scalar C and
  about `6.01ms` with NEON, while preserving the bounded rerank set shape at
  about `27.8` candidates and `106.8KB` of full-vector payload per query. The
  native/Python candidate-count delta is `0` for every query. This is a
  synthetic microbenchmark, not PostgreSQL AM latency, but it confirms that
  the Phase 3 layout is worth carrying into a storage design.
- the native hIVF subset scan closes the next production-shaped gap. The
  Python hIVF scheduler opens compressed-code row regions, writes those row
  ids as a subset, and the C/NEON scalar-quantized gate scans only that subset
  from the same binary segment contract. On GIST1M 5k with the current
  32x3x8 hIVF shape, the native subset scanner reads about `7.44MB/query`,
  returns `19` candidates on average, and matches the Python subset-gate
  reference exactly. This validates the intended cost split: hIVF should own
  region scheduling, scalar quantized bounds should own exact gating, and full
  vectors should remain limited to the final certified rerank set. The
  remaining implementation gap is to move hIVF traversal and subset
  materialization into the native segment/index layout instead of relying on a
  Python-generated subset file.
- the native hIVF segment scan implements that next bridge. The binary segment
  now carries hIVF metadata after the quantized code payload and block
  metadata: a compact node table, child-id table, optional leaf-row table, and
  centroid array. In leaf-contiguous mode the metadata stores physical row
  ranges instead of materialized leaf row ids. The C scanner can read the
  metadata, traverse node bounds directly, open those row ranges, compute
  upper and lower scalar-quantized bounds in one distance pass, and then
  compare stored lower bounds against the final gate. On GIST1M 5k with the
  current 32x3x8 hIVF shape, this path opens about `3894.2` rows/query, reads
  about `3.74MB/query`, returns `19` candidates on average, matches the Python
  hIVF upper-gate reference exactly, and runs the NEON path in about `1.97ms`.
  On the true GIST1M 20k fixture it opens about `18431.6` rows/query, reads
  about `17.69MB/query`, returns `27.8` candidates on average, and runs in
  about `4.44ms` with zero candidate/opened-row/doc-id delta. This is still a
  pre-AM benchmark, but it removes both the Python-generated subset file and
  the second compressed-code scan from the core execution shape.
- the selectivity tuning pass adds an optional `quantized_box` hIVF node bound:
  every node can store byte-code min/max ranges plus max reconstruction error,
  and the executor combines that exact-safe box lower bound with the existing
  centroid/radius lower bound. This does reduce opened rows, but the current
  implementation is not the default path because high-dimensional box checks
  add more traversal cost than they save. On GIST1M 20k, `32x4x4` with
  `quantized_box` opens about `13211.8 / 20000` rows, but the NEON path takes
  about `13.36ms`; the lean `32x3x8` centroid/radius path opens more rows but
  remains much faster. The conclusion is that V1 should keep `quantized_box`
  as an optional research/diagnostic bound while the next real selectivity
  step should be residual/PQ-style bounds or a graph/codebook scheduler that
  avoids per-node 960-dimensional box work.
- the next selectivity probe adds an optional `pivot_range` hIVF node bound:
  the segment stores a small global farthest-first pivot table plus each
  node's min/max L2 distance to those pivots. Query traversal computes
  query-to-pivot distances once, then combines the resulting triangle-inequality
  lower bound with the centroid/radius bound. This keeps the node check
  proportional to pivot count instead of vector dimension. On GIST1M 20k,
  `32x3x8` with 8 pivots opens about `17146.2 / 20000` rows and runs the NEON
  path in about `4.71ms`, preserving zero candidate/opened-row/doc-id delta.
  This is better than the high-dimensional `quantized_box` path and slightly
  better than the matching centroid/radius 20k latency, but the deeper
  configurations still show traversal overhead. The current conclusion is to
  keep `pivot_range` as the leading exact-safe selectivity candidate while
  continuing to test it against larger fixtures and hybrid workloads before
  promoting it to the default.
- the larger 50k/100k vector-only scaling pass keeps that conclusion modest.
  On GIST1M 50k with `32x3x8`, pivot-range opens `44091.8 / 50000` rows and
  runs in `10.59ms`, versus centroid/radius `45717.0` rows and `11.00ms`. On
  100k, pivot-range opens `90570.0 / 100000` rows and runs in `18.12ms`, versus
  centroid/radius `94286.0` rows and `19.13ms`. The result is consistently
  positive but still small because the hIVF tree opens most rows. A 50k shape
  sweep confirms the tradeoff: wider/deeper trees and pivot ranges reduce rows
  further, but traversal overhead dominates and `32x3x8` remains the fastest
  shape. The next performance breakthrough should target scheduler/traversal
  cost or a stronger region layout, not simply more hIVF depth.
- the first fixed-normalization hybrid hIVF probe is more sobering. On the
  SciFact+BGE-M3 500-document hybrid fixture, node-level BM25 term upper bounds
  plus hIVF vector bounds certify exact fixed-oracle results and prune to about
  `58%` scored documents with the best `16x3x8` shape. However, `pivot_range`
  opens exactly the same nodes/leaves/documents as centroid/radius and only
  adds overhead. A block-level `l2-pivot-ranges` hybrid bound scored all 500
  documents. For hybrid RAG, the useful direction is therefore not just a
  tighter vector node bound; it needs field/term-aware node layout, better
  lexical upper bounds, or a source scheduler that can balance lexical and
  vector evidence without letting one loose component dominate the fused upper
  bound.
- the next hybrid scheduler probe implements that pivot. Instead of continuing
  to tighten only the hIVF vector bound, the benchmark can now build a
  term-sharded hIVF forest: documents are assigned to a primary lexical term
  shard, and each shard owns its own vector hIVF tree and BM25 term-upper
  metadata. This keeps the fused bound exact while letting lexical layout
  tighten the scheduler before vector traversal dominates. The first
  SciFact+BGE-M3 result is directionally useful but exposes an important
  engineering constraint: coarse `64` or `128` term shards leave a large
  residual shard and regress to `378.0` or `361.5` scored docs. A finer
  `256`-shard cap produces `223` actual trees, preserves recall `1.0` with
  zero certification failures, and improves the best `32x3x8` centroid/radius
  run to `264.6 / 500` scored docs at `19.24ms`, versus the previous
  vector-only layout's `316.8 / 500` docs at `20.43ms`. `pivot_range` remains
  non-helpful on this hybrid fixture, so the next default candidate should be
  field/term-aware layout plus source scheduling, not stronger vector geometry
  alone.
- the next iteration separates two questions that were previously coupled:
  physical layout and frontier scheduling. The hybrid benchmark now supports
  exact-safe source scheduling priorities (`fused_upper`, `lexical_first`, and
  `vector_first`). Non-fused priorities can change expansion order, but the
  stop rule still checks the maximum true fused upper bound in the frontier.
  On the current BEIR+BGE-M3 slices, `fused_upper` remains the best scheduler:
  lexical-first and vector-first both expand more nodes because they raise the
  top-k threshold later. The stronger signal is layout, not priority tweaking.
- a query-field-term layout oracle gives the clearest target shape. It assigns
  each document to the strongest matching query field/term shard, leaving
  non-matching documents in a vector-only residual. This is not a final
  storage layout because the benchmark rebuilds the forest per query, and that
  setup costs roughly `90-100ms` on 500-document slices. It is still useful as
  an upper-bound design probe: with `32x3x8`, `fused_upper`, and centroid/radius
  bounds, it reduces scored documents on SciFact from `316.8 / 500` to
  `171.4 / 500` and query time from about `20.7ms` to `11.5ms`, with recall
  `1.0` and zero certification failures. Across the available 500-document
  BEIR+BGE-M3 slices, the best field/term-aware layout reduces scored rows by
  about `30%` on FiQA, `50%` on Quora, `60%` on SciDocs, and `46%` on SciFact
  relative to the vector-only hIVF baseline. The production translation should
  therefore be a static field/term shard directory and source scheduler that
  approximates this query oracle without query-time rebuild.
- the first static field/term directory prototype is useful but not yet the
  final storage answer. It assigns each document to a single stable strongest
  field/term label and builds a disjoint hIVF shard forest. On 500-document
  BEIR+BGE-M3 slices it consistently beats the vector-only hIVF baseline, but
  the winner varies by dataset: term-only shards are stronger on FiQA and
  Quora, static field/term shards are stronger on SciFact, and the query-time
  field/term oracle remains the upper bound on SciDocs and SciFact. On the
  larger SciFact+BGE-M3 5k fixture, the exact-safe `32x3x8` centroid/radius
  run scores `3366.0 / 5000` rows for vector-only hIVF, `2611.8` for term
  shards, `2992.4` for static field/term shards, and `1738.9` for the
  query-field-term oracle; all preserve recall `1.0` with zero certification
  failures. This pushes the next physical layout away from a naive single-label
  field/term assignment and toward a richer static shard directory: term-family
  residuals, optional overlapping postings-like shard membership, or an
  explicit source scheduler that can prefer lexical evidence without losing the
  certified fused bound.
- the first term-family residual probe validates that pivot. It keeps the
  field/term layout disjoint, but replaces the single giant `__other__`
  residual with bounded stable hash family buckets. On the SciFact+BGE-M3 5k
  fixture, this is a large win when the family/explicit-label split is balanced:
  `128` family buckets with a `256` total shard cap scores `1206.5 / 5000`
  rows at `103.0ms`, versus `3366.0` rows for vector-only hIVF, `2611.8` for
  term shards, `2992.4` for static field/term shards, and `1738.9` for the
  query-field-term oracle. The same run with `192` or `224` family buckets
  regresses sharply because too few explicit labels are retained and important
  lexical regions merge into loose hash families. The next design step is an
  adaptive shard allocator: choose the explicit-label/family split from
  generation statistics, and then test bounded overlap only where disjoint
  ownership leaves too much lexical evidence in residual families.
- the first adaptive field/term-family allocator is now implemented as an
  exact-safe generation-static probe. It chooses the smallest family bucket
  count that keeps the largest residual family near `sqrt(N)` while reserving
  at least half of the shard budget for explicit field/term labels. On the 5k
  SciFact+BGE-M3 fixture it selects `128` buckets and matches the best fixed
  family run: `1206.5 / 5000` scored rows at about `101.4ms`. On 500-document
  slices it chooses smaller splits (`16` or `32` buckets), improving Quora and
  SciFact versus the fixed family defaults while avoiding the 5k overfit. This
  is the first allocator that looks like product metadata rather than a manual
  benchmark knob, though it still needs a richer objective before storage
  format freeze.
- bounded overlapping field/term membership is now implemented as a diagnostic
  probe, and it is not the next default. The idea was to recover documents that
  carry several useful lexical labels by routing each document into its top
  `N` field/term-family shards and deduplicating doc ids before exact scoring.
  The result is exact-safe, but the current V1 layout inflates the frontier too
  much. On the SciFact+BGE-M3 5k fixture, overlap `2` scores `2453.2 / 5000`
  docs at `193.4ms`, and overlap `3` scores `3978.7 / 5000` docs at
  `290.1ms`, versus the adaptive disjoint allocator's `1206.5 / 5000` docs at
  about `101.2ms`. 500-document FiQA, Quora, SciDocs, and SciFact slices show
  the same pattern: recall remains `1.0`, but duplicate memberships push the
  scored set close to a full scan. Overlap should only return if it becomes
  query-aware or label-selective enough to avoid doubling the candidate
  frontier.
- the follow-up query-aware exploration separates two new ideas. First,
  `query_match_first` changes source scheduling priority to open exact
  field/term label shards before other frontier nodes while preserving the same
  max-fused-upper certification rule. It is exact-safe, but it is not a win:
  on SciFact 5k it opens and scores the same `1206.5 / 5000` documents as
  `fused_upper` while increasing latency from about `105.5ms` to `128.1ms`.
  Cross-BEIR slices show the same pattern or only noise-level changes. This
  means simple priority reshuffling is not enough; the physical layout must
  make the fused bound tighter, not merely visit query-labelled shards earlier.
  Second, `workload_adaptive_field_term_family_hivf` keeps disjoint ownership
  but lets a query distribution influence which labels stay explicit. With a
  `query_label_boost` of `8`, SciFact 5k improves from `1206.5` to `1173.5`
  scored docs with recall `1.0`. The cross-BEIR 500-document slices are mixed
  and mostly small: FiQA improves slightly, Quora and SciFact are roughly flat,
  and SciDocs regresses slightly. This is a useful allocator signal, but not
  strong enough to replace the pure generation-statistics allocator as the
  default.
- the allocator-v2 probe adds a richer build-time objective without changing
  correctness semantics. `value_adaptive_field_term_family_hivf` still
  publishes a disjoint field/term-family shard directory, but scores candidate
  explicit labels with three normalized signals: generation-local label value,
  query-distribution label value, and label selectivity/tightness. This is a
  better production-shaped metadata contract than query priority alone because
  it can be computed from the indexed generation and optionally tuned with a
  query workload. The first SciFact+BGE-M3 5k sweep found a useful scored-doc
  pruning point at weights `1/4/2`: `1163.6 / 5000` scored rows for 25 queries
  and `1165.0 / 5000` for 50 queries, with recall `1.0` and zero
  certification failures. However, workload-aware boost `8` still slightly
  wins the 50-query scored-doc count (`1151.9`) and has comparable latency.
  The current conclusion is therefore conservative: allocator-v2 is a useful
  candidate objective and metadata shape, but not the default until it beats
  workload-aware selection across larger and less SciFact-shaped fixtures.
- the shard-forest segment prototype turns the disjoint field/term-family
  layout into concrete `.bm25vseg` metadata. A segment can now carry a
  `BM25VF1` shard-forest trailer: one canonical shard directory, contiguous
  per-shard row ranges, stable labels, and one nested hIVF metadata blob per
  shard. The trailer now also carries a small generation-level layout metadata
  payload, so allocator decisions such as selection reason, residual family
  bucket counts, largest shard size, entropy, and duplication ratio survive
  segment serialization rather than living only in the benchmark JSON. The
  writer reorders generation rows into shard order, the validator requires the
  directory to cover all rows exactly once, and the native C segment reader can
  validate and skip the metadata payload before traversing the forest. The C
  traversal now splits
  query state into a `BM25VQP1` query-bound plan and a `BM25VQS1` score-oracle
  table. The plan carries only per-node BM25 upper bounds and vector weight;
  exact row scores are fetched through a lookup boundary only after a leaf is
  opened. This keeps the permanent segment format query-independent while
  proving the native scan-time execution shape that PostgreSQL would later
  back with index tuples, scan keys, and exact rerank state. The standalone
  benchmark still writes a full score-oracle table because it has no
  PostgreSQL executor callback; the important boundary is that the native
  traversal no longer treats exact row scores as part of the query-bound plan
  and only performs lookups for opened leaves.
  On the SciFact+BGE-M3 5k fixture, the serialized forest preserves the
  adaptive disjoint result (`1206.5 / 5000` scored rows, recall `1.0`, zero
  certification failures) with about `13.8MB` of shard metadata plus a `509B`
  layout metadata payload, and C native
  top-k matches the oracle on all `25 / 25` queries at about `3.24ms` mean
  traversal time. The workload-aware boost-8 variant preserves `1173.5 / 5000`
  scored rows with about `13.9MB` of shard metadata plus an `886B` layout
  metadata payload and also matches `25 / 25` oracle top-k results at about
  `3.26ms`. In both cases,
  `score_lookups` equals the scored-document count rather than the full
  `5000`-row base.

The current storage tradeoff points toward 256-level scalar quantization as
the first default: on 960-dimensional GIST vectors it uses about `960B` per row
versus `3840B` for float32 vectors. The 20k scalar-level sweep kept zero
certification failures at 32, 64, 128, and 256 levels, but lower levels widened
the exact-rerank frontier sharply: about `2544.0` reranks at 32 levels,
`363.2` at 64 levels, `69.4` at 128 levels, and `27.8` at 256 levels. Because
the current V1 segment stores one byte per dimension, lower levels do not
reduce the actual byte-coded segment size yet. Lower-bit packing and PQ remain
future capacity work; 256-level byte-coded scalar quantization is the first
storage-prototype baseline.

### Phase 4: Generationed Maintenance

The Phase 3 vector-bound gate now has a credible first answer for L2:
quantized vectors plus reconstruction-error bounds. Phase 4 should design this
as generation metadata rather than query-time Python state, and should keep
coarse block geometry as a secondary scheduling hint rather than the primary
certificate source.

- Define immutable segment metadata. V1 is now represented in the oracle by a
  `QuantizedVectorGeneration` that wraps the packed scalar-quantized base
  index, generation id, delta docs, and tombstone set.
- Add delta segments. V1 keeps the base generation immutable and exact-reranks
  the delta tail before merging it with the certified base top-k. On GIST1M
  20k with 128 delta records, this preserved exact vector top-k with zero
  certification failures while scanning about `38.15MB` of compressed base
  codes and reranking about `155.8` full vectors per query.
- Add background compaction. V1 can fold the selected generation's searchable
  base rows and delta tail into a new packed-code base generation. On the 20k
  GIST1M slice, this compaction rebuild took about `6.72s` in the Python
  oracle and produced a clean 20k-row base.
- Add generationed publish. V1 models publish as immutable generation
  replacement: the old generation remains unchanged, the new generation id
  advances, delta records drop to zero, and tombstones are cleared into the
  rebuilt base. The harness now also models crash-atomic file publish: segment
  bytes are written and validated before manifest replacement, and recovery
  keeps the old generation if a crash happens before the manifest becomes
  active.
- Add calibration and codebook metadata per generation. V1 keeps scalar
  quantization levels, dimensions, min/step codebook metadata, and
  reconstruction-error bounds inside the generation's base index; learned
  calibration and PQ tables remain later design work.
- Add scalar-quantized or product-quantized vector codes with reconstruction
  error bounds. V1 implements 256-level scalar byte codes. Product
  quantization and lower-bit packing remain follow-ups for larger-scale
  capacity pressure rather than blockers for the first storage prototype.
- Add an upper-bound gate executor that scans packed codes, exact-reranks a
  bounded full-vector candidate set, and exposes certificate diagnostics. V1
  now exposes generation id, base/delta/tombstone counts, compressed scan bytes,
  full-vector rerank bytes, and certification counts.
- Model per-query compressed-code scan bytes and full-vector rerank bytes as
  first-class telemetry. V1 records both in the benchmark JSON and docs.
- Keep the C/SIMD packed-code scan microbenchmark as the pre-AM throughput
  guardrail, because the Python harness proves correctness and candidate counts
  while the native path validates physical scan shape.
- Add the first C-level storage contract. V1 now serializes a compacted
  generation into a fixed 128-byte little-endian header plus `mins`, `steps`,
  `errors`, `doc_ids`, and packed byte `codes` arrays. The native scanner reads
  this segment directly and matches Python candidate counts on GIST1M 20k.
- Add native subset scanning as the bridge from vector-only segment scans to a
  production hIVF executor. V1 can now pass an explicit row-id subset into the
  C scanner and verify that the native scalar gate matches the Python subset
  reference. This keeps the hot loop in native code while the current oracle
  still prototypes tree traversal in Python.
- Add hIVF metadata to the binary segment. V1 now serializes the hIVF node
  table, child ids, optional leaf row ids, and centroids after the existing
  payloads, guarded by a segment flag and validated by the Python layout
  reader. Leaf-contiguous metadata stores range starts and counts rather than
  a per-row table.
- Add native hIVF traversal. V1 now lets the C scanner traverse hIVF metadata
  directly when no explicit subset file is supplied, then scans the internally
  opened row ranges with the same scalar-quantized gate. The native path
  stores lower bounds during the hIVF distance pass, so the candidate compare
  phase no longer rescans compressed codes.
- Add optional hIVF quantized-box bounds. V1 can now serialize node-level
  byte-code min/max ranges and max reconstruction error into the hIVF metadata
  and use that exact-safe lower bound in the native scheduler. Benchmarks show
  it improves selectivity but not latency on high-dimensional GIST vectors, so
  it remains non-default.
- Add optional hIVF pivot-range bounds. V1 can serialize global pivot vectors
  and per-node pivot min/max distance ranges into the hIVF metadata. The native
  scheduler computes query-to-pivot distances once and uses the resulting
  exact-safe bound during traversal. Current GIST1M 20k benchmarks show this
  is a more promising selectivity/latency tradeoff than quantized boxes, but
  it is still treated as a candidate rather than the default.
- Add a fixed-normalization hybrid hIVF oracle harness. V1 can now evaluate
  hIVF node scheduling with node-level BM25 term upper metadata plus vector
  bounds, then compare against the fixed hybrid oracle. The first SciFact+BGE-M3
  result shows safe pruning, but not a pivot-specific hybrid win.
- Add a term-aware hybrid hIVF layout probe. V1 can now compare the original
  single vector hIVF tree against a term-sharded forest that keeps independent
  BM25 upper metadata per lexical shard. The current result confirms the design
  direction and also shows that residual shard size is a first-order scheduler
  variable.
- Add exact-safe hybrid source scheduling and field/term layout probes. V1 can
  now test `fused_upper`, `lexical_first`, and `vector_first` expansion
  priorities while still certifying against the maximum true fused upper bound.
  The current result keeps `fused_upper` as the default. V1 also compares
  term-only shards, static field/term shards, and a query-field-term oracle on
  BEIR+BGE-M3 fixtures; the 5k SciFact run confirms the headroom for richer
  field/term-aware physical layouts without changing correctness semantics.
- Add bounded-overlap field/term-family diagnostics. V1 can route a document
  into multiple field/term-family shards with doc-id deduplication and duplicate
  telemetry. The probe is exact-safe, but current benchmark evidence marks it
  as non-default because duplicate memberships expand the exact scoring
  frontier.
- Add query-aware, workload-aware, and value-aware allocator diagnostics. V1
  can now compare fused-upper scheduling against `query_match_first`, choose
  explicit field/term labels using query-distribution weights, or combine
  generation-local label value, query distribution, and selectivity/tightness
  into one allocator objective. The scheduler variant is currently a negative
  result. The workload and value allocators are positive signals on 5k SciFact,
  but both need stronger cross-workload evidence before either becomes the
  default storage allocator.
- Keep the segment contract reusable outside benchmark orchestration. V1 now
  has a dedicated Python header/layout writer and validator. The validator
  rejects non-canonical offsets for this version, so the next storage prototype
  can reuse the same binary contract instead of copying benchmark-only
  serialization code.
- Keep segment inspection separate from benchmark execution. The benchmark can
  preserve a generated `.bm25vseg` file, and the inspector can read the same
  contract to report generation id, dimensions, byte stride, payload offsets,
  and storage ratio.
- Promote shard-forest metadata from pure diagnostics into PostgreSQL
  index-relation query execution. The current `USING bm25v` L2 path reads
  `BM25VF1` shard records, parses each shard's hIVF root centroid/radius,
  orders shards by a conservative vector lower bound, and skips shards whose
  lower bound cannot beat the established top-k gate. When a shard carries
  leaf-contiguous hIVF metadata, the executor now also reads certified leaf row
  ranges and scans only leaf ranges whose vector lower bound can still beat the
  top-k gate. It still streams data through index-relation page ranges and
  reports shard/block counters in `index_query_l2_explain`. This does not yet
  implement full hybrid source scheduling inside PostgreSQL, but it proves that
  generation-local physical layout is visible to the executor without reading
  the full segment into backend memory.
- Treat vector-only shard selection as a measured baseline, not as the final
  RAG layout. Controlled clustered fixtures prove the selector and leaf
  traversal machinery, but real GIST1M and BEIR+BGE-M3 runs show only small
  compressed-byte savings. The next BM25v storage step should translate the
  existing field/term-family and source-scheduler oracle evidence into static
  generation metadata instead of relying on deeper vector hIVF alone.
- Translate field/term-family layout evidence into the PostgreSQL
  index-relation path. V1 can now build a static field/term-family shard forest
  for `BM25VF1`, store rows in shard/leaf-contiguous order, and query it through
  the same `USING bm25v` page-range scanner. This path is exact only when shard
  and leaf skips account for scalar-code reconstruction error: a pure geometric
  hIVF lower bound can skip rows that still pass the packed-code candidate
  bound. The executor therefore uses a conservative quantization-error margin
  before skipping index-relation ranges. Current SciFact+BGE-M3 evidence shows
  correctness and measurable smoke-test pruning, but the 5k fixture still scans
  all shards for the sampled query, so the remaining work is layout/selectivity
  quality rather than storage plumbing.
- Add query-label-aware PostgreSQL shard scheduling diagnostics. V1 can now
  pass query field/term labels into the index-relation L2 path, sort matching
  field/term-family shards ahead of non-matching shards, and build a
  workload-aware disjoint layout that forces available query labels into
  explicit shards with a per-label document cap. This preserves exact file,
  `bytea`, and index parity, but the 5k SciFact+BGE-M3 result only skips
  `1 / 256` shards because the certificate is still pure L2. The design
  conclusion is to stop treating shard order as the main lever: the next
  material win requires fused BM25+vector bounds or a source scheduler whose
  stop condition includes lexical upper bounds.
- Add qbox leaf-scheduler diagnostics as a negative vector-side control. The
  index-relation upper pass can use per-leaf quantized-box candidate lower
  bounds when qbox hIVF metadata is explicitly present, but the current
  SciFact+BGE-M3 5k result preserves parity without improving skip rate and
  increases payload size/latency. This keeps qbox as a diagnostic option, not
  a default storage decision.
- Add a PostgreSQL index-relation fused-frontier diagnostic. V1 now exposes a
  controlled C path that reads the committed `USING bm25v` generation and
  executes a fused upper-bound frontier using query-local `node_bm25_upper`
  and exact `row_scores` arrays supplied by the harness. A prunable two-shard
  smoke proves exact top-k output and fused-bound certification after opening
  only the near shard. This is not the final BM25v user API yet; it is the
  storage-path bridge needed before lexical upper metadata is embedded in the
  generation itself.
- Integrate BM25 bounds only after the vector-only certificate path is
  stable; otherwise BM25v risks hiding vector-index problems behind lexical
  candidates.
- Add crash-safety tests. V1 now covers crash after segment temp write, crash
  after segment file publish but before manifest publish, and crash after
  manifest temp write. All three recover to the old active generation.

### Phase 5: PostgreSQL Index AM

- Expose `USING bm25v`.
- Add operator class and query constructors.
- Add maintenance and diagnostics functions.
- Add index-relation publish/query/compact/recovery smoke coverage.
- Add shard-forest layout inspection for visible generations.
- Add shard-aware page-range streaming for the L2 prototype. This is the
  current query-usable layout bridge, not the final hybrid scorer.
- Add vector-side shard selection for the L2 prototype. This is an exact-safe
  selector based on shard hIVF root centroid/radius bounds, not yet the final
  BM25+vector hybrid source scheduler.
- Add a field/term-family shard-forest source for the L2 prototype. This proves
  the PostgreSQL index-relation path can consume field/term-aware physical
  layout metadata while preserving file/`bytea` parity.
- Add query-label-aware index-relation scheduling diagnostics for the L2
  prototype. This confirms the plumbing but also confirms that lexical labels
  need fused bounds before they can materially prune real fixtures.
- Add fused-frontier index-relation diagnostics over explicit per-query
  lexical upper and score-table arrays. This proves the PostgreSQL storage path
  can run the same fused stop rule as the native harness before the physical
  generation format stores BM25v lexical upper metadata internally.
- Add repeatable PostgreSQL benchmark coverage for that diagnostic bridge. The
  benchmark can derive exact row scores and query-local per-node BM25 upper
  bounds from a fixture, then call the index-relation fused API. The first
  SciFact+BGE-M3 500-doc field/term-family run proves exact fused top-10
  parity and certification after `408 / 500` row-score lookups. This is enough
  evidence to move the next design step from "can PostgreSQL execute fused
  frontier?" to "where should lexical upper metadata live in the generation?"
- Quantify the exact per-node lexical upper table before freezing storage. The
  native hybrid harness now reports a `lexical_upper_metadata` footprint. On
  the same SciFact+BGE-M3 500-doc adaptive field/term-family fixture, full
  exact node term-upper metadata uses `65,189` entries across `104` nodes,
  roughly `522KB` with a compact `(term_id u32, upper f32)` encoding excluding
  the shared vocabulary. That is useful as an oracle and bridge format, but it
  is too large to adopt directly for large RAG indexes. The next storage
  format should test term-family upper summaries, bounded top-N entries with a
  safe residual bound, or shard-level lexical bounds before committing to full
  per-node term maps.
- Persist that exact oracle as an optional `BM25VL1` section on `BM25VF1`
  shard-forest segments. The Python writer/validator and PostgreSQL C layout
  inspector now agree on the section header, record counts, offsets, and
  posting ranges. Later C fused diagnostics consume the same metadata to derive
  query-local BM25 upper bounds.
- Test the simplest compression idea and record why it is not enough. A
  per-node top-N term table plus one residual upper per field cuts storage
  sharply (`top4` about `8KB`, `top64` about `90KB` on the 500-doc fixture),
  but the bound becomes too loose: even `top64` has mean positive-bound ratio
  around `12.7x` and p95 additive slack around `88.5` in raw BM25 upper space.
  This keeps top-N residual maps as a possible fallback guard, not the main
  source scheduler representation. The next promising path is a term-family or
  workload-aware upper table that preserves useful query terms without paying
  for full per-node maps.
- Test term-family and workload-aware lexical upper tables. Pure family buckets
  are safe and smaller than full maps, but still too loose on the 10-query
  SciFact 500-doc probe: `family_only` with 128 buckets uses about `131KB`, but
  still has mean positive-bound inflation around `63.7x`. If the query workload
  terms are stored exactly and only the remaining terms fall back to family
  buckets, the same run is exact for seen workload terms (`1.0x` positive-bound
  ratio). The holdout-style half-workload probe is more realistic: with 128
  buckets it uses about `143KB`, but still has about `31.3x` positive-bound
  inflation for unseen terms. This suggests a viable production direction only
  if the generation owns a workload/query-log exact-term dictionary that is
  periodically refreshed; family buckets alone are not tight enough.
- Move that compression check into the PostgreSQL fused diagnostic bridge
  before changing the physical format. The benchmark can now pass compressed
  node upper arrays derived from generation lexical metadata into
  `psql_bm25s_bm25v_index_query_fused(...)`. On the SciFact+BGE-M3 500-doc
  fixture, all tested upper models preserve exact fused top-10 and report zero
  bound violations. The useful result is the tradeoff: `workload-exact-family`
  keeps the same `444 / 500` row-score lookup count as full `term-exact`, but
  lowers compact upper metadata from about `522KB` to `149KB`. Plain `family`
  and `topn-residual` stay safe but are too loose on this query and score
  essentially the full 500 rows. This confirms the next storage prototype
  should carry a workload exact-term dictionary plus family fallback, not only
  static family buckets.
- Run the broader strategy matrix before promoting any compressed upper model.
  `bm25v-strategy-matrix-scifact-bge-m3-500-current.json` compares lexical
  upper models, source schedulers, and field/term layouts on the same 500-doc,
  10-query SciFact+BGE-M3 fixture. The result is deliberately conservative:
  the actual `term-centric-exact` posting path has the same pruning as
  `node-exact` (`431.8 / 500` mean scored docs), but reads only about `4.5KB`
  of fixed-width upper postings per query on average, or about `2.8KB` with
  delta-varint node ordinals. The implementation exposed and fixed an important
  query-semantics bug: repeated query tokens must multiply posting
  contributions, not be treated as a set, otherwise term-centric upper bounds
  understate node scores. `topn-residual` and plain `family` are safe but
  collapse to almost full scoring (`499.5` and `498.9` docs).
  `half-workload-exact-family` improves over plain family but still scores
  `462.3` docs. Among schedulers, `fused_upper` remains best; `vector_first`
  regresses to `464.7` scored docs. The 5k SciFact+BGE-M3 matrix confirms the
  same direction at a less toy scale: term-centric and node-exact both score
  `4463.65 / 5000` rows with exact recall and zero oracle misses, while query
  access is about `46.8KB` fixed postings or `29.2KB` delta-varint postings.
  `topn-residual` and plain `family` again approach full scoring, and
  `vector_first` regresses to `4894.4` scored docs. The best current layout
  signal is `workload_adaptive_field_term_family_hivf` /
  `value_adaptive_field_term_family_hivf`, which both reduce 5k scoring to
  `4346.5 / 5000` with exact recall. The next direction is therefore not
  another coarse upper compression pass. It is a term-centric exact upper
  posting layout embedded in the generation, paired with workload/value-aware
  field/term layout and fused source scheduling.
- Promote the PostgreSQL fused diagnostic bridge from "external per-node array"
  to "can consume term-centric-derived upper metadata". The segment benchmark
  can now build field/term postings, merge the current query terms with token
  multiplicity, and pass the resulting node upper array into
  `psql_bm25s_bm25v_index_query_fused(...)`. The 500-doc SciFact+BGE-M3 smoke
  returns exact top-10, reports zero bound violations, and certifies after
  `444 / 500` row-score lookups. This is still a diagnostic bridge because the
  generation does not yet store the posting lists, but it proves the C
  index-relation frontier does not require a dense per-node term map at query
  time.
- Add the first generation-local lexical upper metadata slice. `BM25VF1` shard
  forests can now carry an optional `BM25VL1` section with term-centric upper
  postings. The 500-doc SciFact+BGE-M3 smoke stores `13,483` field terms and
  `65,189` postings, and the existing native shard-forest executor still
  matches the oracle top-k because it can ignore the section. This is the
  correct migration shape: publish query-independent lexical upper metadata
  first, then teach C/PostgreSQL to derive query-local `node_bm25_upper` from
  it. The current fixed-width section is about `1.13MB`, so storage compression
  remains open.
- Teach the PostgreSQL fused diagnostic to consume that generation-local
  lexical upper metadata. `psql_bm25s_bm25v_index_query_fused_lexical(...)`
  derives per-node BM25 upper bounds from `BM25VL1` using query-time
  `field_names[]` and `field_weights[]`, then runs the existing exact fused
  frontier. This stage proves executor-owned upper-bound derivation and keeps
  the score-ownership step scoped to a real format extension rather than an ad
  hoc SQL wrapper.
- Add a generation-owned score-source bridge. `BM25VF1` metadata extensions can
  now use a `BM25VD1` section directory that points to `BM25VL1` lexical upper
  metadata and an optional `BM25VS1` score table.
  `psql_bm25s_bm25v_index_query_fused_lexical_owned(...)` derives BM25 upper
  bounds from `BM25VL1` and reads exact row scores from `BM25VS1`, so the SQL
  caller no longer passes `row_scores[]`. On the 500-doc SciFact+BGE-M3
  field/term-family smoke, explicit fused, lexical fused, and owned-score fused
  all return the same exact top-10; the owned-score path averages about
  `3.19ms` over three repeats. This remains a diagnostic bridge because
  `BM25VS1` is query/fusion-specific in the benchmark writer. The production
  design still needs query-independent scorer state or executor scorer
  callbacks.
- Split fused execution from the physical score source. The C frontier scanner
  now reads row scores through a score-source interface instead of directly
  indexing a materialized `float[]`. Explicit diagnostics still use an array
  source, while the `BM25VS1` owned-score diagnostic uses an index-backed,
  page-cached source and no longer copies the whole score table into backend
  memory. The 500-doc SciFact+BGE-M3 owned-score smoke remains exact and
  averages about `3.28ms` over five repeats; the default L2 guard remains
  `success=true` at about `2.68ms` over ten repeats. This is the bridge needed
  for a future query-independent lexical/vector scorer callback.
- Add the first query-independent row-score callback: vector-owned fused
  scoring. `psql_bm25s_bm25v_index_query_fused_vector_owned(...)` computes
  fixed-normalized L2 scores directly from the visible generation's stored
  quantized vector codes. It still uses the same fused frontier, hIVF bounds,
  and score-source interface, but it does not need SQL `row_scores[]` and does
  not rely on query-specific `BM25VS1` tables. The result is exact relative to
  the stored quantized representation; full-vector rerank and lexical row
  scoring remain separate next steps.
- Add the first compressed query-independent lexical row-score callback:
  `BM25VR2` stores `(field, term) -> (row, raw BM25 contribution)` postings in
  the visible generation. `psql_bm25s_bm25v_index_query_fused_lexical_row_owned(...)`
  derives node upper bounds from `BM25VL1`, computes row BM25 from `BM25VR2`,
  and computes vector scores from stored quantized codes through the same score
  source interface. This removes both SQL `row_scores[]` and query-specific
  `BM25VS1` from the newest fused diagnostic path. Row ids are delta-varint
  encoded and raw BM25 contributions remain `float4`, preserving exact fused
  ranking while reducing row metadata bytes. The reader loads only the
  `BM25VR2` header, directory, and labels into backend memory, then decodes the
  query-selected posting lists into query-local score state for fast
  candidate-row lookup. Query setup now coalesces duplicate query labels by
  summing their field weights before posting decode. For bounded generations it
  also folds selected postings into a query-local dense raw-BM25 row-score
  cache, giving candidate scoring O(1) lookup while preserving exact
  multiplicity and ranking. Larger generations fall back to per-posting-list
  binary search instead of allocating unbounded workspace. The remaining
  storage work is dictionary design for large vocabularies, not executor
  ownership.
- Add fused query-label telemetry. Lexical fused scans derive active
  `field:term` labels from the query and feed them to shard metadata loading,
  but still keep the exact fused frontier order. Explain output splits shard
  totals, popped nodes, and hIVF loads by query-label match so we can judge
  whether field/term-aware layout is useful before promoting a scheduler or
  stronger fused-bound policy.
- Add score-query label retention telemetry. Benchmark layout metadata now
  records how many active `field:term` labels for the measured fused query are
  retained as explicit shard labels, so a zero query-label hit rate can be
  attributed to either layout retention or later frontier behavior.
- Add a benchmark-only score-query layout mode. It overfits the field/term
  shard layout to the measured query and is not a production policy; the point
  is to determine whether perfect or near-perfect query-label retention would
  materially improve the fused frontier before we spend engineering budget on
  a more general scheduler.
- Add bounded query-local vector score caching for the lexical-row fused path.
  When the generation is above the dense-vector minimum and its quantized code
  payload is under the dense-code budget, query setup reads the code payload
  once, computes exact fixed-normalized vector scores into a dense `float4`
  array, and lets frontier candidate lookup reuse those scores. Small
  generations keep on-demand row-code lookup because the precompute fixed cost
  can dominate the few rows actually scored by the frontier. Larger generations
  also keep on-demand lookup if they exceed the workspace budget. This is
  intended to remove random payload-page reads in medium fixtures without
  changing vector ranking semantics.
- Replace the score source's single payload-page cache with a bounded
  direct-mapped payload cache. This keeps index-backed score-table and posting
  reads exact, but reduces avoidable buffer reads when the frontier alternates
  across a small set of payload pages. The cache is intentionally tiny and
  query-local; it is not a shared generation cache.
- Add fused-frontier upper-source telemetry to the explain path. Each popped
  frontier node now records the BM25 upper component and vector upper component,
  then reports mean popped upper values plus BM25/vector dominance counts. This
  is the measurement surface for the next hybrid source scheduler iteration:
  if BM25 dominates most popped nodes, the scheduler should invest in tighter
  lexical layout or lexical residual bounds; if vector dominates, vector-side
  shard ordering and payload scheduling become the primary target.
- Add bounded lazy hIVF shard loading. Fused scans now validate shard headers
  first and can push root frontier items from shard-root selector lower bounds.
  Small shard forests keep full hIVF blobs lazy and only load popped shards.
  Large shard forests keep eager hIVF preloading because the benchmark showed
  sequential metadata loading is faster than many random lazy reads on the
  current PostgreSQL payload path.
- Add fused phase timing telemetry. Explain output now carries millisecond
  timings for preliminary shard loading, upper-source setup, score-source
  setup, scan shard loading, frontier traversal, hIVF loading, and score
  lookup. The 5k SciFact+BGE-M3 phase runs show that score-query/workload
  layouts can improve query-label retention and slightly reduce popped nodes,
  but the newest lexical-row owned path is currently dominated by score-source
  setup, especially dense vector score precompute. The next executor-side
  breakthrough should therefore focus on score-source scheduling/caching and
  field/term-aware physical layout, not another standalone hIVF bound tweak.
  Timing collection is intentionally explain-only; normal fused query entry
  points must not pay per-lookup timer overhead.
- Reject routing lazy vector row-code reads through the existing direct-mapped
  payload-page cache for now. The experiment preserved exactness but made the
  5k workload `vector_owned` path slower because full row-code reads have
  different locality from small score/posting reads. Vector-side caching needs
  a dedicated row-code page or batch-gather design rather than reuse of the
  current tiny payload cache.
- Treat dense-vector precompute as a scale-sensitive choice, not an always-on
  medium-generation default. Before leaf-batch scoring, forcing the 5k fixture
  onto lazy vector row-code lookup reduced setup time but moved too much cost
  into random candidate lookup. After contiguous-leaf batch scoring, the same
  5k SciFact+BGE-M3 workload improves when it stays lazy: workload layout
  lexical-row owned falls from about `9.99ms` to `8.80ms`, and score-query
  layout falls from about `9.70ms` to `8.87ms`, while preserving exact top-k.
  The dense precompute threshold is therefore raised conservatively to keep
  5k-class generations on lazy/batch scoring and leave larger generations on
  dense precompute until they have their own workload evidence.
- Add exact-safe contiguous-leaf vector batch scoring for lazy vector score
  sources. When a popped hIVF leaf maps to a contiguous row-id range and the
  score source has not materialized dense vector scores, the executor reads the
  leaf's row-code span once and computes vector scores from that buffer. This
  improves the vector-only owned diagnostic on the 5k workload. Once the
  dense-vector precompute threshold is raised, it also improves the hybrid
  lexical-row-owned diagnostic for 5k-class generations by replacing a large
  fixed setup cost with batched leaf-local score lookup. The remaining broad
  breakthrough is still fused source scheduling: the frontier remains dominated
  by vector upper bounds and still opens nearly every shard on the SciFact 5k
  fixture.
- Use the same exact-L2 scoring primitive everywhere, with an ARM NEON fast path
  when available and scalar fallback elsewhere. This keeps exact vector fallback
  and lazy vector row-code scoring semantically identical while removing most of
  the exact-scan cost on Apple Silicon and other ARM NEON hosts.
- Build a query-time ADC lookup table for `BM25VP1` PQ vector source
  materialization. The source scheduler only needs a monotonic vector-source
  order, so it can rank PQ candidates by squared ADC distance without
  recomputing every centroid dimension or taking per-row square roots. Exact
  fused scoring remains in the final rerank path.
- Keep source-union scoring final-union-only. The source-union executor uses
  PQ/hIVF vector prefixes and lexical posting prefixes to build a small
  candidate union, then exact-reranks only that union. It must therefore not
  pay the lexical-row fused frontier's dense vector precompute cost up front.
  The score-source initializer now lets fused frontier paths keep the dense
  cache when useful, while source-union uses sparse row-code lookup for the
  final rerank set. This preserves the intended source-union shape on large
  generations: source materialization may be approximate, but final scoring is
  restricted to the candidate union rather than total generation rows.
- Treat a missing lexical source as a correctness boundary. If source-union
  has no usable BM25 row postings for the query, the vector source is the only
  source and a PQ shortlist cannot be treated as an exact oracle. The current
  PostgreSQL diagnostic therefore falls back to an exact vector source scan for
  vector-only or lexical-miss queries. Hybrid queries keep the bounded PQ/hIVF
  source because the lexical source remains available and the source-union
  contract can evaluate recall against the fused oracle.
- Reject simple query-label-first scheduling in the PostgreSQL fused path.
  Moving query-label matched shards ahead of other shards while preserving
  exactness requires separating pop priority from the global max-upper
  certificate. The prototype preserved top-k parity, but the 5k workload
  lexical-row owned path regressed from about `8.80ms` to `9.08ms` and only
  increased matched popped nodes from `20` to `22`. The next scheduler cannot
  be another priority reshuffle over the same scalar frontier; it needs a
  source-specific certificate or field/term-aware physical layout that lowers
  vector-only frontier pressure.
- Add compact node-level vector cover balls as the next source-certificate
  direction. Python diagnostics now compare several exact-safe vector lower
  bounds on the 5k SciFact+BGE-M3 workload. AABB helps but is only a moderate
  win (`4066.4` to `3495.3` scored docs), while centroid subvector balls are
  effectively noise (`4056.1`). Covering each hIVF node with multiple vector
  balls is qualitatively stronger: `16` balls/node reaches `2381.4` scored
  docs, `32` balls/node reaches `612.9`, and `64` balls/node matches the
  node-exact oracle's `556.3` scored docs and `29.5` opened leaves. This keeps
  the exact-safe certificate model: each node's documents are covered by a
  union of balls, so `min(max(distance(query, center) - radius, 0))` is a valid
  lower bound on query-to-node distance. The production question is storage and
  CPU shape, not correctness: per-node centers must be quantized or shared
  enough that the bound metadata does not dominate index size.
- Use generation-local scalar quantization for the first compact cover-ball
  path. The prototype quantizes ball centers with a per-tree min/step codebook
  and inflates every radius by the L2 reconstruction error of that center.
  This preserves the cover guarantee, because every document that was within
  radius `r` of the original center is within `r + center_error` of the decoded
  center. On the 5k SciFact+BGE-M3 workload, 8-bit `32` balls/node keeps
  almost all of the float32 pruning effect (`619.2` vs `612.9` scored docs,
  `31.4` vs `31.1` opened leaves) while reducing estimated vector-upper
  metadata from about `30.6MB` to `9.7MB`. 16-bit centers recover the exact
  float32 pruning shape but cost about `17.3MB`, so 8-bit centers are the
  better first production target unless larger datasets show unacceptable
  bound loosening. For partitioned hybrid layouts, prefer one generation-local
  codebook over one codebook per shard/tree: the SciFact 5k probe reduces
  estimated metadata from about `9.7MB` to `7.7MB` while only loosening scored
  docs from `619.2` to `624.9`.
- Keep cover balls as source certificates, not as the whole vector engine. A
  GIST20k vector-only scale check confirms that 8-bit cover balls help but do
  not solve hard high-dimensional vector search alone: centroid/radius scans
  about `18516.1` docs, 8-bit `32` balls/node scans about `14120.1`, and 8-bit
  `64` balls/node scans about `11866.3`, all with exact top-k. This means
  cover balls are useful for lowering fused-frontier pressure and for hybrid
  shard scheduling, while the vector-only breakthrough still needs the
  compressed-code gate/PQ-style path that already exists elsewhere in the
  BM25v harness.
- Treat full-dimensional cover-ball traversal as a validated format, not a
  default hot path yet. The native segment prototype now stores a fixed-width
  cover-ball section in hIVF metadata and the C scanner consumes it with exact
  parity against the Python reference. The result validates the canonical
  section layout and radius-inflation correctness. It also shows why the
  production version needs acceleration: on GIST 5k, 8-bit `32` balls/node
  opens only `849.6` rows instead of `3894.2`, but NEON latency is still about
  `18.3ms` versus `1.94ms` for centroid/radius because every popped node may
  evaluate many full-dimensional center distances. The next production-shaped
  step is not more balls; it is subspace/PQ cover bounds, SIMD distance
  kernels for cover centers, or a two-tier policy that applies cover balls only
  to promising shallow nodes.
- Add subspace cover-ball and shallow-cover probes, but do not promote either
  as the next default. The hIVF metadata can now encode an exact-safe subspace
  cover-ball section: each node stores a shared vector quantization codebook,
  per-subspace cover centers, and per-subspace inflated radii; the native C
  scanner combines the per-subspace lower bounds with
  `sqrt(sum(subspace_lower^2))`. This is exact-safe and matches the Python
  reference, but GIST 5k shows the cost/pruning tradeoff is still not good
  enough. With `16` subspaces and `2` balls/subspace, NEON latency is about
  `3.12ms` and opens `3666.2` rows, versus the centroid baseline's `2.00ms`
  and `3894.2` rows. More balls prune harder (`16x4` opens `3155.8` rows) but
  raise NEON latency to about `4.29ms`. A two-tier full-cover probe that only
  applies cover balls to nodes at depth `<= 1` is safer operationally but also
  not a breakthrough: `8` balls is effectively centroid-like (`2.05ms`,
  `3887.0` rows), while `32` balls reaches `2.49ms` and `3767.0` rows. The
  conclusion is stronger than before: node cover certificates are useful
  research scaffolding, but the next meaningful win should move to a
  source-aware scheduler, PQ/asymmetric-distance shortlist, or field/term-aware
  physical layout instead of spending more effort on standalone hIVF bound
  variants.
- Try the three next-stage directions side by side. The strategy matrix now
  includes two additional exact-safe source schedulers, `source_balanced` and
  `bm25_dominance_first`, plus overlap and query-field-term layout probes. On
  the SciFact+BGE-M3 1k slice, plain `fused_upper` remains the best scheduler
  (`38.5ms`, `605.6` scored docs). The new source-aware priorities preserve
  recall but do not beat it: `source_balanced` regresses to `43.5ms` and
  `679.0` scored docs, while `bm25_dominance_first` lands at `42.0ms` and
  `643.4` scored docs. This reinforces the earlier conclusion that scheduler
  priority alone is not the breakthrough unless it is paired with a stronger
  physical certificate.
- The field/term-aware layout signal is stronger. On the same 1k slice,
  `workload_adaptive_field_term_family_hivf` improves the static layout to
  `35.9ms` and `553.0` scored docs, while bounded overlap reaches `35.5ms` and
  `483.3` scored docs at the cost of roughly `2.7x` more lexical upper entries
  (`375918` versus `137114`). The query-time field/term oracle is the clearest
  target shape: `23.2ms`, `367.6` scored docs, exact recall. The next layout
  iteration should therefore try to approximate that oracle with static
  multi-label routing or compact query-label directories, not just increase
  overlap everywhere.
- The first static query-label approximation works only after filtering common
  terms. A naive workload query-label layout was worse than the adaptive
  baseline because common query tokens such as stopword-like terms made almost
  every document look query-relevant. Adding a field-specific IDF gate and
  limiting query-label membership fixes the shape. On the same SciFact+BGE-M3
  1k slice, `workload_query_field_term_family_hivf` with
  `query_label_min_idf=4.0` and `query_label_overlap=1` reaches exact recall
  with `27.8ms` mean query time and `414.6` scored docs. This is close to the
  per-query oracle (`24.6ms`, `367.6` scored docs), beats generic overlap's
  scored-doc count (`483.3`), and uses much less lexical upper metadata
  (`156090` entries versus `375918`). This is the strongest production-shaped
  layout direction so far: compact workload query-label directories plus a
  residual/family route, not unfiltered overlap.
- The PQ/asymmetric-distance shortlist path is the most promising vector-side
  accelerator, but it is not an exact certificate by itself. On GIST 5k,
  `32` subvectors and `128` centroids reach exact recall with only `80`
  full-vector reranks (`3.67ms`) versus the certified PQ gate's near-full
  rerank (`17.1ms`). On SciFact+BGE-M3 5k, the same setting is weaker:
  `32x128` at `640` reranks reaches about `0.98` recall, while `64x128`
  reaches exact recall at `640` reranks (`7.28ms`) and `64x256` needs `1280`
  reranks (`8.12ms`). The right production interpretation is a fast
  asymmetric candidate source feeding exact rerank and hybrid fusion, with a
  recall/latency knob; do not present it as the exact-safe pruning mechanism
  unless it is paired with a conservative fallback gate.
- For hybrid fusion, PQ ADC should be treated as one candidate source rather
  than a standalone vector answer. On SciFact+BGE-M3 5k hybrid queries, pure
  vector ADC shortlists miss lexical-heavy results (`32x128` at `640` reranks
  is only about `0.79` recall). Unioning a tiny BM25 candidate source changes
  the result: `32x128` with `8k` vector ADC candidates and `8k` BM25 candidates
  averages about `147` exact reranks and reaches exact recall in the current
  fixture. The Python harness spends about `94ms` because BM25 shortlist
  generation is still a full scan, but the candidate size signal is strong.
  The production path should therefore build postings-backed BM25 candidate
  generation and feed the union into exact fixed-score rerank.
- A postings-backed BM25 shortlist probe confirms that the source model is
  viable. The harness now builds a lightweight field/term posting directory
  and scores only the posting lists for query terms before unioning with PQ ADC
  candidates. On the same SciFact+BGE-M3 5k hybrid probe, `32x128` with `8k`
  vector ADC candidates and `8k` BM25 posting candidates keeps exact recall and
  the same `146.9` mean rerank count, while query time drops from about
  `106ms` with the full-scan BM25 source to about `21.5ms`. This is still a
  Python harness, but it is the first production-shaped hybrid source
  scheduler result: compressed vector candidates plus postings-backed lexical
  candidates, followed by exact fixed-score rerank. A parity guard confirms
  that the postings shortlist exactly matches the full-scan BM25 shortlist for
  the tested `80`-candidate window (`10/10` queries, exact order match).
- The candidate budget is smaller than expected on the current SciFact slice.
  With postings-backed BM25 candidates, a 50-query sweep over the 5k fixture
  shows `2k` vector ADC candidates unioned with `2k` BM25 candidates already
  reaches exact recall (`0` oracle misses), averages only `34.6` exact reranks,
  and runs in about `17.7ms` per query in Python. This should not be treated as
  a universal default yet, but it strongly supports the source-union shape:
  use small independent vector and lexical candidate budgets first, then grow
  adaptively only when the exact rerank frontier is unstable.
- The first PostgreSQL source-union vector shortlist is implemented in C. When
  a generation has shard/hIVF metadata, the `BM25VP1` vector source selects
  nearest shard/leaf row ranges and computes PQ ADC only inside that bounded
  shortlist; otherwise it falls back to the full PQ scan. On the local
  SciFact+BGE-M3 5k fixture, the source-union SQL diagnostic preserves exact
  oracle parity while reducing mean query time from about `8.80ms` to the
  observed `4.13ms`-`5.15ms` range and vector-source time from about
  `4.59ms` to about `1.35ms`. This validates source shortlisting as the
  correct next layer, but the lexical source still needs the same treatment.
- The lexical source now has the matching dense-cache shortlist primitive.
  While building the dense `BM25VR2` row-score cache, the executor records the
  unique touched rows and later builds source-union BM25 order from that row
  list instead of scanning the whole dense array. On the 5k fixture the
  measured phase is small (`0.048ms` to `0.038ms`), but the asymptotic change
  matters: lexical source-order generation is now proportional to query
  postings/touched rows rather than total generation rows whenever dense
  scores are available.
- The vector shortlist is now source-aware. Source-union builds `field:term`
  query labels and passes them into shard-range loading, then carries the
  shard label-match bit into the vector PQ scan-range ordering. This keeps the
  same bounded hIVF row-budget shape while preferring shards that are both
  vector-near and lexically relevant. The 500 and 5k local fixtures keep exact
  oracle parity; a 5-repeat SciFact+BGE-M3 5k run reports about `3.66ms` mean
  source-union latency, with vector-source time around `1.24ms`.
- Axis-aware adaptive source growth is a better operational policy than
  symmetric growth. Starting from `1k` vector and `1k` BM25 candidates, the
  harness expands the vector or lexical source independently and stops when
  one-step expansion of either source no longer changes the top-k document ids.
  On the 5k SciFact+BGE-M3 50-query slice, this reaches exact recall with only
  `24.0` mean exact reranks. The mean final budget is asymmetric:
  `1.02k` vector candidates and `1.68k` BM25 candidates, which matches the
  earlier fixed-budget observation that the tested workload is more
  lexical-sensitive than vector-sensitive. Python latency is still about
  `17.3ms` because the harness reranks probe windows while deciding which axis
  to grow; production should make the source-axis decision with cheaper
  frontier summaries before the final exact rerank.
- Cache exact probe scores inside the adaptive source scheduler. The same 5k
  SciFact+BGE-M3 50-query run now keeps exact recall, mean final rerank count
  `24.0`, and asymmetric final budgets (`1.02k` vector / `1.68k` BM25), while
  reducing Python mean query time to about `14.46ms`. The scheduler still
  evaluates about `47.4` exact scores per query because probe branches need
  scoring before the final union is chosen, but those scores are no longer
  recomputed. This makes cached axis growth the current default research
  scheduler. A smaller 500-doc, 20-query cross-workload smoke on FiQA,
  SciDocs, Quora, and SciFact also preserves exact recall with zero oracle
  misses, so the behavior is not isolated to the larger SciFact slice.
- Test score-frontier stopping as a cheaper source scheduler and keep it as a
  negative result. A single-source exact frontier stop is too aggressive:
  it scored only about `25.5` documents but dropped recall to `0.984` on the
  5k SciFact+BGE-M3 50-query slice. Adding a joint next-vector + next-BM25
  guard restores exact recall, but raises cost to about `26.7` final reranks,
  `53.4` exact score evaluations, and `15.96ms` mean query time. The lesson is
  that source-frontier summaries are useful only if they avoid both false
  stopping and extra guard reranking; until then, cached axis growth is the
  safer scheduler.
- Fix the current source-union benchmark contract. The new
  `scripts/benchmark_bm25v_source_union_contract.py` runner executes the
  cached-axis source-union path across four 500-document BEIR+BGE-M3 smoke
  cases and the 5k SciFact+BGE-M3 medium case, then emits JSON and Markdown
  artifacts. The current run is exact on all five cases with zero oracle
  misses. It also confirms the next C bridge target: adaptive source growth
  lowers the final union size, but Python probe scoring still adds overhead,
  so the PostgreSQL/C diagnostic should reuse generation-owned score sources
  instead of materializing external candidate windows.
- Add the first `BM25VP1` segment metadata slice for PQ ADC vector candidates.
  Python packing, validation, and summary inspection now cover PQ codebooks,
  per-row codes, metric, dimensions, subvector count, centroid count, code
  width, and canonical offsets. This closes the first storage gap for moving
  the source-union contract from in-memory harness state toward a
  generation-owned C diagnostic path.
- Decode `BM25VP1` and `BM25VR2` back into Python candidate sources. The
  segment-owned source-union smoke now reconstructs PQ ADC vector order and
  BM25 row-posting order from stored metadata, then confirms the final top-k
  equals the in-memory source-union oracle.
- Add the first C `BM25VP1` diagnostic reader. The reader is currently a
  standalone harness binary, not a PostgreSQL SRF, and verifies that C PQ ADC
  top-k rows/doc ids/distances match the Python segment-owned oracle.
- Record a C/Python parity artifact for `BM25VP1` on 1,024 synthetic documents
  and five queries. The current contract has zero top-k mismatches and max
  distance error around `1.6e-8`.
- Add the first C `BM25VR2` diagnostic reader. It reconstructs lexical
  candidate scores from segment-owned `(field, term)` row postings, applies
  query-time field weights, and matches the Python decoded-posting oracle on
  the same 1,024-document, five-query smoke with zero top-k mismatches.
- Add the first PostgreSQL source-union diagnostic path. It reads
  generation-owned `BM25VP1` vector PQ candidates and `BM25VR2` lexical row
  candidates, grows each source with the cached axis-adaptive policy, and
  reranks the final candidate union through the existing generation-owned
  lexical-row/vector score source.
- Bound PostgreSQL source-union source materialization to the maximum prefix
  the adaptive loop can consume. This keeps the current diagnostic contract
  intact while avoiding full source-order arrays and full source-order sorts.
  The follow-up ADC lookup-table path keeps vector source construction bounded
  to selected scan ranges and removes per-row centroid scans. The remaining
  bottleneck has shifted back to planner/API validation and stronger
  source-aware scheduling, not raw PQ distance materialization.
- Validate planner/API behavior for the current diagnostic bridge. The
  PostgreSQL index-relation smoke now asserts that source-union query/explain
  SRFs remain stable, strict, parallel-unsafe, set-returning functions with the
  expected default-argument shape. This prevents accidental planner-contract
  drift before BM25v has a planner-native operator/index-scan surface.
- Add source materialization telemetry for the next scheduler iteration. The
  explain SRF now distinguishes total source population, materialized source
  order rows, scanned vector rows, touched BM25 rows, and final consumed source
  candidates. This makes over-materialization visible enough to guide a
  streaming/lazy source scheduler instead of guessing from final top-k counts.
- Add lazy source-prefix materialization for the PostgreSQL source-union
  diagnostic. Initial source orders now cover only the next adaptive probe
  budget instead of the whole `k * max_multiplier` ceiling. If the scheduler
  later accepts a larger vector or BM25 multiplier, the corresponding source is
  rebuilt to the required prefix. This keeps final rerank exactness unchanged
  while removing stable-query over-materialization from the current diagnostic
  path.
- Add source setup breakdown telemetry and move BM25VR2 full directory
  validation out of the query hot path. Source-union explain output now shows
  vector setup, lexical metadata load, lexical lookup, posting decode, and
  dense-build timing. Query execution treats the immutable generation-owned
  lexical row directory as trusted after header and section bounds checks, and
  validates only the labels and posting ranges it actually touches.
- Decode selected BM25VR2 posting lists as contiguous payload slices. The
  source-union decoder still validates row-id monotonicity and score ranges,
  but it no longer calls the payload cache once per varint byte and once per
  score. It resolves the selected field-term record, computes the next posting
  offset from the immutable directory, copies that posting payload through the
  page cache, and then decodes locally. This preserves exact BM25 row scores
  while reducing executor overhead for query-local lexical candidates.
- Split the source-union benchmark contract into generation-owned parity and
  full-vector oracle parity. This is a correction to the evaluation surface,
  not a scheduler change. The current C bridge final-reranks with
  generation-owned `BM25VR2` lexical scores plus stored quantized vector codes;
  the Python full oracle uses original fixture vectors. A full-window
  `initial=max=50` diagnostic still misses the same SciFact/FiQA tail cases
  against the full oracle, proving the miss is a scoring-contract difference
  rather than candidate-window early stopping. The four 500-document
  BEIR+BGE-M3 source-union sweeps now report `10/10` generation-owned parity on
  SciFact, FiQA, SciDocs, and Quora; full-vector parity remains a separate
  quality signal. GIST1M 5k/20k vector-only scaling shows the no-lexical
  fallback still scans all rows, so the next vector-side decision is whether to
  store a certified full-vector rerank payload or keep vector-only acceleration
  outside the source-union bridge.
- Add an optional full-vector scoring payload for source-union truth checks.
  `BM25VV1` stores row-major `float4` vectors in the physical segment row
  order. When present, source-union vector scoring and vector-only exact source
  ordering can use original vectors instead of the generation-owned quantized
  codes. This makes the PostgreSQL/C bridge comparable to the Python full
  vector oracle while preserving the existing quantized path when the payload
  is absent. The cost is explicit and large: storage is `dimensions * 4` bytes
  per row, or `4096` bytes per row for BGE-M3 `1024`-dimensional vectors and
  `3840` bytes per row for GIST `960`-dimensional vectors. For that reason
  `BM25VV1` is a validation/scoring-truth option, not the default production
  scheduler optimization.
- Track source-union probe scoring by axis. The C diagnostic now reports both
  `vector_probe_score_evaluations` and `bm25_probe_score_evaluations` in
  addition to total exact score evaluations. This does not change query
  semantics; it identifies which branch caused probe work before changing the
  scheduler. The current SciFact+BGE-M3 5k sweep is BM25-probe-heavy, so the
  next scheduler iteration should focus on lexical-side expansion and repeated
  probe-union rebuilds before adding more vector-side tie-breaks.
- Use the optional full-vector payload for full-oracle scheduler claims. The
  wider SciFact+BGE-M3 `0-9` guard shows one default quantized tail mismatch:
  query index `8` ranks doc `119` ahead of `73` by about `1e-5`, while the
  full-vector oracle expects the reverse. Enabling `BM25VV1` with
  `--index-source-union-full-vector-rerank` restores `10/10` full-oracle
  exactness. This keeps the contracts separate: the default source-union path
  is the generation-owned quantized production scorer, while `BM25VV1` is the
  oracle mode for validating scheduler changes against original vectors.
- Add a diagnostic-only BM25 source-aware upper-bound probe. For a candidate
  newly introduced by BM25 source expansion, the lexical contribution is bounded
  by `bm25_weight * norm(raw_bm25)` and the vector contribution is bounded by
  `vector_weight`. The C explain path now reports how many BM25 probes and score
  evaluations would have been safe to skip under that bound, without changing
  executor behavior yet. The SciFact+BGE-M3 5k full-vector guard still passes
  `10/10` exact and `10/10` full-oracle exact, with mean latency around `1.93ms`,
  but the diagnostic reports `0.0` skippable BM25 probes. This rejects the
  simple `lexical_upper + vector_weight` bound as an executor optimization for
  the current workload: it is safe, but too loose to reduce work.
- Track discarded branch-probe scoring separately from total probe scoring. The
  source-union executor now reports score evaluations spent on vector and BM25
  branch probes that were not adopted into the final source budget. This keeps
  future scheduler experiments honest: total probe overhead is useful, but
  discarded probe work is the work a better scheduler could actually avoid
  without changing final rerank semantics. On the SciFact+BGE-M3 5k full-vector
  guard, mean probe overhead remains `20.6`; discarded vector probe work averages
  `9.0` score evaluations and discarded BM25 probe work averages `11.9`. The
  next useful scheduler direction is therefore not a larger candidate window,
  but a way to avoid scoring both branch probes when only one branch can be
  adopted.
- Treat small source-growth as a tuning knob that still needs a minimum
  evidence window. The first small-growth sweep showed the failure mode:
  Quora could stop at a local stable `k/k` source prefix even though an oracle
  doc was just outside that prefix. The benchmark harness now records
  source-coverage ranks for the exact oracle docs, and the C source-union
  executor refuses to stop on local top-k stability until the adopted source
  prefixes have reached at least `2*k` rows, when that many source rows exist.
  With this guard, Quora+BGE-M3 `0-4` passes at both `growth=1.25` and
  `growth=1.1` with zero uncovered oracle docs, and FiQA+BGE-M3 `0-4` also
  passes at `growth=1.1`. This does not make small growth a universal default;
  it makes it a safer workload knob by replacing the earlier
  local-stability-only stop with a concrete coverage floor.
- Add an oracle source-budget diagnostic for the next scheduler step. The
  coverage harness now computes the minimum vector/BM25 source prefixes that
  would cover the exact oracle top-k if the executor knew the answer. This is
  not executable query logic; it is a target signal. On SciFact+BGE-M3 `0-9`,
  the current stable-window executor reads an average source-prefix sum of
  `40.0`, while the oracle cover needs only about `10.6`, mostly from BM25.
  On Quora+BGE-M3 `0-4` at `growth=1.1`, the executor also reads `40.0`,
  while the oracle cover needs about `15.2`. This explains why naive
  one-branch prefill was not enough: the real win is source-aware budget
  selection that can stop over-reading the weak source for lexical-dominant
  queries without weakening the stability guard.
- Add source-policy simulation on top of the coverage oracle. The sweep now
  evaluates fixed asymmetric source-prefix policies such as `bm25_2k`,
  `bm25_3k`, `balanced_k`, and lexical-biased mixes against the exact oracle
  docs without changing the SQL/C executor. Across SciFact, FiQA, SciDocs, and
  Quora 5k `0-4` guards, `bm25_2k` covers all oracle docs for SciFact, FiQA,
  and SciDocs but misses one Quora query; `bm25_3k` covers all four 5-query
  guards with a source prefix sum near `30`, versus the current stable-window
  executor's `40`. This is a stronger candidate direction than symmetric
  tuning, but it is still an oracle coverage result, not a correctness
  certificate. The next C experiment should therefore use lexical-biased
  candidate generation plus an explicit verification step, rather than simply
  replacing the stable-window guard with `bm25_3k`.
- Add an opt-in lexical-biased source-union scheduler diagnostic. The new
  `lexical_biased_verify` scheduler starts from a BM25-heavy source prefix,
  then materializes a bounded vector prefix as a verification step. The fast
  stop also checks the next BM25 tail through an upper-bound guard, because a
  stable vector signature alone does not prove that deeper lexical candidates
  cannot enter the fused top-k. If either verification is unsafe, the executor
  adopts the verified vector prefix and falls back to the stable adaptive
  scheduler. This is deliberately not the default path: the default remains
  `adaptive_stable`. On local 5k BEIR+BGE-M3 `0-24` guards with full-vector
  rerank, the scheduler preserves `25/25` exact and full-oracle exact results
  on SciFact, FiQA, SciDocs, and Quora. A 10k truncated SciDocs guard exposed
  the vector-only verification gap at query 11; the BM25-tail guard restores
  `25/25` exact coverage by falling back to adaptive for that case. The fallback
  takes one incremental BM25 step before geometric growth so an unsafe `3x`
  lexical seed does not immediately overshoot to `6x`. On the 10k truncated
  SciDocs q0-24 guard this preserves exact coverage with mean source prefix
  about `50.4` and mean exact score evaluations about `77`. The q0-24
  comparison against `adaptive_stable` shows the current trade-off: lower mean
  latency and probe overhead, but higher BM25 source-order materialization. The
  next design step is a source-aware scheduler that keeps the lower probe count
  without always paying the BM25-heavy seed. Latency is still workload- and
  noise-sensitive, so this remains a correctness-preserving scheduler diagnostic
  rather than a production default.
- Add `source_aware_verify` as the first source-aware variant. It keeps the same
  vector verification, BM25 tail guard, and incremental fallback machinery, but
  uses a smaller `2x` lexical seed. On the 10k truncated SciDocs q0-24 guard it
  preserves exact coverage, matches `adaptive_stable` source materialization,
  and reduces exact score evaluations and probe overhead. The previous
  BM25-tail certificate was too loose: the scheduler could stay exact but fall
  back through `adaptive_source_axis_stable` even when source-coverage oracle
  data showed that small lexical prefixes should be enough. The current guard
  fixes that by combining the cheap lexical-plus-max-vector upper bound with a
  bounded exact score lookup for only the tail rows whose cheap upper bound can
  still threaten the current top-k threshold. On the currently available local
  q0-24 guards, SciFact 5k, FiQA 5k, SciDocs 5k, Quora 5k, and SciDocs 10k
  truncated all preserve `25/25` exact and full-oracle exact results. The
  aggregate stop split is `109/125`
  `source_aware_vector_bm25_bound_verified` and `16/125`
  `adaptive_source_axis_stable`. Quora 5k is the current pressure workload:
  it has the fewest fast stops (`19/25`) and the largest mean source-prefix
  sum (`26.4`). The next design step is no longer another fixed seed or
  classifier; it is to reduce the bounded exact tail-check cost by replacing
  the loose `vector_weight` max-vector bound with a row-specific safe vector
  upper. A follow-up Quora 5k diagnostic confirmed the shape of the problem:
  the BM25-tail guard saw mean tail rows `22.04`, cheap-safe rows `0.0`,
  cheap-threat rows `22.04`, exact-safe rows `21.68`, and exact-threat rows
  `0.36`. Existing PQ/LUT vector source order is approximate, so it cannot be
  reused as a safe row-level upper. The first safe row-specific upper now uses
  existing scalar quantized code plus the stored per-row vector error bound to
  derive a conservative vector-score upper before full exact scoring. On Quora
  5k q0-24 this keeps exact/full-oracle exact coverage, reduces mean exact
  score evaluations from `63.72` to `43.96`, and proves about `20.64` tail rows
  per query safe through the row-vector upper. The remaining engineering issue
  is read overhead: the current implementation does small code/error reads. A
  per-query sparse row-upper cache was added as the first low-risk mitigation,
  but Quora 5k q0-24 shows only `0.36` mean cache hits versus `20.44` misses per
  query. A follow-up locality diagnostic shows mean contiguous ranges `19.44`,
  almost matching the miss count, so the tail rows are scattered. The next
  latency-focused step should therefore make the upper-bound physical layout
  cheaper to read rather than relying on ordinary contiguous coalescing. A
  first partial-prefix experiment using `64` scalar-code dimensions was also
  rejected: it stayed exact, but filtered `0.0` tail rows per query on Quora 5k
  q0-24, so ad-hoc dimension prefixes are too loose for this guard. Later
  compact vector-certificate probes reached the same conclusion. Farthest-first
  anchors with up to `64` anchors resolved only `3/540` Quora 5k BM25-tail rows,
  single semantic-codebook centroid/residual certificates resolved at most
  `2/540`, and product/subvector codebooks through `32x32` centroids resolved
  `0/540`. A simulated exact vector prefix boundary would be useful, but the
  current PQ/hIVF source prefix is approximate and cannot certify correctness.
  A C trial using hIVF unselected-range frontier bounds preserved exactness but
  did not reduce row-upper cache misses, so it was reverted. The current C path
  now adds a bounded ordered row-upper prefetch step: before evaluating a
  BM25-tail guard, it gathers the next row-specific vector-upper rows, sorts
  and de-duplicates them, fills the sparse cache with capped code/error range
  reads, and then evaluates in BM25 order. The range coalescer is deliberately
  conservative: it only merges rows when the row span remains close to the
  number of useful rows, preventing the large overread seen in the earlier
  page/span experiment. It also exposes prefetch rows, unique rows, duplicate
  rows, contiguous ranges, span rows, range reads, range-read rows,
  range-overread rows, batch count, and timing in the source-union explain
  output. The latest 5-fixture q4/q11/q17/q20/q22 guard is still `25/25`
  exact/full-oracle exact. The profile confirms that most row-upper rows remain
  sparse, but read amplification is now bounded to small values: Quora 5k
  averages `3.4` overread rows and SciDocs10k-trunc1536 averages `9.2`. The
  latest field/term locality telemetry adds the missing design signal. On the
  full 5-fixture q4/q11/q17/q20/q22 guard, every row-upper prefetch row is
  associated with active query `field:term` posting lists and zero rows are
  unknown or unmatched. Distinct effective labels touched are often lower than
  current range reads
  (`7.4` versus `19.8` on Quora, `15.4` versus `24.6` on SciDocs10k), which
  supports testing a field/term-aware row-upper layout. The caution is that the
  same rows are heavily multi-label: Quora reports `75.0` label hits for
  `20.8` prefetched rows, while SciDocs10k reports `189.2` label hits for
  `29.8` prefetched rows. The next design step should therefore move away from
  generic vector-only certificates and toward a compact field/term physical
  layout that reduces scattered row-upper reads without naively duplicating
  vector-upper payload in every posting. The benchmark harness now includes a
  first compact-layout estimator over the same explain telemetry. It treats
  naive per-label vector-upper duplication as a negative control and compares
  it with a compact block-local directory using small label-to-row pointers.
  On the targeted Quora 5k and SciDocs10k-trunc1536 q11/q22 pressure guard,
  exact/full-oracle exact coverage remains `4/4`. The compact estimate reduces
  Quora range reads from `19.0` to `13.0` and SciDocs10k reads from `25.0` to
  `15.5`, while staying well below naive storage fanout. A constrained
  block-size and pointer-width sweep improves the best estimate to `12.0`
  reads / `2.11x` storage on Quora and `14.0` reads / `2.16x` storage on
  SciDocs10k. The C explain path now goes one step further and simulates the
  actual label/block distribution from the per-row query-label mask. This
  block-directory prototype stores label-to-block references with row bitmaps
  instead of row pointers. On the same Quora/SciDocs10k q11/q22 guard it keeps
  exact/full-oracle exact coverage at `4/4`, preserves the read estimates, and
  lowers projected storage to `1.85x` on Quora and `1.70x` on SciDocs10k. The
  next step is to compare that query-local projection with a real global
  metadata section.
- The segment format now has that first global section: `BM25VB1`. It stores
  field/term label records and label-to-block refs with row bitmaps under the
  existing `BM25VD1` section directory. This makes the physical sizing problem
  concrete: the same guard remains exact, but global metadata is about
  `2.45MB` on Quora 5k and `38.06MB` on SciDocs10k-trunc1536. The section is
  valuable as a decode-validated benchmark artifact, but it also shows that a
  production layout should not blindly materialize every label/block
  combination without compression, label pruning, or a more selective
  field/term physical layout.
- The query-label-pruned projection strengthens that selective-layout thesis.
  When the same `BM25VB1` shape is built only for the labels used by the active
  query, Quora drops to about `77.6KB` and SciDocs10k drops to about
  `184.3KB`. That is only `3.17%` and `0.48%` of the global section bytes. The
  best single-block-size projection is even smaller: about `7.8KB` on Quora
  and `17.3KB` on SciDocs10k. The next BM25v layout should therefore make the
  global structure a label lookup and compressed block-ref source, not a fully
  eager label/block materialized table.
- `BM25VC1` is the first compressed version of that direction. It stores one
  block layout, delta-varint block ids, and varint row bitmaps, while `BM25VB1`
  remains the richer four-layout sizing artifact. On Quora 5k q22 the compressed
  global stream is about `483KB`, roughly one fifth of the `BM25VB1` global
  directory, and the active-query stream projection is about `6.9KB`. On the
  SciDocs10k q11 long-tail guard the same shape is about `5.41MB` versus
  `38.06MB` for `BM25VB1`, with a best active-query stream projection near
  `19.5KB`. This supports the current physical-layout direction: global
  metadata should be a compact label-to-stream source, and the C hot path
  should decode only query-active label streams.
- The first C consumer for `BM25VC1` started as an explain-only decoder and is
  now used by the source-aware scheduler as a conservative prewarm source. The
  hot path decodes only query-active label streams, validates block ids and row
  bitmaps, expands matched rows into a bounded unique row list, and uses those
  rows to prefetch vector upper bounds before the BM25-tail guard runs. This is
  not a scoring shortcut: final ranking still uses the existing exact
  score-source path, and the scheduler falls back to the older tail prefetch
  behavior when the stream source is missing or exceeds the current safety cap.
- The cap sweep shows that `BM25VC1` should stay opportunistic. Quora500 can
  use a moderate cap to materialize all query-active stream rows, but the
  Quora5k and SciDocs10k pressure queries often expand to thousands of rows.
  A larger global cap can make some pressure queries prefetch, but it also
  shifts work into broad materialization and range prefetch. The next design
  step is therefore not "raise the cap"; it is a selectivity-aware stream
  scheduler that only materializes compressed streams when decoded label/ref
  telemetry predicts a small, locality-friendly row set.
- The first selectivity gate now implements that direction for the built-in
  dynamic cap. It uses decoded block-ref breadth as a conservative early
  signal and skips row-list materialization when the stream is broad. Explicit
  cap overrides remain forceful diagnostics. This keeps the safe default path
  narrow while preserving the ability to measure broad stream prefetch costs.
- The gate is now a three-factor budget rather than a single magic threshold.
  Decoded block refs estimate downstream range/read work, compressed stream
  bytes estimate payload traffic, and matched labels estimate fanout. All three
  budgets derive from the active dynamic row cap. This keeps BM25VC1 prewarm
  opportunistic: narrow query-active streams can help the source-aware
  scheduler, but broad streams fall back to the existing tail prefetch path
  before materializing thousands of candidate rows.
- Wider local coverage confirms that the three-factor gate should remain
  conservative. Quora5k and SciDocs10k-trunc1536 q0-q24 both stay exact and
  full-oracle exact under the default dynamic cap, but true materialized stream
  prefetch is zero on those pressure workloads because every query exceeds the
  decoded block-ref budget. A targeted cap sweep shows why this is intentional:
  Quora5k representative queries gain no stable latency benefit at caps
  `512`-`2048`, while cap `4096` makes broad materialization expensive; the
  SciDocs10k representatives still do not materialize at caps `512` or `1024`.
  The next design direction is therefore a more selective stream/layout source,
  not a broader row cap.
- The first selectivity improvement is to stop scanning every `BM25VC1` label
  record at query time. `BM25VC1` labels are sorted, so the C hot path now does
  one binary search per distinct query label and decodes only matching label
  streams. This preserves the same decoded refs/bytes/labels and final
  exactness, but removes the O(section labels) scan cost. On local Quora5k
  q0-q24, mean stream decode time drops from about `1.97ms` to `0.075ms`, and
  mean end-to-end source-aware latency drops from about `5.48ms` to `2.62ms`.
  On SciDocs10k representatives, q10/q18 stream decode drops from about
  `8-10ms` to below `0.16ms`.
- The exact-eval-heavy classifier now uses a certificate-first preverify path.
  Broad over-cap stream telemetry no longer expands the first BM25 probe to
  `4x` immediately. The scheduler keeps the normal `2x` source-aware seed,
  verifies the deeper `4x` BM25 tail with row-vector upper bounds, and accepts
  the smaller candidate set only when that bound proves no deeper lexical row
  can enter the top-k. This preserves exact/full-oracle exactness while cutting
  exact score evaluations on SciDocs10k queries where the `2x` lexical seed is
  already sufficient; unsafe cases still fall back to promoted/ladder/adaptive
  paths.
- Preverify fallback is intentionally split. If the preverify seed fails on a
  narrow exact-eval stream, the scheduler jumps directly to the `4x` fallback
  certificate instead of paying for both a `3x` promoted probe and a later `4x`
  ladder probe. Wider failures still try the `3x` promoted path first because
  some queries converge there with fewer exact score evaluations. The split
  uses only stream telemetry available before scoring, so it does not add a new
  scoring dependency or rely on post-hoc benchmark annotations.
- Source-aware verification uses a smaller vector prefix than the historical
  lexical-biased verifier. Lexical-biased verification keeps the conservative
  `2x` vector prefix, while the primary source-aware path uses `1x` because
  the BM25 tail certificate now carries the correctness burden for deeper
  lexical rows. This reduces fixed exact-score pressure on ordinary
  source-aware queries without changing the final exact rerank semantics; broad
  guard results remain exact/full-oracle exact.
- The source-aware seed now has a vector-bound early convergence proof before
  materializing the full verification vector probe. For rows that would be
  newly admitted by the deeper vector prefix, the scheduler first combines the
  exact lexical component with the safe vector upper bound. If that fused upper
  cannot beat the current top-k boundary, the full vector probe is skipped. If
  the BM25 tail certificate later fails and a fallback branch needs a concrete
  vector probe, the scheduler materializes that probe before continuing; this
  keeps the fast path from transferring NULL probe ownership into the adaptive
  loop. On local Quora5k q0-q9 production-path runs, exact score evaluations
  dropped from `28.2` to `21.9`, vector probe evaluations dropped from `7.2`
  to `0.9`, and the result stayed successful. A `1x` BM25 seed was rejected:
  it increased promoted fallbacks and score evaluations, so the source-aware
  BM25 seed remains `2x`.
- The source-union probe itself is now bound-aware. Once the candidate heap has
  `k` rows, uncached union rows are first checked against a conservative fused
  upper bound: exact lexical component plus safe vector upper. Rows whose upper
  bound cannot beat the current heap boundary are skipped without loading the
  concrete vector score. The explain output keeps `exact_rerank_count` as the
  final union candidate count and uses `exact_score_evaluations` for the number
  of concrete score materializations. On local Quora5k q0-q9 production-path
  runs, `mean_exact_score_evaluations` dropped further from `21.9` to `13.6`
  while the full-oracle Quora500 q0-q4 smoke stayed exact. A broader Quora5k
  q0-q24 production sanity run stayed successful with
  `mean_exact_score_evaluations = 15.08`.
- Source-union explain output now reports final-probe bound telemetry:
  checked rows, skipped rows, vector-upper cache hits/misses, and bound-check
  time. On local Quora5k q0-q24 `repeat=3`, the current bound-aware branch
  averaged `2.283ms` and `15.08` exact score evaluations, compared with
  `2.318ms` and `24.04` exact score evaluations for the same-machine
  `d014959` baseline. The improvement is modest in wall-clock terms but large
  in score-materialization terms, and the bound check itself averaged only
  about `0.0065ms/query` while skipping about `15.4` rows/query. Broader
  SciDocs10k-trunc1536 q0-q9 `repeat=2` validation averaged `3.142ms`,
  `13.6` exact score evaluations, `10.8` bound-skipped rows, and about
  `0.006ms/query` bound-check time. This means the current bound path is cheap
  and useful, but the next meaningful gains should come from scheduler-level
  early convergence and benchmark setup reuse rather than more per-row bound
  micro-optimizations.
- The pressure harness now separates outer full-case repeats from inner query
  repeats. `--query-repeats` forwards to the SQL benchmark loop, so a scheduler
  experiment can repeat query timing without rebuilding the fixture and segment
  for every sample. A Quora5k q0-q24 production-style run with
  `--query-repeats 10` completed in `128.7s` and kept the same
  `15.08` exact score evaluation profile. This is the preferred harness shape
  for the next source-scheduler A/B work.
- `source_aware_verify_half_vector` is now available as an opt-in diagnostic
  scheduler variant. It uses the same proof and fallback contract as
  `source_aware_verify`, but starts the vector verification budget at `0.5x`.
  Local Quora500 q0-q9 repeat-3 validation stayed exact/full-oracle exact, and
  Quora5k q0-q24 repeat-10 production-style timing reported `2.157ms` mean
  latency with the same `15.08` exact score evaluation profile as the current
  source-aware baseline. This is not enough evidence to make it the default; it
  is a controlled A/B knob for the next broader scheduler sweep.
- The broader FiQA5k/SciDocs5k q0-q24 repeat-10 comparison confirms that the
  half-vector knob is not a stable default. FiQA regressed from `2.413ms` to
  `2.586ms`, while SciDocs was effectively flat (`2.579ms` to `2.562ms`), and
  both kept the same exact score-evaluation profile. A half-vector q0-q9
  repeat-3 exact guard stayed exact/full-oracle exact on both datasets. The
  useful next design is therefore a conditional source scheduler, not another
  fixed multiplier: query telemetry should decide when the `0.5x` vector seed
  is safe and likely cheaper.
- A first hand-tuned conditional half-vector gate was tested and rejected. It
  selected the `0.5x` vector seed only for small field/term stream footprints,
  passed exact/full-oracle smoke validation, but regressed the production-style
  q0-q24 repeat-10 run on Quora5k, FiQA5k, and SciDocs5k. This means the next
  source-scheduler step should not be another fixed threshold. Either the
  scheduler needs a broader learned/query-telemetry classifier, or it should
  pivot toward reducing candidate materialization directly.
- The first offline learned-selector check reinforces that caution. A
  reusable analyzer now compares paired per-query scheduler outputs and tests
  simple leave-one-dataset-out telemetry rules, ridge delta predictors, and
  kNN delta predictors before any hot-path change. The current
  Quora5k/FiQA5k/SciDocs5k repeat-10 evidence shows real oracle headroom
  (`2.510ms` baseline mean versus `2.189ms` per-query oracle), but neither
  one-threshold rules nor these small learned probes generalize safely across
  datasets. This keeps learned scheduling in the "needs broader telemetry"
  bucket and makes candidate-materialization reduction the cleaner near-term
  implementation target.
- The first candidate-materialization reduction removes the temporary
  source-union `rows[]` array from the C hot path. The probe now de-duplicates
  source rows and scores accepted rows in source order, using the `doc_id`
  already present in each source-order entry. A naive extracted helper was too
  expensive, but the inline version kept the exact score-evaluation profile
  unchanged and improved the saved Quora5k q0-q24 repeat-10 no-split timing
  from `2.537ms` to `2.393ms`. This is a useful constant-cost win, not a
  candidate-set reduction. The next materialization step should make the
  scheduler converge on fewer source rows, or make the physical source union
  tighter, rather than only changing how the same rows are represented.
- A direct sparse score-cache substitution was tested and rejected for the
  current hot path. Replacing the dense `score_seen[]` and `score_cache[]`
  arrays with the existing linear row-float cache keeps memory proportional to
  materialized candidates, but it regressed the Quora5k q0-q24 repeat-10
  no-split run from `2.393ms` to `2.838ms` with the same score-evaluation
  profile. The idea remains valid only if backed by a true O(1) sparse cache or
  by a tighter source-order path that avoids emitting candidate rows rather
  than making the same row set more expensive to look up.
- The O(1) sparse score cache validates that narrower workspace can also be a
  hot-path win when lookup remains constant time. The C source-union path now
  uses an open-addressed row-keyed cache for exact fused scores instead of
  allocating dense `score_seen[]` and `score_cache[]` arrays for every base row.
  The duplicate-row `seen` bitmap is intentionally unchanged for now. Quora500
  q0-q4 exact/full-oracle smoke stayed exact, and the Quora5k q0-q24 repeat-10
  no-split run improved from `2.393ms` to `2.169ms` while preserving the same
  `15.08` exact score-evaluation profile. The next workspace target is the
  remaining dense duplicate-row bitmap or a source-order layout that needs even
  fewer candidate rows.
- A direct sparse replacement for the duplicate-row `seen` bitmap was tested
  and rejected. Making it a candidate-sized O(1) row-set stayed exact on the
  Quora500 q0-q4 smoke, but regressed Quora5k q0-q24 repeat-10 no-split timing
  from `2.169ms` to `2.650ms` with the same score-evaluation profile. The
  dense bitmap remains the right current choice. If we revisit this area, the
  design should reuse per-query row-set storage or reduce source-order fanout
  before duplicate tracking, rather than allocate per-probe hash tables.
- Source-order `doc_id` prefiltering was also tested and rejected. A
  heap-admission precheck preserved exactness on Quora500 q0-q4, but regressed
  Quora5k q0-q24 repeat-10 no-split timing from `2.169ms` to `2.533ms` with
  the same score-evaluation profile. The better direction is a physical
  source-order layout that carries `doc_id` with source candidates, not extra
  per-row checks in the current hot loops.
- Source-union `doc_id` reads now use a bounded lazy reader as a transitional
  workspace guard. Small generations still read the full `doc_ids` section in
  one contiguous buffer, while generations above `256KiB` use one `4096`-row
  cache block. The accepted inline path keeps Quora5k q0-q24 repeat-10
  no-split performance at `2.1605ms` versus the saved `2.1687ms` baseline and
  validates a 50k synthetic vector-only source-union run above the lazy
  threshold. This does not replace the preferred physical-layout direction:
  future source-order or active-gather sections should store `doc_id` beside the
  source candidate so the reader does not need a separate doc-id section lookup.
- Source-union prefix expansion now has a guarded reuse path. When a scheduler
  step only adds a source tail, the probe can seed the heap from the previous
  top-k and score only newly added rows while preserving exactness. The
  implementation intentionally falls back to the full probe for small prefixes:
  an ungated version regressed the Quora5k q0-q24 repeat-10 path, while the
  gated `64`-row reuse threshold kept the accepted exact profile and removed
  that small-query risk. This is a large-prefix optimization, not a replacement
  for the broader physical source-order layout work.

## Open Questions

- Should BM25v live in this repository or a sibling extension?
- Should the first vector backend be internal, VectorChord-backed, or
  `pgvector`-compatible?
- What is the minimum useful vector feature set for V1?
- Should default fusion be RRF, percentile score fusion, or confidence-gated
  score fusion?
- What upper bounds are safe for each supported vector backend?
- Can a semantic codebook become useful only when it is tied to source
  scheduling or field/term layout, rather than used as a generic row-level L2
  certificate?
- How much exactness should realtime mode promise?
- Can PostgreSQL filters be pushed into segment pruning early enough to matter?
- How should BM25v expose per-field score explanations without slowing the hot
  path?
