# BM25v Milestone 2 Planning

Status: in progress

Baseline tag: `bm25v-milestone-1`

Converged input:
[BM25v Deep Engine Exploration Report](BM25v_Deep_Engine_Exploration_Report.md)

Phase 1 result:
[BM25v Milestone 2 Phase 1 Report](BM25v_Milestone2_Phase1_Report.md)

Phase 2 result:
[BM25v Milestone 2 Phase 2 Report](BM25v_Milestone2_Phase2_Report.md)

Phase 3 result:
[BM25v Milestone 2 Phase 3 Report](BM25v_Milestone2_Phase3_Report.md)

Phase 4 result:
[BM25v Milestone 2 Phase 4 Report](BM25v_Milestone2_Phase4_Report.md)

## Purpose

Milestone 1 proved that BM25v has a credible pre-productization baseline:
VU5 compact-proof metadata, exact fused rerank, and VectorChord/rabitq8 as a
strong candidate source.

The deep-engine exploration changed the preferred productization direction.
The strongest evidence now points to an all-in-one hybrid graph plus mutable
tail repair, not a candidate-source fusion stack.

Milestone 2 exists to answer one question before product engineering starts:

```text
Can BM25v become a single deeply integrated physical index that avoids
large-scale late fusion while preserving recall and exact final ranking?
```

If the answer is yes, productization should target the integrated graph
engine. If the answer is no, productization should fall back to the Milestone 1
VU5 + VectorChord/rabitq8 path.

## Direction Change

### Previous Productization Candidate

```text
VectorChord/rabitq8 candidate source
+ BM25v VU5 compact-proof overlay
+ exact fused rerank
```

This path is practical and close to productization, but it still depends on
separate candidate sources and late candidate merging.

### Milestone 2 Candidate

```text
All-in-one hybrid graph segment
+ source-aware entry selection
+ mutable-tail repair overlay
+ exact fused rerank
+ VU5 compact-proof diagnostics/certification
```

This path is more ambitious. It is also closer to the core BM25v thesis:
lexical, field-aware sparse, dense vector, mutable state, and top-k scheduling
should live inside one physical index.

## Non-Negotiable Ranking Contract

Milestone 2 may use approximate graph traversal for candidate discovery, but
final returned scores must still come from exact fused scoring inputs.

Required contract:

- graph traversal may admit candidates;
- contextual postings may add candidates;
- mutable-tail repair may add or redirect graph edges;
- query-adaptive calibration may choose internal weights;
- final top-k must be exact reranked over the admitted set;
- every benchmark must report overlap against the exact hybrid oracle;
- no approximation may silently become final ranking truth.

## Main Track: Integrated Hybrid Graph

The main track owns the milestone result. Auxiliary tracks may help it, but
they do not define success alone.

### M2.1 Compact Graph Segment

Goal: replace the Python object graph prototype with a compact binary segment
that is close to a PostgreSQL index payload.

Deliverables:

- segment writer for all-in-one graph nodes and edges;
- segment reader with deterministic traversal;
- adjacency layout that stores dense, lexical, and title/field-aware edges in
  one structure;
- metadata for edge class, doc slot, source score hints, and payload offsets;
- smoke tests that prove reader/writer round-trip stability.

Success criteria:

- 5k fixture traversal matches Python prototype candidate sets;
- segment reader avoids full document materialization;
- segment bytes per doc are measured and reported;
- no regression in existing BM25v segment tests.

Kill criteria:

- segment overhead is larger than keeping separate dense/vector and lexical
  candidate sources without a measurable candidate-reduction benefit;
- traversal requires full graph scan to preserve recall.

### M2.2 Source-Aware Entry Selection

Goal: avoid scoring all documents to find graph entry points.

Entry sources:

- rare lexical terms;
- title/field-aware lexical hits;
- vector LSH/rabitq8 bucket hints;
- static navigation anchors;
- mutable-tail anchors.

Deliverables:

- entry-selector benchmark with ablations;
- per-query entry count, visited node count, and miss diagnostics;
- fallback path when lexical or vector evidence is absent.

Success criteria:

- 5k and 10k top100 overlap stays near exact while entry selection avoids full
  document scoring;
- source-aware entry selection beats random/static anchors by a clear margin;
- query classes with sparse-only, vector-only, and hybrid evidence all work.

Kill criteria:

- high recall requires too many entry points;
- entry selection becomes a hidden late-fusion candidate window.

### M2.3 Mutable-Tail Repair Overlay

Goal: support write-heavy workloads without forcing disruptive whole-generation
rebuilds.

Design target:

```text
base graph generation
+ append-only tail nodes
+ local repaired edges from tail to base
+ local repaired reverse edges from base to tail
+ eventual background compaction into a new base generation
```

Deliverables:

- tail overlay prototype;
- simulated insert/update/delete workload;
- repair quality metrics by tail ratio: 1%, 5%, 10%, 20%;
- interrupted-maintenance behavior defined at engine level.

Success criteria:

- 90/10 base/tail split keeps near-exact overlap, matching the first deep
  exploration result;
- tail query cost scales with tail size, not full base size;
- stale or failed compaction leaves the old generation readable.

Kill criteria:

- tail repair requires global graph rewiring for every batch;
- tail overlay grows into a second full candidate source.

### M2.4 5k / 10k Validation Matrix

Goal: determine whether the integrated graph still works after the initial
2k probe.

Required fixtures:

- balanced BEIR Snowflake-256;
- at least `scifact`, `fiqa`, `scidocs`, `quora`;
- 5k and 10k document caps where available;
- q0-q24 first, then wider query set if stable.

Metrics:

- top100 overlap versus exact hybrid oracle;
- qrels recall@100;
- qrels nDCG@10;
- candidates evaluated;
- visited nodes;
- segment bytes per doc;
- graph build time;
- tail repair time;
- query p50/p95 when repeats are available.

Success criteria:

- all-in-one graph keeps at least `0.995` mean top100 overlap at 5k;
- 10k stays close enough to justify product engineering, ideally `>= 0.990`;
- qrels recall/nDCG does not regress versus exact hybrid oracle;
- visited nodes remain materially below full document count.

Kill criteria:

- overlap falls below `0.990` at 5k without a clear repair path;
- qrels recall drops in a way exact rerank cannot recover;
- graph build cost becomes worse than generation rebuild in the current
  BM25v path.

## Auxiliary Research Tracks

These tracks are not independent product paths. They feed the main integrated
graph design or get closed.

### A1 Dense-Sparse Unified Graph Fallback

Purpose: keep a lower-budget graph variant for ablation and fallback.

Use it to answer:

- how much overlap do dense+body lexical edges provide without title/field
  edges?
- can it become a cheaper mode for memory-constrained deployments?

Expected role: fallback, not default.

### A2 Contextual Postings Side Source

Purpose: recover lexical-semantic misses without becoming the main engine.

Use it to answer:

- can contextual postings improve entry selection?
- can postings-shaped token expansion fix graph misses cheaply?
- can this be maintained more easily than graph rewiring?

Expected role: auxiliary entry/candidate source.

### A3 Late-Interaction Revisit Gate

Purpose: keep a narrow gate for PLAID/ColBERT-style ideas without blocking
Milestone 2.

Only revisit if:

- real token embeddings are available;
- centroid pruning is implemented;
- the prototype can avoid naive per-token all-pairs scoring.

Expected role: future high-quality rerank or premium mode, not M2 default.

### A4 Query-Adaptive Calibration

Purpose: choose internal scoring weights without exposing more user knobs.

Use it to answer:

- should high-IDF queries lean lexical?
- should low-IDF semantic queries lean vector?
- do field-aware title/body weights need query-class-specific defaults?

Expected role: scoring policy inside exact rerank.

### A5 VU5 Certification And Diagnostics

Purpose: keep the Milestone 1 compact-proof machinery as a diagnostic and
certification layer for the graph path.

Use it to answer:

- when did graph traversal miss exact-oracle candidates?
- which source would have admitted the missed candidate?
- can a compact proof bound traversal enough to stop safely?

Expected role: correctness guard and explainability, not the main candidate
source.

### A6 Product Baseline Comparator

Purpose: keep the existing product path honest.

Compare integrated graph against:

- main branch field-aware BM25;
- current hybrid vector + BM25 fusion helpers;
- Milestone 1 VU5 + VectorChord/rabitq8 candidate path.

Expected role: release gate. If integrated graph does not beat the product
baseline, it should not become the productization target.

## Phase Plan

### Phase 0: Planning And Harness Lock

Outputs:

- this planning document;
- fixed benchmark command set;
- explicit success/kill criteria;
- milestone 1 tag as fallback baseline.

Exit condition:

- no new engine direction can enter M2 without a written hypothesis and metric.

### Phase 1: Compact Segment Prototype

Status: completed.

Outputs:

- all-in-one graph segment writer/reader;
- segment round-trip tests;
- 2k reproduction of current Python graph result.

Exit condition:

- segment prototype reaches the same top100 overlap as the Python graph at 2k.

### Phase 2: Source-Aware Entry Selection

Status: completed at 2k scale.

Outputs:

- entry selection ablation;
- no-full-score entry path;
- miss diagnostics.

Exit condition:

- entry selection preserves recall without scoring all documents.

### Phase 3: Mutable Tail

Status: completed at 2k scale.

Outputs:

- append-only tail overlay;
- local repair strategy;
- tail ratio matrix.

Exit condition:

- 90/10 base/tail split remains near-exact and avoids whole-generation rebuild.

Result:

- 2k balanced BEIR matrix passed for hybrid, lexical-only, and vector-only
  query classes;
- 10% and 20% mutable-tail rows matched the 0% baseline top100 overlap;
- the prototype still rewrites a full Python segment, so Phase 4 must separate
  engine quality from append-only storage implementation work.

### Phase 4: 5k / 10k Engine Matrix

Status: partially completed.

Outputs:

- 5k and 10k performance/recall report;
- candidate and visited-node scaling curve;
- build and memory report.

Exit condition:

- integrated graph either passes the productization threshold or is demoted.

Current result:

- the main-equivalent qrels matrix is now implemented;
- 2k Snowflake qrels-aware fixtures across `scifact`, `fiqa`, `scidocs`, and
  `quora` show integrated graph tail 0/10/20% matching exact fused qrels
  metrics;
- existing 5k SciDocs+BGE-M3 fixture repeats the same pattern;
- full Snowflake embeddings are being streamed into the local PostgreSQL
  `bm25v_snowflake_full` store;
- `scripts/export_bm25v_pg_fixture.py` can now export qrels-aware capped
  fixtures from that full store, and a FIQA smoke confirmed those fixtures can
  feed the phase-4 recall matrix harness;
- `scripts/run_bm25v_pg_phase4_pipeline.py` wraps the export plus matrix run so
  completed full-store datasets can be validated with one command;
- full 5k/10k Snowflake validation is now blocked only on enough full-store
  datasets completing, not on missing harness plumbing.

### Phase 5: Commons Slice

Outputs:

- local Commons slice fixture;
- real-title/body/vector query set;
- comparison against existing deployed BM25/hybrid behavior.

Exit condition:

- integrated graph holds up on realistic documents and query shapes.

### Phase 6: Milestone 2 Decision Report

Outputs:

- final M2 report;
- recommendation: productize integrated graph, productize M1 fallback, or keep
  BM25v as research.

Exit condition:

- product engineering can start without an unresolved engine-route dispute.

## Default Decision Rules

Use these rules to avoid endless exploration:

- if all-in-one graph passes 5k and 10k recall thresholds, it becomes the
  productization path;
- if all-in-one graph fails but VU5 + VectorChord/rabitq8 remains strong, fall
  back to Milestone 1 productization;
- contextual postings and calibration may improve the main graph, but cannot
  delay M2 by themselves;
- late interaction does not block M2 unless it produces a real centroid-pruned
  prototype with better quality/cost than the graph;
- every result must include exact-oracle overlap, qrels metrics, and candidate
  or visited-node counts.

## Expected Breakthrough

The intended breakthrough is not a better fusion helper.

The intended breakthrough is:

```text
one physical hybrid graph index
that internally schedules lexical, field-aware, vector, and mutable-tail
evidence,
admits a small candidate frontier,
and still returns exact fused top-k scores.
```

If Milestone 2 proves that shape at 10k and on a Commons slice, BM25v should
enter product engineering as a genuinely integrated RAG index rather than a
late-fusion wrapper.
