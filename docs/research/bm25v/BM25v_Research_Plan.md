# BM25v Research Plan

Status: working research plan

Branch: `bm25v`

First-pass report: [BM25v_Research_Report.md](BM25v_Research_Report.md)

Benchmark/oracle guide: [BM25v_Benchmark_Guide.md](../../../BM25v_Benchmark_Guide.md)

## Purpose

BM25v should not start from intuition alone. The design space touches mature IR
top-k algorithms, dense vector databases, learned sparse retrieval, late
interaction models, PostgreSQL index access methods, hybrid ranking products,
and mutable-index maintenance.

This plan defines the pre-implementation research gate. The goal is to study
the relevant papers, systems, codebases, benchmarks, and failure modes before
locking the BM25v architecture.

The expected output is not a literature survey for its own sake. The expected
output is a corrected BM25v design that can justify:

- what is novel;
- what is borrowed;
- what is intentionally rejected;
- what must be benchmarked before implementation;
- what risks can break correctness, latency, memory, or maintainability.

## First-Pass Execution Status

The first research pass has been completed for all planned tracks. Detailed
notes are stored under `research/bm25v/`, and the synthesis is summarized in
[BM25v_Research_Report.md](BM25v_Research_Report.md).

The first pass changed the implementation order:

1. Build benchmark and exact oracle first.
2. Prototype exact internal fusion before building a new PostgreSQL AM.
3. Add adaptive frontier expansion before promising a new physical index.
4. Add certified fused bounds before using lossy accelerators for pruning.
5. Treat semantic codebooks as optional acceleration, not default final
   scoring.
6. Keep eventual freshness separate from generation-local ranking
   correctness.

The remaining research gate is no longer "read more sources" by default. The
next gate is empirical:

- extend the implemented benchmark/oracle harness with PostgreSQL-backed
  baselines;
- reproduce current BM25, vector, and hybrid baselines;
- measure whether exact internal fusion materially reduces SQL materialization
  and candidate-window cost;
- only then continue to adaptive frontier execution.

The benchmark/oracle design has been drafted in
[BM25v_Benchmark_Guide.md](../../../BM25v_Benchmark_Guide.md). It adopts the
VectorChord/ANN pattern of recall-versus-throughput evaluation, but extends it
with exact fused-ranking oracle checks, database filters, maintenance state,
and branch-versus-`main` regression comparison.

The initial executable harness is now available as
`scripts/benchmark_bm25v_oracle.py`, with a focused smoke report at
[docs/performance/reports/bm25v-oracle-harness.md](../../performance/reports/bm25v-oracle-harness.md).
It proves the exact fused-oracle contract on deterministic synthetic data and a
BEIR-backed local slice.

The first PostgreSQL-backed comparison runner is also available as
`scripts/benchmark_bm25v_postgres.py`, with a focused smoke report at
[docs/performance/reports/bm25v-postgres-comparison.md](../../performance/reports/bm25v-postgres-comparison.md).
It measures the current PostgreSQL BM25 fusion and hybrid candidate-fusion
paths against the exact oracle.

Branch-versus-`main` regression automation is available as
`scripts/benchmark_bm25v_compare_main.py`, with a focused smoke report at
[docs/performance/reports/bm25v-main-comparison.md](../../performance/reports/bm25v-main-comparison.md).
The PostgreSQL runner now also supports `--vector-source pgvector-exact` as an
exact dense-vector control and `--vector-source vectorchord-rq` for hosts with
the `vchord` extension installed. The local development machine now has
`vchord 1.1.1` installed and measured. The runners now also support
`--dataset-mode sql-slice` and `--dataset-mode fixture-jsonl`. A 5k real
Policy CA chunk slice has been measured. Standard fixture preparation is now
available as `scripts/prepare_bm25v_standard_datasets.py`, and the first local
standard hybrid baseline, `beir-scifact-bge-m3` with a 500-document / 25-query
slice, has been measured against both `pgvector-exact` and
`vectorchord-rq`. A second baseline, `beir-fiqa-bge-m3`, has now been measured
at the same slice size and shows the same dense-engine parity but materially
harsher fixed candidate-window quality. A third baseline,
`beir-quora-bge-m3`, now shows the same pattern. The fourth baseline,
`beir-scidocs-bge-m3`, behaves closer to `SciFact`, confirming that the
fixed-window quality loss is strongly corpus-dependent.

This changes the remaining Phase 0 order:

- expand BEIR+BGE-M3 baselines first;
- use the now-implemented fixture-prep path for BigANN-style sources to add
  public vector-only corpora honestly;
- only after that return to larger realistic slices such as arXiv and PubMed
  once the remote DDL window finishes.

The standard benchmark split should follow VectorChord's pattern:

- vector-only scale baselines: GIST1M, LAION 5M/100M/400M, and eventually
  DEEP-1B;
- hybrid RAG baselines: BEIR datasets such as FiQA, Quora, SCIDOCS, and
  SciFact with BGE-M3 dense embeddings and NDCG@10 evaluation;
- product realism: arXiv, PubMed, and Policy CA slices exported from `elm`
  and benchmarked locally.

Current practical status:

- BEIR+BGE-M3 is the active standard-development baseline;
- `SciFact`, `FiQA`, `Quora`, and `SCIDOCS` are now measured locally at
  500 docs / 25 queries;
- our own corpora remain later-stage validation only;
- vector-only public datasets are now in the benchmark registry, and the
  harness can represent native `cosine`, `l2`, and `ip` metrics;
- BigANN-style binary fixture prep is now implemented for public vector-only
  corpora, with optional HDF5 support when `h5py` is available;
- real-source vector-only GIST1M slices at 5k, 20k, 50k, and 100k docs are now
  measured locally with `pgvector-exact` and `vectorchord-rq`;
- the PostgreSQL runner now defaults to COPY-based fixture loading, but larger
  GIST1M runs should still reduce fixture-load overhead further so measurement
  time reflects search behavior rather than import cost;
- direct HDF5/BigANN vector-source runner mode is now implemented for
  vector-only baselines, so larger GIST/LAION/DEEP slices can avoid mandatory
  JSONL materialization;
- the first GIST1M 50k direct-source check loads in about 75 seconds with exact
  quality, confirming that the new path reduces harness ingestion overhead
  without changing query semantics;
- the matching GIST1M 100k direct-source check loads in about 150 seconds,
  down from about 242-248 seconds in the earlier JSONL fixture baseline;
- the Phase 1 exact internal-fusion prototype is now implemented in the oracle
  harness; the first FiQA run is exact but slower than the materializing oracle
  because current minmax fusion requires two passes;
- the buffered exact internal-fusion variant keeps minmax exact quality while
  returning to roughly materializing-oracle latency by storing raw scores before
  heap selection; this is the preferred V1 C-shape candidate;
- the first one-pass fixed-normalization variant recovers one-pass latency but
  drops FiQA recall to `0.824` against the minmax exact oracle, so it should
  stay in the approximate/candidate bucket for now;
- the remaining blocker for LAION and DEEP is acquiring their public source
  files and budgeting larger local runs, not score semantics.

The engine-only exploration closeout is now recorded in
[BM25v_Engine_Exploration_Closeout.md](BM25v_Engine_Exploration_Closeout.md).
It classifies the explored directions as accepted, rejected, or parked before
any mainstream SQL/API work. The conclusion is that broad exploration is done:
`BM25VU5` is the accepted compact-proof section, and the next phase should
focus on PostgreSQL-owned storage plus a small SQL/API boundary.

## Research Questions

1. Can BM25v avoid fixed hybrid candidate windows while preserving final top-k
   correctness for the searched generation?
2. Which existing sparse top-k pruning algorithms can be reused for lexical and
   semantic evidence?
3. Which vector-index traversal models can expose useful upper bounds or
   monotonicity signals?
4. Can semantic codebooks help scheduling and pruning without becoming the
   final ranking truth?
5. Which score normalization methods are stable enough for database-level
   ranking?
6. How should eventual consistency be separated from ranking correctness?
7. What storage layout minimizes duplicate docid, visibility, cache, and delta
   maintenance across sparse and dense evidence?
8. What would make BM25v meaningfully better than:
   - `psql_bm25s + VectorChord + SQL/C fusion`;
   - Vespa hybrid search;
   - Weaviate hybrid search;
   - learned sparse retrieval;
   - late-interaction retrieval engines.

## Research Method

Every paper, article, and codebase should produce a short research note with
the same structure:

```text
Source:
Problem addressed:
Core idea:
Data structure:
Query algorithm:
Update / maintenance model:
Correctness or recall contract:
Performance evidence:
Engineering constraints:
What BM25v should absorb:
What BM25v should avoid:
Open questions:
```

After each research track, update `BM25v_Design.md` if the design should
change. Do not wait until the end to correct wrong assumptions.

## Track 0: Baseline And Evaluation Setup

Objective: define how BM25v will be judged before studying solutions.

Tasks:

- Define baseline query workloads:
  - pure BM25 top-k;
  - pure vector top-k;
  - current C-backed hybrid fusion;
  - current SQL-side production-style hybrid path;
  - field-aware BM25 queries;
  - filtered RAG queries with time/category constraints;
  - write-heavy knowledge-base refresh.
- Define correctness targets:
  - exact final score for searched generation;
  - top-k overlap against brute-force exact scoring;
  - recall against large-window hybrid;
  - false-prune count must be zero for certified mode.
- Define performance targets:
  - p50/p95/p99 query latency;
  - cold backend and warm backend latency;
  - memory per backend;
  - shared cache memory;
  - build time;
  - update throughput;
  - maintenance convergence time.
- Select datasets:
  - local medium dataset for fast iteration;
  - arXiv;
  - PubMed;
  - policy-like legal/regulatory corpus;
  - BEIR/MS MARCO where useful for external comparability.

Deliverables:

- `BM25v_Benchmark_Guide.md` (drafted)
- initial exact brute-force evaluator for small/medium data (implemented)
- PostgreSQL comparison runner with SQL-slice input (implemented)
- baseline result table

## Track 1: Classical Sparse Top-K Retrieval

Objective: understand the exact-pruning machinery BM25v should reuse for
lexical evidence and possibly semantic-code evidence.

Primary sources:

- WAND / MaxScore literature.
- Ding and Suel, "Faster Top-k Document Retrieval Using Block-Max Indexes":
  https://research.engineering.nyu.edu/~suel/papers/bmw.pdf
- Lucene Block-Max WAND implementation and history:
  https://issues.apache.org/jira/browse/LUCENE-8135
- Weaviate BlockMax WAND engineering writeup:
  https://weaviate.io/blog/blockmax-wand
- Lucene / Weaviate source code paths for block metadata, postings
  compression, deletion handling, and scorer integration.

Questions:

- What upper bounds are safe for BM25 and BM25F?
- How are block max scores stored without bloating the index?
- Where do common correctness bugs enter WAND/BMW implementations?
- How do deleted documents and field-length normalization interact with block
  max scores?
- Can semantic codebook postings use the same impact/block-max layout?

Expected findings:

- safe block-level upper bounds are the foundation for certified lexical
  pruning;
- unsafe learned estimates may guide scheduling but cannot certify pruning;
- index layout must be designed around block metadata from the beginning.

BM25v design impact:

- lexical layer should likely start with block-max postings;
- semantic-code layer, if used, should also expose block-level upper bounds;
- final scorer must be separated from bound estimator.

## Track 2: Production Hybrid Search Systems

Objective: study how successful systems expose hybrid retrieval, where they
still depend on candidate windows, and what operational lessons they encode.

Primary sources:

- Vespa hybrid search tutorial:
  https://docs.vespa.ai/en/learn/tutorials/hybrid-search
- Vespa nearest-neighbor guide:
  https://docs.vespa.ai/en/querying/nearest-neighbor-search-guide
- Vespa hybrid retrieval blog:
  https://blog.vespa.ai/redefining-hybrid-search-possibilities-with-vespa/
- Vespa codebase:
  https://github.com/vespa-engine/vespa
- Weaviate hybrid search explanation:
  https://weaviate.io/blog/hybrid-search-explained
- Weaviate codebase:
  https://github.com/weaviate/weaviate
- Chroma sparse vector search:
  https://www.trychroma.com/project/sparse-vector-search
- TopK true hybrid docs:
  https://docs.topk.io/concepts/true-hybrid-search

Questions:

- Which systems use independent candidate sources versus unified executors?
- How do they normalize BM25 and vector scores?
- How do they expose debug score components?
- Where do they rely on `targetHits`, rerank-count, or fixed windows?
- What is their update and consistency model?
- What operational knobs confuse users?

Expected findings:

- current production systems are strong but mostly remain candidate-window
  hybrid systems;
- Vespa is the most mature reference for ranking expression design and
  multi-phase ranking;
- production UX matters as much as algorithmic purity.

BM25v design impact:

- BM25v should expose score components as first-class diagnostics;
- user-facing knobs must be minimal;
- fixed candidate windows should not be the correctness boundary in certified
  mode.

## Track 3: VectorChord And PostgreSQL Vector Engines

Objective: understand the best available PostgreSQL vector index engineering
before designing any dense layer.

Primary sources:

- VectorChord repository:
  https://github.com/tensorchord/VectorChord
- VectorChord docs:
  https://docs.vectorchord.ai/
- VectorChord storage/cost blog:
  https://blog.vectorchord.ai/vectorchord-store-400k-vectors-for-1-in-postgresql
- VectorChord multi-vector, quantization, prewarm, prefilter, prefetch,
  rerank-in-table, and monitoring docs.
- pgvector source:
  https://github.com/pgvector/pgvector
- RaBitQ paper and references linked by VectorChord.

Questions:

- What makes VectorChord disk-friendly?
- How does RaBitQ preserve recall and bound quantization error?
- How does autonomous reranking work?
- What does prefiltering cost in practice?
- What memory is shared and what remains backend-local?
- Which parts should BM25v integrate, wrap, or avoid duplicating?

Expected findings:

- BM25v should not rebuild a complete vector database blindly;
- the dense layer should either reuse proven vector backends or copy only
  well-understood ideas;
- exact/high-fidelity vector rerank must stay in the final scoring path.

BM25v design impact:

- initial BM25v dense source may be VectorChord-backed or adapter-based;
- long-term BM25v may need its own traversal interface, not just a top-k API;
- memory and prewarm strategy must be designed before production use.

## Track 4: Adaptive Vector Traversal And Database Integration

Objective: learn how to avoid guessing K for vector and filtered queries.

Primary sources:

- VBase OSDI paper:
  https://www.usenix.org/system/files/osdi23-zhang-qianxi_1.pdf
- VBase-related presentations or code if available.
- Filtered ANN papers and current vector DB behavior studies.

Questions:

- What exactly is relaxed monotonicity?
- Can HNSW, IVF, and RaBitQ expose a `next()` traversal interface?
- What termination condition is strong enough for BM25v's fused top-k?
- Where does VBase preserve semantics and where does it still rely on ANN
  recall?
- How would PostgreSQL planner/executor integration differ from an extension
  index AM?

Expected findings:

- adaptive frontier expansion is a known and credible idea;
- vector indexes need traversal-state exposure, not only `topK(k)`;
- "same as optimal K" is not the same as exact nearest neighbors when the
  underlying ANN itself is approximate.

BM25v design impact:

- dense backends should expose iterator/frontier APIs;
- BM25v certification must distinguish exact upper bounds from ANN confidence;
- future API should avoid user-facing candidate-window tuning where possible.

## Track 5: Learned Sparse Retrieval And Semantic Codebooks

Objective: understand when semantic evidence can live in sparse postings and
why it should not replace exact vector scoring by default.

Primary sources:

- SPLADE:
  https://arxiv.org/abs/2107.05720
- SPLADE v2:
  https://arxiv.org/abs/2109.10086
- SPLADE v3:
  https://arxiv.org/abs/2403.06789
- SPLADE code:
  https://github.com/naver/splade
- DeepImpact / DeeperImpact papers.
- Guided traversal for learned sparse retrieval:
  https://arxiv.org/abs/2305.01203
- Faster Learned Sparse Retrieval with Block-Max Pruning:
  https://arxiv.org/abs/2405.01117
- Searching Dense Representations with Inverted Indexes:
  https://arxiv.org/abs/2312.01556
- Hybrid Inverted Index Is a Robust Accelerator for Dense Retrieval:
  https://arxiv.org/abs/2210.05521
- HI2 code:
  https://github.com/namespace-Pt/Adon/tree/HI2

Questions:

- When do learned sparse vectors beat BM25?
- What is the real index-size and latency cost?
- Can BM25-driven traversal damage learned sparse quality?
- Which semantic-code strategies preserve recall well enough for acceleration?
- How much codebook drift is tolerable under changing data distributions?

Expected findings:

- learned sparse retrieval validates "semantic evidence as postings";
- direct dense-to-inverted retrieval has poor tradeoffs in some studies;
- BM25v should treat codebooks as acceleration and scheduling, not final truth.

BM25v design impact:

- add semantic-code postings only after exact rerank and certification are
  defined;
- require quantization diagnostics;
- avoid learned sparse dependency in V1 unless it clearly beats simpler
  codebooks.

## Track 6: Late Interaction And Multi-Vector Retrieval

Objective: learn from systems that push beyond single-vector embeddings without
falling back to full cross-encoder cost.

Primary sources:

- ColBERT:
  https://arxiv.org/abs/2004.12832
- ColBERTv2:
  https://cs.stanford.edu/~matei/papers/2022/naacl_colbert_v2.pdf
- ColBERT code:
  https://github.com/stanford-futuredata/ColBERT
- PLAID:
  https://arxiv.org/abs/2205.09707
- PLAID reproducibility:
  https://arpi.unipi.it/retrieve/7c34a9a6-ad2b-45d9-9fa0-9339bde8a602/2404.14989v1.pdf
- WARP:
  https://arxiv.org/abs/2501.17788
- VectorChord multi-vector retrieval docs.

Questions:

- Which pruning and compression ideas work without hurting quality?
- How do centroid interaction and residual compression map to BM25v codebooks?
- Can BM25v support multi-vector/chunk-level evidence later?
- What is the cost of exposing per-token or per-chunk explanations?

Expected findings:

- centroid/codebook pruning can preserve quality when paired with exact or
  high-fidelity refinement;
- multi-vector retrieval is a future direction, not a V1 requirement;
- BM25v should avoid overfitting to single-vector RAG if the architecture can
  support multi-vector later.

BM25v design impact:

- design shared document/chunk layer with future multi-vector support;
- do not force V1 to implement ColBERT-like scoring;
- reserve explain surfaces for per-field and per-evidence contribution.

## Track 7: Score Fusion, Calibration, And Ranking Semantics

Objective: identify score models that are stable enough to be database
semantics, not just experiments.

Primary sources:

- Vespa rank-profile examples for BM25 + vector closeness.
- RRF literature and production usage.
- Hybrid search empirical reports from Vespa, Weaviate, and RAG systems.
- Recent Bayesian/log-odds BM25 hybrid discussions as secondary material.
- Internal `docs/hybrid-vector-bm25-use-case-design.md`.

Questions:

- When is RRF safer than score fusion?
- When does linear fusion fail?
- Can percentile/sigmoid calibration be stable across corpus updates?
- How should BM25v expose score components for debugging?
- Can a single default fit arXiv, PubMed, and policy/legal corpora?

Expected findings:

- raw BM25 and vector distance should never be naively added;
- final scoring needs explicit normalization contract;
- production systems need explanation surfaces for tuning and trust.

BM25v design impact:

- start with inspectable score fusion and RRF-compatible diagnostics;
- keep exact component scores available;
- use corpus-specific benchmark evidence before hardcoding defaults.

## Track 8: Mutable Index Maintenance

Objective: carry forward the strongest `psql_bm25s` lesson: large RAG systems
need stable reads, cheap writes, and background convergence.

Primary sources:

- Existing `psql_bm25s` index policy and generation/cache work.
- VectorChord build, prewarm, monitoring, and fallback docs.
- PostgreSQL index AM, WAL, VACUUM, and crash-safety constraints.
- Weaviate WAL/reindex operational notes where relevant.

Questions:

- How should BM25 statistics evolve under writes?
- Can vector graph/codebook updates be delayed safely?
- What must be crash-atomic?
- What can be stale?
- How does the index report maintenance debt?
- How should generationed publish interact with PostgreSQL transactions?

Expected findings:

- immutable segment + delta + background compaction is the right default;
- exact realtime for all evidence is too expensive for large RAG workloads;
- maintenance policy must be simple at the user level.

BM25v design impact:

- default should favor eventual freshness with certified generation-local
  ranking;
- manual/realtime modes need clear operational reasons;
- background maintenance must be interrupt-safe.

## Track 9: PostgreSQL Extension And Access Method Feasibility

Objective: decide whether BM25v belongs inside this extension, a sibling
extension, or a staged prototype outside PostgreSQL first.

Primary sources:

- PostgreSQL index access method documentation and source.
- Current `psql_bm25s` AM implementation.
- `pgvector` and VectorChord PostgreSQL integration.
- VBase PostgreSQL integration details.

Questions:

- Can PostgreSQL's index scan API express BM25v's adaptive frontier loop?
- Does BM25v need custom executor/planner support?
- Which functions should be SQL-visible?
- How should ordered scan, bitmap scan, and recheck behave?
- What catalog metadata is required for diagnostics?

Expected findings:

- a full AM is likely necessary for the final system;
- an external prototype may be faster for algorithm validation;
- SQL-visible API should stay small until the semantics are settled.

BM25v design impact:

- do not start with a full AM until benchmark and semantics are proven;
- prototype the executor in C or Rust with PostgreSQL data dumps first if that
  reduces risk;
- keep compatibility with current `psql_bm25s` data models where useful.

## Track 10: Synthesis And Redesign

Objective: turn the research into an updated BM25v architecture.

Tasks:

- Write the first-pass synthesis in `BM25v_Research_Report.md`.
- Update `BM25v_Design.md` with the corrected roadmap and design contract.
- Produce a decision matrix:
  - absorb;
  - reject;
  - defer;
  - benchmark first.
- Identify V1 MVP:
  - exact scorer;
  - internal fusion;
  - benchmark harness;
  - no silent approximate final ranking.
- Identify V2:
  - adaptive frontier expansion;
  - safe fused upper bounds;
  - semantic-code scheduling.
- Identify V3:
  - vector traversal interface;
  - generationed maintenance;
  - optional multi-vector support.

Deliverables:

- final revised design document;
- research notes for each track;
- benchmark harness;
- go/no-go recommendation for implementation.

## Study Order

Recommended order:

1. Track 0: Baseline and evaluation setup.
2. Track 1: Classical sparse top-k retrieval.
3. Track 4: VBase and adaptive vector traversal.
4. Track 3: VectorChord and PostgreSQL vector engines.
5. Track 2: Production hybrid systems.
6. Track 5: Learned sparse and semantic codebooks.
7. Track 6: Late interaction and multi-vector retrieval.
8. Track 7: Score fusion and calibration.
9. Track 8: Mutable index maintenance.
10. Track 9: PostgreSQL AM feasibility.
11. Track 10: Synthesis and redesign.

This order is intentional. BM25v's correctness and benchmark contract should
come before studying advanced representation tricks.

## Research Artifacts

Use this file naming convention:

```text
research/bm25v/00-baseline.md
research/bm25v/01-sparse-topk.md
research/bm25v/02-production-hybrid.md
research/bm25v/03-vectorchord.md
research/bm25v/04-vbase.md
research/bm25v/05-learned-sparse.md
research/bm25v/06-late-interaction.md
research/bm25v/07-calibration.md
research/bm25v/08-maintenance.md
research/bm25v/09-postgres-am.md
research/bm25v/10-synthesis.md
```

Each artifact should end with:

```text
Design changes required:
Benchmark changes required:
Implementation risks:
Decision:
```

## Success Criteria

The research phase is complete only when these conditions are met:

- every primary source has a research note;
- every claimed BM25v novelty is compared against prior art;
- every proposed upper-bound pruning rule has a correctness argument;
- every approximate accelerator is marked as routing, scheduling, or final
  scoring;
- final scoring never depends on lossy codebook evidence unless the mode is
  explicitly approximate;
- benchmark harness can compare BM25v candidates against exact brute force on
  small/medium corpora;
- updated BM25v design has a clear V1 implementation scope.

## Initial Hypotheses To Test

These are hypotheses, not conclusions:

1. The strongest BM25v V1 is not a new vector index. It is a unified exact
   scorer and internal fusion executor that removes SQL-level candidate
   materialization.
2. The strongest BM25v V2 is adaptive frontier expansion inspired by VBase plus
   sparse Block-Max WAND certification.
3. Semantic codebooks are useful as scheduling and bound signals, but dangerous
   as final ranking truth.
4. VectorChord-style compressed vector storage and rerank ideas are more useful
   to absorb than a full custom dense index in V1.
5. Eventual freshness is acceptable for RAG. Silent ranking approximation is
   not acceptable as the default.
6. The hardest unsolved part is not score fusion. It is a safe fused upper bound
   that combines BM25, vector, semantic-code, and metadata evidence without
   false pruning.
