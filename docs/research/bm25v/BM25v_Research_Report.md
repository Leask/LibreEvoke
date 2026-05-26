# BM25v Research Report

Status: first-pass synthesis

Detailed notes live under `research/bm25v/`.

Benchmark/oracle design: [BM25v_Benchmark_Guide.md](../../../BM25v_Benchmark_Guide.md)

## Source Map

The first pass reviewed these source groups:

- Classical sparse top-k:
  [Block-Max WAND](https://research.engineering.nyu.edu/~suel/papers/bmw.pdf),
  [Lucene Block-Max WAND issue](https://issues.apache.org/jira/browse/LUCENE-8135),
  and [Weaviate BlockMax WAND](https://weaviate.io/blog/blockmax-wand).
- Production hybrid systems:
  [Vespa hybrid tutorial](https://docs.vespa.ai/en/learn/tutorials/hybrid-search),
  [Vespa hybrid blog](https://blog.vespa.ai/redefining-hybrid-search-possibilities-with-vespa/),
  [Weaviate hybrid search](https://weaviate.io/blog/hybrid-search-explained),
  [Chroma sparse vector search](https://www.trychroma.com/project/sparse-vector-search),
  and [TopK true hybrid search](https://docs.topk.io/concepts/true-hybrid-search).
- PostgreSQL vector engines:
  [VectorChord repository](https://github.com/tensorchord/VectorChord),
  [VectorChord hybrid search](https://docs.vectorchord.ai/vectorchord/use-case/hybrid-search.html),
  [VectorChord recall measurement](https://docs.vectorchord.ai/vectorchord/usage/measure-recall.html),
  [VectorChord prewarm](https://docs.vectorchord.ai/vectorchord/usage/prewarm.html),
  [VectorChord prefilter](https://docs.vectorchord.ai/vectorchord/usage/prefilter.html),
  [VectorChord rerank-in-table](https://docs.vectorchord.ai/vectorchord/usage/rerank-in-table.html),
  and [VectorChord ColBERT rerank](https://docs.vectorchord.ai/vectorchord/use-case/colbert-rerank.html).
- Adaptive database traversal:
  [VBase OSDI paper](https://www.usenix.org/system/files/osdi23-zhang-qianxi_1.pdf).
- Learned sparse and semantic-code evidence:
  [SPLADE](https://arxiv.org/abs/2107.05720),
  [SPLADE v2](https://arxiv.org/abs/2109.10086),
  [SPLADE v3](https://arxiv.org/abs/2403.06789),
  [SPLADE code](https://github.com/naver/splade),
  [Guided traversal for learned sparse retrieval](https://arxiv.org/abs/2305.01203),
  [Faster learned sparse retrieval with block-max pruning](https://arxiv.org/abs/2405.01117),
  [Searching dense representations with inverted indexes](https://arxiv.org/abs/2312.01556),
  [HI2 paper](https://arxiv.org/abs/2210.05521),
  and [HI2 code](https://github.com/namespace-Pt/Adon/tree/HI2).
- Late interaction and multi-vector retrieval:
  [ColBERT](https://arxiv.org/abs/2004.12832),
  [ColBERTv2](https://cs.stanford.edu/~matei/papers/2022/naacl_colbert_v2.pdf),
  [ColBERT code](https://github.com/stanford-futuredata/ColBERT),
  [PLAID](https://arxiv.org/abs/2205.09707),
  [WARP](https://arxiv.org/abs/2501.17788),
  and [VectorChord multi-vector retrieval](https://docs.vectorchord.ai/vectorchord/usage/indexing-with-maxsim-operators.html).

## Executive Summary

The first research pass supports BM25v as a credible direction, but it changes
the implementation order.

The strongest version of BM25v is not "BM25 plus vector in one SQL helper" and
not "semantic codebook replaces vector search." The strongest version is:

```text
eventual freshness
+ generation-local certified ranking
+ exact BM25 and exact/high-fidelity vector final scoring
+ adaptive frontier expansion
+ safe fused upper-bound pruning
+ optional semantic/codebook accelerators
```

The most important design constraint is:

```text
Approximate structures may guide search. They must not silently define final
ranking in default mode.
```

## Main Findings

### Candidate windows are the real bottleneck

Vespa, VectorChord hybrid examples, Weaviate, Chroma, and most RAG systems are
still fundamentally candidate-window systems. They are strong and practical,
but they require a user or planner to choose `targetHits`, probes, rerank-count,
or candidate budgets.

BM25v should make this internal and adaptive.

### Safe upper bounds are non-negotiable

Block-Max WAND shows the correct mental model: skip only when a safe upper
bound proves the block cannot enter top-k.

For BM25v, every evidence type must be classified as:

- final scorer;
- safe bound;
- scheduling hint;
- approximate score.

Only safe bounds can certify pruning.

### VBase is the key database-systems reference

VBase proves the value of replacing fixed top-k interfaces with iterator-like
adaptive traversal and termination checks. BM25v should absorb that structure.

The caveat is important: VBase preserves semantics relative to the underlying
ANN top-k solution. BM25v needs a stricter mode when claiming certified fused
ranking.

### VectorChord is the dense-engine benchmark

VectorChord demonstrates the right operational priorities for PostgreSQL:

- disk-friendly vector indexing;
- RaBitQ/compressed candidate generation;
- adaptive/high-fidelity rerank;
- recall measurement;
- prewarm of hot index data;
- prefilter tradeoff;
- per-index fallback parameters;
- multi-vector path.

BM25v should not try to clone this before proving the unified executor.

### Semantic codebooks are useful, but only as accelerators first

SPLADE, HI2, SLIM, PLAID, and WARP validate the larger idea that semantic
signals can become sparse, centroid, or codebook-style evidence.

But the dense-to-inverted-index line also has negative evidence: direct dense
retrieval with inverted indexes can be technically possible but practically
weak. Therefore BM25v should keep exact/high-fidelity vector rerank as the
default final scoring truth.

### Score calibration is part of correctness

Raw BM25 and vector closeness should not be added directly. Score fusion must
be explicit, versioned, and inspectable.

RRF is useful as a baseline because it avoids raw scale comparison, but it is
not obviously compatible with certified score upper bounds.

## Proposed Revised Roadmap

### Phase 0: Benchmark And Oracle

- Build exact brute-force oracle on small/medium data. Initial pure-Python
  harness exists in `scripts/benchmark_bm25v_oracle.py`.
- Establish current BM25, VectorChord, and hybrid baselines. Initial
  PostgreSQL BM25/hybrid comparison exists in
  `scripts/benchmark_bm25v_postgres.py`.
- Capture score components.

### Phase 1: Exact Internal Fusion

- Shared docid map.
- Exact BM25 score.
- Exact/high-fidelity vector score.
- C/Rust internal fusion.
- No fixed SQL materialization.
- No full AM yet.

### Phase 2: Adaptive Frontier Expansion

- Lexical frontier.
- Dense frontier.
- Exact rerank frontier.
- Stop condition metrics.
- Compare fixed-window and adaptive behavior.

### Phase 3: Certified Fused Bounds

- BM25 block max.
- Vector bounds if available.
- Semantic-code bounds if conservative.
- Metadata/filter bounds.
- Zero false pruning.

### Phase 4: Generationed Maintenance

- Immutable base segments.
- Bounded delta.
- Background compaction.
- Generationed publish.
- Calibration/codebook per generation.

### Phase 5: PostgreSQL Physical AM

- `USING bm25v`.
- Ordered scan.
- Diagnostics.
- Maintenance functions.

Only after Phases 0-3 prove value should BM25v become a full physical AM.

## Key Design Corrections

- V1 should be an executor prototype, not a full physical AM.
- Semantic codebook should be optional acceleration, not default scoring.
- Certified and approximate modes must be separate.
- RRF should be a baseline/diagnostic mode; certified mode likely needs
  score-based fusion.
- Dense backend integration should initially prefer VectorChord-style proven
  ideas over a fresh vector engine.
- Eventual consistency should mean stale freshness, not stale ranking inside
  the selected generation.

## Decision Matrix

### Absorb

- Block-Max/WAND-style safe upper-bound thinking for lexical pruning.
- VBase-style adaptive traversal instead of fixed `k` guessing.
- VectorChord-style compressed candidate generation, exact or high-fidelity
  rerank, prewarm, recall measurement, and operational diagnostics.
- Vespa-style explicit rank expressions and score-component explanations.
- Generationed immutable base plus bounded delta plus background compaction.

### Benchmark First

- Whether exact internal fusion is enough to beat SQL candidate
  materialization.
- Whether adaptive frontier expansion reduces rerank count on arXiv, PubMed,
  and policy/legal queries.
- Whether semantic codebook postings improve scheduling without hurting
  certified ranking.
- Whether percentile, sigmoid, or confidence-gated normalization gives stable
  cross-corpus behavior.
- Whether vector backends can expose conservative bounds useful for fused
  pruning.

### Defer

- Full `USING bm25v` physical AM.
- Multi-vector or ColBERT-style late interaction.
- Custom dense-vector storage engine.
- Learned sparse model dependency.
- Approximate-latency mode as a default user-facing behavior.

### Reject For Default Mode

- Fixed candidate windows as the correctness boundary.
- Raw BM25 score plus raw vector distance without explicit normalization.
- Semantic codebook score as the only vector evidence in final ranking.
- Non-conservative learned estimates used as pruning proof.
- Hidden ranking approximation under the name of eventual consistency.

## Engineering Warnings

- A fused index can be faster only if it removes duplicated work. If it simply
  embeds two independent engines under one SQL API, it will add complexity
  without architectural gain.
- Certification depends on safe bounds. Any bound affected by score
  normalization must be proven safe after normalization, not before it.
- ANN recall and certified fused ranking are different contracts. BM25v must
  label them separately.
- PostgreSQL AM integration should come after the executor semantics are
  stable. The AM boundary is a poor place to debug ranking correctness.
- Eventual maintenance is acceptable for RAG freshness. It is not permission
  to return silently approximate final scores.

## Open Hard Problems

- Safe vector upper bounds for fused pruning.
- Upper bounds after nonlinear normalization.
- Frontier scheduling across sparse, dense, semantic, and metadata evidence.
- Handling ANN recall while preserving a clear certified/approximate contract.
- Keeping exact rerank count small under PubMed/arXiv/policy queries.
- PostgreSQL AM integration without planner lies.

## Current Recommendation

Proceed, but do not implement `USING bm25v` yet.

The next concrete step should be:

1. Add standard vector and hybrid baselines so results are externally
   comparable.
2. Run the SQL-slice loader against realistic arXiv, PubMed, and policy data.
3. Prototype exact internal fusion outside the full AM.
4. Measure whether avoiding SQL candidate materialization is enough to justify
   the next phase.
5. Only then attempt adaptive frontier and certified bounds.

The benchmark/oracle guide now makes step 1 concrete. It requires exact fused
top-k oracle output, VectorChord-style recall measurement, repeated local
branch-versus-`main` runs, and database-specific operational metrics before
BM25v implementation begins. The first executable oracle and PostgreSQL
comparison harnesses are in place, including branch-versus-`main`
orchestration, an exact pgvector control source, and an optional VectorChord
RQ source. The local machine now has `vchord 1.1.1` installed and measured on
the synthetic harness. The SQL-slice loader is now implemented and smoke-tested.
It has also been measured on a 5k real Policy CA chunk slice with 256-dimensional
embeddings. On that small slice, VectorChord RQ and exact pgvector produced the
same recall/NDCG, so the observed misses are currently candidate-window misses,
not ANN misses. Phase 3 now has a packed scalar-quantized gate plus native
scan microbenchmark, and Phase 4 has the first executable generation model:
immutable packed-code base generation plus exact delta tail. On the GIST1M 20k
slice with 128 delta records, that model preserved exact vector top-k with zero
certification failures while keeping the base compressed scan and delta rerank
costs explicit. The same harness now folds that selected generation into a new
clean immutable base generation, which gives the first concrete lifecycle model
for background compaction and publish. The first C-level storage contract is
also in place: a compacted generation can be serialized into a fixed-header
binary segment and scanned by a native file-backed reader with matching Python
candidate counts. The harness now also has a crash-atomic generation-store
model: manifest replacement is the publish boundary, and interrupted writes
recover to the old active generation. The scalar-level sweep now closes the
first storage-layout gate: 256-level scalar byte codes are the right V1
baseline because lower levels do not shrink the current byte-coded segment and
substantially widen the exact-rerank frontier. The remaining Phase 0 gap is
larger real-slice evaluation, especially arXiv and PubMed after the current
remote DDL window finishes.
