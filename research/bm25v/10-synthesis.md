# Track 10: Synthesis And Redesign

Status: first-pass complete

## Source

Synthesis across Tracks 0-9.

## Core Findings

### 1. BM25v's core novelty should be certified adaptive execution

The field already has hybrid search, learned sparse retrieval, vector search,
and multi-vector rerank. BM25v should not compete by merely being another
hybrid helper.

The novel target is:

```text
one generation-aware sparse+dense executor
+ adaptive frontier expansion
+ safe fused upper-bound pruning
+ exact final rerank
```

### 2. Candidate windows are the main thing to eliminate

Most production hybrid systems still depend on target hits, rerank counts,
probes, or top-k windows. This is operationally useful but creates the exact
problem BM25v wants to solve: users must trade recall against latency manually.

BM25v should instead make frontier expansion internal and stop by proof or by
explicit approximate policy.

### 3. Semantic codebooks are useful but dangerous

Learned sparse retrieval, HI2, SLIM, PLAID, and VectorChord all validate that
quantized/sparse/centroid signals can speed retrieval.

But codebooks are lossy. They should be routing/scheduling/bound signals before
they become scoring signals.

Default final score should remain:

```text
exact BM25 + exact/high-fidelity vector distance + explicit normalization
```

### 4. Block-Max/WAND is the sparse-side foundation

Safe upper bounds are the difference between fast exact retrieval and fast
wrong retrieval. BM25v's lexical and semantic sparse layers should be built
around block-level bound metadata.

### 5. VBase gives the right database execution intuition

VBase's relaxed monotonicity and `Next`-style traversal strongly support the
BM25v instinct to avoid guessing K.

However, VBase preserves semantics relative to an ANN top-k interface; BM25v
must be stricter when it claims exact/certified fused ranking.

### 6. VectorChord should be treated as a dense-engine teacher, not something
to clone immediately

VectorChord's important lessons:

- compressed candidate generation;
- exact/high-fidelity rerank;
- recall measurement;
- hot/cold prewarm;
- prefilter tradeoffs;
- per-index fallback parameters;
- multi-vector future path.

BM25v V1 should probably integrate or emulate these patterns, not rewrite a
full vector engine first.

### 7. Score calibration is a product feature, not a math detail

Raw BM25 and vector scores should never be added directly. Vespa and
VectorChord examples both show that hybrid quality is dataset-dependent.

BM25v needs score-component diagnostics and versioned calibration.

### 8. Eventual consistency is acceptable; hidden approximate ranking is not

The right contract is:

```text
eventual freshness
certified ranking for selected generation
```

This should become the central sentence of the design.

## Revised Architecture Direction

### V1: Exact Internal Fusion Prototype

Goal:

- prove BM25v can beat SQL/C helper hybrid overhead without changing ranking.

Features:

- shared docid map;
- exact BM25 score;
- exact/high-fidelity vector score;
- internal C/Rust top-k fusion;
- score-component diagnostics;
- brute-force oracle benchmark;
- no semantic codebook yet unless as an optional ablation.

Not required:

- full PostgreSQL AM;
- certified pruning;
- custom vector storage;
- multi-vector support.

### V2: Adaptive Frontier Executor

Goal:

- remove fixed candidate windows.

Features:

- lexical frontier;
- dense frontier;
- exact rerank frontier;
- frontier expansion metrics;
- stop condition relative to available bounds;
- VBase-inspired iterator shape.

### V3: Certified Fused Upper Bounds

Goal:

- skip whole segments/blocks safely.

Features:

- BM25 block max;
- vector/backend bounds where possible;
- semantic-code block bounds;
- metadata/filter bounds;
- proof that false-prune count is zero in certified mode.

### V4: Generationed Mutable Index

Goal:

- production RAG operations.

Features:

- immutable segments;
- bounded delta;
- background compaction;
- generationed publish;
- maintenance debt;
- calibration/codebook per generation.

### V5: Physical PostgreSQL AM

Goal:

- expose BM25v as `USING bm25v`.

Prerequisite:

- V1-V3 algorithms must already have benchmark evidence.

## Absorb

- Block-Max WAND's safe block-level pruning.
- Vespa's ranking expression and diagnostics culture.
- VectorChord's compressed candidate generation, exact rerank, prewarm,
  recall-measurement, and per-index fallback patterns.
- VBase's adaptive traversal / no fixed K idea.
- SPLADE/HI2/SLIM proof that semantic sparse evidence is useful.
- PLAID/WARP proof that centroid/codebook pruning can preserve quality when
  paired with refinement.

## Reject For Default Mode

- Fixed candidate windows as correctness boundary.
- Raw weighted BM25 + vector score addition.
- Codebook-only vector ranking.
- Learned sparse final ranking dependency in V1.
- Full PostgreSQL AM before algorithmic proof.

## Defer

- ColBERT-style multi-vector physical index.
- Learned semantic tokenizer.
- Fully custom dense vector engine.
- GPU execution.
- Distributed/sharded BM25v.

## Benchmark First

- Whether semantic codebooks improve frontier scheduling.
- Whether VectorChord can expose enough traversal/bound state.
- Whether percentile normalization can support safe upper bounds.
- Whether exact rerank count remains small under PubMed/arXiv/policy queries.
- Whether eventual delta overlay can stay bounded under write-heavy workloads.

## Design Changes Required

Update `BM25v_Design.md` to:

- make V1 a prototype, not a full AM;
- introduce implementation phases from standalone executor to AM;
- define certified vs approximate modes;
- make semantic codebook optional acceleration;
- add prior-art differentiation.

## Benchmark Changes Required

Create `BM25v_Benchmark_Guide.md` and a small exact oracle before any code
prototype.

## Implementation Risks

- Dense backend may not provide safe bounds.
- Certified mode may fall back to too much exact rerank.
- Score normalization may make upper bounds difficult.
- PostgreSQL AM integration may be harder than the core algorithm.

## Decision

BM25v remains worth pursuing, but the first implementation should be a
research-grade executor prototype with exact scoring and benchmark proof. A
full physical AM should be the later productization step, not the first step.

