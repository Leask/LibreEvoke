# Track 6: Late Interaction And Multi-Vector Retrieval

Status: first-pass complete

## Source

- ColBERT:
  https://arxiv.org/abs/2004.12832
- ColBERTv2:
  https://cs.stanford.edu/~matei/papers/2022/naacl_colbert_v2.pdf
- ColBERT code:
  https://github.com/stanford-futuredata/ColBERT
- PLAID:
  https://arxiv.org/abs/2205.09707
- WARP:
  https://arxiv.org/abs/2501.17788
- VectorChord ColBERT rerank:
  https://docs.vectorchord.ai/vectorchord/use-case/colbert-rerank.html
- VectorChord multi-vector retrieval:
  https://docs.vectorchord.ai/vectorchord/usage/indexing-with-maxsim-operators.html

## Problem Addressed

Single-vector embeddings lose fine-grained token-level information. Cross
encoders are accurate but too expensive for first-stage retrieval. Late
interaction models aim to preserve more interaction while keeping document
representations precomputable.

## Core Idea

ColBERT encodes query and document independently into token vectors and uses a
cheap late interaction step, typically MaxSim. PLAID accelerates this with
centroid interaction and pruning. WARP adds dynamic similarity imputation,
implicit decompression, and staged reduction.

VectorChord exposes MaxSim-style multi-vector retrieval in PostgreSQL and
documents ColBERT rerank over vector candidates.

## Data Structure

- token-level vector arrays;
- centroid or codebook representation;
- residual/compressed vectors;
- per-document multi-vector payload;
- optional sentence-level vector for first-pass recall.

## Query Algorithm

Common pattern:

1. use sentence-level or approximate retrieval for candidates;
2. compute token-level MaxSim for rerank;
3. use centroid/codebook pruning to reduce expensive token interactions.

VectorChord's multi-vector implementation performs separate vector searches
for each query vector and merges results. Its default may use estimated
distances, with `maxsim_refine` replacing estimated distances with actual
distances up to a configured depth.

## Update / Maintenance Model

Multi-vector data multiplies storage and update cost. It should be planned in
the physical layout even if not implemented in V1.

## Correctness Or Recall Contract

PLAID and WARP emphasize preserving retrieval quality while pruning or
compressing. VectorChord exposes explicit parameters for refinement depth,
which again reinforces that approximate acceleration needs observability.

## Performance Evidence

ColBERT reports strong ranking quality with much lower cost than pairwise BERT
reranking. PLAID reports large CPU/GPU speedups without quality loss in its
setting. WARP reports substantial speedups over XTR and PLAID-style engines.

VectorChord's ColBERT guide reports BEIR examples where reranking improves
NDCG over vector search.

## Engineering Constraints

- Multi-vector storage is large.
- Query-time MaxSim can be expensive without pruning.
- Compression/refinement choices affect quality.
- GPU and CPU performance profiles differ.

## What BM25v Should Absorb

- Design the shared document layer with future chunk/multi-vector support.
- Treat centroid/codebook pruning as a proven acceleration pattern.
- Keep exact/high-fidelity refinement in the final scorer.
- Reserve diagnostics for per-evidence contribution.

## What BM25v Should Avoid

- Do not make ColBERT-like multi-vector retrieval part of V1.
- Do not store token vectors without a clear memory/index-size budget.
- Do not hide estimated-distance final ranking unless mode is explicit.

## Open Questions

- Can BM25v's semantic codebook layer later evolve into PLAID-like centroid
  interaction?
- Should BM25v support document chunks as first-class internal docs?
- Can MaxSim contribution be fused with BM25 under a safe upper-bound model?

## Design Changes Required

BM25v V1 should remain single-vector plus BM25. The physical document layer
should still reserve the concept of chunk id / subdocument id for later
multi-vector support.

## Benchmark Changes Required

Add a future benchmark slot for multi-vector rerank over BM25v candidates, but
do not block V1 on it.

## Implementation Risks

Overloading V1 with multi-vector support would likely destroy scope discipline.

## Decision

Late interaction is a major future direction. For now, absorb the pruning and
refinement pattern, not the full model.

