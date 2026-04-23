# Track 5: Learned Sparse Retrieval And Semantic Codebooks

Status: first-pass complete

## Source

- SPLADE:
  https://arxiv.org/abs/2107.05720
- SPLADE v2:
  https://arxiv.org/abs/2109.10086
- SPLADE v3:
  https://arxiv.org/abs/2403.06789
- SPLADE code:
  https://github.com/naver/splade
- Guided traversal for learned sparse retrieval:
  https://arxiv.org/abs/2305.01203
- Faster Learned Sparse Retrieval with Block-Max Pruning:
  https://arxiv.org/abs/2405.01117
- Searching Dense Representations with Inverted Indexes:
  https://arxiv.org/abs/2312.01556
- Hybrid Inverted Index:
  https://arxiv.org/abs/2210.05521
- HI2 code:
  https://github.com/namespace-Pt/Adon/tree/HI2
- SLIM:
  https://arxiv.org/abs/2302.06587

## Problem Addressed

Dense vectors capture semantic similarity but are hard to integrate with
inverted-index top-k pruning. Learned sparse retrieval tries to keep semantic
quality while using sparse/inverted structures.

## Core Idea

SPLADE learns sparse representations that inherit the efficiency and exact
matching properties of inverted indexes while adding semantic expansion.

HI2 combines embedding clusters and salient terms to accelerate dense
retrieval. SLIM maps contextual token vectors to sparse lexical space to make
multi-vector retrieval compatible with inverted indexes.

## Data Structure

Common structures:

- sparse learned term weights;
- subword or vocabulary-aligned postings;
- learned document/query expansion;
- cluster + term inverted lists;
- two-stage retrieval plus refinement.

For BM25v, semantic codebooks are analogous but should be treated as an
accelerator rather than final scoring truth.

## Query Algorithm

Learned sparse systems often use inverted index retrieval directly. Some use
BM25-guided traversal or block-max variants. The guided traversal paper warns
that unconstrained BM25-driven skipping can visibly degrade relevance when the
guiding model is not aligned with the learned sparse model or when retrieval
depth is small.

## Update / Maintenance Model

Learned sparse representations are usually generated offline or at ingestion.
They are not free under mutable workloads:

- model changes require re-encoding;
- token distributions can shift;
- index size can grow from expansion terms;
- subword statistics differ from classic BM25 terms.

## Correctness Or Recall Contract

Learned sparse retrieval optimizes retrieval quality, not exact equivalence to
dense vector scoring. HI2 claims lossless retrieval quality in its experimental
setting, but that is tied to its selector design and benchmarks, not a general
database correctness guarantee.

Searching dense representations directly with inverted indexes is possible but
has been reported as a poor practical tradeoff in at least one study.

## Performance Evidence

SPLADE v2/v3 report strong effectiveness against dense and sparse baselines.
SPLADE v3 reports statistically significant improvements over BM25 and
SPLADE++ and competitive results with rerankers.

BMP for learned sparse retrieval exists because learned sparse indexes differ
structurally from traditional BM25 indexes: longer queries, smaller
vocabularies, subword tokenization, and different score distributions.

## Engineering Constraints

- Learned sparse models add ML dependency and model lifecycle complexity.
- Score distributions differ from BM25.
- Block pruning must be tailored to learned sparse statistics.
- If BM25 drives traversal for another model, misalignment can hurt quality.

## What BM25v Should Absorb

- Semantic evidence can be represented as sparse postings.
- Codebook/semantic postings can help scheduling and acceleration.
- Model alignment matters for pruning.
- Learned sparse and semantic-code postings need their own statistics and
  calibration.

## What BM25v Should Avoid

- Do not replace exact vector scoring with learned sparse or codebook scoring
  in default mode.
- Do not assume BM25 bounds are safe for learned sparse evidence.
- Do not add a learned model dependency before V1's exact scoring path is
  proven.

## Open Questions

- Is a simple unsupervised codebook enough to improve BM25v frontier
  scheduling?
- Can semantic-code postings expose conservative upper bounds?
- Is learned sparse useful as optional evidence, or should BM25v stay model
  agnostic?

## Design Changes Required

BM25v should split semantic sparse evidence into three roles:

- routing signal;
- scheduling signal;
- optional scoring signal in explicit approximate/learned mode.

Only exact BM25 and exact/high-fidelity vector distance should be default final
scoring signals.

## Benchmark Changes Required

Add ablations:

- no semantic codebook;
- unsupervised codebook scheduling;
- learned sparse optional evidence;
- exact rerank with and without codebook.

## Implementation Risks

The biggest risk is codebook optimism: it may look fast and relevant on one
dataset while silently losing exact vector-relevant candidates.

## Decision

Semantic codebook remains in the design, but only as an accelerator until it
earns a scoring role through benchmark evidence.

