# SAE M130 BM25+SAE Super-Recall Plan

Date: 2026-05-23

## Summary

M130 starts after the M125-M129 full-corpus frontier. M125 remains the best
balanced Recall@100 checkpoint, while M128 is the best top-rank checkpoint.
The next step is not another scalar fusion sweep. M130 treats BM25 lexical
evidence and SAE semantic evidence as one training target and one full-corpus
index contract.

The main new teacher candidate is `perplexity-ai/pplx-embed-v1-0.6B`.
It is evaluated beside the existing Snowflake route and a stronger Stella
control. The goal is to train BM25-aware SAE retrieval that beats BM25+dense
on the same full-corpus evaluation surface.

## Execution Resources

| Host | Role |
| --- | --- |
| `homeai` / `huoju@100.86.174.112` | Primary pplx TEI endpoint on RTX 3090 GPU1 |
| `spark` / `huoju@100.123.2.95` | Training host, secondary pplx TEI endpoint, Aim |
| `xiaoni-mbp.local` | Preprocessing, sharding, validation merge |
| `Flora` | Orchestration, reports, small validation |

The M129 frontier is saved with tag
`m129-bm25-sae-frontier-before-m130`.

Runtime note: TEI remains the preferred serving shape, but current pplx
materialization uses PyTorch/SentenceTransformer because TEI did not become
stable on the available `homeai`/`spark` targets. This does not change the
evaluation contract: pplx rows still use 1024-dimensional, unnormalized
embeddings and cosine similarity.

## Required Gates

M130 must complete these gates in order:

1. Full-corpus baseline parity: one evaluator must output BM25, dense,
   BM25+dense, BM25+SAE, and pplx-backed controls on the same corpus, qrels,
   metrics, and top-k.
2. Miss taxonomy: classify dense/BM25+dense hits that BM25+SAE misses into
   candidate-coverage misses, score-ordering misses, BM25 suppression, and
   high-fanout/noise cases.
3. Teacher/backbone sweep: compare Snowflake, pplx, and Stella under the same
   full-corpus gate before promoting a training route.
4. BM25-aware training: optimize semantic coverage and lexical complementarity
   together, not as independent post-hoc fusion.

## Training Design

Stage A builds semantic teachers. It materializes pplx/Snowflake/Stella dense
neighborhoods and trains SAE atoms to preserve dense near-miss coverage while
penalizing high-DF fanout.

Stage B adds BM25-aware supervision. Candidate rows must include qrel
positives, BM25 hard negatives, dense near-misses, SAE near-misses, and random
background negatives. The loss should include listwise relevance, teacher
coverage, BM25 complementarity, score calibration, and posting/fanout budget.

Stage C refreshes full-corpus hard negatives from the actual posting path. A
candidate-surface win is not sufficient unless the full-corpus index contract
also improves.

## Promotion Criteria

The promoted checkpoint must beat BM25+dense on the full-corpus evaluator for
Recall@100, NDCG@10, and MAP@100. MRR must not regress materially. It must
also produce a credible physical-cost profile: candidate docs, SAE postings,
BM25 postings, rerank terms, and latency must be reported for every promoted
row.

Exploration may use larger postings budgets, but the promoted result should be
near the M125/M128 frontier unless quality forms a clear Pareto improvement.
