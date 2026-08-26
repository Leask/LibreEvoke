# Semantic Essential-Term Product Executor

Date: 2026-08-26

## Decision

The representation signal is real, but the conservative exact executor is not
a product route. It preserves top-k membership and retrieval quality while
reducing some decoded postings, yet its two-stage prefix and residual work is
slower than the packed exact authority on the local scale ladder.

Score-bit identity is not a product gate. Predicate membership, MVCC
visibility, CRUD behavior, and conservative-bound safety remain exact. Query
admission is instead based on a declared retrieval-quality budget and measured
physical work: overlap, Recall, MRR, NDCG, score error, postings, blocks, pages,
bytes, p50, and p95.

The final local experiment therefore adds a hidden top-k boundary budget to
the same executor. It does not omit query terms globally. It permits blocks to
be rejected only when their conservative upper bound lies within an explicit
fraction of the query semantic absolute bound above the derived kth lower
bound. This targets actual residual block decoding after the essential prefix.

## Product Shape

The implementation is isolated behind test GUCs and reuses the current root,
semantic BMP records, scorer, WAL, worker, publication, retirement, and
reclamation. It adds no persistent artifact or lifecycle.

The route:

1. Accumulates lexical contributions and a forced semantic prefix into the
   existing corpus-sized `float` score array.
2. Derives a conservative signed residual cap and floor.
3. Builds a kth lower bound without a second corpus-sized score array.
4. Rejects blocks below the exact or quality-budgeted candidate threshold.
5. Scores residual terms only in retained blocks through the existing BMP
   authority.

Residual super-reference metadata is cached only when it fits the existing
64 MiB statement working-set guard. The implementation does not reproduce the
oracle's complete term-reference prepass or 7.6--7.9 GiB backend RSS.

## Validation

The current-format SAE lifecycle passed all 70 gates in the isolated PG18
cluster. The suite covers CRUD, MVCC, eventual semantic completion, restart,
VACUUM, accelerator publication, and memory observability.

Focused product-contract tests pass. The route remains hidden and cannot be
selected by the default planner.

## Exact-Safe Scale Ladder

### FIQA 1K

Across ten queries, every forced prefix retained `O@10=1.0` and `O@100=1.0`.
Maximum score error was approximately `1.14e-5`, caused by float accumulation
order. The exact packed p50 was approximately `5.16 ms`; all essential routes
were slower and saved negligible posting work because nearly every 16-document
block remained competitive.

### NFCorpus 3,633

The corrected 25-query qrels run produced:

| Route | Active | Posting fraction | p50 | p95 | O@100 | Recall@100 | MRR@20 | NDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| packed exact | - | 1.0000 | 7.13 ms | 7.96 ms | 1.0000 | 0.18125 | 0.60833 | 0.35646 |
| N=24 exact-safe | 88% | 0.9579 overall / 0.8927 active | 13.64 ms | 16.11 ms | 1.0000 | 0.18125 | 0.60833 | 0.35646 |
| N=32 exact-safe | 100% | 0.9145 | 15.31 ms | 17.05 ms | 1.0000 | 0.18125 | 0.60833 | 0.35646 |
| N=48 exact-safe | 100% | 0.9978 | 16.96 ms | 21.74 ms | 1.0000 | 0.18125 | 0.60833 | 0.35646 |

Caching residual super references reduced the N=24 p50 from approximately
`15.20 ms` to `13.64 ms`, confirming that repeated residual metadata lookup
was one measured hot loop. It did not change the decision: the best exact-safe
route remained about `1.9x` slower than packed exact.

The oracle's projected 23%--58% work reduction did not productize directly
because the oracle counted only postings. The real executor also pays for a
complete prefix pass, kth construction, block selection, residual metadata,
and scattered survivor scoring. On small roots, the residual survivor set is
too broad for those fixed costs.

## Boundary-Budget Result

The final run fixed `N=32` and varied only the per-query boundary budget. This
is not a dataset-tuned route search; it is a monotone test of whether accepting
bounded top-k movement unlocks the oracle's projected work reduction.

| Boundary budget | Candidate blocks | Posting fraction | p50 | p95 | Mean O@100 | Min O@100 | O@10 | Recall@100 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 103.44 | 0.9145 | 15.02 ms | 17.17 ms | 1.0000 | 1.00 | 1.0000 | 0.18125 |
| 0.10% | 102.00 | 0.9134 | 15.07 ms | 17.17 ms | 0.9984 | 0.98 | 1.0000 | 0.18125 |
| 0.25% | 99.84 | 0.9114 | 14.98 ms | 17.45 ms | 0.9960 | 0.96 | 1.0000 | 0.18205 |
| 0.50% | 97.08 | 0.9092 | 14.89 ms | 17.03 ms | 0.9888 | 0.88 | 1.0000 | 0.18291 |
| 1.00% | 89.80 | 0.9029 | 14.95 ms | 17.66 ms | 0.9760 | 0.78 | 1.0000 | 0.18473 |
| 2.00% | 77.12 | 0.8909 | 14.90 ms | 17.16 ms | 0.9296 | 0.60 | 1.0000 | 0.18703 |

MRR@20 and NDCG@10 were unchanged in this 25-query sample. Recall increased
slightly because the moved tail happened to contain additional qrels
positives; this is not evidence of a generally better ranker. The overlap tail
shows the cost clearly: by 0.50%, one query has already lost 12% of its exact
top100, while latency has not improved materially.

The quality-budget correction therefore does not rescue this executor. The
boundary relaxation removes residual survivor blocks, but the fixed 32-term
prefix still decodes approximately 19,113 postings per query. Total decoded
work falls only another 2.4 percentage points between the exact-safe and 2%
settings, while O@100 becomes unstable. Prefix work, kth construction, and the
second execution phase remain dominant.

Compact reproducibility artifact:

```text
docs/performance/data/raw/semantic-essential-product-executor-2026-08-26/
nfcorpus-boundary-summary.json
sha256 9729db75c5a0f8aef5b470dda6a6ef676cb5a422faef866a4be1bf5ae23782d1
```

## Promotion Boundary

Do not promote the exact-safe route or any boundary-budget setting. The local
curve meets the stop condition: quality movement arrives before a material
latency margin. A full-root run might have a larger survivor saving, but this
executor still imposes a complete prefix pass and a second scoring phase. The
local evidence does not justify consuming Shadow or PubMed qualification time.

Stop this executor family. The next structural boundary is a posting layout
that makes essential block bounds cheaper to read or publishes a stronger
threshold seed. It is not another prefix count, boundary ratio, route ratio,
or term-level pruning threshold. The implementation remains a hidden research
artifact on the isolated branch and must not be merged into the product route.
