# High-DF low-discrimination semantic atom sidecar

Date: 2026-08-13

Status: local read-only experiment; not a product default

## Question

Can an II42 query omit semantic atoms whose posting lists cover most of the
corpus because those atoms contribute little ranking discrimination?

The useful version of the hypothesis is not a global high-DF blacklist. It is
a query-aware admission rule for semantic atoms that combine:

- high physical traversal cost;
- high document frequency;
- low bounded score contribution for the current query; and
- a declared approximation budget or exact fallback.

## Safety boundary

The experiment used the installed local PostgreSQL 18 instance and existing
v3 II42 indexes. It did not rebuild or mutate an index, change a catalog, alter
the Shadow rebuild, or modify the public query contract. All A/B controls were
session-local hidden test GUCs.

Raw output is under
`docs/performance/data/raw/high-df-low-discrimination-2026-08-13/`.

## Surfaces

| Surface | Documents | Queries | Index |
| --- | ---: | ---: | --- |
| FIQA official | 57,638 | 648 | `ii42_beir15.docs_fiqa_bm25_idx` |
| NFCorpus official | 3,633 | 323 | `ii42_beir15.docs_nfcorpus_bm25_idx` |

SciFact was intentionally not rebuilt for this side experiment. Its local
index still used obsolete metapage v2 and the current runtime correctly
rejected it with a v3 REINDEX requirement.

## FIQA canary work telemetry

The 50-query canary ran both public native search and the page-native work
probe. DF limit means that semantic-only terms above the threshold were
omitted. Term budget admits omitted terms in ascending absolute contribution
bound until the query-level budget is consumed.

| Policy | Setting | Mean pruned postings | O@100 | Recall@100 delta | NDCG@10 delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| DF limit | 75% | 39,863 | 0.9760 | 0.0000 | +0.00111 |
| DF limit | 50% | 85,676 | 0.9450 | 0.0000 | +0.00702 |
| DF limit | 35% | 140,428 | 0.8730 | -0.00250 | +0.00556 |
| Term budget | 0.5% | 40,523 | 0.9920 | 0.0000 | -0.00022 |
| Term budget | 1.0% | 61,653 | 0.9858 | 0.0000 | -0.00040 |
| Term budget | 2.0% | 86,525 | 0.9716 | 0.0000 | +0.00598 |

At approximately 40,000 omitted postings, the query-aware bound preserved
substantially more exact top-100 membership than DF alone (`0.992` versus
`0.976`). High DF therefore identifies expensive terms, but it does not by
itself predict the quality cost of omitting them.

## Full official results

### FIQA

| Policy | Setting | O@100 | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | p50 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact | - | 1.0000 | 0.33418 | 0.27918 | 0.61878 | 0.41774 | 83-87 |
| DF limit | 75% | 0.9657 | 0.33557 | 0.28043 | 0.61933 | 0.42027 | 86.3 |
| DF limit | 50% | 0.9315 | 0.33926 | 0.28272 | 0.62464 | 0.42446 | 85.8 |
| Term budget | 0.5% | 0.9907 | 0.33470 | 0.27962 | 0.61789 | 0.41821 | 90.8 |
| Term budget | 2.0% | 0.9725 | 0.33614 | 0.28011 | 0.62509 | 0.42173 | 104.6 |

The macro metrics can improve even when individual queries are badly harmed.
At DF 75%, five queries lost Recall@100 and the worst query lost all of its
relevant top-100 results. At a 0.5% term budget, three queries lost recall.
This does not reject an approximate product mode. It means the product must
publish the observed tail-risk distribution instead of claiming an exact or
row-safe contract.

### NFCorpus

| Policy | Setting | O@100 | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | p50 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact | - | 1.0000 | 0.34649 | 0.16663 | 0.29263 | 0.55910 | 58-61 |
| DF limit | 75% | 0.9852 | 0.34656 | 0.16683 | 0.29445 | 0.55933 | 59.2 |
| DF limit | 50% | 0.9251 | 0.34506 | 0.16649 | 0.29408 | 0.55439 | 63.1 |
| Term budget | 0.5% | 0.9942 | 0.34678 | 0.16668 | 0.29287 | 0.55944 | 55.5 |
| Term budget | 2.0% | 0.9794 | 0.34592 | 0.16674 | 0.29430 | 0.55772 | 59.2 |

The cross-corpus result has the same shape. A small query-aware budget is more
conservative than a comparable global DF rule, while aggressive omission
trades macro recall against MRR/NDCG and harms individual queries.

## Why latency did not fall

The current hidden controls are diagnostic, not pre-open admission. The query
path loads every query term plan before applying the DF and absolute-bound
filters. This retains term-directory and planning work even when later scoring
omits many postings. On FIQA and NFCorpus, text encoding and fixed query costs
also constitute a large fraction of end-to-end latency.

The experiment therefore validates available redundant scoring work, but does
not validate a production latency improvement. A useful implementation must
decide admission from root metadata before opening the posting stream.

## Product interpretation

Do not add a separately maintained SQL table. Extend the existing disposable,
root-scoped semantic accelerator directory with atom admission metadata and
publish it atomically with its source-root fingerprint. Candidate fields are:

- live document frequency and posting/block cost;
- maximum absolute impact for a safe bound;
- impact range or quantiles for a lossy low-discrimination estimate; and
- metadata version and source-authority checksum.

For query atom `t`, a conservative admission cost is based on
`abs(query_weight[t]) * max_abs_impact[t]`. A tighter lossy discriminator can
use the impact range, but it must report an accumulated query error bound and
optionally fall back to exact evaluation when the selected quality profile
requires it.

The public contract should eventually expose three index-level profiles rather
than per-query tuning:

| Profile | Objective | Expected behavior |
| --- | --- | --- |
| `exact` | Qualification oracle | No approximate atom omission. |
| `quality` | Small bounded loss | Conservative query-aware omission with exact fallback for unresolved boundaries. |
| `speed` | Maximum bounded work reduction | Larger declared error budget; no requirement for exact top-100 identity. |

Promotion should be based on a corpus-level Pareto curve: decoded postings and
blocks, p50/p95/p99 latency, throughput under concurrency, macro retrieval
metrics, and tail-loss quantiles. A large speed gain may justify a measurable
quality loss; the unacceptable outcome is an unmeasured or unstable loss, not
any loss at all.

Centering remains an oracle worth testing after pre-open admission:

```text
posting_weight(t, d) = corpus_mean(t) + residual(t, d)
```

The mean contribution is rank-invariant. Only residual exceptions need to be
searched if they remain sparse, including the missing-document correction.
This is not yet demonstrated by the current index statistics.

## Decision

The hypothesis has a real signal and warrants one bounded product experiment:
pre-open, root-scoped, query-aware atom admission. Raw DF-only filtering is a
negative control, not the implementation. Do not run more threshold grids or
change training before the pre-open oracle proves materially lower decoded
blocks and latency on a large v3 index and produces a complete, configurable
quality-cost curve. Exact top-100 identity remains the oracle, not the only
acceptable product operating point.
