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

The deployed-code boundary was frozen independently as commit `bb6a46ea`.
It keeps retained-impact builder policy 2 with a 64-document seed cap. The
larger-cap, retained-union, centered-exception, and Seismic runs below are
research controls; none remains as an additional runtime authority.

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

## Scale closure

The follow-up separated four possible explanations: insufficient retained
impact, physical document locality, semantic geometry, and a rank-invariant
per-term component. Each was evaluated before adding product state.

### Retained impact and global threshold

A fixed 64-posting cap reduced direct scoring work to `0.069-0.222x` over ten
surfaces, but mean O@100 ranged from `0.505` to `0.897`; minimum O@100 was at
most `0.18` and commonly near zero. Candidate coverage appeared complete only
after adding the exact residual union. Global impact thresholds did not repair
the Touche or Hotpot tails. Increasing the native ArXiv cap from 64 to 1,000
raised mean O@100 only from about `0.9920` to `0.9927`, improved minimum O@100
from `0.72` to `0.75`, and slowed p50 from about `140-143` to `162.9 ms`.

The result rejects cap expansion and global-threshold sweeps. The exact residual
union, not the retained surface, was preserving quality.

### Physical blocks and semantic geometry

Source-order document blocks do not provide portable semantic locality. At a
6,400-document budget, Touche reached mean/minimum O@100 of `0.9937/0.92` at
`0.389x` work, while Hotpot reached only `0.4947/0.13` at `0.553x` work.

The Seismic geometry search itself was cheap: about `4-7 ms` on Touche and
`11 ms` on the 5.23-million-document Hotpot surface. It was not a sufficient
candidate source:

| Surface | Geometry mass | Geometry O@100 | Geometry Recall@100 | Exact Recall@100 | Residual-union candidates | End-to-end p50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Touche | 30% | 0.5373 | 0.2556 | 0.4715 | 83,204 | 116.3 ms |
| Touche | 45% | 0.7694 | 0.3755 | 0.4715 | 43,662 | 61.4 ms warm replay |
| Hotpot | 30% | 0.3023 | 0.4250 | 0.8750 | 662,400 | 1,285.1 ms |

The Touche 45% point improves coverage, but still loses substantial retrieval
quality. On Hotpot, exact residual completion is near-corpus and slower than the
about `898 ms` exact route. Geometry can reduce candidate generation work; it
cannot eliminate the linear residual evidence required by the current model.

### Centered exceptions

The rank-invariant decomposition was tested explicitly:

```text
posting_weight(t, d) = fixed_baseline(t) + signed_exception(t, d)
```

On Touche, a 2% tolerance retained `99.73%` of selected postings as exceptions;
a 5% tolerance retained `98.46%`. On FIQA the corresponding ratios were
`98.85%` and `90.76%`, with the 5% point reducing mean/minimum O@100 to
`0.9562/0.89`. The posting impacts are not concentrated around a reusable
constant. Centered signed exceptions therefore do not remove enough DF to
justify a new product format.

### Seeded BMP

The guarded seeded-BMP route remained exact only because admission rejected the
experimental stream and fell back to packed scoring. It was slower
(`303.3 ms` p50 versus `216.3 ms` exact), while a forced 20-query canary exposed
an invalid serialized format. It is not a promotion candidate.

## Why latency did not fall

The query-aware budget is applied after immutable term plans expose DF and BMP
impact bounds but before omitted posting streams are opened. The final native
ArXiv run used 150 fixed cross-domain queries:

| Budget | Decoded posting ratio | p50 ms | p95 ms | Mean O@100 | Minimum O@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact | 1.0000 | 217.9 | 279.6 | 1.0000 | 1.00 |
| 0.10% | 0.9781 | 216.5 | 273.6 | 0.9985 | 0.98 |
| 0.25% | 0.9542 | 214.5 | 276.4 | 0.9950 | 0.97 |
| 0.50% | 0.9362 | 216.2 | 276.6 | 0.9890 | 0.94 |

The conservative bound is working as designed, but the model leaves too little
safe work to remove. The 0.25% point is the best p50 result and improves only
`1.6%`; the best p95 result improves only `2.1%`. At 0.5%, removing `6.4%` of
decoded postings is mostly absorbed by term planning, block metadata, score
array, heap, and fixed query costs, while the quality tail has already crossed
the declared floor. A support floor could reduce tail movement only by
retaining more terms, so it cannot repair the missing speed margin.

## Product interpretation

Do not add a separately maintained SQL table, a second posting authority, or a
new public approximation profile. The existing packed-run metadata already
provides live DF and conservative minimum/maximum impact bounds, and the native
A/B proved that moving this decision before stream open does not create enough
speed margin.

The reusable result is the executable error contract. For query atom `t`, the
bound is based on `abs(query_weight[t]) * max_abs_impact[t]`; the sum over
omitted atoms bounds every document's score error by the triangle inequality.
Keep this machinery hidden as a qualification oracle. It may evaluate a future
DF-controlled model, but it is not worth another product lifecycle or routing
surface for the current posting distribution.

## Decision

The broad hypothesis is real: expensive query atoms contain removable scoring
work. The engine-only geometry, cap, threshold, source-order block, centered
exception, and seeded-BMP shapes do not safely identify enough of it. Do not
run more cap or threshold grids and do not add another independently maintained
sidecar.

The native ArXiv admission A/B does not materially lower p50/p95 before its
quality tail crosses the floor. The engine-only branch has reached its stop
condition. Do not expose the diagnostic error-budget GUCs as product profiles,
add a support-floor sweep, or add another accelerator artifact. Exact packed
scoring remains the product default.

The next model iteration must control corpus DF during training rather than ask
the runtime to recover a distribution the representation never learned. This
handoff is supported by [DF-FLOPS](https://arxiv.org/abs/2505.15070), which
targets observed corpus document frequency rather than treating average sparse
activation as a sufficient proxy, and by the independent
[IDF-aware FLOPS](https://arxiv.org/abs/2411.04403) result that term frequency
must enter learned-sparse efficiency control explicitly.
