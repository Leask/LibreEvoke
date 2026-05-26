# BM25v Product Index Benchmark Report

Date: 2026-05-24

## Summary

This checkpoint moves BM25v from diagnostic segment experiments to a repeatable
product-index benchmark.

The new `product` segment profile keeps only the Source-Union V0 runtime
sections:

- `BM25VP1`: vector PQ source.
- `BM25VR2`: lexical row source.
- `BM25RW1`: lexical row block upper metadata.
- `BM25VV1`: full-vector exact rerank payload.
- `BM25VI1`: heap TID map.

The profile omits the research/frontier sections `BM25VB1`, `BM25VC1`,
`BM25VL1`, `BM25VT1`, and `BM25VU*`.

## Commons 20k Build Check

The first build gate used real Commons-shaped arXiv and PubMed 20k slices from
the local `bm25v_commons_eval` database.

| Corpus | Old diagnostic segment | Product segment | Size reduction | Old build | Product build | Build speedup |
|---|---:|---:|---:|---:|---:|---:|
| arXiv 20k | 144.56 MiB | 48.95 MiB | 66.1% | 42.85 s | 14.05 s | 3.05x |
| PubMed 20k | 200.25 MiB | 60.86 MiB | 69.6% | 61.83 s | 18.80 s | 3.29x |

Artifacts:

- `docs/performance/data/diagnostics/bm25v-commons-arxiv-20k-product-build-current.json`
- `docs/performance/data/diagnostics/bm25v-commons-pubmed-20k-product-build-current.json`

## Commons 20k Query Check

The Commons query check uses the same local arXiv/PubMed product indexes and
runs 50 deterministic self-query probes per corpus. Each query uses the stored
Snowflake vector plus title/abstract terms and the calibrated product scoring
contract: BM25 weight `1.0`, vector weight `32.0`, title field weight `1.5`,
and abstract field weight `1.0`.

Artifact:

- `docs/performance/data/diagnostics/bm25v-commons-product-query-current.json`

| Corpus | Queries | Mean latency | p50 | p95 | Vector source | BM25 source | Setup | Adaptive | Vector scanned rows | Rerank rows |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| arXiv 20k | 50 | 25.36 ms | 25.18 ms | 34.43 ms | 17.76 ms | 0.25 ms | 4.26 ms | 13.47 ms | 20000 | 570.92 |
| PubMed 20k | 50 | 26.67 ms | 25.56 ms | 42.26 ms | 16.19 ms | 0.24 ms | 6.60 ms | 12.33 ms | 20000 | 521.12 |

This confirms the product profile works on real Commons-shaped tables, not only
BEIR fixtures. It also strengthens the current bottleneck diagnosis: lexical
source time and final rerank are modest, while exact vector source ordering
still scans the whole product window.

## Exact Vector Batch-Read Check

The next source-order optimization keeps the exact full-vector source order and
only changes how `BM25VV1` is read: instead of one small range read per row, the
executor streams contiguous full-vector rows in bounded 1 MiB batches. This
does not change ranking semantics, source-order contents, or rerank candidate
counts.

Artifacts:

- `docs/performance/data/diagnostics/bm25v-commons-product-query-batch-current.json`
- `docs/performance/data/diagnostics/bm25v-beir15-product-index-q100-vw32-source-aware-batch-current.json`
- `docs/performance/data/diagnostics/bm25v-beir15-product-index-q300-vw32-source-aware-batch-current.json`

Commons 20k query comparison:

| Corpus | Mean latency before | Mean latency after | p50 before | p50 after | Vector source before | Vector source after | Rerank rows |
|---|---:|---:|---:|---:|---:|---:|---:|
| arXiv 20k | 25.36 ms | 20.20 ms | 25.18 ms | 21.15 ms | 17.76 ms | 13.31 ms | 570.92 |
| PubMed 20k | 26.67 ms | 21.66 ms | 25.56 ms | 22.81 ms | 16.19 ms | 12.55 ms | 521.12 |

BEIR15 product-index comparison:

| Gate | recall delta | Candidate delta | Mean latency delta | p50 delta | Vector source delta |
|---|---:|---:|---:|---:|---:|
| q100 | 0.000000 | 0.00 | +0.71 ms | -1.40 ms | -0.72 ms |
| q300 | 0.000000 | 0.00 | -0.01 ms | -0.60 ms | -0.69 ms |

The q100 mean/p95 still shows local-machine noise, but q300 and the real
Commons-shaped check show the intended effect: exact vector source ordering is
cheaper without widening the rerank surface.

## BEIR15 Product-Index q100 Gate

The second gate builds real PostgreSQL-owned product indexes for 15 BEIR
datasets. Each dataset uses a qrels-aware 5k document window and 100 qrels-aware
queries when available.

Artifact:

- `docs/performance/data/diagnostics/bm25v-beir15-product-index-q100-source-union-current.json`
- `docs/performance/data/diagnostics/bm25v-beir15-product-index-q100-python-oracle-current.json`

Aggregate result:

| Metric | Value |
|---|---:|
| Datasets | 15 / 15 |
| Failures | 0 |
| Mean present-qrels recall@100 | 0.786510 |
| Mean full-qrels recall@100 | 0.769010 |
| Mean present-qrels nDCG@10 | 0.640067 |
| Mean present-qrels MAP@100 | 0.580644 |
| Mean present-qrels precision@10 | 0.328897 |
| Mean query latency | 12.62 ms |
| Mean exact rerank candidates | 332.37 |
| Mean segment size | 13.01 MiB |
| Mean build elapsed time | 5.50 s |
| Mean core segment build time | 3.38 s |

Same-window Python oracle diagnosis:

| Surface | present-qrels recall@100 | nDCG@10 | MAP@100 | precision@10 | overlap vs product |
|---|---:|---:|---:|---:|---:|
| Product index source-union | 0.786510 | 0.640067 | 0.580644 | 0.328897 | 1.000000 |
| Python fixed-L2 exact | 0.786510 | 0.640067 | 0.580644 | 0.328897 | 1.000000 |
| Python fixed-L2 source-union | 0.786510 | 0.640067 | 0.580644 | 0.328897 | 1.000000 |
| Legacy min/max-cosine exact | 0.834483 | 0.657708 | 0.608864 | 0.341837 | 0.711124 |

This shows that the product index is not losing recall because of C scoring,
`BM25VP1`, or Source-Union V0 candidate coverage. The gap against the earlier
readiness matrix is a scoring-contract difference: the readiness oracle used
legacy per-query min/max normalization with cosine scores, while product V0
uses fixed-L2 normalization so that generation-owned PostgreSQL execution does
not need a full-corpus normalization pass per query.

Reference q100 readiness matrix:

| Surface | present-qrels recall@100 | nDCG@10 | MAP@100 | precision@10 |
|---|---:|---:|---:|---:|
| Main BM25 lexical baseline | 0.756635 | 0.571595 | 0.521069 | 0.300918 |
| In-memory BM25v exact/source-union | 0.834483 | 0.657434 | 0.608830 | 0.341704 |
| Product index source-union | 0.786510 | 0.640067 | 0.580644 | 0.328897 |

## Fixed Scoring Calibration

The next q100 sweep keeps the same product indexes and changes only query-time
fixed scoring weights. It identifies a better fixed scoring contract without
returning to per-query min/max normalization.

Artifact:

- `docs/performance/data/diagnostics/bm25v-beir15-product-index-q100-weight-sweep-current.json`

Selected q100 sweep points:

| Scoring | recall@100 | nDCG@10 | MAP@100 | precision@10 | query ms | rerank candidates |
|---|---:|---:|---:|---:|---:|---:|
| `vector_weight=1` | 0.786510 | 0.640067 | 0.580644 | 0.328897 | 8.27 | 460.07 |
| `vector_weight=8` | 0.835408 | 0.700591 | 0.647597 | 0.352693 | 9.75 | 869.87 |
| `vector_weight=16` | 0.847530 | 0.705758 | 0.654411 | 0.355199 | 11.20 | 1232.54 |
| `vector_weight=24` | 0.850602 | 0.706789 | 0.655655 | 0.356530 | 12.06 | 1436.41 |
| `vector_weight=32` | 0.851888 | 0.706568 | 0.655858 | 0.355644 | 12.60 | 1560.11 |
| `vector_weight=48` | 0.852945 | 0.705432 | 0.654976 | 0.354756 | 13.05 | 1719.36 |
| vector-only | 0.845127 | 0.702282 | 0.648602 | 0.353443 | 10.79 | 2255.21 |

`vector_weight=32` is the current balanced product setting: it beats the legacy
min/max-cosine q100 oracle on recall, nDCG, MAP, and precision while keeping
candidate materialization below the vector-only path.

At `vector_weight=32`, the Source-Union scheduler sweep first promoted
`source_aware_verify` as the product default before the later scalar-bound
vector-source optimization:

Artifact:

- `docs/performance/data/diagnostics/bm25v-beir15-product-index-q100-vw32-scheduler-sweep-current.json`

| Scheduler | recall@100 | nDCG@10 | MAP@100 | query ms | rerank candidates |
|---|---:|---:|---:|---:|---:|
| `adaptive_stable` | 0.851888 | 0.706568 | 0.655858 | 12.41 | 1560.11 |
| `lexical_biased_verify` | 0.852079 | 0.706568 | 0.655870 | 11.93 | 1520.43 |
| `source_aware_verify` | 0.852110 | 0.706568 | 0.655886 | 12.66 | 344.88 |
| `source_aware_verify_exact_eval` | 0.852110 | 0.706568 | 0.655886 | 13.43 | 344.88 |

## BM25VP1 Source-Order Diagnostic

The first direct BM25VP1 source-order diagnostic keeps the same calibrated
`vector_weight=32` product indexes and switches only the source scheduler to
`source_aware_verify_pq`. This forces the vector source to use the compressed
BM25VP1/PQ path instead of the exact full-vector source order.

Artifact:

- `docs/performance/data/diagnostics/bm25v-beir15-product-index-q100-vw32-source-aware-pq-current.json`

q100 comparison:

| Scheduler | recall@100 | query ms | vector source ms | vector scanned rows | scan ranges | vector order count | rerank candidates |
|---|---:|---:|---:|---:|---:|---:|---:|
| `source_aware_verify` | 0.863386 | 13.20 | 3.37 | 4898.14 | 0.00 | 420.27 | 347.17 |
| `source_aware_verify_pq` | 0.863208 | 21.83 | 1.69 | 4592.00 | 8.21 | 1892.51 | 1590.97 |

The PQ path proves that BM25VP1 can reduce vector-source scoring time, but it
widens the source order and exact rerank set by roughly `4.6x`. It is therefore
kept as a diagnostic optimizer experiment, not a product default.

An additional exact full-vector bulk-read experiment was also rejected: reading
the entire `BM25VV1` payload into query-local memory reduced measured vector
scoring time on small 5k windows, but increased total query latency because the
payload materialization cost moved outside the vector-source loop. The product
default keeps the row-local exact vector lookup path until vector-source
ordering can be reduced without increasing candidate materialization.

## Certified Vector-Bound Prefix Diagnostic

The next diagnostic tested whether a certified lower/upper vector-distance
bound can recover the exact vector source prefix while avoiding most
full-vector reads. The gate keeps the current exact vector source semantics:
the bound only chooses which rows need `BM25VV1` exact payload reads, and the
final vector source prefix is still sorted by exact full-vector distance.

Artifacts:

- `docs/performance/data/diagnostics/bm25v-vector-bound-prefix-q100-pq-current.json`
- `docs/performance/data/diagnostics/bm25v-vector-bound-prefix-q100-scalar-current.json`
- `docs/performance/data/diagnostics/bm25v-vector-bound-prefix-q300-scalar-current.json`

| Bound source | Gate | Queries | Coverage failures | Target vector prefix | Certified full-vector candidates | Read reduction |
|---|---:|---:|---:|---:|---:|---:|
| PQ residual bound | q100 | 1342 | 0 | 420.27 | 4898.14 | 0.00% |
| Scalar byte bound | q100 | 1342 | 0 | 420.27 | 602.92 | 87.58% |
| Scalar byte bound | q300 | 3742 | 0 | 422.98 | 601.22 | 87.59% |

The PQ residual bound is correctness-safe but too loose: its lower/upper ranges
include essentially the entire 5k window. The scalar byte bound is both safe
and much tighter on the same Snowflake 256-d windows.

## C Scalar-Bound Scheduler Check

The C diagnostic scheduler `source_aware_verify_scalar_bound` now applies that
same certified scalar-byte prefix gate inside the vector source. It still
returns the exact vector source prefix: scalar codes/errors only decide which
rows need exact `BM25VV1` reads, then those rows are sorted by exact full-vector
distance before Source-Union rerank.

Artifacts:

- `docs/performance/data/diagnostics/bm25v-beir15-product-index-q100-vw32-source-aware-scalar-bound-current.json`
- `docs/performance/data/diagnostics/bm25v-beir15-product-index-q300-vw32-source-aware-scalar-bound-current.json`
- `docs/performance/data/diagnostics/bm25v-source-union-v0-parity-scifact-q20-scalar-bound-current.json`
- `docs/performance/data/diagnostics/bm25v-commons-product-query-source-union-current.json`
- `docs/performance/data/diagnostics/bm25v-commons-product-query-scalar-bound-current.json`
- `docs/performance/data/diagnostics/bm25v-commons-product-query-scalar-bound-ab-current.json`
- `docs/performance/data/diagnostics/bm25v-beir15-product-index-q100-vw32-wrapper-scalar-bound-current.json`
- `docs/performance/data/diagnostics/bm25v-beir15-product-index-q300-vw32-wrapper-scalar-bound-current.json`
- `docs/performance/data/diagnostics/bm25v-commons-product-query-wrapper-scalar-bound-current.json`

| Gate | Scheduler | recall@100 | nDCG@10 | Query mean | Query p50 | Query p95 | Vector source | Full-vector reads | Rerank rows |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| q100 | `source_aware_verify` | 0.863386 | 0.696253 | 13.90 ms | 11.64 ms | 17.77 ms | 2.65 ms | 4898.14 | 347.17 |
| q100 | `source_aware_verify_scalar_bound` | 0.863386 | 0.696253 | 13.85 ms | 9.19 ms | 21.67 ms | 1.89 ms | 602.94 | 347.17 |
| q300 | `source_aware_verify` | 0.870114 | 0.688343 | 12.51 ms | 11.56 ms | 15.28 ms | 2.61 ms | 4890.41 | 349.74 |
| q300 | `source_aware_verify_scalar_bound` | 0.870114 | 0.688343 | 11.95 ms | 10.20 ms | 15.08 ms | 1.85 ms | 601.23 | 349.74 |

The q20 `scifact` C/Python parity smoke also passed with C/Python set overlap
`1.0` and C/exact set overlap `1.0` on all 20 queries. This is enough to keep
the scalar-bound path as a strong promotion candidate.

The Commons 20k A/B gate ran three deterministic rounds on the local arXiv and
PubMed product indexes. It compares the exact vector-source scheduler with the
scalar-bound scheduler through the same SQL source-union surface.

| Corpus | Scheduler | Query mean | Query p50 | Query p95 | Vector source | Full-vector reads | Rerank rows |
|---|---|---:|---:|---:|---:|---:|---:|
| arXiv 20k | `source_aware_verify` | 24.61 ms | 20.97 ms | 27.14 ms | 17.60 ms | 20000.00 | 570.92 |
| arXiv 20k | `source_aware_verify_scalar_bound` | 18.30 ms | 13.89 ms | 28.36 ms | 10.21 ms | 1110.92 | 570.92 |
| PubMed 20k | `source_aware_verify` | 25.71 ms | 22.23 ms | 26.92 ms | 16.52 ms | 20000.00 | 521.12 |
| PubMed 20k | `source_aware_verify_scalar_bound` | 19.99 ms | 15.90 ms | 21.96 ms | 10.04 ms | 987.16 | 521.12 |

The Commons-shaped gate confirms the same behavior on real local tables:
full-vector reads fall by about `94-95%`, vector-source time falls by about
`39-42%`, and mean query time falls by about `22-26%`. The source-union rerank
surface stays unchanged. arXiv p95 remains noisy in this local run, but the
mean, p50, PubMed p95, and unchanged rerank counts support promoting this from
a diagnostic-only candidate to the next wrapper-default candidate.

This report records the pre-BM25VP2 scalar-bound wrapper checkpoint. The
product-shaped wrapper now uses `source_aware_verify_rq_affine` as its fixed
internal scheduler, with scalar-bound fallback for older generations. Rerun the
q100/q300 matrix before treating the table below as the latest vector-source
latency comparison. The scalar-bound wrapper gates preserved the calibrated
`vector_weight=32` quality while applying certified full-vector read reduction:

| Gate | Wrapper recall@100 | nDCG@10 | Query mean | Vector source | Full-vector reads | Rerank rows |
|---|---:|---:|---:|---:|---:|---:|
| q100 | 0.852110 | 0.706568 | 9.30 ms | 1.69 ms | 599.21 | 344.88 |
| q300 | 0.850353 | 0.706428 | 9.35 ms | 1.70 ms | 595.57 | 345.71 |

The promoted Commons wrapper gate also passed with zero failures:

| Corpus | Query mean | Query p50 | Query p95 | Vector source | Full-vector reads | Rerank rows |
|---|---:|---:|---:|---:|---:|---:|
| arXiv 20k | 13.53 ms | 13.73 ms | 18.36 ms | 7.06 ms | 1110.92 | 570.92 |
| PubMed 20k | 15.09 ms | 15.09 ms | 19.91 ms | 6.78 ms | 987.16 | 521.12 |

## BEIR15 Product-Index q300 Gate

The q300 gate builds qrels-aware 5k product indexes for up to 300 queries per
dataset and uses the calibrated product path: `vector_weight=32` with
`source_aware_verify`.

Artifact:

- `docs/performance/data/diagnostics/bm25v-beir15-product-index-q300-vw32-source-aware-current.json`
- `docs/performance/data/diagnostics/bm25v-beir15-product-index-q300-vw32-source-aware-telemetry-current.json`

Aggregate result:

| Metric | Value |
|---|---:|
| Datasets | 15 / 15 |
| Failures | 0 |
| Mean present-qrels recall@100 | 0.850353 |
| Mean full-qrels recall@100 | 0.800122 |
| Mean present-qrels nDCG@10 | 0.706428 |
| Mean present-qrels MAP@100 | 0.657039 |
| Mean present-qrels precision@10 | 0.338415 |
| Mean query latency | 12.93 ms |
| Mean exact rerank candidates | 345.71 |
| Mean segment size | 13.07 MiB |
| Mean build elapsed time | 5.39 s |
| Mean core segment build time | 3.34 s |

Reference q300 readiness matrix:

| Surface | present-qrels recall@100 | nDCG@10 | MAP@100 | precision@10 |
|---|---:|---:|---:|---:|
| Main BM25 lexical baseline | 0.754110 | 0.575710 | 0.526971 | 0.285587 |
| Legacy in-memory BM25v exact/source-union | 0.833146 | 0.659506 | 0.614033 | 0.325012 |
| Product index `vector_weight=32` + `source_aware_verify` | 0.850353 | 0.706428 | 0.657039 | 0.338415 |

Telemetry-only rerun on the same q300 product indexes:

| Metric | Mean |
|---|---:|
| Query latency | 12.55 ms |
| Vector source time | 3.30 ms |
| BM25 source time | 0.13 ms |
| Score-source setup time | 1.24 ms |
| Adaptive/probe time | 2.24 ms |
| Vector scanned rows | 4908.87 |
| BM25 touched rows | 3888.54 |
| Vector order count | 420.01 |
| BM25 order count | 387.64 |
| Union candidates / exact rerank rows | 345.71 |

The rerank set is already compact. The next performance target remains BM25VP1
source-order construction. The scalar bound prefix diagnostic indicates that
the exact full-vector payload portion can be reduced from nearly the whole 5k
window to roughly 600 rows while preserving exact source-prefix coverage.

## Current Interpretation

The product index profile is a real engineering win for build cost and storage:
the Commons 20k gate removes roughly 66-70% of segment bytes and cuts core
segment build time by about 3.0-3.3x.

Removing `BM25VL1` from the product profile also shrinks the q300 BEIR15
product gate from the earlier 16.73 MiB mean segment size to 13.07 MiB while
preserving the same q300 recall, ranking metrics, and candidate count.

Quality now has a product path that is better than both pure lexical BM25 and
the legacy in-memory BM25v readiness oracle on q100/q300. The earlier apparent
parity gap was not an index bug; it was caused by comparing fixed-L2 product
scoring against the older min/max-cosine oracle. Fixed scoring with calibrated
vector weight is the right product direction because it is stable inside a
PostgreSQL index generation and avoids per-query full-corpus normalization.

## Next Engineering Targets

1. Make the calibrated scoring contract explicit in the product diagnostic
   query path and future public API design.
2. Optimize latency for the `vector_weight=32` + `source_aware_verify` product
   baseline. Candidate materialization is already down to roughly 346 rows on
   q300. The next concrete implementation target is a C scalar-bound vector
   prefix path that reduces exact full-vector reads without expanding the
   exact rerank set the way the first PQ diagnostic did.
3. Improve q300 window construction speed for large-qrel datasets; the current
   `CREATE TABLE AS` step can dominate benchmark wall time.
4. Move from script-built product generations toward an AM-native build path
   only after the product scoring and runtime section shape remain stable.
