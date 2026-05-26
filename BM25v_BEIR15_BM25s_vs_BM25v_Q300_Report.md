# BM25s vs BM25v BEIR15 q300 Quality Matrix

Generated at: `2026-05-26T00:19:54+00:00`

Update note: this report captures the pre-BM25VP2 scalar-bound wrapper matrix.
The current product-shaped wrapper default has moved to
`source_aware_verify_rq_affine`; rerun the q300 matrix before using this report
as the latest vector-source latency comparison.

## Scope

This is the strict same-window comparison that is available now:

- BM25s baseline: `docs/performance/data/diagnostics/bm25v-pg-readiness-q300-current.json` -> `main_bm25s_lexical`;
- BM25v product wrapper: `docs/performance/data/diagnostics/bm25v-beir15-product-index-q300-vw32-wrapper-scalar-bound-current.json` -> `source_aware_verify_scalar_bound`;
- datasets: BEIR15;
- docs window: qrels-aware PostgreSQL window, `docs_limit=5000`;
- query limit: q300 where available;
- embedding/model: Snowflake 256-d normalized vectors;
- scoring: BM25 weight `1.0`, vector weight `32.0`, title weight `1.5`, body/abstract weight `1.0`.

This table does not mix in the older full-corpus main matrix, because that is directional rather than apples-to-apples.

## Macro Summary

| Variant | Recall@100 | NDCG@10 | MAP@100 | P@10 |
| --- | ---: | ---: | ---: | ---: |
| BM25s lexical | 0.754110 | 0.575710 | 0.526971 | 0.285587 |
| BM25v product wrapper | 0.850353 | 0.706428 | 0.657039 | 0.338415 |
| Delta | 0.096243 | 0.130718 | 0.130067 | 0.052828 |

BM25v wrapper runtime telemetry, macro-averaged across datasets:

| Query mean | Vector source | Full-vector reads | Rerank rows |
| ---: | ---: | ---: | ---: |
| 9.35 ms | 1.70 ms | 595.57 | 345.71 |

## Dataset Detail

| Dataset | Queries | BM25s R@100 | BM25v R@100 | Delta R | BM25s NDCG@10 | BM25v NDCG@10 | Delta NDCG | BM25s MAP@100 | BM25v MAP@100 | BM25s P@10 | BM25v P@10 | BM25v ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| arguana | 300 | 0.953177 | 0.993311 | 0.040134 | 0.324429 | 0.418114 | 0.093684 | 0.218162 | 0.292125 | 0.070903 | 0.084281 | 11.05 |
| climate-fever | 300 | 0.660167 | 0.883556 | 0.223389 | 0.328747 | 0.495036 | 0.166290 | 0.267279 | 0.406173 | 0.108333 | 0.165333 | 8.80 |
| cqadupstack | 300 | 0.759683 | 0.934090 | 0.174407 | 0.456816 | 0.703583 | 0.246767 | 0.403527 | 0.641080 | 0.110333 | 0.173333 | 8.30 |
| dbpedia-entity | 300 | 0.749820 | 0.927530 | 0.177710 | 0.484984 | 0.706309 | 0.221325 | 0.495591 | 0.757083 | 0.404124 | 0.587285 | 8.93 |
| fever | 300 | 0.990000 | 0.998889 | 0.008889 | 0.970292 | 0.992322 | 0.022030 | 0.962546 | 0.988486 | 0.110667 | 0.115000 | 8.80 |
| fiqa | 300 | 0.707499 | 0.918193 | 0.210694 | 0.419857 | 0.635349 | 0.215492 | 0.367162 | 0.575813 | 0.111667 | 0.178333 | 9.21 |
| hotpotqa | 300 | 0.958333 | 0.991667 | 0.033333 | 0.869232 | 0.935268 | 0.066035 | 0.819930 | 0.906589 | 0.178333 | 0.189667 | 9.40 |
| msmarco | 43 | 0.736178 | 0.821521 | 0.085343 | 0.577996 | 0.749300 | 0.171304 | 0.786929 | 0.932686 | 0.946512 | 0.983721 | 7.30 |
| nfcorpus | 300 | 0.238166 | 0.321893 | 0.083727 | 0.303449 | 0.373539 | 0.070091 | 0.142305 | 0.187716 | 0.212667 | 0.267667 | 8.71 |
| nq | 300 | 0.961667 | 1.000000 | 0.038333 | 0.714258 | 0.914316 | 0.200058 | 0.675347 | 0.887298 | 0.105000 | 0.123667 | 9.54 |
| quora | 300 | 0.987619 | 1.000000 | 0.012381 | 0.922449 | 0.980802 | 0.058353 | 0.902551 | 0.974352 | 0.197667 | 0.220000 | 7.84 |
| scidocs | 300 | 0.466111 | 0.563889 | 0.097778 | 0.239854 | 0.331985 | 0.092131 | 0.172533 | 0.247037 | 0.120333 | 0.164000 | 10.28 |
| scifact | 300 | 0.887556 | 0.966667 | 0.079111 | 0.609815 | 0.721464 | 0.111649 | 0.576655 | 0.683827 | 0.080000 | 0.095000 | 10.87 |
| trec-covid | 50 | 0.323001 | 0.465281 | 0.142280 | 0.576642 | 0.820403 | 0.243761 | 0.319536 | 0.557266 | 0.664000 | 0.882000 | 10.33 |
| webis-touche2020 | 49 | 0.932678 | 0.968807 | 0.036129 | 0.836829 | 0.818626 | -0.018203 | 0.794520 | 0.818048 | 0.863265 | 0.846939 | 10.90 |

## Interpretation

- BM25v improves every macro quality metric in this strict q300 matrix.
- Macro recall@100 improves by `0.096243`.
- Macro NDCG@10 improves by `0.130718`.
- Macro MAP@100 improves by `0.130067`.
- Macro P@10 improves by `0.052828`.
- BM25v query latency shown here is wrapper telemetry only; this artifact does not include BM25s latency telemetry.

## Caveats

- This is the qrels-aware 5k PostgreSQL window, not the older full-corpus main matrix.
- `msmarco`, `trec-covid`, and `webis-touche2020` have fewer than 300 qrels-aware queries available in the current local store.
- BM25v metrics in this historical artifact come from the previous product
  wrapper default `source_aware_verify_scalar_bound`.
