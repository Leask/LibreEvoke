# BM25v Field/Term Stored-Cell Sweep Report

Generated at: `2026-05-17T15:22:43+00:00`

## Run Configuration

| Field | Value |
| --- | --- |
| DSN | `dbname=bm25v_snowflake_full` |
| Schema | `bm25v` |
| Model | `snowflake-256` |
| Datasets | `arguana, climate-fever, cqadupstack, dbpedia-entity, fever, fiqa, hotpotqa, msmarco, nfcorpus, nq, quora, scidocs, scifact, trec-covid, webis-touche2020` |
| Docs limit | `5000` |
| Query limit | `300` |
| Field/term shards | `[128]` |
| Cell target sizes | `[8]` |
| Cell max per shard | `[16]` |
| Cell refinement iterations | `3` |

## Decision

Status: `hold`

Reason: stored-cell configurations keep correctness but do not reduce materialization enough to replace source-union.

Source-union recall@100 is `0.833146`
with `363.451972` candidates.

Best stored-cell config is `s128_c8_m16` with recall@100
`0.833146`, overlap
`1.000000`, and
`4812.676837` scored rows.

Best directory shape: `128.000000` shards,
`671.333333` cells, largest shard
`95.266667`, largest cell
`31.666667`.

## Config Ranking

| Config | Recall@100 | Overlap | Candidates | Source candidates | Ratio | Opened shards | Opened cells | Skipped cells | Shards | Cells | Largest shard | Largest cell | Cell bytes | Promote |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s128_c8_m16 | 0.833146 | 1.000000 | 4812.676837 | 363.451972 | 13.241576 | 124.988369 | 613.274856 | 58.058477 | 128.000000 | 671.333333 | 95.266667 | 31.666667 | 6828542.200000 | no |

## Dataset Breakdown For Best Config

| Dataset | Mode | Docs | Queries | Source recall | Source candidates | Best config | Best recall | Best overlap | Best candidates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| arguana | qrels_window | 5000 | 300 | 0.996656 | 320.396667 | s128_c8_m16 | 0.996656 | 1.000000 | 4964.030000 |
| climate-fever | qrels_window | 5000 | 300 | 0.854389 | 335.953333 | s128_c8_m16 | 0.854389 | 1.000000 | 4909.283333 |
| cqadupstack | qrels_window | 5000 | 300 | 0.884389 | 335.186667 | s128_c8_m16 | 0.884389 | 1.000000 | 4937.476667 |
| dbpedia-entity | qrels_window | 5000 | 300 | 0.911970 | 369.793333 | s128_c8_m16 | 0.911970 | 1.000000 | 4982.410000 |
| fever | qrels_window | 5000 | 300 | 0.998889 | 359.830000 | s128_c8_m16 | 0.998889 | 1.000000 | 4912.393333 |
| fiqa | qrels_window | 5000 | 300 | 0.855122 | 357.123333 | s128_c8_m16 | 0.855122 | 1.000000 | 4928.663333 |
| hotpotqa | qrels_window | 5000 | 300 | 0.993333 | 460.310000 | s128_c8_m16 | 0.993333 | 1.000000 | 4971.603333 |
| msmarco | qrels_window | 5000 | 43 | 0.810359 | 333.209302 | s128_c8_m16 | 0.810359 | 1.000000 | 4482.255814 |
| nfcorpus | full_corpus | 3633 | 300 | 0.313514 | 283.206667 | s128_c8_m16 | 0.313514 | 1.000000 | 3597.656667 |
| nq | qrels_window | 5000 | 300 | 1.000000 | 491.880000 | s128_c8_m16 | 1.000000 | 1.000000 | 4939.313333 |
| quora | qrels_window | 5000 | 300 | 0.999942 | 420.956667 | s128_c8_m16 | 0.999942 | 1.000000 | 4903.773333 |
| scidocs | qrels_window | 5000 | 300 | 0.537056 | 340.783333 | s128_c8_m16 | 0.537056 | 1.000000 | 4965.193333 |
| scifact | qrels_window | 5000 | 300 | 0.951667 | 368.183333 | s128_c8_m16 | 0.951667 | 1.000000 | 4937.123333 |
| trec-covid | qrels_window | 5000 | 50 | 0.420869 | 319.620000 | s128_c8_m16 | 0.420869 | 1.000000 | 4882.140000 |
| webis-touche2020 | qrels_window | 5000 | 49 | 0.969030 | 355.346939 | s128_c8_m16 | 0.969030 | 1.000000 | 4876.836735 |

## Interpretation

- This sweep keeps source-union as the V0 productization fallback.
- Stored-cell frontier is only promotion-eligible when it keeps exact fused
  overlap while reducing scored rows below the source-union candidate gate.
- If this report remains `hold`, the next step should move away from simple
  cell splitting and toward tighter stored bounds or a fused-score-density
  allocator.
