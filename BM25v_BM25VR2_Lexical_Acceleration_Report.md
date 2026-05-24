# BM25VR2 Lexical Acceleration Report

Generated at: `2026-05-23T14:20:12.289565+00:00`

## Decision

BM25VR2 lexical acceleration is now in the baseline-gate stage.

The current product-shaped BM25v wrapper remains correctness-safe: q100 and
q300 both preserve exact fused top-k set parity. The lexical source is also now
measured separately enough to justify the next C-level increment.

The key observation is that BM25VR2 still starts from a full query-postings
decode plus dense-score build. On q300 it touches
`0.7711` of the 5k evaluation window on average and decodes
about `17789.8` postings per query. `BM25RW1` now provides the
first certified source-order pruning step, but the deeper remaining target is
to avoid posting decode and dense-score materialization before source-order
heap construction.

## Wrapper Correctness And Lexical Work

| Metric | Value |
| --- | ---: |
| q100 queries | `1342` |
| q100 failures | `0` |
| q100 C/exact set overlap | `1.000000` |
| q100 mean C union candidates | `334.031` |
| q100 mean BM25 source ms | `0.124` |
| q100 p95 BM25 source ms | `0.180` |
| q100 mean BM25 touched rows | `3739.6` |
| q100 mean touched ratio | `0.7479` |
| q100 mean decoded postings | `16380.2` |
| q100 mean decode payload MiB | `0.078` |
| q100 mean lexical decode ms | `0.088` |
| q100 mean dense build ms | `0.041` |
| q100 mean bound safe rows | `298.1` |
| q100 mean bound threat rows | `300.5` |
| q100 mean source-order pruned rows | `n/a` |
| q100 mean source-order prune ratio | `n/a` |
| q300 queries | `3742` |
| q300 failures | `0` |
| q300 C/exact set overlap | `1.000000` |
| q300 mean C union candidates | `336.158` |
| q300 mean BM25 source ms | `0.128` |
| q300 p95 BM25 source ms | `0.185` |
| q300 mean BM25 touched rows | `3855.5` |
| q300 mean touched ratio | `0.7711` |
| q300 mean decoded postings | `17789.8` |
| q300 mean decode payload MiB | `0.085` |
| q300 mean lexical decode ms | `0.100` |
| q300 mean dense build ms | `0.044` |
| q300 mean bound safe rows | `299.5` |
| q300 mean bound threat rows | `302.1` |
| q300 mean source-order pruned rows | `n/a` |
| q300 mean source-order prune ratio | `n/a` |

## Dataset Pressure Ranking

The table ranks q300 datasets by decoded lexical postings per query.

| Dataset | Queries | BM25 ms | Touched rows | Touched ratio | Decoded postings | Decode MiB | Decode ms | Dense ms | Source-order pruned | Prune ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `arguana` | `300` | `0.167` | `5000.0` | `1.0000` | `99380.8` | `0.474` | `0.534` | `0.148` | `n/a` | `n/a` |
| `trec-covid` | `50` | `0.137` | `4785.7` | `0.9571` | `27359.7` | `0.131` | `0.140` | `0.070` | `n/a` | `n/a` |
| `scifact` | `300` | `0.136` | `4616.1` | `0.9232` | `18379.7` | `0.088` | `0.099` | `0.053` | `n/a` | `n/a` |
| `hotpotqa` | `300` | `0.145` | `4697.7` | `0.9395` | `15065.1` | `0.072` | `0.086` | `0.041` | `n/a` | `n/a` |
| `cqadupstack` | `300` | `0.130` | `4298.7` | `0.8597` | `14288.8` | `0.068` | `0.074` | `0.048` | `n/a` | `n/a` |
| `fiqa` | `300` | `0.139` | `4348.7` | `0.8697` | `12901.4` | `0.062` | `0.068` | `0.041` | `n/a` | `n/a` |
| `climate-fever` | `300` | `0.138` | `4293.2` | `0.8586` | `12788.2` | `0.061` | `0.083` | `0.037` | `n/a` | `n/a` |
| `scidocs` | `300` | `0.128` | `4376.5` | `0.8753` | `12290.0` | `0.059` | `0.076` | `0.054` | `n/a` | `n/a` |
| `nq` | `300` | `0.131` | `4530.0` | `0.9060` | `11135.0` | `0.053` | `0.064` | `0.037` | `n/a` | `n/a` |
| `webis-touche2020` | `49` | `0.128` | `4067.5` | `0.8135` | `10646.5` | `0.051` | `0.059` | `0.037` | `n/a` | `n/a` |
| `fever` | `300` | `0.142` | `3728.9` | `0.7458` | `7639.0` | `0.036` | `0.051` | `0.025` | `n/a` | `n/a` |
| `msmarco` | `43` | `0.101` | `3322.5` | `0.6645` | `5221.5` | `0.025` | `0.028` | `0.018` | `n/a` | `n/a` |
| `quora` | `300` | `0.141` | `2706.7` | `0.5413` | `4292.0` | `0.020` | `0.030` | `0.020` | `n/a` | `n/a` |
| `dbpedia-entity` | `300` | `0.085` | `2267.1` | `0.4534` | `4159.7` | `0.020` | `0.028` | `0.014` | `n/a` | `n/a` |
| `nfcorpus` | `300` | `0.053` | `1288.9` | `0.2578` | `2531.4` | `0.012` | `0.020` | `0.011` | `n/a` | `n/a` |

## Standalone C Block-Upper Diagnostic

The standalone `bm25v_lexical_row_diag.c` reader now accepts an optional `block_rows` argument. It reads generation-owned `BM25RW1` block-upper metadata when available, and falls back to computed bounds for older segments or non-matching block sizes.

| Metric | Value |
| --- | ---: |
| Fixture docs | `1024` |
| Query count | `5` |
| k | `10` |
| Block rows | `8` |
| Block upper source counts | `stored=5` |
| Top-k mismatches | `0` |
| Block bound violations | `0` |
| Max score absolute error | `0.000000750` |
| Mean C process ms | `3.850` |
| Mean matched postings | `828.0` |
| Mean block refs | `500.2` |
| Mean skippable blocks | `10.4` |
| Mean skippable rows | `83.2` |

Interpretation: the bound is safe on the fixture, and small blocks expose some lexical-only skip headroom. This checkpoint moves the diagnostic bound source into generation-owned metadata; the PostgreSQL source-union diagnostic now also reads `BM25RW1` and uses query-active block-upper metadata for certified source-order pruning. Final ranking still comes from exact rerank.

## PostgreSQL Source-Order Pruning Smoke

The PostgreSQL source-union wrapper smoke validates the new `BM25RW1` source-order pruning counters on a small scifact fixture. It is a schema/correctness smoke, not a replacement for the full q100/q300 gate.

| Metric | Value |
| --- | ---: |
| Completed queries | `5` |
| Failures | `0` |
| C/exact set overlap | `1.000000` |
| Mean checked rows | `1516.0` |
| Mean pruned rows | `567.2` |
| Mean prune ratio | `0.3915` |

## Current BM25VR2 Shape

- `BM25VR2` already provides generation-owned lexical row/postings metadata.
- The wrapper uses `BM25VP1` and `BM25VR2` through `source_aware_verify`.
- Final ranking remains exact fused rerank, so BM25VR2 acceleration must only
  prune work that is certified below the current top-k threshold.
- Existing BM25-bound counters report verification work after candidate
  materialization. `BM25RW1` now adds source-order pruning telemetry, but it
  still runs after postings have been decoded into the dense lexical row source.

## Phase 6 Next C Increment

The standalone C diagnostic and PostgreSQL source-union diagnostic now have a
generation-owned block metadata source, and the source-union path uses it as a
certified source-order pruning input. The next implementation should move the
same bound shape earlier into the lexical decode/source construction path:

1. Use block upper values only as certified pruning metadata; exact rerank
   remains the only scoring truth.
2. Record telemetry for blocks opened, blocks skipped, postings decoded, dense
   rows materialized, source-order pruned rows, and lexical-source latency.
3. Run q100 wrapper parity first. Only run q300 after q100 remains exact.

This report still does not mark Phase 6 complete. It locks the source-order
pruning checkpoint and identifies deeper decode-time pruning as the next
integration point.

## Acceptance Boundary

| Requirement | Status |
| --- | --- |
| q100/q300 exact top-k set parity | Done in current wrapper artifacts. |
| Lexical telemetry baseline | Done in this report and machine summary. |
| Block-max/WAND C diagnostic | Started with standalone `BM25VR2` block-upper telemetry. |
| Generation-owned block metadata | Done for standalone and PostgreSQL source-union diagnostics through `BM25RW1`. |
| Safe source-order pruning | Started with `BM25RW1` certified block upper metadata. |
| Safe pruning before dense materialization | Not started. |
| BM25 main benchmark regression | Required only after C/SQL/AM changes. |

Machine-readable summary: `docs/performance/data/diagnostics/bm25v-bm25vr2-lexical-acceleration-current.json`
