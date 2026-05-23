# BM25VR2 Lexical Acceleration Report

Generated at: `2026-05-23T03:14:25.511615+00:00`

## Decision

BM25VR2 lexical acceleration is now in the baseline-gate stage.

The current product-shaped BM25v wrapper remains correctness-safe: q100 and
q300 both preserve exact fused top-k set parity. The lexical source is also now
measured separately enough to justify the next C-level increment.

The key observation is that BM25VR2 still behaves like a full query-postings
decode plus dense-score source-order build. On q300 it touches
`0.7711` of the 5k evaluation window on average and decodes
about `17789.8` postings per query. Current bound telemetry is
useful for source-union verification, but it does not yet reduce BM25VR2
posting decode or dense-score materialization.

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

## Dataset Pressure Ranking

The table ranks q300 datasets by decoded lexical postings per query.

| Dataset | Queries | BM25 ms | Touched rows | Touched ratio | Decoded postings | Decode MiB | Decode ms | Dense ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `arguana` | `300` | `0.167` | `5000.0` | `1.0000` | `99380.8` | `0.474` | `0.534` | `0.148` |
| `trec-covid` | `50` | `0.137` | `4785.7` | `0.9571` | `27359.7` | `0.131` | `0.140` | `0.070` |
| `scifact` | `300` | `0.136` | `4616.1` | `0.9232` | `18379.7` | `0.088` | `0.099` | `0.053` |
| `hotpotqa` | `300` | `0.145` | `4697.7` | `0.9395` | `15065.1` | `0.072` | `0.086` | `0.041` |
| `cqadupstack` | `300` | `0.130` | `4298.7` | `0.8597` | `14288.8` | `0.068` | `0.074` | `0.048` |
| `fiqa` | `300` | `0.139` | `4348.7` | `0.8697` | `12901.4` | `0.062` | `0.068` | `0.041` |
| `climate-fever` | `300` | `0.138` | `4293.2` | `0.8586` | `12788.2` | `0.061` | `0.083` | `0.037` |
| `scidocs` | `300` | `0.128` | `4376.5` | `0.8753` | `12290.0` | `0.059` | `0.076` | `0.054` |
| `nq` | `300` | `0.131` | `4530.0` | `0.9060` | `11135.0` | `0.053` | `0.064` | `0.037` |
| `webis-touche2020` | `49` | `0.128` | `4067.5` | `0.8135` | `10646.5` | `0.051` | `0.059` | `0.037` |
| `fever` | `300` | `0.142` | `3728.9` | `0.7458` | `7639.0` | `0.036` | `0.051` | `0.025` |
| `msmarco` | `43` | `0.101` | `3322.5` | `0.6645` | `5221.5` | `0.025` | `0.028` | `0.018` |
| `quora` | `300` | `0.141` | `2706.7` | `0.5413` | `4292.0` | `0.020` | `0.030` | `0.020` |
| `dbpedia-entity` | `300` | `0.085` | `2267.1` | `0.4534` | `4159.7` | `0.020` | `0.028` | `0.014` |
| `nfcorpus` | `300` | `0.053` | `1288.9` | `0.2578` | `2531.4` | `0.012` | `0.020` | `0.011` |

## Standalone C Block-Upper Diagnostic

The standalone `bm25v_lexical_row_diag.c` reader now accepts an optional `block_rows` argument and computes query-active block upper telemetry without changing the top-k result.

| Metric | Value |
| --- | ---: |
| Fixture docs | `1024` |
| Query count | `5` |
| k | `10` |
| Block rows | `8` |
| Top-k mismatches | `0` |
| Block bound violations | `0` |
| Max score absolute error | `0.000000750` |
| Mean C process ms | `3.965` |
| Mean matched postings | `828.0` |
| Mean block refs | `500.2` |
| Mean skippable blocks | `10.4` |
| Mean skippable rows | `83.2` |

Interpretation: the bound is safe on the fixture, and small blocks expose some lexical-only skip headroom. The next step is to move this from on-the-fly diagnostic computation into generation-owned BM25VR2 block metadata, then verify q100/q300 wrapper parity before touching the default executor.

## Current BM25VR2 Shape

- `BM25VR2` already provides generation-owned lexical row/postings metadata.
- The wrapper uses `BM25VP1` and `BM25VR2` through `source_aware_verify`.
- Final ranking remains exact fused rerank, so BM25VR2 acceleration must only
  prune work that is certified below the current top-k threshold.
- Existing BM25-bound counters report verification work after candidate
  materialization. They do not yet provide block-max/WAND-style posting blocks
  that can avoid decoding or scoring lexical rows up front.

## Phase 6 Next C Increment

The standalone C diagnostic is now present. The next implementation should move
that diagnostic shape into generation-owned metadata:

1. Add query-independent block metadata to BM25VR2 posting lists:
   block row range, max term contribution, posting count, and payload offset.
2. Teach the BM25VR2 source-order diagnostic to read stored block metadata
   rather than recomputing block upper values from decoded postings.
3. Keep exact rerank as the only scoring truth; the diagnostic must report
   changed work counts but identical top-k sets.
4. Record telemetry for blocks opened, blocks skipped, postings decoded,
   dense rows materialized, and lexical-source latency.
5. Run q100 wrapper parity first. Only run q300 after q100 remains exact.

The report does not mark Phase 6 complete. It locks the baseline and identifies
the precise hot path to change next.

## Acceptance Boundary

| Requirement | Status |
| --- | --- |
| q100/q300 exact top-k set parity | Done in current wrapper artifacts. |
| Lexical telemetry baseline | Done in this report and machine summary. |
| Block-max/WAND C diagnostic | Started with standalone `BM25VR2` block-upper telemetry. |
| Generation-owned block metadata | Not started. |
| Safe pruning before dense materialization | Not started. |
| BM25 main benchmark regression | Required only after C/SQL/AM changes. |

Machine-readable summary: `docs/performance/data/diagnostics/bm25v-bm25vr2-lexical-acceleration-current.json`
