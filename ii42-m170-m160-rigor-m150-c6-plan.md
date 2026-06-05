# ii42 M170 M160-Rigor / M150-C6 Plan

Date: 2026-06-05

## Summary

M170 is a clean reset after the M160/M150 review.

The working hypothesis is now explicit:

- M160A has the cleaner broad PPLX Stage-A representation and data discipline.
- M150 C6 had the better training target: dense-miss, score-low, and
  BM25+dense admission/ranking repair.
- M170 must combine both, without inheriting the loose M150 data surface or the
  later M160 B/C scoring-only drift.

The first run is:

```text
ii42-m170-m160rigor-m150c6-v1
```

Runner:

```bash
scripts/run_ii42_m170_m160rigor_m150c6_spark.sh
```

## Non-Negotiable Contract

M170 must fail fast instead of silently falling back to a convenient surface.

Hard requirements:

- model family: `perplexity-ai/pplx-embed-v1-0.6B`;
- dense embedding dimension: `1024`;
- SAE latent features: `16384`;
- start checkpoint: M160A broad Stage-A continuation, not B8/B12;
- no 768-dimensional Snowflake rows;
- no official `test` qrels in training rows;
- full-corpus documents are not sampled when building rows;
- query caps are allowed only as supervised-row caps;
- BM25 scores, SAE source scores, and BM25+SAE source ranks must be nonzero;
- every row build and merge must pass `research_sae_stageb_preflight.py`;
- promotion is based on official full-corpus evaluation, not local candidate
  metrics.

## Why M170 Starts From M160A Stage A

M150 was strong, but not clean enough to productize directly:

- the early Stage-A execution did not fully match the intended broad-corpus
  plan;
- the strongest C6 row was narrow and needs comparability re-verification;
- several results were measured on the M130 continuity surface rather than the
  final official BEIR15 matrix.

M160A fixed the broad-data representation problem. Its weakness was later
Stage-B/Stage-C transfer: the training target became less surgical than M150
C6, and post-hoc admission/fusion could not close the remaining top-rank gap.

Therefore M170 uses M160A for representation and M150 C6 for the supervised
failure surface.

## Stage Layout

### M170.0 Strict Preflight

Before training starts:

1. Resolve the M160A Stage-A checkpoint on Spark.
2. Validate checkpoint shape: `d_model=1024`, `n_features=16384`.
3. Validate PPLX materialized BEIR roots.
4. Validate qrel split usage and reject `test` in train specs.
5. Validate any reused roots; v1 defaults to rebuilding rows, so reuse is off.

### M170B Broad C6-Style Stage B

This is the first active run.

It rebuilds the row surface from the M160A Stage-A checkpoint with the M150 C6
idea:

- qrel positives;
- BM25 top-k;
- dense top-k;
- SAE top-k from the current checkpoint;
- BM25+dense teacher ranks;
- BM25+SAE source ranks;
- dense-hit / SAE-miss rows;
- SAE-positive lost-by-fusion rows;
- BM25-positive lost-by-fusion rows;
- high-BM25 false positives;
- score-low / rank-regression rows.

The objective is not generic dense imitation. It is final BM25+SAE
admission/ranking repair.

### M170C Official Dense-Miss Correction

Only run this after M170B improves or at least matches the current M160 B12
continuity gate.

M170C should continue from the M170B checkpoint and apply a narrower C6-style
official non-test dense-miss correction. It may freeze the document SAE if the
M170B document atoms are already strong and the remaining issue is query-side
admission/scoring.

### M170G Official Gate

Every promoted checkpoint must run:

- official BEIR full-corpus per-dataset matrix;
- continuity matrix for comparability with M130/M150/M160;
- SAE-only, BM25, dense, BM25+dense, BM25+SAE score fusion, and RRF rows;
- physical matrix: SAE postings/query, accumulator entries/query, latency, and
  payload size where available;
- miss taxonomy: dense-hit/SAE-miss, candidate-hit/score-low, BM25 false
  positive, SAE positive lost by fusion.

## v1 Data Surface

M170 v1 does not reuse B8/B12 rows. It rebuilds rows from materialized PPLX
BEIR full-corpus data under:

```text
/home/huoju/leask/runs/m150-beir-full-pplx
```

Training row specs:

| Dataset | Split | Query cap | Query pool |
| --- | --- | ---: | ---: |
| `fiqa` | `train` | all | all |
| `nfcorpus` | `train` | all | all |
| `scifact` | `train` | all | all |
| `msmarco` | `train` | `5000` | `15000` |
| `hotpotqa` | `train` | `5000` | `15000` |
| `fever` | `train` | `5000` | `15000` |
| `dbpedia-entity` | `dev` | `5000` | `15000` |

Validation row specs:

| Dataset | Split | Query cap | Query pool |
| --- | --- | ---: | ---: |
| `fiqa` | `dev` | all | all |
| `nfcorpus` | `dev` | all | all |
| `quora` | `dev` | `1500` | `5000` |
| `msmarco` | `dev` | `1000` | `5000` |
| `hotpotqa` | `dev` | `1000` | `5000` |
| `fever` | `dev` | `1000` | `5000` |

The query caps keep the first run practical, but the row builder scores against
full corpus documents. If v1 is healthy, the next expansion should increase
query caps before changing the loss.

## v1 Training Defaults

Core surface:

| Parameter | Value |
| --- | ---: |
| `candidate_k` | `192` |
| `source_top_k` | `500` |
| `dense_top_k` | `500` |
| `bm25_top_k` | `500` |
| `sae_top_k` | `500` |
| `feature_k` | `96` |
| `doc_active_k` / `query_active_k` while building rows | `96 / 96` |
| `max_df_ratio` | `0.12` |
| `bm25_max_df_ratio` | `0.30` |
| fusion mode | `residual` |

Builder teacher and row weights:

| Signal | Weight |
| --- | ---: |
| dense teacher score | `0.80` |
| BM25+dense rank target | `0.75` |
| BM25 rank target | `0.05` |
| dense-hit / SAE-miss | `4.00` |
| BM25 false positive | `2.00` |
| score-low | `2.50` |
| rank regression | `4.00` |
| not retrieved | `1.50` |

Training loss:

| Loss | Weight |
| --- | ---: |
| recall | `1.35` |
| single-positive CE | `0.15` |
| multi-positive CE | `1.00` |
| teacher KL | `0.65` |
| complement | `0.75` |
| final hard pairwise | `0.80` |
| SAE hard pairwise | `0.80` |
| row-weighted admission | `1.00` |
| BM25 false positive | `0.50` |
| SAE lost preservation | `0.80` |
| reconstruction | `0.02` |
| k-budget | `0.00` |
| scale regularization | `0.03` |

## Acceptance Gates

M170 v1 is worth continuing only if it satisfies at least one gate:

1. It beats M160 B12 on the continuity full-corpus surface in at least three
   of four metrics without a severe fourth-metric regression.
2. It clearly improves `NDCG@10`/top-rank quality while preserving the M160 B12
   recall/MAP advantage over dense.
3. It reproduces the M150 C6 direction under strict M160/PPLX rows, proving the
   old result was not an artifact.

If local candidate metrics improve but full-corpus metrics do not, do not tune
weights blindly. Inspect:

- row category distribution;
- SAE-only transfer;
- BM25+SAE source rank regression;
- dense-hit/SAE-miss coverage;
- score-low rows where candidate admission is correct but ranking fails.

## Execution State

Initial local setup:

```text
commit before M170: 9f23a87 Record M160 frontier before M170 reset
tag: m160-frontier-before-m170
```

M170 v1 has not passed promotion yet. The first action is to run strict
preflight and row building on Spark through:

```bash
scripts/run_ii42_m170_m160rigor_m150c6_spark.sh
```

Launch note, 2026-06-05:

- local M170 control files are committed;
- Spark and homeai SSH checks timed out, so the training run was not started;
- `asa` is reachable and has an idle RTX 3090, but it currently has only a
  partial `fever` materialized root and is not a valid M170 training host yet;
- do not run M170 on `asa` until the complete BEIR official cache, PPLX
  materialized root, M160A checkpoint, repo checkout, and `diffsae-codex` path
  all pass the same preflight contract.
