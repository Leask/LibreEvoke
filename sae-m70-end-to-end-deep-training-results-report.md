# SAE M70 End-To-End Deep Training Results Report

Date: 2026-05-21

Status: M70 implementation started. The first commit is a reproducibility
smoke, not a product-quality claim.

## Summary

M70 now has a runnable end-to-end training path that starts from random model
weights and directly trains the deployed retrieval shape:

```text
query text + document text
  -> asymmetric query/doc atom encoder
  -> hard sparse atom path
  -> dynamic BM25/SAE scales
  -> final BM25 + SAE ranking loss
```

This is materially different from the M60 line. It does not initialize from a
previous text-to-atoms checkpoint, and it does not train only a scalar
calibration head. The smoke result proves the new objective is executable and
reproducible before scaling to Spark.

## Implemented Pieces

| Piece | File | Status |
| --- | --- | --- |
| M70 source registry v2 | `scripts/research_sae_m70_source_registry.py` | implemented |
| End-to-end deep trainer | `scripts/research_sae_m70_e2e_deep_train.py` | implemented |
| Local reproducibility smoke | `results/sae/m70/e2e-deep-smoke` | completed |
| Source/leakage registry output | `results/sae/m70/source-registry` | completed |

## Source Registry Snapshot

The first registry pass found the currently available local training and
evaluation surface:

| Source | Role | Datasets | Docs | Queries | Qrel pairs | Notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `beir15_current_eval` | eval | 15 | 49059 | 1342 | 39742 | full15 regression |
| `m32_official_train_dev` | train | 8 | 128816 | 2167 | 18957 | official train/dev |
| `m39_broad_plus_nfcorpus` | train | 9 | 146353 | 4981 | 146212 | broad generated source |
| `m60_official_msmarco_train` | train | 1 | 100000 | 2000 | 2128 | official MS MARCO slim source |
| `m20_real_corpus_efficiency` | representation | 4 | 30000 | 1200 | 0 | quality claims disabled |

Leakage gate:

```text
train_query_keys = 6681
eval_query_keys = 1342
overlap_count = 0
status = passed
```

Planned M70 expansion remains: Wikipedia passages, larger arXiv/PubMed/Commons
representation text, TREC DL, NQ retrieval, and LoTTE/domain holdouts.

## Reproducibility Smoke

Command:

```bash
PYTHONPATH=scripts python3 scripts/research_sae_m70_e2e_deep_train.py \
  --datasets scifact nfcorpus \
  --output-dir results/sae/m70/e2e-deep-smoke \
  --max-docs-per-dataset 1200 \
  --max-train-queries-per-dataset 60 \
  --max-eval-queries-per-dataset 40 \
  --latent-dims 256 \
  --query-active-dims 12 \
  --doc-active-dims 24 \
  --token-dim 96 \
  --hidden-dim 192 \
  --epochs 2 \
  --batch-size 8 \
  --candidate-k 60 \
  --max-candidates 72 \
  --device auto
```

Scope:

| Item | Value |
| --- | ---: |
| Datasets | 2 |
| Documents | 2400 |
| Train queries | 112 |
| Eval queries | 43 |
| Vocab size | 24526 |
| Device | `mps` |
| Elapsed | 9.44 seconds |

Metrics:

| Source | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: |
| `bm25` | 0.5258 | 0.6051 | 0.4705 | 0.3531 |
| `student` | 0.5457 | 0.6012 | 0.4688 | 0.3535 |

Training loss:

| Epoch | Loss | Listwise | Pairwise | BM25 complement | Cost | BM25 scale | SAE scale |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4.1820 | 3.7725 | 0.7939 | 0.0414 | 0.0315 | 1.0834 | 0.2374 |
| 2 | 3.8299 | 3.4439 | 0.7579 | 0.0228 | 0.0305 | 1.0214 | 0.1360 |

Interpretation:

- The result is not strong enough to promote anything.
- It is enough to prove the new M70 operator is trainable from scratch and
  reproducible.
- Recall improved over BM25 on the smoke split, while MRR/NDCG stayed flat.
  That is acceptable for a first smoke because the objective is now wired end
  to end and can be scaled.

## Current Engineering Meaning

The M70 base is ready for the next step: large source materialization and Spark
training. The immediate blocker is no longer "can we express the objective?"
but "can the objective improve quality at full data scale without exploding
SAE postings?"

Next run should not be another tiny local smoke. It should use the source
registry to build a larger Spark train/eval artifact and then run:

```text
M70B: broad representation pretraining
M70C: supervised final BM25+SAE ranking training
M70D: hard-negative refresh
```

Promotion remains blocked until M70 beats the M60/BM25 baselines under the
full quality and physical-cost gates.
