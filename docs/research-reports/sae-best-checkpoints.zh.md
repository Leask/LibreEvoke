# SAE Best Checkpoints

更新日期：2026-06-29

## 目的

本文是当前 SAE retrieval 实验中 “best checkpoint” 的 canonical 入口。后续做
BEIR/MTEB eval、训练对照、报告引用时，优先使用这里的路径，避免把 eval surface
名称、Q2/B5 checkpoint 和真正的强 checkpoint 混在一起。

## Canonical Best Checkpoints

| Alias | Role | Checkpoint |
| --- | --- | --- |
| `m190_old_m310_surface_best` | old BEIR/M310 surface strong checkpoint；MTEB q80/d64 复核已通过 | `/home/huoju/leask/runs/ii42-m190-m150-fusionnorm-strictscale-v1/bm25sae_stageb_best.pt` |
| `simple_c6_best` | simple C6 / MTEB strong baseline checkpoint | `/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-loss-v1/bm25sae_stageb_best.pt` |
| `qa_recall_gate_best_m6e_step4000` | Qa 系列当前 recall gate best；q192/d384 capacity probe，已超过 M5B step9000 two-surface hit@100/hit@50 no-harm gate | `/home/huoju/leask/runs/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt` |

## Eval Profiles

### M190

Use this profile when reproducing the old strong M310-surface behavior:

```text
checkpoint = /home/huoju/leask/runs/ii42-m190-m150-fusionnorm-strictscale-v1/bm25sae_stageb_best.pt
doc_active_k = 64
query_active_k = 80
encode_doc_feature_k = 0
encode_query_feature_k = 0
candidate_k = 300
latent_weight = 0.35
latent_query_k3 = 8.0
```

Latest MTEB 10 task result:

```text
run_root = /home/huoju/leask/runs/mteb-eng-v2-retrieval-m190-q80d64-m310surface-v1
report   = /home/huoju/leask/runs/mteb-eng-v2-retrieval-m190-q80d64-m310surface-v1/_report/mteb_m310_surface_scores.md
SAE macro NDCG@10 = 0.47782
best local fusion macro NDCG@10 = 0.52695
```

### simple_c6

Use this profile when reproducing the simple C6 MTEB baseline:

```text
checkpoint = /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-loss-v1/bm25sae_stageb_best.pt
profile = simple_c6 / q96-d96 style, as used by the existing MTEB history run
```

Latest MTEB 10 task reference:

```text
run_root = /home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/simple_c6
SAE macro NDCG@10 = 0.48474
BM25+SAE macro NDCG@10 = 0.52603
```

### Qa Recall Gate

Use this profile when reproducing the current Qa hit@100 / hit@50 recall gate
best. This is a Qa-specific retrieval100 checkpoint. It has now been evaluated
on the local 10-task MTEB full-corpus matrix, but it still does not replace the
MTEB/simple_c6 hit/recall baseline.

```text
checkpoint = /home/huoju/leask/runs/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt
label = m6e_capacity_q192d384_step4000
train_run = /home/huoju/leask/runs/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1
gate_eval = /home/huoju/leask/runs/ii42-qa-m6e-capacity-q192d384-gate-eval-v1/eval_summary.json
feature_k = 192
coverage_active = q192/d384
```

Latest MTEB 10-task full-corpus check:

```text
run_root = /home/huoju/leask/runs/mteb-eng-v2-retrieval-qa-m6e-step4000-q192d384-v1
report   = /home/huoju/leask/runs/mteb-eng-v2-retrieval-qa-m6e-step4000-q192d384-v1/_report/m6e_step4000_mteb_hit_recall_summary.md

BM25+SAE macro H@20   = 0.858758
BM25+SAE macro H@100  = 0.930030
BM25+SAE macro R@20   = 0.579091
BM25+SAE macro R@100  = 0.710252
BM25+SAE macro NDCG@10 = 0.540441

vs simple_c6 BM25+SAE:
  dH@20  = -0.004884
  dH@100 = -0.006248
  dR@20  = -0.006957
  dR@100 = -0.011592
  dNDCG@10 = +0.014411
```

Interpretation: M6E step4000 remains the QA recall gate best, but Simple C6
remains the stronger MTEB hit/recall reference. Ranking metrics were computed
for context only and are not the current promotion gate.

#### M6E Recipe Snapshot

M6E 是当前 Qa recall gate best 的训练配方；后续引用
`qa_recall_gate_best_m6e_step4000` 时，应同时理解下面的数据和结构约束。

Checkpoint:

```text
label = m6e_capacity_q192d384_step4000
checkpoint = /home/huoju/leask/runs/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt
train_run = /home/huoju/leask/runs/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1
train_data = /home/huoju/leask/runs/ii42-qa-m6a-recall-bucket-oversample-v1/data/train_weighted
```

Model / serving shape:

```text
input embedding dim = 1024
SAE atoms / n_features = 16384
SAE fixed feature_k = 192
query/doc SAE dictionary = shared
retrieval objective k = 100
coverage / eval active budget = query 192, doc 384
scorer = normalized sparse dot, score_scale 20.0
training = Stage-A from zero, 10000 max steps, batch_size 384, lr 5.0e-5
selected checkpoint = step4000
```

Training data lineage:

```text
M2 large train
  -> M2A noharm repair weighted train
  -> M5E recall-only hard-negative mining
  -> M6A recall-bucket oversample
  -> M6E q192/d384 from-zero training
```

Raw row mix used by M6E:

| component | rows | raw share | effective weight |
| --- | ---: | ---: | ---: |
| M2A old QA base | 87,219 | 72.37% | 84,858.345 |
| M2A new leakage-safe source-doc base | 17,302 | 14.36% | 12,976.500 |
| M6A oversampled recall memory | 16,000 | 13.28% | 96,000.000 |
| total | 120,521 | 100.00% | 193,834.845 |

Effective training pressure after row weights:

| component | effective share |
| --- | ---: |
| old QA base | 43.78% |
| new source-doc base | 6.69% |
| oversampled recall memory | 49.53% |

M2A base rows:

| source | rows |
| --- | ---: |
| old QA / H160 regenerated train | 87,219 |
| new leakage-safe source-doc rows | 17,302 |

Old QA base family distribution:

| family | rows |
| --- | ---: |
| `beir_qa_fact:hotpotqa` | 13,514 |
| `scientific_biomedical_technical:nfcorpus` | 11,571 |
| `c6_continuity:fiqa` | 10,576 |
| `beir_qa_fact:fever` | 10,162 |
| `entity_finance:fiqa` | 9,759 |
| `long_tail_stackexchange:stackexchange-accepted-answer` | 7,302 |
| `argument_failure:nfcorpus` | 5,464 |
| `c6_continuity:nfcorpus` | 5,003 |
| `web_search_weak:msmarco` | 4,826 |
| `noharm_retention:fiqa` | 2,934 |
| `long_tail_stackexchange:stackexchange-duplicate` | 2,642 |
| `c6_continuity:scifact` | 1,493 |
| `noharm_retention:nfcorpus` | 1,388 |
| `noharm_retention:scifact` | 474 |
| `scientific_biomedical_technical:scifact` | 111 |

New source-doc distribution:

| dataset | rows |
| --- | ---: |
| `climate-fever` | 6,000 |
| `nq` | 6,000 |
| `cqadupstack` | 3,657 |
| `trec-covid` | 1,371 |
| `scidocs` | 205 |
| `arguana` | 69 |

Recall-memory construction:

```text
teacher = M5B step9000
filter = teacher positive rank >= 51
raw recall-memory rows = 631
oversampled recall-memory rows = 16000
memory row_weight = 6.0
```

Recall-memory rank buckets:

| teacher positive rank bucket | raw rows | oversampled rows |
| --- | ---: | ---: |
| 51-100 | 425 | 10,770 |
| >100 | 206 | 5,230 |

Top oversampled recall-memory families:

| family | oversampled rows |
| --- | ---: |
| `c6_continuity:fiqa` | 3,765 |
| `beir_qa_fact:hotpotqa` | 3,329 |
| `c6_continuity:nfcorpus` | 1,999 |
| `beir_qa_fact:fever` | 1,729 |
| `long_tail_stackexchange:stackexchange-accepted-answer` | 1,089 |
| `entity_finance:fiqa` | 1,065 |
| `noharm_retention:nfcorpus` | 584 |
| `c6_continuity:scifact` | 560 |
| `long_tail_stackexchange:stackexchange-duplicate` | 533 |
| `noharm_retention:fiqa` | 430 |
| `qa_m2_source_doc:nq` | 408 |
| `noharm_retention:scifact` | 204 |
| `web_search_weak:msmarco` | 152 |
| `argument_failure:nfcorpus` | 77 |
| `qa_m2_source_doc:cqadupstack` | 50 |
| `scientific_biomedical_technical:nfcorpus` | 26 |

Loss / optimization recipe:

```text
weight_coverage_recall = 0.25
weight_coverage_old_pairwise = 0.05
weight_coverage_admission_noharm = 0.03
coverage_admission_margin = 4.0
weight_reconstruction = 0.03
weight_auxk_dead_latent = 0.03125
```

Why q192/d384:

- M6A kept q128/d256 and only oversampled the 631 recall-error rows; it moved
  the right direction but did not beat M5B step9000.
- M6D changed the threshold/admission objective at q128/d256; it still failed
  the two-surface hit@100/hit@50 no-harm gate.
- M6E kept the M6A data and M5D-like recall recipe but raised active sparse
  capacity to q192/d384; multiple checkpoints passed the M5B no-harm gate.
- Larger q224/d448 and q256/d512 smokes later improved hit@50/MRR but hurt
  old-tail hit@100, so q192/d384 is the current empirical sweet spot.

Qa gate result vs previous M5B step9000 recall-best:

```text
M5B step9000 anchor:
  qa_heldout:
    hit@100 = 0.993536055
    hit@50  = 0.973904729
    mrr@20  = 0.707996428
  mix_dev_fullold:
    hit@100 = 0.995468259
    hit@50  = 0.987348914
    mrr@20  = 0.831735194

M6E step4000:
  qa_heldout:
    hit@100 = 0.994892657
    hit@50  = 0.979411066
    mrr@20  = 0.744073689
  mix_dev_fullold:
    hit@100 = 0.995782971
    hit@50  = 0.988104224
    mrr@20  = 0.847821712

Aggregate:
  M6E step4000 avg hit@100 = 0.995337814
  M6E step4000 avg hit@50  = 0.983757645
  M6E step4000 avg mrr@20  = 0.795947701
  min delta hit@100 vs M5B = +0.000314713
  min delta hit@50  vs M5B = +0.000755310
```

## Important Naming Rules

- `M310B` is not the name of the best checkpoint. In the old good BEIR result,
  `M310B` refers to the cached-scaleup / M310-style evaluation surface.
- The checkpoint behind the old good BEIR/M310 surface is `M190`.
- Do not use `ii42-q2-stageb-checkpoints-for-m310b-v1/b5_step1500.pt` as the
  best checkpoint. That was a Q2/B5 checkpoint copy for M310B-style testing and
  has been removed locally to avoid confusion.
- If a future report says “M310B checkpoint”, rewrite it as either:
  - `M190 checkpoint under M310 surface`; or
  - `Q2/B5 checkpoint under M310 surface`;
  depending on the actual `args.checkpoint` recorded in `posting_surface_summary.json`.

## Verification Anchors

Relevant local reports:

```text
docs/research-reports/sae-mteb-m310b-beir-discrepancy-root-cause.zh.md
docs/research-reports/sae-mteb-m190-q80d64-eval-run.zh.md
docs/research-reports/sae-mteb-unified-run-audit-simple-c6-vs-m310b.zh.md
```

Before trusting a run label, always check:

```text
posting_surface_summary.json -> args.checkpoint
```
