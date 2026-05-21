# SAE M80-A2 Sparse Preservation Report

Date: 2026-05-21

Status: active implementation. The A2 harness is implemented and smoke-tested,
but the first sparse checkpoints are not yet promotable.

## Summary

M80-A2 starts after the current M80-A1 dense checkpoint:

```text
/home/huoju/leask/runs/m80-a1-snowflake-last2-truncate768-lr5e6-e2-savebest/trainable_dense_student.best.pt
```

The A2 objective is not BM25+SAE product ranking. It is a narrower sparse-tax
question:

```text
Can hard TopK SAE atoms preserve the A1 dense candidate ranking with low loss?
```

The implemented script is:

```text
scripts/research_sae_m80_sparse_preservation.py
```

It does the following:

- loads the M80-A1 dense checkpoint;
- encodes candidate-set documents and queries into dense student vectors;
- trains a `TopKSAE` over the dense vectors;
- adds candidate-set dense-teacher KL so sparse scores preserve dense ranking;
- evaluates dense vs sparse candidate metrics and reports sparse tax.

## Harness Smoke

Run:

```text
m80-a2-sparse-preservation-smoke-l256-k16
latent_dims = 256
active_dims = 16
epochs = 1
train_rows = 32
eval_rows = 32
```

Result:

| Source | Recall@10 | MRR | NDCG@10 |
| --- | ---: | ---: | ---: |
| dense | 0.5431 | 0.8840 | 0.7869 |
| sparse | 0.5126 | 0.7388 | 0.6936 |

Sparse tax:

| Metric | Sparse - dense |
| --- | ---: |
| Recall@10 | -0.0305 |
| MRR | -0.1452 |
| NDCG@10 | -0.0933 |

This validates the path, but it is far below the sparse-tax gate.

## First Medium Run

Run:

```text
m80-a2-sparse-preservation-l2048-k32-e5
latent_dims = 2048
active_dims = 32
epochs = 5
train_rows = 367
eval_rows = 73
candidate_kl_weight = 0.20
```

Result:

| Source | Recall@10 | MRR | NDCG@10 |
| --- | ---: | ---: | ---: |
| dense | 0.5844 | 0.8859 | 0.8357 |
| sparse | 0.4988 | 0.7695 | 0.7214 |

Sparse tax:

| Metric | Sparse - dense |
| --- | ---: |
| Recall@10 | -0.0856 |
| MRR | -0.1164 |
| NDCG@10 | -0.1143 |

Source-family detail:

| Family | Source | Recall@10 | MRR | NDCG@10 |
| --- | --- | ---: | ---: | ---: |
| BEIR current eval surface | dense | 0.5190 | 0.8638 | 0.7980 |
| BEIR current eval surface | sparse | 0.4140 | 0.7374 | 0.6803 |
| broad generated query surface | dense | 0.6781 | 0.9175 | 0.8899 |
| broad generated query surface | sparse | 0.6204 | 0.8154 | 0.7804 |

## Current Interpretation

The A2 implementation is functioning, but the first capacity is not enough.
The failure mode is not document reconstruction; reconstruction loss is already
small. The issue is sparse ranking preservation: MRR and NDCG drop too much.

Immediate next test:

```text
m80-a2-sparse-preservation-l4096-k64-kl1-e15
latent_dims = 4096
active_dims = 64
candidate_kl_weight = 1.0
```

## Capacity And Scoring Diagnostics

### 4096/k64 normalized sparse score

Run:

```text
m80-a2-sparse-preservation-l4096-k64-kl1-e15
latent_dims = 4096
active_dims = 64
candidate_kl_weight = 1.0
score = normalized sparse dot
```

Result:

| Source | Recall@10 | MRR | NDCG@10 |
| --- | ---: | ---: | ---: |
| dense | 0.5844 | 0.8859 | 0.8357 |
| sparse | 0.5530 | 0.7933 | 0.7568 |

Sparse tax:

| Metric | Sparse - dense |
| --- | ---: |
| Recall@10 | -0.0314 |
| MRR | -0.0926 |
| NDCG@10 | -0.0789 |

This materially improves Recall@10 tax but still loses too much top-rank
quality.

### 4096/k128 normalized sparse score

Run:

```text
m80-a2-sparse-preservation-l4096-k128-kl1-e15
latent_dims = 4096
active_dims = 128
candidate_kl_weight = 1.0
score = normalized sparse dot
```

Result:

| Source | Recall@10 | MRR | NDCG@10 |
| --- | ---: | ---: | ---: |
| dense | 0.5844 | 0.8859 | 0.8357 |
| sparse | 0.5552 | 0.8111 | 0.7646 |

Sparse tax:

| Metric | Sparse - dense |
| --- | ---: |
| Recall@10 | -0.0292 |
| MRR | -0.0747 |
| NDCG@10 | -0.0711 |

Increasing active budget helps, but does not close the ranking tax.

### 4096/k128 raw sparse score

Run:

```text
m80-a2-sparse-preservation-l4096-k128-kl1-e15-rawscore
latent_dims = 4096
active_dims = 128
candidate_kl_weight = 1.0
score = raw sparse dot
```

Result:

| Source | Recall@10 | MRR | NDCG@10 |
| --- | ---: | ---: | ---: |
| dense | 0.5844 | 0.8859 | 0.8357 |
| sparse | 0.5416 | 0.7241 | 0.7070 |

Sparse tax:

| Metric | Sparse - dense |
| --- | ---: |
| Recall@10 | -0.0428 |
| MRR | -0.1617 |
| NDCG@10 | -0.1288 |

Raw sparse dot is worse. Normalized sparse dot remains the better first scoring
surface.

## Current Interpretation After A2 Diagnostics

Capacity and candidate KL help recall, but hard TopK still loses too much
top-rank ordering. If the active 8192/k128 run does not materially reduce
MRR/NDCG tax, the next code change should be soft/differentiable TopK or a
learned sparse score calibration head, not simply more epochs on the same hard
TopK objective.

### 8192/k128 normalized sparse score

Run:

```text
m80-a2-sparse-preservation-l8192-k128-kl1-e15
latent_dims = 8192
active_dims = 128
candidate_kl_weight = 1.0
score = normalized sparse dot
```

Result:

| Source | Recall@10 | MRR | NDCG@10 |
| --- | ---: | ---: | ---: |
| dense | 0.5844 | 0.8859 | 0.8357 |
| sparse | 0.5690 | 0.8117 | 0.7778 |

Sparse tax:

| Metric | Sparse - dense |
| --- | ---: |
| Recall@10 | -0.0154 |
| MRR | -0.0742 |
| NDCG@10 | -0.0580 |

8192/k128 nearly closes Recall@10, but top-rank quality remains weak on BEIR
current-surface rows.

### 8192/k256 normalized sparse score

Run:

```text
m80-a2-sparse-preservation-l8192-k256-kl1-e15
latent_dims = 8192
active_dims = 256
candidate_kl_weight = 1.0
score = normalized sparse dot
```

Result:

| Source | Recall@10 | MRR | NDCG@10 |
| --- | ---: | ---: | ---: |
| dense | 0.5844 | 0.8859 | 0.8357 |
| sparse | 0.5661 | 0.8296 | 0.7981 |

Sparse tax:

| Metric | Sparse - dense |
| --- | ---: |
| Recall@10 | -0.0182 |
| MRR | -0.0563 |
| NDCG@10 | -0.0376 |

This is the best A2 result so far, but k256 is expensive and still does not
meet the sparse-tax gate. It is useful evidence, not a promoted sparse model.

## A2 Next Direction

The next A2 implementation should not be another scalar sweep over the same
shared hard-TopK SAE. The useful options are:

- query/document asymmetric sparse encoders that share the same latent
  coordinate space but do not force query and document text through identical
  encoder weights;
- soft or straight-through TopK training, with hard TopK retained for export;
- sparse score calibration tied to candidate KL, if asymmetric encoders still
  leave top-rank tax.

The immediate preferred direction is asymmetric query/document sparse
preservation, because the current failures are strongest on query-side
top-rank ordering rather than Recall@10 coverage.

## Asymmetric Encoder Probe

Run:

```text
m80-a2-asym-l4096-q128-d256-kl1-e15
latent_dims = 4096
active_query_dims = 128
active_doc_dims = 256
candidate_kl_weight = 1.0
```

Result:

| Source | Recall@10 | MRR | NDCG@10 |
| --- | ---: | ---: | ---: |
| dense | 0.5844 | 0.8859 | 0.8357 |
| sparse | 0.4961 | 0.6727 | 0.6511 |

Sparse tax:

| Metric | Sparse - dense |
| --- | ---: |
| Recall@10 | -0.0882 |
| MRR | -0.2131 |
| NDCG@10 | -0.1846 |

Decision:

```text
naive asymmetric encoders are parked
```

This version starts query and document SAE encoders independently. That breaks
latent coordinate alignment, and candidate KL alone is not enough to align the
two spaces on the current M80-A0 V0 surface. If asymmetric sparse preservation
is reopened, it should use shared initialization, tied decoder/atoms, or an
explicit coordinate-alignment loss.

## Revised Next Direction

The best current A2 evidence is shared 8192/k256 hard TopK. It nearly closes
Recall@10 but still loses too much MRR/NDCG and uses a large active budget.

The next implementation should therefore be one of:

- shared encoder plus query-side adapter/gate, initialized from the shared SAE
  rather than independently random query/doc encoders;
- soft or straight-through TopK training with hard TopK export;
- explicit score/rank calibration loss over the top few positions.

Do not continue naive asymmetric training without an alignment mechanism.
