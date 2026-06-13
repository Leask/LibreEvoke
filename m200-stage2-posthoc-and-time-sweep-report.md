# M200 Stage2 Post-hoc and Time Sweep Report

Date: 2026-06-12

Source result:

```text
/home/huoju/leask/runs/m200/m200-b0-a2-pae-v1/pae_combined/geometry_matrix.md
```

Plan:

```text
new-pre-train-plan-stage2.md
```

## Runs

### P1 no-retrain diagnostics

Command:

```bash
scripts/run_m200_stage2_posthoc_sweep_local.sh
```

Artifacts:

```text
session: m200_stage2_posthoc_sweep_v1
log:     /home/huoju/leask/logs/m200-stage2-posthoc-sweep-v1.log
output:  /home/huoju/leask/runs/m200/m200-stage2-posthoc-sweep-v1
report:  /home/huoju/leask/runs/m200/m200-stage2-posthoc-sweep-v1/m200_stage2_posthoc_sweep.md
json:    /home/huoju/leask/runs/m200/m200-stage2-posthoc-sweep-v1/m200_stage2_posthoc_sweep.json
```

Scope:

```text
checkpoints:
  m200_v2_latest
  m200_b0_a2_seed207
  m200_b0_a2_seed208

sweeps:
  max_df_ratio = 0.12, 0.10, 0.08, 0.06, 0.04, 0.03
  idf_alpha = 0.00, 0.25, 0.50, 0.75, 1.00
  query high-DF prune = 0%, 5%, 10%, 20%
```

### P2 feasible checkpoint-time sweep

Command:

```bash
scripts/run_m200_stage2_time_sweep_local.sh
```

Artifacts:

```text
session: m200_stage2_time_sweep_v1
log:     /home/huoju/leask/logs/m200-stage2-time-sweep-v1.log
output:  /home/huoju/leask/runs/m200/m200-stage2-time-sweep-v1
report:  /home/huoju/leask/runs/m200/m200-stage2-time-sweep-v1/m200_stage2_posthoc_sweep.md
json:    /home/huoju/leask/runs/m200/m200-stage2-time-sweep-v1/m200_stage2_posthoc_sweep.json
```

Scope:

```text
checkpoints:
  m200_v2_latest
  m200_b0_a2_seed207_5k_best
  m200_b0_a2_seed207_5k_latest

fixed profile:
  max_df_ratio = 0.12
  doc_active_k = 96
  query_active_k = 96
```

The requested 2.5k/10k/15k/20k time sweep is not fully recoverable from existing files. Training runs only retained `best.pt` and overwritten `latest.pt`; no step-named checkpoints were found. The `seed207-5k best.pt` checkpoint is also not a true 5k endpoint: its `best_event.step` is 1. The true 5k endpoint is `seed207-5k latest.pt`.

## P1 Results

### Iso-cost rows

| Checkpoint | Sweep | Config | MRR@20 | R@100 | SAE hit@1000 | Postings | Accum | Dense preserved | Margin | Gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `m200_v2_latest` | df cap | df=0.12 | 0.5229 | 0.6838 | 0.8975 | 744,753 | 316,502 | 0.8106 | 0.1510 | pass |
| `m200_b0_a2_seed207` | df cap | df=0.04 | 0.4990 | 0.6649 | 0.9030 | 612,634 | 329,215 | 0.8029 | 0.1013 | fail |
| `m200_b0_a2_seed208` | idf/prune | df=0.12, prune=10% | 0.5185 | 0.6739 | 0.9075 | 784,470 | 367,430 | 0.8190 | 0.1185 | fail |

### Best retrieval rows

| Checkpoint | Sweep | Config | MRR@20 | R@100 | SAE hit@1000 | Postings | Accum | Dense preserved | Margin | Gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `m200_v2_latest` | df cap | df=0.12 | 0.5229 | 0.6838 | 0.8975 | 744,753 | 316,502 | 0.8106 | 0.1510 | pass |
| `m200_b0_a2_seed207` | idf/prune | idf=0.25, prune=0% | 0.5252 | 0.6862 | 0.9100 | 1,175,081 | 444,847 | 0.8374 | 0.2021 | fail |
| `m200_b0_a2_seed208` | df cap | df=0.12 | 0.5259 | 0.6881 | 0.9140 | 1,178,605 | 445,858 | 0.8414 | 0.1364 | fail |

Interpretation:

```text
Raw A2 still wins retrieval and dense-positive preservation, but only at ~1.58x postings and ~1.41x accumulator entries.
When A2 is brought near baseline cost, retrieval drops below baseline and margin remains below baseline.
IDF score downweight can improve contribution margin without pruning, but it does not reduce scan cost.
Query high-DF pruning reduces postings, but retrieval and margin do not remain competitive.
```

## P2 Results

| Checkpoint | Meaning | MRR@20 | R@100 | SAE R@100 | SAE hit@1000 | Postings | Accum | Dense preserved | Margin | Gate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `m200_v2_latest` | baseline | 0.5226 | 0.6839 | 0.6852 | 0.8975 | 744,753 | 316,502 | 0.8106 | 0.1509 | pass |
| `m200_b0_a2_seed207_5k_best` | selection best, actually step 1 | 0.5210 | 0.6569 | 0.6409 | 0.8520 | 463,683 | 305,337 | 0.7569 | 0.1334 | fail |
| `m200_b0_a2_seed207_5k_latest` | true 5k endpoint | 0.5017 | 0.6708 | 0.6579 | 0.8890 | 1,300,987 | 464,446 | 0.7897 | 0.1315 | fail |

Interpretation:

```text
There is no recoverable early Pareto checkpoint among existing A2 files.
The low-cost 5k best is an undertrained step-1 checkpoint and loses retrieval/coverage.
The true 5k endpoint already has worse retrieval and worse fanout than baseline.
```

## Decision

Raw `B0 + A2 balanced` remains:

```text
retrieval proxy: positive
GSQ/deep coverage: positive
P2/fanout: fail
SSC margin: fail under raw scoring; partly recoverable by IDF score only
endpoint readiness: fail
```

Do not expand raw A2, do not promote raw A2 as Stage-A endpoint, and do not send raw A2 into Stage-B except as a diagnostic upper bound.

Do not launch the A2-F training matrix from this state with the current training code. The existing train script only has batch-level fanout loss; it does not implement the plan's required train-time controls:

```text
document DF EMA cap
query scan-cost loss
top-mass/concentration proxy
high-DF value penalty
IDF-aware TopK selection
step checkpoint persistence
```

The next implementation step should be train-time fanout-aware A2-F support plus persistent step checkpoints. After that, rerun a small A2-F matrix and select by hard P2 gate before any Stage-B smoke.
