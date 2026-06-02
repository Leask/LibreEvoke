# M160A Broad Neutral Stage-A Results Report

Date: 2026-06-02

## Scope

M160A is a corrective Stage-A dense-distillation run. It starts from random
initialization and uses a broad source-balanced PPLX manifest instead of the
BEIR-only M150 Stage-A execution surface.

This report records the completed primary run. It is a Stage-A milestone, not
a BM25+SAE product promotion result.

## Primary Run

```text
run_name: bm25sae-m160a-pplx16384k96-stagea-v1
host: spark / huoju@100.123.2.95
output: /home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-v1
manifest: /home/huoju/leask/runs/m160a-broad-neutral-manifest
clearml_project: psql_bm25s_sae/M160
```

Final training state:

| Metric | Value |
| --- | ---: |
| Steps | `269,040` |
| Epochs | `2` |
| Examples | `103,311,067` |
| Final mode | `straight_through` |
| Final tau | `0.35` |
| Final loss | `0.06669` |
| Final neighbor overlap | `0.8534` |
| Elapsed | `29,119 s` |
| Throughput | `9.24 steps/s` |

Artifacts:

| Artifact | Path |
| --- | --- |
| latest checkpoint | `/home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-v1/bm25sae_stagea_latest.pt` |
| objective-selected checkpoint | `/home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-v1/bm25sae_stagea_best.pt` |
| summary | `/home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-v1/bm25sae_stagea_summary.json` |
| events | `/home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-v1/events.jsonl` |

## Data Actually Used

The final summary confirms the intended broad neutral surface was used. Total
source-count examples include repeated exposure from the source-weighted
manifest.

| Source group | Examples |
| --- | ---: |
| BEIR corpus/query examples | `75,057,816` |
| Neutral Wikipedia examples | `9,600,000` |
| Neutral arXiv examples | `9,560,512` |
| Neutral PubMed examples | `9,531,648` |
| Other neutral/proxy examples | `2,820,078` |

The important correction versus M150 is that Wikipedia, arXiv, and PubMed were
not just planned; they were actually consumed by the training loop.

## Candidate Eval Readout

The candidate eval is a small continuity surface. It is useful for trend
diagnosis but is not the final Stage-A gate.

Final checkpoint:

| Row | Hit@10 | Hit@20 | MRR@10 | MRR@20 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | `0.5384` | `0.6061` | `0.3903` | `0.3951` |
| Dense | `0.6298` | `0.6817` | `0.4639` | `0.4677` |
| M160A latest | `0.5926` | `0.6648` | `0.4354` | `0.4400` |

Best observed candidate-ranking point during the run:

| Step | Hit@20 | MRR@10 | MRR@20 | Mode |
| ---: | ---: | ---: | ---: | --- |
| `257250` | `0.6749` | `0.4437` | `0.4483` | `straight_through` |

Best observed candidate-admission point:

| Step | Hit@20 | MRR@10 | MRR@20 | Mode |
| ---: | ---: | ---: | ---: | --- |
| `250` | `0.7201` | `0.4252` | `0.4314` | `soft` |

## Interpretation

M160A clearly beats BM25 on candidate admission and ranking, and it narrows the
gap to dense. The final checkpoint is still not dense-equivalent:

| Metric | Dense | M160A latest | Gap |
| --- | ---: | ---: | ---: |
| Hit@20 | `0.6817` | `0.6648` | `-0.0169` |
| MRR@10 | `0.4639` | `0.4354` | `-0.0285` |
| MRR@20 | `0.4677` | `0.4400` | `-0.0277` |

The late `straight_through` phase improved top-rank metrics. The last 50k
steps still showed ranking gains, so the run does not look fully saturated.
However, candidate admission and top-rank ranking are not optimized by the same
checkpoint: early soft checkpoints had stronger Hit@20, while late
straight-through checkpoints had stronger MRR.

## Decision

Primary M160A is saved as a milestone, but Stage A is not closed.

Next action:

1. Start an explicit continuation from `bm25sae_stagea_latest.pt`.
2. Run a bounded `30k-50k` step continuation under a new run name.
3. Stop if MRR@10/MRR@20 plateau for `20k-30k` steps or if Hit@20 degrades
   materially below `0.66`.
4. After continuation, run the formal Stage-A gate over latest/objective-best
   checkpoints and compare against M130/M150.

The first continuation launch was stopped after `750` steps because the default
schedule restarted from `soft/tau ~= 1.0`. A valid continuation must preserve
the late-stage shape:

```text
lr: 5e-5
mode: straight_through from step 1
tau: 0.35 -> 0.25
max_steps: 50000
```

## Corrected Continuation

The corrected continuation is running under a separate run name:

```text
run_name: bm25sae-m160a-pplx16384k96-stagea-cont-e3-v1
host: spark / huoju@100.123.2.95
output: /home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-cont-e3-v1
clearml_task: http://100.116.110.26:8080/projects/9cd355b16f5c48e49c9aa5aff5f013e0/experiments/61f0d0d3050349d8980d9d1ebf755a97/output/log
```

The first event confirms that the corrected run resumes in the intended
late-stage shape instead of restarting the soft schedule:

```text
step: 1
mode: straight_through
tau: 0.349998
lr: 5e-5
```
