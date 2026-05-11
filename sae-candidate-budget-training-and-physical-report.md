# SAE Candidate-Budget Training and Physical Simulation Report

Date: 2026-05-11

## Scope

This phase extends the incremental candidate-budget gate in four directions:

1. train a query encoder with the same candidate-budget gate used at export;
2. evaluate train/export consistency on all current benchmark corpora;
3. add an impact-ordered MaxScore-style physical simulator;
4. compare physical traversal for the original baseline and budget-gated
   query latents.

This is still a research prototype. It does not change the native extension.

## New Scripts

```text
scripts/research_sae_candidate_budget_train.py
scripts/research_sae_impact_ordered_sim.py
```

`research_sae_candidate_budget_train.py` keeps the document SAE fixed, trains a
query encoder with dense top-k teacher distributions, and uses the incremental
candidate-budget gate both during query-teacher training and final query
latent export.

`research_sae_impact_ordered_sim.py` is an approximate MaxScore-style
candidate-generation simulator. It traverses SAE postings by impact and stops
when a global unseen-impact bound drops below the current top-k threshold. This
is not an exact WAND implementation, but it is a useful physical-layer pressure
test.

## Candidate-Budget-Aware Training

Configuration:

```text
candidate_budget_weight: 0.010
epochs: 3
learning_rate: 2e-5
teacher_sample_k: 32
pseudo_fraction: 0.10
base run: baseline_dcost10_mask999
datasets: scifact, scidocs, nfcorpus, arguana, fiqa
```

Aggregate result:

| Path | Direct R@100 | Direct MRR@20 | Unified R@100 | Unified MRR@20 | SAE candidates | SAE postings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| post-training gate | `0.9242` | `0.7709` | `0.9308` | `0.7669` | `1249.2` | `2930.6` |
| trained query encoder | `0.9227` | `0.7484` | `0.9255` | `0.7559` | `1142.9` | `2481.6` |

Per dataset:

| Dataset | Path | Unified R@100 | Unified MRR@20 | SAE candidates | SAE postings |
| --- | --- | ---: | ---: | ---: | ---: |
| `arguana` | post-training gate | `1.0000` | `0.5496` | `745.4` | `1385.6` |
| `arguana` | trained query encoder | `1.0000` | `0.5684` | `659.5` | `1145.3` |
| `fiqa` | post-training gate | `0.9800` | `0.7643` | `1619.0` | `4278.5` |
| `fiqa` | trained query encoder | `0.9675` | `0.7419` | `1586.0` | `3767.7` |
| `nfcorpus` | post-training gate | `0.7520` | `0.8570` | `1960.3` | `5490.9` |
| `nfcorpus` | trained query encoder | `0.7461` | `0.8325` | `1918.8` | `4921.7` |
| `scidocs` | post-training gate | `0.9220` | `0.7860` | `938.6` | `1746.2` |
| `scidocs` | trained query encoder | `0.9140` | `0.7673` | `764.3` | `1296.3` |
| `scifact` | post-training gate | `1.0000` | `0.8776` | `982.5` | `1751.8` |
| `scifact` | trained query encoder | `1.0000` | `0.8695` | `785.9` | `1277.0` |

Interpretation:

```text
the training loop learns cheaper query latents.
the current teacher loss sacrifices ranking quality.
post-training candidate-budget gate remains the better default.
training-aware integration is promising but not solved.
```

The direct failure mode is held-out ranking quality. The model can reduce
postings, but dense-teacher KL alone over the budget-gated sparse scores pulls
the query encoder away from the stronger original document-SAE query geometry.

The next training attempt should add a retention term:

```text
loss =
    dense_teacher_kl
    + alpha * preserve_original_budget_gated_scores
    + beta * qrel_positive_margin
    + gamma * activation_l1
```

The qrel margin is important because dense teacher lists alone can optimize for
teacher-neighborhood smoothness while weakening task-specific relevant hits.

## Impact-Ordered Physical Simulation

I compared the original baseline query latents against the post-training
candidate-budget `0.010` query latents.

Five-dataset aggregate:

| Path | Recall@100 | MRR@20 | Postings touched | Touch ratio | Candidate docs |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | `0.9262` | `0.7685` | `2786.0` | `0.889` | `0.609` |
| candidate-budget `0.010` | `0.9252` | `0.7709` | `2605.2` | `0.893` | `0.580` |

Dataset summary for candidate-budget `0.010`:

| Dataset | Recall@100 | MRR@20 | Postings touched | Candidate docs |
| --- | ---: | ---: | ---: | ---: |
| `arguana` | `1.0000` | `0.5967` | `1202.7` | `0.338` |
| `fiqa` | `0.9630` | `0.8211` | `3475.9` | `0.706` |
| `nfcorpus` | `0.7510` | `0.8213` | `5107.4` | `0.937` |
| `scidocs` | `0.9120` | `0.8174` | `1608.0` | `0.443` |
| `scifact` | `1.0000` | `0.7982` | `1632.1` | `0.473` |

Interpretation:

```text
candidate-budget query gating improves physical candidate coverage.
impact-ordered traversal still touches most available postings.
NFCorpus remains the hardest physical-index case.
better query gates alone will not create a fast native index.
```

The key systems result is that `candidate_budget_weight=0.010` reduces average
postings touched while preserving average quality. The limitation is that the
touch ratio stays near `0.89`, which is too high for the final native-index
goal.

## Current Direction

The strongest current path is:

```text
baseline document SAE
+ post-training incremental query candidate-budget gate
+ future retention-aware query distillation
+ future block/impact-max physical pruning
```

Do not replace the current post-training gate with the trained query encoder
yet. The next productive iteration is not another plain dense-teacher training
run. It should explicitly preserve the original strong query geometry while
learning cheaper query selections.
