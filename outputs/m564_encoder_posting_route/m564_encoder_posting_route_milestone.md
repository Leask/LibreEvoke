# M564 Encoder/Posting Route Milestone

M564 consolidates the route after the M563 DREAM-attention detour.
It uses M551 as the stable BM25-free baseline and checks whether the
current larger encoder/posting route has earned a milestone.

## Current Stable Baseline

- Model family: `M551 shared_locked_support_residual_dream_lite`
- Support: locked dense top128 support
- Residual scale: `0.025`
- Teacher temperature: `0.025`
- Student temperature: `0.050`
- Epochs: `4`
- Teacher pool: `128`
- Random negatives: `128`
- BM25: disabled

## Three-Seed Broad10 Delta Versus Dense Top128 Sparse

| Metric | Mean | Std | Min | Max |
| --- | ---: | ---: | ---: | ---: |
| NDCG@10 | +0.00670 | 0.00277 | +0.00428 | +0.01058 |
| MAP@100 | +0.00652 | 0.00232 | +0.00355 | +0.00922 |
| R@100 | +0.00479 | 0.00165 | +0.00246 | +0.00601 |
| MRR@20 | +0.01080 | 0.00231 | +0.00784 | +0.01347 |
| O@100 | +0.00337 | 0.00061 | +0.00251 | +0.00381 |

## Per-Seed Broad10 Matrix

| Seed | Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 551 | dense_topk128_sparse | 0.50631 | 0.36104 | 0.65816 | 0.59552 | 0.52768 |
| 551 | M551 promoted | 0.51689 | 0.37026 | 0.66407 | 0.60899 | 0.53148 |
| 551 | M551 delta | +0.01058 | +0.00922 | +0.00591 | +0.01347 | +0.00380 |
| 552 | dense_topk128_sparse | 0.49713 | 0.35647 | 0.65734 | 0.58886 | 0.52737 |
| 552 | M551 promoted | 0.50141 | 0.36002 | 0.65980 | 0.59670 | 0.52988 |
| 552 | M551 delta | +0.00428 | +0.00355 | +0.00246 | +0.00784 | +0.00251 |
| 553 | dense_topk128_sparse | 0.50653 | 0.36196 | 0.65578 | 0.61196 | 0.53436 |
| 553 | M551 promoted | 0.51178 | 0.36874 | 0.66179 | 0.62304 | 0.53817 |
| 553 | M551 delta | +0.00525 | +0.00678 | +0.00601 | +0.01108 | +0.00381 |

## M555 Weak-Positive Versus M551 Stable Baseline

| Metric | M551 mean delta | M555 mean delta | M555 - M551 |
| --- | ---: | ---: | ---: |
| NDCG@10 | +0.00670 | +0.00720 | +0.00050 |
| MAP@100 | +0.00652 | +0.00669 | +0.00017 |
| R@100 | +0.00479 | +0.00469 | -0.00011 |
| MRR@20 | +0.01080 | +0.01124 | +0.00044 |
| O@100 | +0.00337 | +0.00381 | +0.00044 |

## M563 DREAM-Attention Detour Status

| Variant | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| M563A true injection | -0.00129 | -0.00088 | +0.00041 | -0.01412 | +0.00125 |
| M563B pairwise | -0.00042 | -0.00071 | +0.00078 | -0.00533 | +0.00151 |
| M563C top1+pairwise | +0.00078 | -0.00050 | -0.00009 | -0.01021 | -0.00150 |
| M563D lowgate+pairwise | -0.00038 | -0.00086 | +0.00063 | -0.00541 | +0.00149 |

## Task Stability

| Metric | Positive tasks | Negative tasks | Worst task | Worst delta |
| --- | ---: | ---: | --- | ---: |
| NDCG@10 | 17 | 13 | Touche2020Retrieval.v3 seed553 | -0.02266 |
| MAP@100 | 20 | 10 | HotpotQAHardNegatives seed552 | -0.01034 |
| R@100 | 17 | 13 | HotpotQAHardNegatives seed552 | -0.01750 |
| MRR@20 | 23 | 7 | CQADupstackUnixRetrieval seed552 | -0.00820 |
| O@100 | 25 | 5 | HotpotQAHardNegatives seed552 | -0.00475 |

## Decision

M551 promoted is the stable BM25-free encoder/posting baseline.
M555 is the current weak-positive M551-family candidate: it improves
NDCG, MAP, MRR, and dense overlap by tiny margins over M551, while
Recall is essentially flat to slightly negative.  This makes M555 a
candidate surface, not a final version.

The M563 DREAM-attention branch is mechanism-positive but not
retrieval-positive, so it should not displace M551/M555.

This is not the final project endpoint because the available shared
task root currently contains only ten materialized tasks.  The next
valid promotion gate is a broader materialized task root or a
separate stronger-judge proof.  Do not spend more work on local
temperature, residual-scale, or pairwise-weight micro-sweeps until
that wider gate exists.
