# M326 Dense-Teacher Admission Scorer Report

## Status

M326 is active. The first valid dense-teacher run shows a real admission
signal, but it is not promoted yet because top-rank metrics are still too
close to M323 and MAP/MRR are not consistently better.

The active follow-up is M326B: keep dense-teacher admission supervision, but
add an explicit qrel-preserving constraint for dense-teacher false positives.

## Baseline Surface

All numbers below use the same seed-1050 heldout split on `nfcorpus`,
`scifact`, and `fiqa`.

| Surface | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: |
| Exact dense teacher | 0.7433 | 0.6152 | 0.5330 | 0.4464 |
| M323 df<=0.25 best | 0.6642 | 0.5485 | 0.4536 | 0.3663 |
| M324 df<=0.25 best | 0.6337 | 0.5236 | 0.4294 | 0.3531 |
| M325 df<=0.25 best | 0.6488 | 0.5131 | 0.4325 | 0.3436 |

The promotion target is still the exact dense teacher gap. M323 is the
local scorer baseline; M324/M325 are useful negative controls.

## Data Corrections

Two issues were found and fixed before trusting M326 results.

1. The first dense-teacher export used PostgreSQL document ids with the
   `beir15:<dataset>:d:` prefix, while M322/M323 scorer surfaces use raw
   BEIR document ids. This produced zero teacher overlap. The exporter now
   normalizes ids back to raw BEIR ids.

2. The first teacher JSON covered only heldout queries. That is valid for
   diagnostics, but it gives no teacher supervision to training examples.
   The valid M326 training teacher is now exported with `split=all`.

After both fixes, the teacher overlap is healthy:

| Variant | Dataset | Teacher query rate | Avg teacher docs in pool |
| --- | --- | ---: | ---: |
| df<=0.25 | fiqa | 1.0000 | 61.17 |
| df<=0.25 | nfcorpus | 1.0000 | 63.28 |
| df<=0.25 | scifact | 1.0000 | 90.76 |
| df<=0.50 | fiqa | 1.0000 | 67.37 |
| df<=0.50 | nfcorpus | 1.0000 | 66.73 |
| df<=0.50 | scifact | 1.0000 | 98.10 |

This means the current failure mode is not candidate admission coverage. The
candidate pool already contains dense-neighborhood evidence; the remaining
issue is scoring and qrel/top-rank calibration.

## M326A Result

M326A used the valid all-query dense teacher with listwise KL:

- `teacher_weight=0.25`
- `teacher_temperature=0.12`
- `candidate_k=160`
- `datasets=nfcorpus,scifact,fiqa`

| Surface | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: |
| M323 df<=0.25 best | 0.6642 | 0.5485 | 0.4536 | 0.3663 |
| M326A df<=0.25 best | 0.6731 | 0.5485 | 0.4542 | 0.3659 |
| M323 df<=0.50 best | 0.6605 | 0.5517 | 0.4557 | 0.3614 |
| M326A df<=0.50 best | 0.6758 | 0.5471 | 0.4588 | 0.3660 |

Interpretation:

- Dense-teacher supervision improves admission and NDCG.
- MAP/MRR do not move enough, and MRR can regress.
- The next step must preserve qrel positives against dense-near false
  positives instead of simply increasing teacher KL.

## M326B Active Canary

M326B adds a false-positive loss for dense-teacher positives that are not
qrel positives:

- `teacher_weight=0.20`
- `teacher_false_positive_weight=0.30`
- `teacher_false_positive_margin=0.03`
- same datasets, checkpoint, seed, split, and candidate surface as M326A.

Run path:

`/home/huoju/leask/runs/ii42-m326-dense-teacher-all-scorer-fp-v1`

Result:

| Surface | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: |
| M323 df<=0.25 best | 0.6642 | 0.5485 | 0.4536 | 0.3663 |
| M326A df<=0.25 best | 0.6731 | 0.5485 | 0.4542 | 0.3659 |
| M326B df<=0.25 epoch20 | 0.6803 | 0.5533 | 0.4593 | 0.3690 |
| M323 df<=0.50 best | 0.6605 | 0.5517 | 0.4557 | 0.3614 |
| M326A df<=0.50 best | 0.6758 | 0.5471 | 0.4588 | 0.3660 |
| M326B df<=0.50 epoch40 | 0.6773 | 0.5566 | 0.4588 | 0.3650 |
| M326B tw0.15/fp0.30 df<=0.25 epoch20 | 0.6777 | 0.5571 | 0.4620 | 0.3724 |
| M326B tw0.15/fp0.50 df<=0.25 epoch20 | 0.6764 | 0.5560 | 0.4629 | 0.3729 |

M326B improves all four metrics over M323 on `df<=0.25`. The `df<=0.50`
variant has the highest MRR, but the best balanced checkpoint is currently
`tw0.15/fp0.30` with `df<=0.25` epoch 20 because it improves MRR, NDCG, and
MAP while keeping almost all of the recall gain.

The `tw0.15/fp0.50` row slightly improves NDCG/MAP, but it gives up more
Recall and MRR. That is not a clear promotion over `tw0.15/fp0.30` for a
retrieval admission scorer.

Later epochs regress for both variants. This confirms that the false-positive
constraint is useful, but the scorer overfits quickly. Any follow-up should
keep early-stopping and avoid increasing epochs.

Expected decision:

- Stop the local sweep here. `tw0.15/fp0.30 df<=0.25 epoch20` is the current
  balanced canary winner.
- Before expanding, add candidate/example caching. The current runner caches
  atom surfaces, but repeated scorer sweeps still spend too much time
  rebuilding lexical/atom candidate examples.
- Next model step: expand the winning configuration to one or two additional
  canary datasets only after the example-cache path is in place.
- Do not expand to larger datasets until this canary surface has a stable
  winner.

## Current Decision

M326B is the current best candidate-pool scorer on the seed-1050 canary. It is
not promoted to broad evaluation yet, but it is strong enough to justify a
small local sweep and then an expansion canary if the sweep confirms the gain.

## Candidate Cache Follow-Up

The scorer runner now supports `--candidate-cache-dir`. This cache stores the
frozen lexical and atom candidate surface after doc/query atoms have been
pooled:

- BM25 rankings and scores.
- Pruned atom rankings and scores for each DF ratio.
- Candidate costs and DF diagnostics.
- Candidate cache config covering data-file stats, checkpoint stats,
  active-k, candidate-k, BM25 parameters, and DF ratios.

Smoke validation on `nfcorpus`:

1. First run wrote the cache:
   `wrote candidate cache dataset=nfcorpus`.
2. Second run loaded the cache:
   `load candidate cache dataset=nfcorpus`.
3. The smoke metrics matched between both runs.

This does not change model behavior. It only removes repeated candidate
surface construction from scorer-loss sweeps. The next expansion should use
this cache path by default.
