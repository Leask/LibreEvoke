# M1556 Boundary Action Observability

Decision: **stop_boundary_guard_training**.

Qrels-derived deltas define gain/harm labels only.  All model inputs
are available from the native query, semantic boundary, and lexical
candidate surface before relevance is known.

- Rows: `586`
- Labels: `{'harm': 28, 'gain': 558}`

| Model | OOF AUC | OOF AP | Gain kept | Harm kept |
| --- | ---: | ---: | ---: | ---: |
| `linear` | 0.7956 | 0.2521 | 0.8996 | 0.4643 |
| `shallow_nonlinear` | 0.8043 | 0.1716 | 0.9695 | 0.7500 |

## LODO folds

| Model | Held out | AUC | Gain kept | Harm kept | Harm count |
| --- | --- | ---: | ---: | ---: | ---: |
| `linear` | `arguana` | 0.5000 | 0.0000 | 0.5000 | 2 |
| `linear` | `cqadupstack` | 0.8010 | 1.0000 | 1.0000 | 5 |
| `linear` | `fiqa` | 0.9375 | 0.6875 | 0.0000 | 1 |
| `linear` | `nfcorpus` | 0.7153 | 0.7778 | 0.5000 | 8 |
| `linear` | `quora` | 0.0000 | 0.9600 | 0.0000 | 0 |
| `linear` | `scidocs` | 0.7479 | 0.7059 | 0.2857 | 7 |
| `linear` | `scifact` | 0.0000 | 0.8000 | 0.0000 | 0 |
| `linear` | `trec-covid` | 0.5179 | 0.5357 | 0.2500 | 4 |
| `linear` | `webis-touche2020` | 0.9500 | 0.7000 | 0.0000 | 1 |
| `shallow_nonlinear` | `arguana` | 0.0000 | 1.0000 | 1.0000 | 2 |
| `shallow_nonlinear` | `cqadupstack` | 0.7790 | 1.0000 | 1.0000 | 5 |
| `shallow_nonlinear` | `fiqa` | 0.8750 | 0.8750 | 0.0000 | 1 |
| `shallow_nonlinear` | `nfcorpus` | 0.6852 | 0.9815 | 0.8750 | 8 |
| `shallow_nonlinear` | `quora` | 0.0000 | 0.9950 | 0.0000 | 0 |
| `shallow_nonlinear` | `scidocs` | 0.7059 | 0.7059 | 0.2857 | 7 |
| `shallow_nonlinear` | `scifact` | 0.0000 | 1.0000 | 0.0000 | 0 |
| `shallow_nonlinear` | `trec-covid` | 0.3839 | 0.9286 | 1.0000 | 4 |
| `shallow_nonlinear` | `webis-touche2020` | 0.9000 | 0.9500 | 1.0000 | 1 |

## Gate

A full observability audit is allowed only when held-out AUC is at
least 0.70,
at least half of gains survive, no more than 25% of harms survive,
and the arguana holdout accepts zero harmful actions.
This qrels-labeled classifier is diagnostic only and cannot be
promoted.  A passing result may authorize a separate qrels-free
teacher/source experiment.
