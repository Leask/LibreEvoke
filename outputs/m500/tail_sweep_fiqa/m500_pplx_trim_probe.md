# M500 Retrieval-Aware PPLX Trim Probe

M500 tests whether intermediate PPLX representations preserve dense
retrieval geometry and deterministic posting structure.

## Config

- Model: `perplexity-ai/pplx-embed-v1-0.6B`
- Tasks: `FiQA2018`
- Device: `cuda`
- Samples: docs `256`, queries `64`
- Layers: `22,23,24,25,26,27,28`
- Pools: `mean`

## Best Candidate Per Task

| Task | Best | Layers | Pools | Seconds |
| --- | --- | ---: | --- | ---: |
| `FiQA2018` | `layer28_mean` | 29 | `mean` | 133.5 |

## Candidate Matrix

| Task | Candidate | Doc Cos | Query Cos | top100 Overlap | Doc Active J | Query Active J | Score Pearson |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `FiQA2018` | `layer28_mean` | 0.98721 | 0.99934 | 0.97141 | 0.90640 | 0.95512 | 0.99189 |
| `FiQA2018` | `layer26_mean` | 0.18142 | 0.19492 | 0.51734 | 0.28443 | 0.38036 | 0.35159 |
| `FiQA2018` | `layer27_mean` | 0.19675 | 0.22521 | 0.51484 | 0.29044 | 0.45827 | 0.34253 |
| `FiQA2018` | `layer22_mean` | 0.08362 | 0.07267 | 0.49875 | 0.16135 | 0.19376 | 0.26252 |
| `FiQA2018` | `layer25_mean` | 0.14024 | 0.14552 | 0.49578 | 0.22942 | 0.30548 | 0.32781 |
| `FiQA2018` | `layer24_mean` | 0.11516 | 0.11135 | 0.48594 | 0.18939 | 0.24885 | 0.30385 |
| `FiQA2018` | `layer23_mean` | 0.09281 | 0.08740 | 0.48281 | 0.16269 | 0.21009 | 0.27920 |

## Reading

This probe does not prove that the model can be physically truncated.
It identifies whether intermediate representations are worth turning
into a real layer-trim or structured-prune experiment.
