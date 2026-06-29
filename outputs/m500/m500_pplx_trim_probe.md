# M500 Retrieval-Aware PPLX Trim Probe

M500 tests whether intermediate PPLX representations preserve dense
retrieval geometry and deterministic posting structure.

## Config

- Model: `perplexity-ai/pplx-embed-v1-0.6B`
- Tasks: `FiQA2018`
- Device: `cuda`
- Samples: docs `64`, queries `16`
- Layers: `auto`
- Pools: `mean,last`

## Best Candidate Per Task

| Task | Best | Layers | Pools | Seconds |
| --- | --- | ---: | --- | ---: |
| `FiQA2018` | `layer28_mean` | 29 | `mean,last` | 85.9 |

## Candidate Matrix

| Task | Candidate | Doc Cos | Query Cos | Top100 Overlap | Doc Active J | Query Active J | Score Pearson |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `FiQA2018` | `layer28_mean` | 0.98879 | 0.99921 | 0.98625 | 0.90314 | 0.95164 | 0.99279 |
| `FiQA2018` | `layer28_last` | 0.74882 | 0.53903 | 0.85125 | 0.39915 | 0.25561 | 0.34927 |
| `FiQA2018` | `layer14_mean` | 0.03255 | 0.05721 | 0.81875 | 0.09390 | 0.08887 | 0.25890 |
| `FiQA2018` | `layer21_mean` | 0.05296 | 0.04634 | 0.81000 | 0.13111 | 0.15439 | 0.20912 |
| `FiQA2018` | `layer00_mean` | 0.14503 | 0.25780 | 0.80875 | 0.09339 | 0.10484 | 0.25127 |
| `FiQA2018` | `layer07_mean` | 0.04274 | 0.07414 | 0.80875 | 0.08785 | 0.08318 | 0.26388 |
| `FiQA2018` | `layer21_last` | 0.15291 | 0.08887 | 0.79125 | 0.11674 | 0.07739 | 0.18272 |
| `FiQA2018` | `layer14_last` | 0.02537 | 0.03963 | 0.77500 | 0.06533 | 0.06177 | 0.08698 |
| `FiQA2018` | `layer07_last` | 0.01333 | 0.03919 | 0.77500 | 0.06264 | 0.04925 | 0.13133 |
| `FiQA2018` | `layer00_last` | 0.01827 | 0.04113 | 0.76500 | 0.04222 | 0.05575 | 0.03370 |

## Reading

This probe does not prove that the model can be physically truncated.
It identifies whether intermediate representations are worth turning
into a real layer-trim or structured-prune experiment.
