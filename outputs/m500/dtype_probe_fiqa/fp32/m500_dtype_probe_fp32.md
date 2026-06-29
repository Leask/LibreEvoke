# M500 Retrieval-Aware PPLX Trim Probe

M500 tests whether intermediate PPLX representations preserve dense
retrieval geometry and deterministic posting structure.

## Config

- Model: `perplexity-ai/pplx-embed-v1-0.6B`
- Tasks: `FiQA2018`
- Device: `cuda`
- Samples: docs `256`, queries `64`
- Layers: `28`
- Pools: `mean`

## Best Candidate Per Task

| Task | Best | Layers | Pools | Seconds |
| --- | --- | ---: | --- | ---: |
| `FiQA2018` | `layer28_mean` | 29 | `mean` | 128.8 |

## Candidate Matrix

| Task | Candidate | Doc Cos | Query Cos | top100 Overlap | Doc Active J | Query Active J | Score Pearson |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `FiQA2018` | `layer28_mean` | 0.98719 | 0.99925 | 0.96984 | 0.91375 | 0.95743 | 0.99464 |

## Reading

This probe does not prove that the model can be physically truncated.
It identifies whether intermediate representations are worth turning
into a real layer-trim or structured-prune experiment.
