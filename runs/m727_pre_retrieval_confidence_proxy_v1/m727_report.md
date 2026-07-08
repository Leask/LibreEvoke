# M727 Pre-Retrieval Confidence Proxy

M727 trains a pre-retrieval model to approximate the M726 dense-only oracle gate.  The proxy target is dense-overlap safety, not qrels.

## Training

- Train rows: 839
- Eval rows: 496
- Train positive share: 0.202622
- Eval positive share: 0.143145
- Train AUC: 0.969454
- Eval AUC: 0.569876
- Threshold: 0.585678

## Gate Replay

| Gate | Accepted | dNDCG@10 | dMAP@100 | dR@100 | dMRR@20 | dO@100 | dO@256 | dCUB | dSupport cos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `oracle_o100_dense_all_nonneg` | 0.180 | +0.000068 | +0.000001 | +0.000009 | +0.000000 | +0.001880 | +0.000083 | -0.000004 | -0.000001 |
| `proxy_all` | 0.168 | +0.000068 | +0.000004 | -0.000003 | +0.000000 | +0.001150 | +0.000061 | -0.000001 | -0.000000 |
| `proxy_eval_only` | 0.047 | +0.000000 | -0.000004 | +0.000000 | +0.000000 | +0.000113 | +0.000013 | +0.000000 | -0.000000 |

## Interpretation

M727 does not find a deployable pre-retrieval proxy for the M726 oracle gate.  The pair-interaction route remains diagnostic only.
