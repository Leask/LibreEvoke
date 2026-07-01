# M528 Raw Denseout Route Gate

M528 evaluates a frozen text path with no LoRA/head training:

```text
text -> PPLX AutoModel mean dense -> support=dense -> posting route
```

## Config

- Tasks: `FiQA2018`
- Route doc limit: `4096`
- Prefixes: `['224']`
- Model revision: `2c4d510dd4a732063c31a0f70193e35067b51fd8`

## Macro Route Metrics

| Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Dense O@100 | Cand R@100 | Touch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `route_subset_teacher_row_int8_dense` | 0.47062 | 0.85703 | 0.56380 | 0.41763 | 1.00000 | 1.00000 | 1.00000 |
| `route_subset_materialized_dense` | 0.47054 | 0.86224 | 0.56380 | 0.41764 | 0.99797 | 1.00000 | 1.00000 |
| `m506_structural_candidates_p224` | 0.46704 | 0.87786 | 0.57153 | 0.41681 | 0.95188 | 0.99984 | 0.99572 |
| `m528_raw_denseout_candidates_p224` | 0.46704 | 0.87786 | 0.57153 | 0.41681 | 0.95188 | 1.00000 | 0.99297 |

## Representation Diagnostics

| Task | Doc Dense Cos | Query Dense Cos | Doc Support Cos | Query Support Cos | Doc Active Jaccard | Query Active Jaccard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `FiQA2018` | 0.98555 | 0.91389 | 0.98555 | 0.91389 | 0.88291 | 0.53360 |

## Training

`{'adapter': 'none', 'dense_head': 'identity', 'posting_head': 'identity', 'trainable_parameters': 0}`
