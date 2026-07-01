# M528 Raw Denseout Route Gate

M528 evaluates a frozen text path with no LoRA/head training:

```text
text -> PPLX AutoModel mean dense -> support=dense -> posting route
```

## Config

- Tasks: `ArguAna, FiQA2018, SCIDOCS, TRECCOVID`
- Route doc limit: `4096`
- Prefixes: `['128', '160', '192', '224']`
- Model revision: `2c4d510dd4a732063c31a0f70193e35067b51fd8`

## Macro Route Metrics

| Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Dense O@100 | Cand R@100 | Touch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `route_subset_materialized_dense` | 0.48043 | 0.66173 | 0.53335 | 0.25565 | 0.99809 | 1.00000 | 1.00000 |
| `route_subset_teacher_row_int8_dense` | 0.48032 | 0.66040 | 0.53348 | 0.25556 | 1.00000 | 1.00000 | 1.00000 |
| `m528_raw_denseout_candidates_p160` | 0.47697 | 0.66179 | 0.52316 | 0.24940 | 0.93141 | 0.99676 | 0.93624 |
| `m528_raw_denseout_candidates_p192` | 0.47697 | 0.66180 | 0.52316 | 0.24942 | 0.93220 | 0.99836 | 0.95538 |
| `m528_raw_denseout_candidates_p224` | 0.47697 | 0.66175 | 0.52316 | 0.24939 | 0.93261 | 0.99906 | 0.96798 |
| `m528_raw_denseout_candidates_p128` | 0.47695 | 0.66172 | 0.52316 | 0.24932 | 0.93010 | 0.99350 | 0.90563 |
| `m506_structural_candidates_p224` | 0.47681 | 0.66176 | 0.52316 | 0.24945 | 0.93085 | 0.99566 | 0.96316 |
| `m506_structural_candidates_p192` | 0.47674 | 0.66194 | 0.52316 | 0.24950 | 0.92981 | 0.99308 | 0.94991 |
| `m506_structural_candidates_p128` | 0.47668 | 0.66254 | 0.52335 | 0.24932 | 0.92039 | 0.97676 | 0.89803 |
| `m506_structural_candidates_p160` | 0.47650 | 0.66391 | 0.52316 | 0.24951 | 0.92749 | 0.98847 | 0.93017 |

## Representation Diagnostics

| Task | Doc Dense Cos | Query Dense Cos | Doc Support Cos | Query Support Cos | Doc Active Jaccard | Query Active Jaccard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ArguAna` | 0.99295 | 0.97364 | 0.99295 | 0.97364 | 0.90519 | 0.72183 |
| `FiQA2018` | 0.98530 | 0.91389 | 0.98530 | 0.91389 | 0.88211 | 0.53360 |
| `SCIDOCS` | 0.99276 | 0.90014 | 0.99276 | 0.90014 | 0.90053 | 0.50283 |
| `TRECCOVID` | 0.98333 | 0.92736 | 0.98333 | 0.92736 | 0.82055 | 0.56574 |

## Training

`{'adapter': 'none', 'dense_head': 'identity', 'posting_head': 'identity', 'trainable_parameters': 0}`
