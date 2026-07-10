# M1553 P1 Single-Index Protected Tail

Decision: **authorize_full_shared15_single_index**.

Semantic and lexical candidates use the same model-backed P1 index regclass on every row.

| Dataset | Policy | NDCG@10 | MAP@100 | R@100 | MRR@20 | CUB | O@10 | O@100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| nfcorpus | p1_semantic | 0.272408 | 0.118020 | 0.266389 | 0.465003 | 0.340952 | 1.000000 | 1.000000 |
| nfcorpus | same_index_lexical | 0.307079 | 0.137543 | 0.234309 | 0.515993 | 0.284866 | 0.212384 | 0.165201 |
| nfcorpus | unified_append | 0.272408 | 0.118020 | 0.266389 | 0.465003 | 0.371822 | 1.000000 | 1.000000 |
| nfcorpus | unified_protected99 | 0.272408 | 0.118330 | 0.279988 | 0.465003 | 0.371822 | 1.000000 | 0.990062 |
| scifact | p1_semantic | 0.643097 | 0.614619 | 0.897667 | 0.623941 | 0.924333 | 1.000000 | 1.000000 |
| scifact | same_index_lexical | 0.663931 | 0.626833 | 0.882556 | 0.634838 | 0.925556 | 0.280667 | 0.219000 |
| scifact | unified_append | 0.643097 | 0.614619 | 0.897667 | 0.623941 | 0.956000 | 1.000000 | 1.000000 |
| scifact | unified_protected99 | 0.643097 | 0.614786 | 0.912667 | 0.623941 | 0.956000 | 1.000000 | 0.990000 |
| fiqa | p1_semantic | 0.437835 | 0.373415 | 0.696602 | 0.530897 | 0.747488 | 1.000000 | 1.000000 |
| fiqa | same_index_lexical | 0.231073 | 0.183892 | 0.510764 | 0.292597 | 0.600087 | 0.150926 | 0.149985 |
| fiqa | unified_append | 0.437835 | 0.373415 | 0.696602 | 0.530897 | 0.788763 | 1.000000 | 1.000000 |
| fiqa | unified_protected99 | 0.437835 | 0.373589 | 0.706542 | 0.530897 | 0.788763 | 1.000000 | 0.990015 |

## Gate

- Passed: `True`
- Macro delta: `{'candidate_upper_bound': 0.034603927738749096, 'map_at_100': 0.00021690830433634956, 'mrr_at_20': 0.0, 'ndcg_at_10': 0.0, 'recall_at_100': 0.012846804363425113}`
- Dataset harms: `[]`
