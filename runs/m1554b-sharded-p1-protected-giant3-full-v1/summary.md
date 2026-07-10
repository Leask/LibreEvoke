# M1554 Sharded P1 Protected Tail

Decision: **promote_sharded_giant3_evidence**.

| Dataset | Policy | NDCG@10 | MAP@100 | R@100 | MRR@20 | CUB | O@10 | O@100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| climate-fever | p1_semantic | 0.316941 | 0.247571 | 0.573366 | 0.433371 | 0.630890 | 1.000000 | 1.000000 |
| climate-fever | unified_append | 0.316941 | 0.247571 | 0.573366 | 0.433371 | 0.656732 | 1.000000 | 1.000000 |
| climate-fever | unified_protected99 | 0.316941 | 0.247704 | 0.581173 | 0.433371 | 0.656732 | 1.000000 | 0.990026 |
| dbpedia-entity | p1_semantic | 0.305783 | 0.169771 | 0.332024 | 0.644276 | 0.400033 | 1.000000 | 1.000000 |
| dbpedia-entity | unified_append | 0.305783 | 0.169771 | 0.332024 | 0.644276 | 0.512545 | 1.000000 | 1.000000 |
| dbpedia-entity | unified_protected99 | 0.305783 | 0.170762 | 0.359900 | 0.644276 | 0.512545 | 1.000000 | 0.990000 |
| nq | p1_semantic | 0.480965 | 0.423250 | 0.774913 | 0.446975 | 0.788818 | 1.000000 | 1.000000 |
| nq | unified_append | 0.480965 | 0.423250 | 0.774913 | 0.446975 | 0.879876 | 1.000000 | 1.000000 |
| nq | unified_protected99 | 0.480965 | 0.423583 | 0.804196 | 0.446975 | 0.879876 | 1.000000 | 0.990009 |

## Gate

- Passed: `True`
- Macro delta: `{'candidate_upper_bound': 0.07647044950066728, 'map_at_100': 0.0004858619100437389, 'mrr_at_20': 0.0, 'ndcg_at_10': 0.0, 'recall_at_100': 0.02165501006764292}`
- Dataset harms: `[]`
