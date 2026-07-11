# M1565 Fixed-Budget Route Frontier

Decision: **stop_corpus_route_source_capacity**.

## Surface

- Documents: 57638
- Queries: 648
- Routes: 3603
- Basis SHA-256: `46c2a0fe2b0b453c91d7bf40cecbab3e3c2bcbc02289ee88fd05400a91e4f9ee`

## Frontier

| Budget | Policy | O@10 | O@100 | O@256 | Recall@100 | NDCG@10 | MAP@100 | MRR@20 | CUB | Reads | Probes |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | centroid | 0.771451 | 0.534136 | 0.381498 | 0.601778 | 0.346717 | 0.292509 | 0.428231 | 0.640981 | 0.005005 | 7.41 |
| 256 | oracle | 0.804321 | 0.604074 | 0.393862 | 0.613058 | 0.355210 | 0.297592 | 0.438496 | 0.651884 | 0.004874 | 9.88 |
| 512 | centroid | 0.861420 | 0.682361 | 0.543138 | 0.649963 | 0.366565 | 0.307940 | 0.450751 | 0.728708 | 0.010415 | 14.64 |
| 512 | oracle | 0.903086 | 0.784645 | 0.550275 | 0.676488 | 0.377456 | 0.316699 | 0.462616 | 0.755516 | 0.009917 | 18.09 |
| 1000 | centroid | 0.921759 | 0.808503 | 0.702311 | 0.683089 | 0.383019 | 0.322550 | 0.468258 | 0.822706 | 0.021159 | 29.41 |
| 1000 | oracle | 0.968519 | 0.933225 | 0.698085 | 0.714086 | 0.394805 | 0.331988 | 0.479564 | 0.839381 | 0.019772 | 30.86 |
| 2048 | centroid | 0.969907 | 0.906235 | 0.842683 | 0.720558 | 0.397244 | 0.334942 | 0.481697 | 0.866777 | 0.045015 | 62.81 |
| 2048 | oracle | 0.997994 | 0.997562 | 0.855155 | 0.733470 | 0.400541 | 0.337819 | 0.485501 | 0.883619 | 0.043694 | 61.38 |
| 8646 | centroid | 0.997222 | 0.989738 | 0.981216 | 0.733148 | 0.399796 | 0.337321 | 0.485030 | 0.896979 | 0.211050 | 298.45 |
| 8646 | oracle | 1.000000 | 1.000000 | 0.985050 | 0.733984 | 0.400339 | 0.337638 | 0.485244 | 0.898421 | 0.210820 | 298.16 |

## Gate

```json
{
  "decision": "stop_corpus_route_source_capacity",
  "deterministic_1000": {
    "map_ratio": false,
    "mrr_ratio": false,
    "ndcg_ratio": false,
    "o10": false,
    "o100": false,
    "o256": false,
    "recall_ratio": false
  },
  "deterministic_2048": {
    "map_ratio": false,
    "mrr_ratio": false,
    "ndcg_ratio": false,
    "o10": false,
    "o100": false,
    "o256": false,
    "recall_ratio": true
  },
  "integrity": {
    "anchor_parity": true,
    "budget_1000": true,
    "official_full_root": true,
    "reads_1000": true
  },
  "oracle_1000": {
    "o100": false,
    "o256": false
  },
  "oracle_2048": {
    "o100": true,
    "o256": false
  },
  "passed": false
}
```

## M1564 Anchor Parity

```json
{
  "fields": {
    "centroid.dense_overlap_at_10": 0.0,
    "centroid.dense_overlap_at_100": 0.0,
    "centroid.dense_overlap_at_256": 0.0,
    "centroid.posting_read_ratio_mean": 0.0,
    "centroid.quality.candidate_upper_bound": 0.0,
    "centroid.quality.map_at_100": 0.0,
    "centroid.quality.mrr_at_20": 0.0,
    "centroid.quality.ndcg_at_10": 0.0,
    "centroid.quality.recall_at_100": 0.0,
    "centroid.quality.touched_upper_bound": 0.0,
    "centroid.raw_union_ratio_mean": 0.0,
    "centroid.route_probes_mean": 0.0,
    "oracle.dense_overlap_at_10": 0.0,
    "oracle.dense_overlap_at_100": 0.0,
    "oracle.dense_overlap_at_256": 0.0,
    "oracle.posting_read_ratio_mean": 0.0,
    "oracle.quality.candidate_upper_bound": 0.0,
    "oracle.quality.map_at_100": 0.0,
    "oracle.quality.mrr_at_20": 0.0,
    "oracle.quality.ndcg_at_10": 0.0,
    "oracle.quality.recall_at_100": 0.0,
    "oracle.quality.touched_upper_bound": 0.0,
    "oracle.raw_union_ratio_mean": 0.0,
    "oracle.route_probes_mean": 0.0
  },
  "maximum_absolute_delta": 0.0
}
```
