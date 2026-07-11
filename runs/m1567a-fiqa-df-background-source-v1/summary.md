# M1567 DF-Bounded Background Source

Decision: **stop_df_background_source_capacity**.

| Variant | O@10 | O@100 | O@256 | Recall@100 | NDCG@10 | MAP@100 | MRR@20 | CUB | Union | Reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| route1000 | 0.921759 | 0.808503 | 0.702311 | 0.683089 | 0.383019 | 0.322550 | 0.468258 | 0.822706 | 0.017350 | 0.021159 |
| df_term256 | 0.323130 | 0.167737 | 0.133339 | 0.357221 | 0.262005 | 0.221330 | 0.327328 | 0.357736 | 0.002902 | 0.005512 |
| route_df_term256 | 0.941358 | 0.831173 | 0.725682 | 0.706666 | 0.394592 | 0.332574 | 0.480059 | 0.853090 | 0.020068 | 0.026671 |
| route_df_term_oracle256 | 0.944290 | 0.835216 | 0.730788 | 0.709367 | 0.396469 | 0.333821 | 0.480969 | 0.856820 | 0.020068 | 0.026671 |

## Gate

```json
{
  "decision": "stop_df_background_source_capacity",
  "deployable": {
    "map_ratio": false,
    "mrr_ratio": false,
    "ndcg_ratio": false,
    "o10": false,
    "o100": false,
    "o256": false,
    "reads": true,
    "recall_ratio": false,
    "union": true
  },
  "integrity": {
    "route1000_parity": true
  },
  "oracle": {
    "o100": false,
    "o256": false,
    "reads": true,
    "union": true
  }
}
```

## Source Statistics

```json
{
  "declared_max_df_ratio": 0.0078125,
  "dimensions": 73718,
  "max_df_ratio": 0.007807349318158159,
  "postings": 1039564,
  "postings_per_document_mean": 18.036087303515043,
  "query_terms_mean": 10.71141975308642,
  "query_terms_p95": 17.649999999999977
}
```
