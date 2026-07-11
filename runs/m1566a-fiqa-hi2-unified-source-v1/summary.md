# M1566 HI2 Unified Source Capacity

Decision: **stop_hi2_unified_source_capacity**.

| Variant | O@10 | O@100 | O@256 | Recall@100 | NDCG@10 | MAP@100 | MRR@20 | CUB | Union | Reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| route1000 | 0.921759 | 0.808503 | 0.702311 | 0.683089 | 0.383019 | 0.322550 | 0.468258 | 0.822706 | 0.017350 | 0.021159 |
| full_term256 | 0.583951 | 0.323873 | 0.223482 | 0.575954 | 0.375539 | 0.309814 | 0.467317 | 0.591570 | 0.004442 | 2.531509 |
| term15_256 | 0.455093 | 0.246713 | 0.170506 | 0.453557 | 0.310819 | 0.256479 | 0.401901 | 0.458058 | 0.004435 | 0.023459 |
| route_full_term256 | 0.956327 | 0.857392 | 0.757409 | 0.721033 | 0.400766 | 0.337479 | 0.486899 | 0.878106 | 0.021788 | 2.552668 |
| route_full_term_oracle256 | 0.997840 | 0.992485 | 0.985448 | 0.731927 | 0.400680 | 0.337622 | 0.485211 | 0.905573 | 0.021788 | 2.552668 |
| route_term15_256 | 0.949383 | 0.843287 | 0.741000 | 0.710759 | 0.395886 | 0.333553 | 0.482150 | 0.862693 | 0.021777 | 0.044619 |
| route_term15_oracle256 | 0.958488 | 0.859645 | 0.763847 | 0.714375 | 0.397032 | 0.334209 | 0.483197 | 0.868109 | 0.021777 | 0.044619 |

## Gate

```json
{
  "checks": {
    "full": {
      "map_ratio": true,
      "mrr_ratio": true,
      "ndcg_ratio": true,
      "o10": false,
      "o100": false,
      "o256": false,
      "reads": false,
      "recall_ratio": true,
      "union": true
    },
    "full_oracle": {
      "o100": true,
      "o256": true,
      "reads": false,
      "union": true
    },
    "term15": {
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
    "term15_oracle": {
      "o100": false,
      "o256": false,
      "reads": true,
      "union": true
    }
  },
  "decision": "stop_hi2_unified_source_capacity",
  "integrity": {
    "route1000_parity": true
  },
  "passed": {
    "full": false,
    "full_oracle": false,
    "term15": false,
    "term15_oracle": false
  }
}
```

## Source Statistics

```json
{
  "full": {
    "dimensions": 75189,
    "max_df_ratio": 0.9273396023456747,
    "postings": 4838599,
    "postings_per_document_mean": 83.94807245220167
  },
  "query_terms": {
    "full": {
      "mean": 10.71141975308642,
      "p95": 17.649999999999977
    },
    "term15": {
      "mean": 10.71141975308642,
      "p95": 17.649999999999977
    }
  },
  "term15": {
    "dimensions": 69003,
    "max_df_ratio": 0.01077414205905826,
    "postings": 862374,
    "postings_per_document_mean": 14.961900135327388,
    "postings_per_document_p95": 15.0
  }
}
```
