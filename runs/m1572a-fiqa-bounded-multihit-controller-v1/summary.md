# M1572 Bounded Multi-Hit Controller

Decision: **stop_lsh_and_single_hop_semantic_sources**.

## Result

```json
{
  "dense_overlap_at_10": 0.2868827160493827,
  "dense_overlap_at_100": 0.1749074074074074,
  "dense_overlap_at_256": 0.1414086612654321,
  "posting_read_ratio_mean": 0.2999930601339394,
  "posting_read_ratio_p95": 0.2999930601339394,
  "quality": {
    "candidate_upper_bound": 0.25948555474018437,
    "map_at_100": 0.16512993606292176,
    "mrr_at_20": 0.30131581929146717,
    "ndcg_at_10": 0.20936429394221678,
    "recall_at_100": 0.2538755911441097,
    "touched_upper_bound": 0.2597427563862749
  },
  "raw_union_ratio_mean": 0.021791179430236996,
  "raw_union_ratio_p95": 0.021791179430236996,
  "rerank_ratio_mean": 0.021791179430236996,
  "rerank_ratio_p95": 0.021791179430236996,
  "route_probes_mean": 70.79166666666667,
  "route_probes_p95": 160.0
}
```

## Diagnostics

```json
{
  "maximum_collision_count": 4.493827160493828,
  "observed_document_ratio": 0.26222412425958697,
  "observed_documents": 15114.074074074075,
  "selected_collision_mean": 2.147391287253283,
  "selected_collision_min": 1.992283950617284,
  "selected_collision_p95": 2.981867283950617,
  "table_count_valid": true
}
```

## Gate

```json
{
  "capacity": {
    "cub": false,
    "o10": false,
    "o100": false,
    "o256": false,
    "recall": false,
    "route1000_o100_gain": false,
    "route1000_o256_gain": false
  },
  "decision": "stop_lsh_and_single_hop_semantic_sources",
  "integrity": {
    "candidate_count": true,
    "read_budget": true,
    "table_count": true
  }
}
```
