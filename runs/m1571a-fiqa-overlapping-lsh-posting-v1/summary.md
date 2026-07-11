# M1571 Overlapping Cosine-LSH Posting

Decision: **stop_m1571_integrity_failure**.

## Source

```json
{
  "collision": {
    "top100_radius0_coverage": 0.30791666666666667,
    "top100_radius1_coverage": 0.8679320987654321,
    "top100_radius2_coverage": 0.9966203703703703,
    "top10_radius0_coverage": 0.39753086419753086,
    "top10_radius1_coverage": 0.9236111111111112,
    "top10_radius2_coverage": 0.9987654320987654,
    "top256_radius0_coverage": 0.27713276427469136,
    "top256_radius1_coverage": 0.8411096643518519,
    "top256_radius2_coverage": 0.9949423707561729
  },
  "key_space": 65536,
  "max_df_ratio": 0.1077414205905826,
  "max_key_load": 6210,
  "mean_nonempty_key_load": 36.00546597430992,
  "nonempty_keys": 25613,
  "normalized_load_entropy": 0.8098816250342562,
  "p95_nonempty_key_load": 138.0,
  "postings": 922208,
  "postings_per_document": 16
}
```

## Frontier

```json
{
  "1000": {
    "dense_overlap_at_10": 0.0896604938271605,
    "dense_overlap_at_100": 0.06299382716049383,
    "dense_overlap_at_256": 0.05457899305555555,
    "posting_read_ratio_mean": 0.017425730581547925,
    "posting_read_ratio_p95": 0.017557861133280128,
    "quality": {
      "candidate_upper_bound": 0.06940144474866697,
      "map_at_100": 0.05024578641192514,
      "mrr_at_20": 0.10302801757480119,
      "ndcg_at_10": 0.0640523885343052,
      "recall_at_100": 0.06637932540710319,
      "touched_upper_bound": 0.06940144474866697
    },
    "raw_union_ratio_mean": 0.017349665151462575,
    "raw_union_ratio_p95": 0.017349665151462575,
    "rerank_ratio_mean": 0.017349665151462575,
    "rerank_ratio_p95": 0.017349665151462575,
    "route_probes_mean": 5.162037037037037,
    "route_probes_p95": 14.0
  },
  "1256": {
    "dense_overlap_at_10": 0.11049382716049384,
    "dense_overlap_at_100": 0.07771604938271605,
    "dense_overlap_at_256": 0.06756968557098765,
    "posting_read_ratio_mean": 0.021920391596936005,
    "posting_read_ratio_p95": 0.022103473402963324,
    "quality": {
      "candidate_upper_bound": 0.08417951647118313,
      "map_at_100": 0.061788286088418916,
      "mrr_at_20": 0.1240236700884849,
      "ndcg_at_10": 0.07813187479573569,
      "recall_at_100": 0.08115739712961935,
      "touched_upper_bound": 0.08417951647118313
    },
    "raw_union_ratio_mean": 0.021791179430236996,
    "raw_union_ratio_p95": 0.021791179430236996,
    "rerank_ratio_mean": 0.021791179430236996,
    "rerank_ratio_p95": 0.021791179430236996,
    "route_probes_mean": 6.006172839506172,
    "route_probes_p95": 14.0
  },
  "2048": {
    "dense_overlap_at_10": 0.16898148148148148,
    "dense_overlap_at_100": 0.12171296296296297,
    "dense_overlap_at_256": 0.10646339699074074,
    "posting_read_ratio_mean": 0.035926149758025716,
    "posting_read_ratio_p95": 0.036341476109511085,
    "quality": {
      "candidate_upper_bound": 0.13013354529558233,
      "map_at_100": 0.08954271297312186,
      "mrr_at_20": 0.17520843417153328,
      "ndcg_at_10": 0.11385955066730072,
      "recall_at_100": 0.1260311790404383,
      "touched_upper_bound": 0.13013354529558233
    },
    "raw_union_ratio_mean": 0.03553211423019536,
    "raw_union_ratio_p95": 0.03553211423019536,
    "rerank_ratio_mean": 0.03553211423019536,
    "rerank_ratio_p95": 0.03553211423019536,
    "route_probes_mean": 8.530864197530864,
    "route_probes_p95": 21.0
  }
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
  "decision": "stop_m1571_integrity_failure",
  "integrity": {
    "candidate_counts": true,
    "max_df": false,
    "mean_read_budget": true,
    "p95_probe_budget": true,
    "p95_read_budget": true,
    "posting_count": true,
    "postings_per_document": true
  }
}
```
