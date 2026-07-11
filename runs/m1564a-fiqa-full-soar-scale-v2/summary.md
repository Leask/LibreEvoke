# M1564 SOAR Scale-Mechanism Audit

Decision: **stop_soar_after_scale_audit**.

## Gate

```json
{
  "checks": {
    "centroid_o100_gain": false,
    "centroid_o256_gain": false,
    "error_correlation_reduction": true,
    "mean_best_route_rank_reduction": true,
    "o10_floor": true,
    "official_full_root": true,
    "oracle_o100_gain": false,
    "reads": true,
    "scale_amplification": false,
    "union": true
  },
  "correlation_ratio": 0.06374877446148992,
  "deltas": {
    "dense_overlap_at_10": 0.0004629629629628873,
    "dense_overlap_at_100": 0.004413580246913629,
    "dense_overlap_at_256": 0.005925684799382713,
    "oracle_dense_overlap_at_100": 0.0
  },
  "mean_best_route_rank_ratio": 0.8265364115616263,
  "nfcorpus_o100_gain": 0.02000000000000024,
  "passed": false
}
```

## Official FiQA Matrix

| Source | Policy | O@10 | O@100 | O@256 | Recall@100 | NDCG@10 | MAP@100 | MRR@20 | CUB | Reads |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| centroid_dual | centroid | 0.997222 | 0.989738 | 0.981216 | 0.733148 | 0.399796 | 0.337321 | 0.485030 | 0.896979 | 0.211050 |
| centroid_dual | oracle | 1.000000 | 1.000000 | 0.985050 | 0.733984 | 0.400339 | 0.337638 | 0.485244 | 0.898421 | 0.210820 |
| soar_dual | centroid | 0.997685 | 0.994151 | 0.987142 | 0.732542 | 0.399796 | 0.337276 | 0.485023 | 0.899897 | 0.195289 |
| soar_dual | oracle | 1.000000 | 1.000000 | 0.989354 | 0.733984 | 0.400339 | 0.337638 | 0.485244 | 0.901559 | 0.195149 |

## Geometry

```json
{
  "centroid_dual": {
    "error_correlation": 0.352245908613622,
    "mean_best_route_rank": 24.410787037037036,
    "p95_best_route_rank": 102.0,
    "top1_pair_coverage": 0.17862654320987653,
    "top4_pair_coverage": 0.4191820987654321,
    "top8_pair_coverage": 0.5708641975308641
  },
  "soar_dual": {
    "error_correlation": 0.02245524498319238,
    "mean_best_route_rank": 20.176404320987654,
    "p95_best_route_rank": 83.0,
    "top1_pair_coverage": 0.1753858024691358,
    "top4_pair_coverage": 0.4259567901234568,
    "top8_pair_coverage": 0.5832253086419753
  }
}
```

## Interpretation

The official full corpus does not produce the predeclared scale amplification. Preserve SOAR as a useful geometric finding, but do not train or productize this source.
