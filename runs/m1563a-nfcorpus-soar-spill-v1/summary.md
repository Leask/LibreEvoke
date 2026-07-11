# M1563 SOAR Spilled-Route Audit

Decision: **stop_soar_assignment_geometry**.

## Gate

```json
{
  "passed": false,
  "rows": [
    {
      "checks": {
        "centroid_o100_gain": false,
        "error_correlation_reduction": true,
        "mean_best_route_rank_reduction": false,
        "o10_floor": true,
        "o256_floor": true,
        "oracle_o100_gain": false,
        "reads": true,
        "union": true
      },
      "correlation_ratio": 0.35163737748161983,
      "dataset": "nfcorpus",
      "deltas": {
        "dense_overlap_at_10": 0.01200000000000001,
        "dense_overlap_at_100": 0.02000000000000024,
        "dense_overlap_at_256": 0.015273437499999931,
        "oracle_dense_overlap_at_100": 0.019000000000000128
      },
      "mean_best_route_rank_ratio": 0.9611350301802373,
      "passed": false
    }
  ]
}
```

## Matrix

| Dataset | Source | Policy | O@10 | O@100 | O@256 | Recall@100 | NDCG@10 | CUB | Reads |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| nfcorpus | centroid_dual | centroid | 0.851000 | 0.644300 | 0.490156 | 0.355283 | 0.455250 | 0.492528 | 0.172981 |
| nfcorpus | centroid_dual | oracle | 0.865000 | 0.734400 | 0.526094 | 0.332412 | 0.434107 | 0.465342 | 0.168580 |
| nfcorpus | soar_dual | centroid | 0.863000 | 0.664300 | 0.505430 | 0.345336 | 0.444219 | 0.495643 | 0.167126 |
| nfcorpus | soar_dual | oracle | 0.881000 | 0.753400 | 0.533711 | 0.345540 | 0.442362 | 0.491684 | 0.166205 |

## Geometry

```json
{
  "nfcorpus": {
    "centroid_dual": {
      "error_correlation": 0.29801966155928594,
      "mean_best_route_rank": 9.4764,
      "p95_best_route_rank": 34.0,
      "top1_pair_coverage": 0.171,
      "top4_pair_coverage": 0.4766,
      "top8_pair_coverage": 0.6596
    },
    "soar_dual": {
      "error_correlation": 0.10479485222866722,
      "mean_best_route_rank": 9.1081,
      "p95_best_route_rank": 33.0,
      "top1_pair_coverage": 0.1761,
      "top4_pair_coverage": 0.483,
      "top8_pair_coverage": 0.6673
    }
  }
}
```

## Interpretation

SOAR did not produce the predeclared residual-decorrelation and route-rank improvement on this embedding surface.
