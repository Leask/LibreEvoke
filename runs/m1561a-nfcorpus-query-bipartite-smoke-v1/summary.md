# M1561 Query-Document Route Source Audit

Decision: **stop_degree2_bipartite_route_capacity**.

## Gates

- parity: `True`
- capacity: `False`
- held-out transfer: `False`

## Held-Out Split Matrix

| Dataset | Seed | Source | Policy | O@10 | O@100 | O@256 | Recall@100 | NDCG@10 | CUB | Reads |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| nfcorpus | 1561 | centroid_dual | centroid | 0.852000 | 0.641400 | 0.489531 | 0.301085 | 0.429832 | 0.449368 | 0.171827 |
| nfcorpus | 1561 | centroid_dual | oracle | 0.858000 | 0.728800 | 0.521328 | 0.281685 | 0.414295 | 0.435838 | 0.169200 |
| nfcorpus | 1561 | train_bipartite_dual | centroid | 0.814000 | 0.604400 | 0.455547 | 0.306964 | 0.434707 | 0.444000 | 0.162821 |
| nfcorpus | 1561 | train_bipartite_dual | oracle | 0.834000 | 0.717800 | 0.508047 | 0.273462 | 0.406567 | 0.390191 | 0.162336 |
| nfcorpus | 1561 | all_query_bipartite_dual | centroid | 0.942000 | 0.673000 | 0.506797 | 0.323187 | 0.441277 | 0.469685 | 0.166612 |
| nfcorpus | 1561 | all_query_bipartite_dual | oracle | 0.952000 | 0.776400 | 0.549297 | 0.297956 | 0.435647 | 0.412265 | 0.165565 |
| nfcorpus | 2561 | centroid_dual | centroid | 0.858000 | 0.652800 | 0.493281 | 0.334271 | 0.479832 | 0.492432 | 0.173233 |
| nfcorpus | 2561 | centroid_dual | oracle | 0.890000 | 0.737000 | 0.525000 | 0.327100 | 0.466038 | 0.482594 | 0.168599 |
| nfcorpus | 2561 | train_bipartite_dual | centroid | 0.828000 | 0.589800 | 0.447031 | 0.330446 | 0.475250 | 0.486579 | 0.161590 |
| nfcorpus | 2561 | train_bipartite_dual | oracle | 0.880000 | 0.702400 | 0.495391 | 0.348800 | 0.475902 | 0.479263 | 0.160184 |
| nfcorpus | 2561 | all_query_bipartite_dual | centroid | 0.934000 | 0.665000 | 0.496641 | 0.358932 | 0.480759 | 0.523260 | 0.166311 |
| nfcorpus | 2561 | all_query_bipartite_dual | oracle | 0.960000 | 0.761800 | 0.538984 | 0.337039 | 0.478221 | 0.477032 | 0.163849 |
| nfcorpus | 3561 | centroid_dual | centroid | 0.836000 | 0.623200 | 0.476797 | 0.349078 | 0.416188 | 0.476975 | 0.171876 |
| nfcorpus | 3561 | centroid_dual | oracle | 0.840000 | 0.718200 | 0.515000 | 0.325649 | 0.394621 | 0.442183 | 0.167164 |
| nfcorpus | 3561 | train_bipartite_dual | centroid | 0.800000 | 0.579200 | 0.445312 | 0.335394 | 0.409816 | 0.458031 | 0.161503 |
| nfcorpus | 3561 | train_bipartite_dual | oracle | 0.852000 | 0.698800 | 0.495312 | 0.327766 | 0.408451 | 0.447320 | 0.161192 |
| nfcorpus | 3561 | all_query_bipartite_dual | centroid | 0.942000 | 0.652000 | 0.492578 | 0.385409 | 0.425321 | 0.511533 | 0.165972 |
| nfcorpus | 3561 | all_query_bipartite_dual | oracle | 0.950000 | 0.748800 | 0.532109 | 0.357105 | 0.421463 | 0.468378 | 0.165090 |

## Gate Details

```json
{
  "capacity": {
    "passed": false,
    "rows": [
      {
        "checks": {
          "centroid_o100_gain": false,
          "cost": true,
          "o10_floor": true,
          "o256_floor": true,
          "oracle_o100_gain": false
        },
        "dataset": "nfcorpus",
        "deltas": {
          "dense_overlap_at_10": 0.09066666666666674,
          "dense_overlap_at_100": 0.0242,
          "dense_overlap_at_256": 0.012135416666666676,
          "oracle_dense_overlap_at_100": 0.03433333333333333
        },
        "passed": false
      }
    ]
  },
  "heldout_transfer": {
    "passed": false,
    "rows": [
      {
        "checks": {
          "cost": true,
          "edge_coverage_at_4_gain": false,
          "every_split_o100_gain": false,
          "mean_o100_gain": false,
          "o10_floor": false,
          "o256_floor": false
        },
        "dataset": "nfcorpus",
        "deltas": {
          "dense_overlap_at_10": -0.03466666666666662,
          "dense_overlap_at_100": -0.04800000000000001,
          "dense_overlap_at_256": -0.037239583333333326
        },
        "edge_coverage_at_4_gain": -0.042799999999999984,
        "passed": false,
        "split_o100_deltas": [
          -0.03700000000000003,
          -0.06300000000000006,
          -0.04399999999999993
        ]
      }
    ]
  }
}
```

## Interpretation

Even transductive query-document edges cannot produce the predeclared access gain with two route postings per document. Do not scale data or train a compiler on this source.
