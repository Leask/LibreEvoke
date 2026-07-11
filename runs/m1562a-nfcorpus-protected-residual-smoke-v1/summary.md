# M1562 Protected Query-Residual Route Audit

Decision: **stop_query_bipartite_route_teacher**.

## Gates

- parity: `True`
- capacity: `False`
- held-out transfer: `False`

## Held-Out Matrix

| Dataset | Seed | Source | Policy | O@10 | O@100 | O@256 | Recall@100 | NDCG@10 | Reads |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| nfcorpus | 1562 | centroid_dual | centroid | 0.828000 | 0.635000 | 0.482891 | 0.337636 | 0.401356 | 0.171643 |
| nfcorpus | 1562 | centroid_dual | oracle | 0.848000 | 0.721000 | 0.515156 | 0.307700 | 0.376868 | 0.168366 |
| nfcorpus | 1562 | centroid_triple | centroid | 0.826000 | 0.629000 | 0.470234 | 0.362041 | 0.398000 | 0.176238 |
| nfcorpus | 1562 | centroid_triple | oracle | 0.858000 | 0.715400 | 0.515703 | 0.357951 | 0.402255 | 0.171556 |
| nfcorpus | 1562 | train_protected_triple | centroid | 0.802000 | 0.603000 | 0.452188 | 0.339009 | 0.397770 | 0.169995 |
| nfcorpus | 1562 | train_protected_triple | oracle | 0.854000 | 0.705000 | 0.507578 | 0.319837 | 0.388864 | 0.170645 |
| nfcorpus | 1562 | all_query_protected_triple | centroid | 0.928000 | 0.665400 | 0.495547 | 0.381114 | 0.414000 | 0.173543 |
| nfcorpus | 1562 | all_query_protected_triple | oracle | 0.956000 | 0.759400 | 0.542266 | 0.351598 | 0.408839 | 0.171614 |
| nfcorpus | 2562 | centroid_dual | centroid | 0.876000 | 0.650800 | 0.486250 | 0.318240 | 0.422170 | 0.173427 |
| nfcorpus | 2562 | centroid_dual | oracle | 0.892000 | 0.749000 | 0.527813 | 0.318421 | 0.413150 | 0.169782 |
| nfcorpus | 2562 | centroid_triple | centroid | 0.854000 | 0.643000 | 0.472109 | 0.325203 | 0.415483 | 0.177857 |
| nfcorpus | 2562 | centroid_triple | oracle | 0.876000 | 0.741800 | 0.530859 | 0.313719 | 0.418661 | 0.174707 |
| nfcorpus | 2562 | train_protected_triple | centroid | 0.832000 | 0.617000 | 0.457578 | 0.317196 | 0.417349 | 0.171963 |
| nfcorpus | 2562 | train_protected_triple | oracle | 0.874000 | 0.724800 | 0.517969 | 0.312084 | 0.407073 | 0.172176 |
| nfcorpus | 2562 | all_query_protected_triple | centroid | 0.938000 | 0.693600 | 0.507266 | 0.331179 | 0.418590 | 0.176394 |
| nfcorpus | 2562 | all_query_protected_triple | oracle | 0.952000 | 0.786000 | 0.555859 | 0.320549 | 0.418473 | 0.175851 |
| nfcorpus | 3562 | centroid_dual | centroid | 0.870000 | 0.652200 | 0.494531 | 0.350460 | 0.459836 | 0.173534 |
| nfcorpus | 3562 | centroid_dual | oracle | 0.878000 | 0.735400 | 0.527578 | 0.318986 | 0.437603 | 0.168415 |
| nfcorpus | 3562 | centroid_triple | centroid | 0.858000 | 0.635600 | 0.474531 | 0.352645 | 0.448356 | 0.177935 |
| nfcorpus | 3562 | centroid_triple | oracle | 0.882000 | 0.735800 | 0.532422 | 0.327150 | 0.434677 | 0.169540 |
| nfcorpus | 3562 | train_protected_triple | centroid | 0.844000 | 0.611800 | 0.457188 | 0.348166 | 0.452261 | 0.171372 |
| nfcorpus | 3562 | train_protected_triple | oracle | 0.852000 | 0.711400 | 0.509531 | 0.329806 | 0.450689 | 0.168900 |
| nfcorpus | 3562 | all_query_protected_triple | centroid | 0.936000 | 0.685000 | 0.505234 | 0.345573 | 0.455323 | 0.174794 |
| nfcorpus | 3562 | all_query_protected_triple | oracle | 0.956000 | 0.775000 | 0.552031 | 0.341136 | 0.453230 | 0.171857 |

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
          "oracle_o100_gain": true
        },
        "dataset": "nfcorpus",
        "deltas": {
          "dense_overlap_at_10": 0.08799999999999993,
          "dense_overlap_at_100": 0.04546666666666669,
          "dense_overlap_at_256": 0.030390625000000022,
          "oracle_dense_overlap_at_100": 0.04246666666666665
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
          "centroid_dual_floor": false,
          "cost": true,
          "edge_coverage_at_4_gain": false,
          "every_split_o100_nonnegative": false,
          "mean_o100_gain": false,
          "o10_floor": false,
          "o256_floor": false
        },
        "dataset": "nfcorpus",
        "deltas": {
          "dense_overlap_at_10": -0.019999999999999945,
          "dense_overlap_at_100": -0.02526666666666666,
          "dense_overlap_at_256": -0.016640624999999982
        },
        "edge_coverage_at_4_gain": -0.030200000000000043,
        "passed": false,
        "split_o100_deltas": [
          -0.025999999999999912,
          -0.026000000000000023,
          -0.023800000000000043
        ]
      }
    ]
  }
}
```

## Interpretation

Preserving both semantic routes does not give the query-edge teacher enough equal-cost capacity. Stop this teacher family.
