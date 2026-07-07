# M654R Ridge-Teacher Query Compiler

Status: `dense_equivalence_gate_failed`

M654R trains the query-side compiler to distill the M653G `ridge_10`
teacher.  It freezes document postings and uses no BM25, reranker,
learned gate, or qrels-driven loss.  Qrels are used only for held-out
metric reporting.

## Example Counts

```json
{
  "dev": 40,
  "test": 40,
  "train": 320
}
```

## Test Macro

| Source | CUB | O@100 | O@256 | NDCG@10 | MAP@100 | R@100 | MRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_root` | 0.980000 | 1.000000 | 1.000000 | 0.772234 | 0.697093 | 0.960000 | 0.829854 |
| `m654r_ridge_teacher` | 0.980000 | 0.955238 | 0.953167 | 0.762908 | 0.693941 | 0.960000 | 0.828555 |
| `p1_native` | 0.980000 | 0.955238 | 0.953185 | 0.762908 | 0.693685 | 0.960000 | 0.828366 |

## Test Deltas vs P1

```json
{
  "accuracy": 0.0,
  "active_support_recall": 0.0,
  "dense_overlap_at_10": 0.0,
  "dense_overlap_at_100": 0.0,
  "dense_overlap_at_256": -1.8601190476141838e-05,
  "dense_overlap_at_50": 0.00035714285714272265,
  "hit_rate_at_10": 0.0,
  "hit_rate_at_100": 0.0,
  "hit_rate_at_1000": 0.0,
  "hit_rate_at_20": 0.0,
  "map_at_10": 0.0,
  "map_at_100": 0.00025586674661393083,
  "map_at_1000": 0.00025996204478673235,
  "map_at_20": 0.00023827887798488767,
  "mrr_at_10": 0.0,
  "mrr_at_100": 0.00018939393939398919,
  "mrr_at_1000": 0.00018939393939398919,
  "mrr_at_20": 0.00018939393939398919,
  "ndcg_at_10": 0.0,
  "ndcg_at_100": 0.00022729747083138907,
  "ndcg_at_1000": 0.00023188807335206008,
  "ndcg_at_20": 0.00021629378376963881,
  "precision_at_10": 0.0,
  "precision_at_100": 0.0,
  "precision_at_1000": 0.0,
  "precision_at_20": 0.0,
  "recall_at_10": 0.0,
  "recall_at_100": 0.0,
  "recall_at_1000": 0.0,
  "recall_at_20": 0.0,
  "support_cosine": 0.0
}
```

## Decision

```json
{
  "checks": {
    "active_support_floor": true,
    "cub_safe": true,
    "dense_overlap_100_safe": true,
    "dense_overlap_256_safe": false,
    "recall_safe": true,
    "support_cosine_floor": true,
    "trained_checkpoint_selected": true
  },
  "deltas": {
    "accuracy": 0.0,
    "active_support_recall": 0.0,
    "dense_overlap_at_10": 0.0,
    "dense_overlap_at_100": 0.0,
    "dense_overlap_at_256": -1.8601190476141838e-05,
    "dense_overlap_at_50": 0.00035714285714272265,
    "hit_rate_at_10": 0.0,
    "hit_rate_at_100": 0.0,
    "hit_rate_at_1000": 0.0,
    "hit_rate_at_20": 0.0,
    "map_at_10": 0.0,
    "map_at_100": 0.00025586674661393083,
    "map_at_1000": 0.00025996204478673235,
    "map_at_20": 0.00023827887798488767,
    "mrr_at_10": 0.0,
    "mrr_at_100": 0.00018939393939398919,
    "mrr_at_1000": 0.00018939393939398919,
    "mrr_at_20": 0.00018939393939398919,
    "ndcg_at_10": 0.0,
    "ndcg_at_100": 0.00022729747083138907,
    "ndcg_at_1000": 0.00023188807335206008,
    "ndcg_at_20": 0.00021629378376963881,
    "precision_at_10": 0.0,
    "precision_at_100": 0.0,
    "precision_at_1000": 0.0,
    "precision_at_20": 0.0,
    "recall_at_10": 0.0,
    "recall_at_100": 0.0,
    "recall_at_1000": 0.0,
    "recall_at_20": 0.0,
    "support_cosine": 0.0
  },
  "failed_checks": [
    "dense_overlap_256_safe"
  ],
  "selected_epoch": 1,
  "selected_global_step": 5,
  "status": "dense_equivalence_gate_failed"
}
```

## Training

```json
{
  "best_epoch": 1,
  "best_gate": {
    "checks": {
      "active_support_floor": true,
      "cub_safe": true,
      "dense_overlap_100_safe": true,
      "dense_overlap_256_safe": true,
      "recall_safe": true,
      "support_cosine_floor": true,
      "trained_checkpoint_selected": true
    },
    "deltas": {
      "accuracy": 0.0,
      "active_support_recall": 0.0,
      "dense_overlap_at_10": 0.0,
      "dense_overlap_at_100": 0.00037500000000012523,
      "dense_overlap_at_256": 6.510416666671848e-05,
      "dense_overlap_at_50": -0.000500000000000056,
      "hit_rate_at_10": 0.0,
      "hit_rate_at_100": 0.0,
      "hit_rate_at_1000": 0.0,
      "hit_rate_at_20": 0.0,
      "map_at_10": 0.0,
      "map_at_100": 1.16522018922538e-05,
      "map_at_1000": 1.2822310656690483e-05,
      "map_at_20": 0.0,
      "mrr_at_10": 0.0,
      "mrr_at_100": 0.0,
      "mrr_at_1000": 0.0,
      "mrr_at_20": 0.0,
      "ndcg_at_10": 0.0,
      "ndcg_at_100": -3.957209582239329e-06,
      "ndcg_at_1000": -1.1253865126459317e-06,
      "ndcg_at_20": 0.0,
      "precision_at_10": 0.0,
      "precision_at_100": 0.0,
      "precision_at_1000": 0.0,
      "precision_at_20": 0.0,
      "recall_at_10": 0.0,
      "recall_at_100": 0.0,
      "recall_at_1000": 0.0,
      "recall_at_20": 0.0,
      "support_cosine": 0.0
    },
    "failed_checks": [],
    "selected_epoch": 1,
    "selected_global_step": 5,
    "status": "dense_equivalence_gate_passed"
  },
  "best_global_step": 5,
  "global_steps": 60,
  "selected_trained_checkpoint": true
}
```

## Conclusion

The ridge-teacher compiler did not pass the canary first-stage gate.  This means the M653G oracle capacity has not yet transferred into the current global compiler architecture.
