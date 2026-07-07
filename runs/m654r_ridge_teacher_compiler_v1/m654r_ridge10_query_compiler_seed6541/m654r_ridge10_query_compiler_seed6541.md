# M654R Ridge-Teacher Query Compiler

Status: `dense_equivalence_gate_failed`

M654R trains the query-side compiler to distill the M653G `ridge_10`
teacher.  It freezes document postings and uses no BM25, reranker,
learned gate, or qrels-driven loss.  Qrels are used only for held-out
metric reporting.

## Example Counts

```json
{
  "dev": 60,
  "test": 86,
  "train": 253
}
```

## Test Macro

| Source | CUB | O@100 | O@256 | NDCG@10 | MAP@100 | R@100 | MRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_root` | 0.983333 | 1.000000 | 1.000000 | 0.659914 | 0.575559 | 0.863747 | 0.766896 |
| `m653_dense_boundary` | 0.983333 | 0.946768 | 0.950775 | 0.661792 | 0.580433 | 0.863047 | 0.775430 |
| `p1_native` | 0.983333 | 0.947674 | 0.950880 | 0.661792 | 0.580396 | 0.863047 | 0.775430 |

## Test Deltas vs P1

```json
{
  "accuracy": 0.0,
  "active_support_recall": 0.0,
  "dense_overlap_at_10": -0.0020869565217391806,
  "dense_overlap_at_100": -0.0009058579953720169,
  "dense_overlap_at_256": -0.00010459482706126622,
  "dense_overlap_at_50": -0.001517135549872095,
  "hit_rate_at_10": 0.0,
  "hit_rate_at_100": 0.0,
  "hit_rate_at_1000": 0.0,
  "hit_rate_at_20": 0.0,
  "map_at_10": 0.0,
  "map_at_100": 3.6551926735461926e-05,
  "map_at_1000": 3.361366800147536e-05,
  "map_at_20": -4.993636250505418e-06,
  "mrr_at_10": 0.0,
  "mrr_at_100": 0.0,
  "mrr_at_1000": 1.5870969245490585e-06,
  "mrr_at_20": 0.0,
  "ndcg_at_10": 0.0,
  "ndcg_at_100": 7.220806278906977e-06,
  "ndcg_at_1000": 1.480738511472346e-05,
  "ndcg_at_20": -1.2562650008263176e-05,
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
    "dense_overlap_100_safe": false,
    "dense_overlap_256_safe": false,
    "recall_safe": true,
    "support_cosine_floor": true,
    "trained_checkpoint_selected": false
  },
  "deltas": {
    "accuracy": 0.0,
    "active_support_recall": 0.0,
    "dense_overlap_at_10": -0.0020869565217391806,
    "dense_overlap_at_100": -0.0009058579953720169,
    "dense_overlap_at_256": -0.00010459482706126622,
    "dense_overlap_at_50": -0.001517135549872095,
    "hit_rate_at_10": 0.0,
    "hit_rate_at_100": 0.0,
    "hit_rate_at_1000": 0.0,
    "hit_rate_at_20": 0.0,
    "map_at_10": 0.0,
    "map_at_100": 3.6551926735461926e-05,
    "map_at_1000": 3.361366800147536e-05,
    "map_at_20": -4.993636250505418e-06,
    "mrr_at_10": 0.0,
    "mrr_at_100": 0.0,
    "mrr_at_1000": 1.5870969245490585e-06,
    "mrr_at_20": 0.0,
    "ndcg_at_10": 0.0,
    "ndcg_at_100": 7.220806278906977e-06,
    "ndcg_at_1000": 1.480738511472346e-05,
    "ndcg_at_20": -1.2562650008263176e-05,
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
    "dense_overlap_100_safe",
    "dense_overlap_256_safe",
    "trained_checkpoint_selected"
  ],
  "selected_epoch": 0,
  "selected_global_step": 0,
  "status": "dense_equivalence_gate_failed"
}
```

## Training

```json
{
  "best_epoch": 0,
  "best_gate": null,
  "best_global_step": 0,
  "global_steps": 48,
  "selected_trained_checkpoint": false
}
```

## Conclusion

The ridge-teacher compiler did not pass the canary first-stage gate.  This means the M653G oracle capacity has not yet transferred into the current global compiler architecture.
