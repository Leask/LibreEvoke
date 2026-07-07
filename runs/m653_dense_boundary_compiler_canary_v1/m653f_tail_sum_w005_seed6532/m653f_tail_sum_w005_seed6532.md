# M653-E Dense-Boundary Compiler Canary

Status: `dense_equivalence_gate_failed`

This canary trains only the query-side output compiler from M653-D
dense-boundary rows.  Training rows explicitly mark `qrels_used=false`
and `bm25_used=false`; qrels are used only for held-out metric
reporting.

## Boundary Rows

```json
{
  "dev": 1842,
  "test": 2491,
  "train": 7853
}
```

## Tail Listwise Examples

```json
{
  "dev": 60,
  "test": 86,
  "train": 253
}
```

## Test Ranking Macro

| Source | CUB | O@10 | O@50 | O@100 | O@256 | Support cos | Active recall | NDCG@10 | MAP@100 | R@100 | MRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_root` | 0.983333 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | n/a | n/a | 0.659914 | 0.575559 | 0.863747 | 0.766896 |
| `m653_dense_boundary` | 0.983333 | 0.938194 | 0.942000 | 0.946768 | 0.950775 | 0.999760 | 1.000000 | 0.661792 | 0.580433 | 0.863047 | 0.775430 |
| `p1_native` | 0.983333 | 0.940281 | 0.943517 | 0.947674 | 0.950880 | 0.999760 | 1.000000 | 0.661792 | 0.580396 | 0.863047 | 0.775430 |

## Test Boundary Rows

| Dataset | Pairs | Target margin | Generated margin | Margin error | Positive-margin rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| `arguana` | 761 | 0.008702 | -0.008367 | 0.017069 | 0.003942 |
| `cqadupstack` | 424 | 0.009556 | -0.007797 | 0.017354 | 0.002358 |
| `fiqa` | 684 | 0.009617 | -0.007304 | 0.016921 | 0.026316 |
| `scidocs` | 622 | 0.008173 | -0.007752 | 0.015925 | 0.000000 |

## Decision

```json
{
  "checks": {
    "active_support_floor": true,
    "boundary_positive_margin_improved": true,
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
  "global_steps": 248,
  "selected_trained_checkpoint": false
}
```

## Conclusion

No trained dense-boundary compiler passed the strict first-stage gate.  Treat this as evidence that the current low-residual compiler capacity/objective is insufficient until the failed checks are analyzed.
