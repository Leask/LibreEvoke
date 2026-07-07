# M654 / Coordinate Feasibility Report

Status: `coordinate_feasible`

M654 is a feasibility audit for the P1 first-stage route. It asks a narrow
question: can individual posting coordinates promote boundary positives into
top100 while preserving dense/P1 protected support?

This is not a trained encoder and not a deployable scorer. It is an oracle
audit over boundary cases that tells us whether the current representation has
safe local movement left.

## Result Summary

M654 found a positive signal that M653 did not find. Local projected query
deltas in M653 could not safely cross the boundary, but coordinate-level edits
in M654 can. On held-out test boundary rows, accepted coordinate edits improve
Recall@100, MAP@100, NDCG@10, and MRR@20 with no dense-overlap loss.

| Scope | Accepted / Attempted | dO@100 | dNDCG@10 | dMAP@100 | dR@100 | dMRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all test | 8 / 33 | 0.000000 | +0.000573 | +0.000374 | +0.001860 | +0.000326 |
| test boundary | 8 / 33 | 0.000000 | +0.004444 | +0.002902 | +0.014430 | +0.002525 |

## Macro Metrics

### Test Boundary

| Source | CUB | O@100 | NDCG@10 | MAP@100 | R@100 | MRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_root` | 0.97121 | 1.00000 | 0.22599 | 0.15971 | 0.38709 | 0.42133 |
| `m549_frozen` | 0.97121 | 0.99545 | 0.22599 | 0.15934 | 0.37698 | 0.42110 |
| `m654_coord_safe` | 0.97121 | 0.99545 | 0.23043 | 0.16225 | 0.39141 | 0.42363 |

### All Test

| Source | CUB | O@100 | NDCG@10 | MAP@100 | R@100 | MRR@20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_root` | 0.98659 | 1.00000 | 0.46837 | 0.36935 | 0.91129 | 0.45136 |
| `m549_frozen` | 0.98659 | 0.99582 | 0.46742 | 0.36813 | 0.90999 | 0.45017 |
| `m654_coord_safe` | 0.98659 | 0.99582 | 0.46799 | 0.36850 | 0.91185 | 0.45050 |

## Counters

| Split | Accepted | Attempted | Boundary positives | Positive gain coord | Safe coord |
| --- | ---: | ---: | ---: | ---: | ---: |
| dev | 10 | 22 | 22 | 22 | 2 |
| dev_boundary | 10 | 22 | 22 | 22 | 2 |
| test | 8 | 33 | 33 | 33 | 3 |
| test_boundary | 8 | 33 | 33 | 33 | 3 |

All boundary queries had at least one coordinate with positive raw gain, but
only a small subset had a coordinate that passed the dense-overlap and ranking
guard. This is the main constraint for the next stage.

## Useful Coordinates

The most frequent candidate dimensions were:

```json
{
    "13": 16,
    "2": 16,
    "35": 16,
    "546": 14,
    "3": 12,
    "538": 12,
    "18": 10,
    "443": 10,
    "602": 10,
    "66": 10,
    "87": 10,
    "871": 10,
    "889": 10,
    "954": 10,
    "987": 10
}
```

This suggests the next model should not freely move all dimensions. It should
learn a constrained coordinate mask or low-rank output head over the recurring
safe coordinate families.

## What This Proves

1. P1 still has useful recall hidden in the representation. The bottleneck is
   not only candidate generation; some positives can be promoted through
   coordinate-local support edits.
2. The previous M653 failure was not a global stop signal for query-side work.
   It was evidence that unrestricted local query deltas have the wrong shape.
3. Dense-support preservation is compatible with small metric gains when the
   movement is coordinate-masked and guarded.
4. The viable next abstraction is not fixed alpha search and not free residual
   tuning. It is constrained posting-coordinate generation.

## Limits And Blocks

1. M654 is oracle-like. It uses qrels/metric gates to choose safe edits during
   audit, so the accepted edits cannot be deployed directly.
2. The safe region is sparse. On test boundary rows, only 8/33 attempted
   boundary queries accepted an edit, and only 3/33 had an independently safe
   coordinate before simulation.
3. The effect size is real but small. Boundary Recall@100 improves by
   +0.01443, but all-test Recall@100 improves by only +0.00186.
4. The audit edits one coordinate at a time. It does not yet prove a learned
   multi-coordinate output head can produce the same safe pattern without
   qrels.
5. The current evidence is still on the M638 boundary-derived surface. It must
   be promoted to broader native evaluation only after a learned M655-style
   compiler exists.

## Next Breakthrough Point

The next useful step is M655: a masked coordinate compiler.

M655 should train or fit a query/document output-head adapter that can predict
the safe coordinate movement found by M654 without using qrels at inference.
The mask should be derived from train/dev feasibility statistics, frozen before
test evaluation, and applied as a constrained output layer. Acceptance should
require:

1. dense overlap does not regress;
2. boundary Recall@100 improves on held-out rows;
3. MAP/NDCG/MRR do not regress materially;
4. gains are not caused by per-dataset thresholds or qrels-time oracle choices.

If M655 cannot learn the safe coordinate mask from train/dev and reproduce any
test-boundary gain, then M654 remains only a diagnostic result. If it can, this
becomes the first real path toward a unified P1 output-head/posting compiler
instead of another hand-tuned scorer.

## Artifacts

- JSON:
  `runs/ii42-m654-coordinate-feasibility-v1/m654_coordinate_feasibility_seed6541/m654_coordinate_feasibility_seed6541.json`
- Per-query rows:
  `runs/ii42-m654-coordinate-feasibility-v1/m654_coordinate_feasibility_seed6541/m654_coordinate_feasibility_seed6541_query_rows.jsonl`
- Log:
  `runs/ii42-m654-coordinate-feasibility-v1/m654_coordinate_feasibility_seed6541/m654_coordinate_feasibility.log`
