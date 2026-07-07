# M654U Boundary-Constrained Teacher

Status: `canary_positive_not_promoted`

M654U is a first-stage dense-equivalence probe.  It keeps the P1.3/M549U
document posting geometry frozen, trains only the query-side compiler, and
does not use BM25, rerankers, learned gates, or qrels-driven objectives.

## Change

M654S showed that ridge-teacher transfer had a narrow safe window: the best
scale improved tail overlap but failed held-out O@100 on one query.  M654U
changes the teacher construction instead of enlarging the model:

- fit the same ridge teacher on dense/P1 candidate docs;
- generate small blended teacher variants between P1 and ridge;
- accept only per-query variants that preserve dense O@100 and support versus
  P1 baseline;
- select the safest variant by O@256 improvement and dense score-fit;
- train the same `p1_support_residual` query compiler on those targets.

Qrels are used only for held-out metric reporting.

## Runs

### Smoke: `m654u_smoke_fiqa_seed6544`

The FiQA smoke selected a trained checkpoint and passed the held-out
dense-equivalence gate.  The final test deltas were effectively neutral:
O@100, O@256, Recall@100, CUB, support, MAP, NDCG, and MRR did not regress,
but the test split did not show meaningful movement.

### Canary: `m654u_canary_boundary_seed6544`

Surface: `fiqa,arguana,scidocs,cqadupstack` with all-query split.

Selected checkpoint: epoch 3, global step 15.

| Metric | P1 native | M654U | Delta |
| --- | ---: | ---: | ---: |
| CUB | 0.975000 | 0.975000 | 0.000000 |
| Dense O@100 | 0.947560 | 0.947560 | 0.000000 |
| Dense O@256 | 0.947433 | 0.947666 | +0.000233 |
| NDCG@10 | 0.670993 | 0.670993 | 0.000000 |
| MAP@100 | 0.605641 | 0.605650 | +0.000009 |
| Recall@100 | 0.906005 | 0.906005 | 0.000000 |
| MRR@20 | 0.712582 | 0.712582 | 0.000000 |
| Support cosine | 0.989813 | 0.989813 | -0.000000 |
| Active support | 1.000000 | 1.000000 | 0.000000 |

Decision: `dense_equivalence_gate_passed`.

Teacher summary on the canary test split:

- moved query rate: 1.000000;
- mean selected scale: 0.0082875;
- teacher O@100 delta: 0.000000;
- teacher O@256 delta: +0.000292969;
- teacher fit MSE delta: -0.000200184;
- teacher support cosine delta: -0.000000687.

## Boundary Ledger

The query-level ledger shows no O@100-loss query in the selected checkpoint.

| Split | Rows | Boundary classes | dO@100 | dO@256 | dRecall@100 | dMAP@100 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| dev | 40 | no_overlap_movement=38, tail_gain_head_flat=2 | 0.000000000 | +0.000195313 | 0.000000000 | 0.000000000 |
| test | 40 | no_overlap_movement=38, tail_gain_head_flat=2 | 0.000000000 | +0.000195313 | 0.000000000 | +0.000008735 |

This directly addresses the M654S failure mode: the tail movement now happens
without the held-out O@100 boundary loss.

## Conclusion

M654U is the first M654 variant with a trained checkpoint that passes the
four-dataset held-out dense-equivalence gate.  The effect size is small, but it
is directionally correct and matches the intended shape: preserve O@100,
support, CUB, and Recall while moving a few tail documents closer to dense.

This is not enough for promotion to the main P1 baseline.  It is a valid
canary-level positive signal and should be expanded to a broader shared15 or
native validation surface before any default changes.

## Next Step

Run M654U on a broader shared15/native surface with the same fixed teacher
policy and no extra tuning.  Promotion requires:

- trained checkpoint selected, not epoch0;
- macro O@100, CUB, Recall@100, support cosine, and active support not
  regressed;
- O@256 or dense score-fit improvement remains non-negative beyond the canary;
- gains do not come from a single dataset.

If broader validation collapses to zero movement, keep M654U as a diagnostic
teacher fix.  If it spends O@100/support, reject it and inspect doc-side or
architecture changes rather than adding BM25.
