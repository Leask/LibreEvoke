# L2.28a: separate teacher conflict from a missed target

[Series](l2-series.md) · [L2.26a](l2-26a-projector.md) · [L1.37](../l1-37-transpose.zh.md)

After the aggregate result of p2601, before inspecting individual changes. Only reuse the saved local score arrays of the two historical JP TRAIN folds. No re-encoding, search, data collection, private holdout, selection, tuning or promotion. Use the same WeMM + fixed b01 lexical contribution as the original projection, so the residual is purely semantic up to storage precision.

For every ordered strictly human-preferred pair use margins b (zero), a (Aligned), t (teacher_mix). First average over pairs in a list, then over lists. Compare squared teacher margin errors on these actual competitors vs the previous global per-row centered score errors, reporting dimensionless fractional reductions separately. For d = a − b, r = t − b, the exact benefit is 2dr − d². Report both terms and teacher-positive subset net gain per all pairs. Repeat for Prior, Interaction and Shuffle purely as controls. Report pooled paired query intervals for squared error changes.

Partition *actual human preference loss* H(b) − H(a), H(x) = 1[x>0]+.5 1[x=0]. Attribute gross damage and recoveries separately to teacher-correct, tied and wrong. Within teacher-correct damage, the target remains on the right side but the fitted update crossed the wrong boundary. Within teacher-wrong damage, the update has the same sign as the desired move for strict crossings; this need not establish causality. Sum all contributions, including ties, and check exact agreement with p2601 strict. Report the same breakdown for absolute margins below the within-query median of |b| as a sensitivity slice, with the full denominator and without choosing any cutoff.

Interpretation: if the majority of gross damage comes from teacher-correct pairs, prioritise the mapping to local contrasts over replacing the teacher. If teacher-wrong pairs dominate, audit human-teacher conflict first. Different dominant causes by fold or weak intervals are reasons not to jump to a single training prescription. No re-using these data for confirmation.
