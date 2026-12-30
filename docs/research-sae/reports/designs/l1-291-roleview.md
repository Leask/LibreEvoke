# L1.291: separate text prefix and pooling role on the same query

Label-blind availability test after L1.290. This is not a new
retrieval result. No product text, grades or other-query context as
model inputs. Use L1.261's TRAIN query keys, tokenizer, length sort
and batches. 32 per site and task first; replay the exact prefix,
record 256 then finish 2048 lists and all 628 ES / 808 JP probe
queries. Resolve existing IDs only, without subsampling. Keep
US FIT, confirmation and replication closed.

Measure four pre-storage outputs of the frozen inference path
on the same original Q64 slots BEFORE truncating again. Preserve
the existing backbone, head precision and token top-k. Change only
the text prefix (Q or D) and forward pooling task (Q or D), in
that order. QQ must exactly recover stored Q64 IDs and FP16 values.
The D task filters skip-token positions after the shared backbone.
Count mask changes and increases, without assuming arithmetic is
identical after a change in kernel shape. Do not call mask-only or
prefix-only synthetic cells official document encodings. Count
new zeros at DD. No assumption that a changed slot is useful.

Compute centered residual energy in DD after projection onto
the original six angular features and weight within each query.
Include the unrounded QQ in the span so the storage residual
cannot pass the test. Use the Moore-Penrose projection with
relative cutoff 1e-10. Divide residual energy by centered DD
energy (zero if constant). Also measure DQ, QD, and the DD minus
DQ minus QD plus QQ interaction. Compare to the residual after
projecting only on QQ and weight. If at least half the queries
in EACH cohort retain over 1% centered DD energy outside this
span, allow one paired transfer test, even if the mask contributes
nothing. This is a resource threshold not a significance test.
If not, retire the alternate view.

Follow-up fixed before grades: fit the same first-moment head on
the seven features alone and with one orthogonal DD residual.
Compare DQ alone, QD alone and a within-query residual permutation,
with identical H votes, ridge, singleton costs, controls and
rank screens as L1.289. No winner selection from the controls.
The extra passes are only allowed for offline diagnosis.
