# L1.230: did the contrast map at least choose useful slots?

Use L1.229 frozen TRAIN actions, L1.228 attainable margins and the
original L1.226b transfer only. Do not train or introduce new labels.
Hold each method's actual nonzero locations fixed per query. Evaluate
its actual margin, the better of its two global signs for this query,
then the best feasible permutation at either sign within precisely
those locations. Compare the latter to the same multiset unrestricted
over all Q64, already solved in L1.228. Verify nested margins, storage,
budget, the original results, both equivalent old-location ceilings,
and first 32 episodes per market before interpreting full results.

For W and P, differences between adjacent stages separate global sign,
remaining within-location assignment, and missing locations. Report
original wins lost and repaired. Count, after within-location
optimization, joint wins newly reachable by the learned locations but
not the old ones and vice versa. Do not sum gains across alternatives.

Only pursue allocation within predicted locations if the full method's
within-location W and P both strictly exceed the original, diagonal,
uncentered, strength, label-flipped and shuffled controls on both
markets. Otherwise retire this cross-market slot predictor, and next
distinguish unavailable source coordinates from failed generalization
before spending more training time. All oracles use test-side TRAIN
preferences; they cannot qualify a student or reopen locked panels.
