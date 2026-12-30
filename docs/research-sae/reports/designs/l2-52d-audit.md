# L2.52d: learned-support audit and one readout

[Training and decision](l2-52c-partner.md)

Additional verification fixed before seeing held metrics. The first two
initialization prefixes are FEVER-only. Rebuild all held queries from each
of the 15 frozen heads; require equality with stored predictions using the
same device and batch sizes. For each arm, fold and paired source, compare
both members of the first pair and the pair containing the most learned
key replacements (first ordinal breaks ties). No label or outcome based
selection. Verify full GPU vs CPU FP64 scores, candidate sets, gathered
logits and donor scores at that fold calibration, finite errors < 1e-10.
Preflight and this mechanical check can access TRAIN gold for exclusion;
held rows do not contribute to parameter updates. Never reroll for a more
favorable prefix or outcome.

Read all 2,474 held predictions on CPU against the full sparse corpus.
Keep the thresholds and macro aggregation locked in L2.52c. Verify each
row's posting budget, recompute the frozen controls, count key changes
and fallbacks, report the mean of the weaker of the two views per metric.
An apparent advantage over shuffled weights would establish something
about the weighting procedure, not prove paraphrase semantics. Holding
weight sums constant does not fix exponentiated softmax mass.
