# L1.5: selection shift and incomplete feedback

Freeze before replay. [L1.4](../l1-4-evidence.zh.md) won on supplied ESCI
lists and lost on retrieved WANDS lists. This is an exposed-panel mechanism
study, not a new held-out result. No encoder updates or server changes.

1. Reconstruct WANDS and the original ESCI test lists. On the same questions
   retrieve 100 by frozen SlideOn from the 133,438-title ESCI catalog,
   standardize both scores on that 100, blend as in L1.2 and take 20.
   No injected positives. Count missing and judged candidates. Measure
   baseline, frozen S and XA. As a separate intervention recompute the
   two-score network inputs on the head alone; hold the initial blend,
   features from text/atoms, candidate order and weights fixed. Do not
   interpret the difference between candidate sources as purely causal.
2. For ESCI FIT only, if at least 512 questions have a supervised swap
   with nonzero weight on retrieved slates, train three arms from scratch
   with the L1.4 architecture, seeds and optimizer. S-R: score only.
   XA-R: full evidence. XA-P: same with a conservative prior. Mask any
   swap lacking either judgment from supervised RankNet. For XA-P only,
   add the mean squared change of pairwise score gaps over unknown pairs,
   weighted by discount distance and multiplied by half the supervised
   swap mass on that question. No input mask or label access at inference.
   No sweeps, evaluation selection or repeated fitting.
3. Primary exploratory contrast: XA-P minus original blend on retrieved
   ESCI. Require at least .003 nDCG@10, paired query bootstrap lower 95%
   bound above zero, each seed positive, R@10 loss at most .005, positive
   judged-order component and nonnegative mean WANDS gain against original.
   Otherwise do not advance the weights. Compare XA-R to S-R, and XA-P
   to XA-R separately. Use the original full denominators and fixed
   unknown-as-zero evaluation for comparability, not ground truth. Report
   changes in judged order vs slot occupancy; retain exposed-panel caveats.
4. Freeze the original 668 XA WANDS unknown pairs, not new-model errors.
   Match distinct judged controls per query using direction, magnitude
   and initial rank (prefer same direction then closest absolute discount
   change then rank, break ties by rank). Include judged zeros. Do not
   expand the pool when exhausted. Randomize two independent annotator
   packets with opaque IDs. Neither labels nor matching information may
   be present in either packet. No automated pseudo-labels. Two independent
   ratings (Exact, Partial, Irrelevant or insufficient evidence), third
   blinded review for disagreements. Report control agreement by grade;
   never replace source judgments. Recompute ideal DCG after adjudication,
   retain unresolved-label sensitivity, and do not use these judgments to
   train or select a model.
