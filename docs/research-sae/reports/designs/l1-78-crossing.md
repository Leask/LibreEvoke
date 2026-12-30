# L1.78: where does a reduction in surrogate risk go?

No training. Reconstruct out-of-fold historical FIT FP16 scores for
L1.77 (ordinary one-step), its matched permutation, L1.68 (ordinary
64 steps) and L1.50. Use each fold's training-only ordinary RMS, gain
one, no penalty. Verify all three outcome counts from the source runs.
For comparisons use m = winner minus competitor, and for two sides
use the joint loss log(1 + exp(-m1) + exp(-m2)). A positive change
means lower loss. Strict wins require both positive, ties are not wins.

Partition outcomes vs L1.50 into stayed incorrect, newly correct,
newly incorrect, stayed correct. Account for the complete population
and its exact mean loss change by outcome under both equal component
and pooled weighting. Separately count any change of a strict side.
Measure the change in minimum margin (the exact strict boundary) and
the fraction of positive loss changes that do not raise that margin.
Check each fold separately. A change on already correct or on still
incorrect outcomes need not be worthless, but does not directly add
strict wins. Whole-set mean improvement without crossing improvements
would separate surrogate fit from boundary transfer. An overall loss
regression would instead challenge extrapolating the initial gradient.
Do not infer a valid step size or train on these groups. No new data.
