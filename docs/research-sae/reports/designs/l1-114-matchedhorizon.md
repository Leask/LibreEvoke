# L1.114: opportunity or sample exposure?

Preserve L1.113 historical opposite-half scores, folds, legal moves and
strict win-change target. Replay block 1, then all five. No student fit,
new validation, or new tuning. Compare only supervision availability.

Per source query-half let k be the smaller of reachable and unreachable
counts. At k=0 matched arms do nothing; keep all queries in the average.
Otherwise draw k without replacement separately from each class and
from all source comparisons. Use independent per-query half streams
(111401, query, half, batch, arm); two disjoint RNG batches of 16 draws
each. Each draw chooses uniformly among positive gradient maxima or
does nothing. Average action probabilities (including abstention) by
batch before joint scoring, independently across queries. Report both
batches and the 32-draw policy; not independent new data.

Compute the exact expected entry-centered dot with the other half's V
under fixed k: the conditional mean of the sample average is the class
average. Report paired differences by query, component and outside fold 0.
Estimate mean cosine by the same draws. Compare all directions on matched
support with all observations from each class and full gradient, and
replay unrestricted L1.113 full. For action selection the common positive
denominator does not matter. Separate losing support from losing quantity.

Prefer either class only if its expected product and sampled cosine are
positive above the other and mixed by query, component and outside fold
zero, cosine direction repeated in both batches. Also require both
batches and combined to beat no move, other and mixed on strict W/P
pooled and by component and no move outside, no ordinary/agreement loss
pooled or by component and no extra DF. This is a supervision diagnostic:
no claim of cost equivalence beyond comparison count and the action cap.
If neither qualifies, stop globally selecting labels by reachability.
