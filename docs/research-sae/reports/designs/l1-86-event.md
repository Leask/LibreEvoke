# L1.86: should the two queries choose different winners?

Use L1.83 training exposures with two strictly graded comparisons only.
No missing or tied grade supplies an event. For the same product order
let x,y be the two student logits. For independent logistic preferences
the log odds of the same winner is logaddexp(0,x+y)-logaddexp(x,y).
Its sign (apart from ties) is the sign of x*y. Use a binary event loss
against human agreement. This differs from L1.64: the target is invariant
to reversing BOTH preferences. It cannot teach which winner is right.
The shared ordinary soft training objective must provide orientation.

Reuse L1.84 training and frozen fold-specific spectral basis. Same 64
updates, 784 parameters plus one gain, half ordinary, half component-
balanced exposure, no conditioning on the class in sampling. Compare the
human event to the event implied by the L1.55 logits, a permutation of
the human event inside each training component, and the average BCE
for both actual human winners. Keep small groups and report the count
of labels that moved. No test-time peer, reranking, or change to postings
support. No new labels or panels. Historical block 1 first, then five folds.

Check event balanced accuracy on eligible held rectangles, credit neither
class on a zero. Also report the two class-specific rates, pooled and
component within class. Better event detection than permutation and
separate human winners must translate to higher human joint wins AND
directional net (pooled and component) vs all matched controls, L1.82,
L1.50 and frozen. Preserve linked reversal, ordinary and same-winner
wins vs L1.50; audit actual document movement. No selection of another
arm or pass on a proxy metric. No new data until historical screen passes.
