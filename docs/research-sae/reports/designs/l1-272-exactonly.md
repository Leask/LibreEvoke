# L1.272: all-exact products as evidence, not zero preferences

TRAIN only. L1.271 found list-wide ties, most at grade E. Such lists
cannot evaluate an internal preference. Test the mechanism first:
use the original alternating halves of L1.245. Decide independently
from each source parity. No model fit, new split, US FIT, L1.22,
reranker or scoring unseen external examples.

An eligible source half contains E and nothing else. Match it to
the next all-E source of identical size in the same market, parity,
and original roster order, cyclically. Exclude singleton groups
from paired comparisons, never look at held judgments to match.
On the current query's active coordinates use the mean source
document code minus the mean code of all source-parity products
excluding this list and its match (uniform per product, no grades).
Construct the same direction for the matched list on the SAME
query, with the identical background. It is not a negative label.
Compare own centered, matched centered, exact mirror of own,
raw, negative raw and unchanged. Also report own uncentered
as a diagnostic, not a competitor selected after scoring.
Original FP16 allocator; priority units 2^-32, constant uses raw.

Freeze all decisions before checking the opposite parity. Evaluate
only matched cases with a strict grade contrast on the held side,
at most one row per query. Count exclusions and list-wide ties.
Use exact scores and scales of L1.264. Require at least 128 cases
per site and beat matched, mirror, raw, negative raw and unchanged
on both means and L1.251 paired screen in each lexical view in both
sites. Also report strict repairs/losses and matched size histogram.
Fixed-action resampling describes these cases only; donor reuse
means it is not an independent generalization test. Do not infer
effects on entirely tied lists, train on held labels, or proceed
to positive-only augmentation on a failed test. Pilot restricts
each site to 32 rows including the match pool, replay separately
before all 2,048. No scores selected from the pilot.
