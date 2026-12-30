# L1.172: paired falsification of the frozen action policy

Historical FIT out-of-fold scores only. No student, tuning,
new labels or independent panel. Restore the L1.171 coefficients,
normalization and training frequencies. Reconstruct the selected
slot and sign even for abstainers. Pilot held fold 1 and require
identical replay. Check both gated and forced scores against
stored scores, including the last bit of each opposing decision.

Shuffle exactly one axis within held fold and exact positive
support size: gate among all documents, signed direction among
active documents or slot weight rank among active documents.
Use all documents, not just those participating in duals. Keep
the other axes fixed and preserve the number of moves. Repeat 31
times per axis with fixed seeds. Compute score changes directly
from FP16 slot deltas and the query's value at that atom.

For each opposing rectangle replay neither, only the first item,
only the second, and both. Record W (two strict wins), P (W less
two strict losses), single-item average gain S, destructive events
(both fail to win together but either edit alone would win), and
synergy (joint win with neither single edit winning). Include
ordinary losses of previously correct opposing sides in the
accounting, not just newly available wins. Do not equate the raw
event count difference with the interaction W11-W10-W01+W00.

Compare original S and joint W gain to the 95th percentile of
paired shuffles, by raw count and linked-group mean of component
means, pooled and excluding fold 0. Require a strict excess in
all four views to call an axis supported for that measure.
Require positive S in every view before attributing a failure
to joint interference alone. This is a mechanism screen, not
a claim of significance, general ranking or independent success.
