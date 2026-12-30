# L1.157: test the trained decision at original strengths

Historical FIT only. No fitting or threshold selection. Reconstruct
the L1.156 ridge, negated and shuffled pre-head movements from stored
coefficients. Check held scores and training ranks against their
original receipts before interpreting any constrained outcome.

The only eligible policy replaces at most one Q64 item per query.
Use the original 57..64 and 65..72 bands of L1.155. Select the weakest
incumbent and strongest entrant by their new pooled values. Only
exchange when the latter strictly exceeds the former. Ties inside
a side prefer the later incumbent and earlier entrant in original
rank order. Keep original FP16 strengths throughout, including on the
entrant. No action for incomplete bands.

Controls: repeat with negative and shuffled pre-head directions;
allow multiple strict crossings in order (no more than eight);
use the same single action mask but uniformly derange each selected
slot on its respective side with nonzero cyclic offsets, seed 115701.
The mask matches query identities and exchange count, not DF. Compute
training and held outcomes jointly, not as sums of potential gains.
Record what fraction of proposed crossings drop an original atom to
zero in the new token path. This is distinct from a changed order
between two surviving responses.

Use the L1.156 gate with strict opposing W/P dominance also over the
original full ridge and all new controls under all weightings, both
scopes. Apply the same retention and FIT traffic tests. Validate fold
1 exactly in the full run. This probe needs both original and adapted
head values; equal posting width does not imply equal encoder latency.
No independent panels, production integration or runtime reranker.
