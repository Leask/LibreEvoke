# L1.85: which side of the decision boundary actually moved?

No new fit. Replay L1.84's document scores, conditional controls,
unmodified lexical reference and the L1.82 student. Run historical FIT
block 1 and verify all five folds. No new labels, no change to folds,
no teacher, competitor or per-query switches at inference.

For opposite human choices align each query margin toward its own
winner. Let c be their half-sum, b the absolute half-difference.
Both win exactly when c > b, both lose when c < -b. Tabulate transitions
among both wrong, nonpositive direction without both wrong, favorable
direction without both right, both right. Audit exact-zero directions
separately. Partition gains/losses by whether the old and new direction
are favorable. Relative to the lexical reference, L1.82 and repeated
exposure, attribute strict wins and directional net to c versus b
symmetrically across the two possible coordinate swap orders, not by
picking a winning arm per question. Report pooled and component results.

Stratify by the teacher's strict result (rescues, breaks, both fail,
both win) and check who wins on human comparisons. Report agreement
with the sign of teacher contrast where the old head is right but
the teacher wrong and vice versa. These are descriptive partitions
using held judgments, not a routing policy or a counterfactual causal
estimate. A deficit on c despite lower KL calls for human-aware
supervision; a deficit on b calls for examining suppression of shared
bias without suppressing correct agreement.
