# L1.249: distill signed cross-family credit into the query encoder

Freeze L1.248 and use only its source-market TRAIN outputs for learning.
Never use destination labels, paired query identity or documents to
encode a query. ES -> JP and JP -> ES are separate, never pooled.
Pilot 32 then 256 then 2,048 lists per market. Do not retune or use
L1.22, US or an online reranker. This is a TRAIN screen.

Normalize each half's ridge direction to unit L2 (zero stays zero).
Credit is the opposite half's average strict and head gain relative
to reversing that direction. The sum of the two credited directions
divided by two is the per-query target. No fallback direction teaches
a preference. Fit a shared linear slot model with squared error,
averaged over slots, summed over queries and unit ridge. Centered
midranks within each Q64: L1.246 first four inputs, projection norm,
effective bias, gate, weight divided by gate, mean, maximum, weighted
mean and RMS off-diagonal unit projection similarity (L1.239).
No query- or document-keyed lookup at inference.

Controls: keep the same head but remove credit, use absolute credit,
or shuffle source labels in the teacher with real credit held fixed;
drop all four similarity columns and refit; use weight only, reflect
weight, weight minus frequency rank, no move, exact opposite of the
student, and exact expectation under independent sign choices. Same
L1.216 movement, FP16, support and scoring codes. The placebo changes
the axis, not the information in the scalar credit.

At full size require both markets to beat every control in whole-list
strict accuracy and nDCG@10, W and P on L1.211 reversal cases, while
retaining at least the better of no movement and weight-only private
counts. Only then consider historical hybrid FIT. Report nonzero
targets, list alignment to the target at destination (diagnostic
only), and list and reversal results regardless of outcome.
