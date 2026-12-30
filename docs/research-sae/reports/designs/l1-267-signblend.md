# L1.267: transferable direction at fixed log distance

TRAIN only. Each market, query, product order and pair of halves
as in L1.264. No data selection, retokenization, US or L1.22.
L1.266 supplies checked semantic scores but no fitted coefficient.
Use the L1.264 reference coefficient for each source parity, fixed
for both halves. Only multiply this lexical term by 1/2, 1 or 2.
No new encoder, no tunable step, no test-time use of judgments.

Count human-strict pairs whose correctness changes between the two
outer options in the source half. If one option wins more pairs than
the other, choose that direction. Otherwise hold (even if both beat
hold). Count separately lack of changes and a tied net vote. Compare
the held half using all queries, zero differences on undefined metrics.

Compare against hold, query-equal highest mean source strict accuracy
among the three constants (hold wins ties then down), the exact
opposite action, and exact mean over all other source actions with
identical changed-pair count, including holds. A singleton keeps its
own action. This is the expectation over derangements, not a ratio
averaged before scoring. Also record simultaneous two-half decisions,
their agreement and its matched null; for the latter hold the observed
decisive subset fixed and condition the other draws within the same
source evidence group on not holding. Self only if no alternative.
No thresholding on that subset and no use in fitting.

Lock a 32-query replay first; verify source and held primitives in
the 2,048 runs. Report 256-prefix coverage. Primary: both strict
accuracy and nDCG@10 must improve vs every control, and the fifth
percentile of paired query resamples of each equal average must be
positive in both markets on both tokenizations (L1.251 screen).
The resampling diagnostic fixes fitted policies and null expectations.
If it fails, do not fit a per-query shrinkage model from this signal.
This is a test of available information, not a deployable policy.
