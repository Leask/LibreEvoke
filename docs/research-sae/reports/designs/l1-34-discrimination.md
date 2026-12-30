# L1.34: supervision on changes of intent, not item popularity

Historical FIT only. L1.33 could not change the intent contrast.
Confine this intervention to projected weights on existing query atoms;
fixed document and BM25 scores. No online teacher or item rescoring.
This research computation does require a frozen reference query bank.
Do not claim equal serving latency from equal postings.

For an active query atom use relative strength, negative log DF in
training documents, mean positive strength in those documents, query
frequency and occurrence among ten nearest other training queries
by sparse cosine. Never include the query itself in either query
statistic. Smooth frequencies by one. Center features at the
mass-weighted query mean. No IDs or teacher outputs. Precompute each
score's derivative w.r.t. these coefficients before fitting.

Train a single five-parameter ridge direction. Each training dual
example has one row: derivative of the sum of both oriented margins.
Normalize it to unit length if nonzero, so shrinking scores has no
benefit. The target is +1 (grow the contrast), not the magnitude of
a noisy advantage. Each component gets one vote per role. Mix 75%
dual, 25% ordinary with ridge .1. Use all ordinary edges with the same
row normalization. Evaluate actual strict wins after FP16 rounding.
Take the same 25% steepest mass transfer operator as L1.32 for all
arms. No output bias, no choice on held outcomes.

Controls: ordinary-only, dual-only, randomized dual orientation per
query pair, no neighborhood feature, untrained IDF-only and opposite
direction. Also compute exact intent-direction hits and paired ordinary
changes. Training documents and reference queries must be disjoint
from held families/queries; preserve all five blocks. Smoke block 1
first. Use L1.32's retention and joint gates, including direction
separation from controls and positive pooled and outside changes.
No other panels unless a viable frozen model emerges.
