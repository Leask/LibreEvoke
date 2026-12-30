# L1.300: pool possible competitor sets, not just observed changes

Original L1.245 TRAIN lists, L1.264 four lexical offsets, identical
L1.251 FP16 allowance. Thirty-two then 2048 per market, fixed order.
No L1.298 tail or L1.22 data. Evaluate a human teacher with source
half only. Each query has two tests, A to B and B to A. All four
mix cells share the same action. Not a trained model.

For each strict human pair, hold the pair in the source half.
Retain every other competitor independently given p, integrating
p uniformly from 0 to 1. Under the unchanged hybrid order, assign
the absolute change in DCG@10 from exchanging their positions,
averaged over those contexts and the four mixes. This weights by
the gain gap times the expected discount gap; no sampled IDCG.
It is neither a model of traffic nor the actual realized nDCG.
Use the weighted average of centered unit posting contrasts from
better to worse, then L1.250 choose including raw fallback on
silence. Compare full-slate absolute DCG weights, gain gap only,
thinned discount only, L1.251 equal votes (exact action replay),
reversed proposal, raw and no movement. Use stable original ties.

Score only held products in the four actual full half lists.
Undefined differences are zero. Equal weight cells, sides, queries.
For each site require positive 2.5th percentiles (4096 paired query
draws) on nDCG vs equal votes and full DCG, positive mean nDCG vs
both factor ablations, raw, reversal and unchanged, and no mean
strict-accuracy cost vs equal votes or unchanged. Require at least
one changed action against equal votes. Do not select a secondary
arm on these tests. If no advantage, do not train on this target:
separate the shared human direction from the extra ranking weights
before increasing scale.
