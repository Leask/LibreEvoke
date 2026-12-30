# L1.173: signed finite effect supervision for a token head

Historical FIT only. Pilot held 1 before five-fold replay. Do not
choose among methods after observing results. Do not use the
compatible oracle assignment as a label, or the held predictions
for fitting. No test panel, runtime reranker or product change.

For every TRAIN posting hit by a judged key compute both actual
inward FP16 +/-25% edits, one at a time. Apply a posting to ALL
keys of its document in a comparison including both sides of a
rectangle. Non-hits cannot change the comparison. Accumulate its
change in ordinary wins, opposing W, opposing P and agreeing W;
each under counts (mean) and link-balanced component means.
Check both signs against explicit sparse document rescoring of
sampled influential postings. Also verify exhaustively on toys.

For each of eight objectives let r be that posting's gain for
plus minus its gain for minus. Both use the same baseline. This
is a directional contrast, not utility relative to no-op. Let h
be unit-length L1.67 document peak state, p the posting weight
normalized over mapped slots of the document, x=h-sum(p*h).
Compute the unit vector proportional to sum(p*r*x) in training.
This maximizes the objective's first derivative if the slot is
drawn from p and the conditional sign probability is a sigmoid
of the inner product with x at zero. It is not a derivative
through ranking or a guarantee on deterministic argmax.

Compute one score per head and mapped slot, p times the dot
product. Select the slot with highest absolute summed score,
ties by CSR order. Apply the sign only when ALL eight heads
strictly agree at that slot, otherwise abstain. This rule makes
no promise about joint effects, so measure actual FP16 rankings
both on train and held. Controls: remove agreement, reverse the
agreed choice, or shuffle centered token supervision within
training documents (same permutation for all heads) and refit.
No per-ID parameters or query features at document application.

Only the agreed policy can advance. Keep support, visits and
positive storage. Require strict W and P gains vs all L1.171
arms and new controls, counts/component/linked in full and
outside 0, ordinary and agreeing retention vs live/soft/lexical
for every weighting and scope. Require positive training W
gain over live in all training complements before expansion.
