# L1.77: one direction, one training-only step

L1.76 suggests that the early ordinary signal may transfer better.
Test a single step, not a checkpoint search. Same centered document
gate and lexical baseline as L1.68. At zero let m be the vector of
ordinary margins divided by the training RMS, w their component weights,
v a proposed unit descent direction and a the derivative of m along v.
For logistic loss on the linearized margin the second derivative
is at most v2 = .25 sum(w*a*a). With .001 squared norm penalty use

    s = max(0, sum(w * sigmoid(-m) * a)) / (v2 + .002).

The bound is only for linearized margins. Evaluate the actual tanh
and FP16 response. Do not adjust s after looking at the held fold.
One shared 768-vector, no teacher, second query or reordering stage.

Primary: exact ordinary gradient descent direction. Controls: same
after shuffling peaks within each document, unit gradient sign, and
the direction of the L1.68 terminal vector with a fresh step from
zero. Replay L1.68 terminal parameters separately. Also include
the normalized sum of the unit initial ordinary and joint reversal
descent directions, using the same ordinary step rule. Record step
and actual training change. Only historical FIT, block 1 first.

Require higher component and pooled reversal wins and directional
net versus frozen, L1.50, L1.68 and permutation; no linked decline
versus L1.50. Require retention of ordinary and agreement component
and pooled relative to L1.50. Compare the two controls on direction
before attribution. Never promote a diagnostic arm based on its
score. No clean data.
