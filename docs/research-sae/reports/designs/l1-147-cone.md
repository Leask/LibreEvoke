# L1.147: train a shared residual on simultaneous human objectives

L1.146 rejects the common scale, not all uses of a teacher. No teacher
scores here. Historical small FIT only, current fixed folds; freeze
L1.124 both-soft coefficients, L1.68 document head, query, document
support and lexical scoring. This is not L1.76's projection of an
ordinary gradient or L1.77's single update. Fit a new 768-vector on
each training complement, never on a score from a different transform.

## Intervention

For each document peak vector h after original RMS normalization and
original head response u, replace u with

    u + (1 - |u|) tanh(h v).

Initialize v=0. Unmapped slots retain zero slack. Use original soft
membership and re-center within each document and fractional cell
as in L1.124. Thus bounded response, conserved cell mass before FP16
and unchanged support. Precompute the sparse linear map M from response
increments to score increments including centering. Validate against
the original unrounded cell formula. Train relative to actual baseline
FP16 scores with continuous increments, then actually encode the held
documents once per arm and re-score. Record rounding error, changed
slots, absolute transport and actual held loss changes.

## Training and controls

Use training ordinary RMS as scale for all tasks. Every comparison in
ordinary, human-opposed and human-agreeing tasks receives logistic
loss on its worst signed margin (split ties equally). In each task
compute both uniform comparison and uniform linked-group losses,
averaging components inside links. Normalize the six gradient vectors
separately. Enumerate simplex faces to find the smallest norm convex
combination p. Check g_j dot p >= p dot p for every normalized gradient.
Then -p/||p|| maximizes the minimum first-order decrease among unit
directions; use zero if ||p|| < 1e-9. This is local, not a guarantee
of lower loss after a finite step or higher discrete accuracy.

Take 32 full steps of Euclidean length 0.5/32, no validation-based
selection. Compare the normalized arithmetic mean with identical
budget, train a within-document feature permutation with the same
solver and steps (L1.68 permutation), and negate the final main vector.
No extra gain, annealing or search. Parameter path length is matched,
not necessarily output movement. The reverse arm is a sign control,
not a separately trained competitor.

Pilot fold 1, replay it fully. Check historical ranks against L1.124.
On pooled and outside fold 0 require the main arm to beat lexical,
hard, soft, mean, permutation and reverse on all six strict reversal
metrics (W and P, pooled/component/linked), retain lexical and soft
on ordinary and agreement wins in all three aggregations. Keep both
L1.22 panels and reserve closed. A failure must distinguish train
objectives, transfer of continuous risks and actual ranking; do not
adjust acceptance from observed labels.
