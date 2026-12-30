# L1.145: is global calibration alone a viable remedy?

Use L1.144 frozen FIT scores only. For each fixed source A, B separately,
analyze scores w0 S + t w1 T for one common finite t >= 0, retaining
the original fold-specific coefficients. S is headed soft; T is Qwen.
No per-fold choice, no tuning or export of multipliers, no new data.

Check necessary conditions only, dropping the placebo and ordinary rules.
Require strict improvement in reversal W and P, for counts, component
and linked means over lexical, hard and soft. Require agreement W not
lower than lexical and soft. Check both all and outside-zero scopes.
Also check soft only to distinguish a stronger-control conflict.
Use exact strict improvement without the extra 1e-12 numerical cushion
and allow 1e-12 tolerance in agreement. This relaxes the L1.144 screen.
An empty feasible set rules out this one-parameter family
under the original constraints; feasibility would not justify promotion.

Treat the saved binary numbers as exact reals. A pair can change sign
only at the rational root of its affine gap. Group equal roots, evaluate
ties separately and both adjacent intervals, including zero and the
unbounded final interval. Never count a tie on either side as a win
or a full loss. Use integer units for all aggregate numerators. Verify
zero and one against saved decisions, and compare a toy sweep against
direct rational evaluation. Pilot fold 1 then repeat on all five.
Report feasible region counts and a smallest conflicting subset of
constraints, not the best t. This tests ideal arithmetic on fixed scores,
not independent per-fold scales, new models or deployment rounding.
