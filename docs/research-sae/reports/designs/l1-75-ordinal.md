# L1.75: can graded supervision identify a better ordering?

Use only the complete ordinary comparisons used by L1.68. Historical
FIT includes four grades. A binary target discards how far apart
they are. Consider the explicit working assumption

    P(Y = r | x) proportional to exp(b[r] + a[r] * s(x)).

For two independently labeled items conditioned on their unordered
pair of grades r > l, the intercepts and normalizers cancel in the
odds of the two assignments. The winning logit is therefore
(a[r] - a[l]) * (s_i - s_j). No grade input at inference.
Conditional independence and spacing are hypotheses, not properties
of ESCI. Do not treat the many derived pairs as independent samples.

Primary: a = (0, 1, 2, 3) for I,C,S,E. Divide gap by its component-
weighted training mean. Compare to L1.68; within-query shuffled gaps;
using that same relative gap to reweight ordinary loss instead of
changing the logit (same derivative at zero); and metric gain gaps
(0, .01, .1, 1). No interpolation or tuning. Same train RMS and
gain, 64 Adam steps, 768 token coefficients, bounded centered document
response, L1.50 lexical score, no teacher or extra postings.

Lock after a support-only count of training grades. Block 1 smoke,
then five historical FIT folds. Do not require grades on the dual
evaluation panel: keep all original judgments. Report ordinary results
by grade pair and held-fold counts. For advancement require component
and pooled reversal wins and net higher than L1.50, frozen, L1.68
and shuffle, no linked reversal decline vs L1.50, and component and
pooled retention of ordinary and matched agreement against L1.50.
Check reweighting separately for evidence that conditional scale
improves over simple emphasis. No clean panels.
