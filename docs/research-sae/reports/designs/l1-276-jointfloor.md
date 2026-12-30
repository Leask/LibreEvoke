# L1.276: can one direction serve ordinary and opposing preferences?

L1.275 reported seven extra JP dual wins but lost private
comparisons. On ES both hybrid channels rose and net wins fell.
Keep the six weighted angular bands. Ask first whether one
source policy can improve two continuous objectives at once,
then whether the legal action does so on real ranks.

Use only the source L1.245 lists and source L1.211 reversals.
The latter were excluded from L1.244 lists and are TRAIN only.
No private comparisons in the loss. No target labels at fit.
Replay 32 lists and 32 paired episodes/site before full size.
No reassignment, no access to US FIT or L1.22.

Ordinary loss A is L1.275 conditional exact likelihood, same
normalization and L2 penalty. Opposing loss B has one row per
episode. Orient both document differences toward their own
source winner. Let m be each native signed margin and X the
signed difference projected on the centered six bands. For
parameter b use margins m + (temp_A/norm_A) X b, divide by
one source RMS of the two sides' native margins. Average
logsumexp(0, -left, -right); same ||b||^2/12 penalty.
This is a convex surrogate, not the dual-win indicator.

For i in {A,B}, let d_i be the drop from zero to the numerical
individual minimum. Require d_i positive and the strong-convexity
residual bound <= 1e-4 d_i. Let r_i be drop at b divided by d_i.
Maximize min(r_A,r_B). Report both actual fractions and an
upper certificate: at the candidate, any convex mixture of the
two fractions bounds the minimum above; maximize its tangent
quadratic using strong concavity sum(weight_i / (6 d_i)).
Minimize the resulting scalar bound on [0,1]. Use SLSQP for
the epigraph and accept a gap <= 1e-5 in fraction units.
Also measure cosine of the two gradients at zero.

Against this compare only A, only B, equal normalized weighting,
and the same maximin with B labels permuted across whole episodes
(seed 127601), retaining opposite signs. Keep raw, reflected raw,
no change, mirror and fair orientation. Same support, FP16 and
2.5% budget, L1.275 gates in both transfers plus certificates.
Require A-only to reproduce L1.275 actions. Measure actual
training and opposite ranks. A large common fraction is not a
promotion. If the certified upper bound is below 1/2 in either
source, do not assume the losses easily coexist. If legal ranks
do not follow proxy gains, diagnose conversion before scaling.
