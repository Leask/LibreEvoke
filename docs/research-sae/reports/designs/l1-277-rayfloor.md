# L1.277: common angular direction with separate training magnitudes

In L1.276 the joint fraction fell to 25.18% in JP even though
the initial gradients were not opposed. Is that because the
continuous tasks want different amplitudes? Do not optimize
on destination data. Keep both source losses, normalizations,
six parameters, 2.5% movement, splits, controls and gates.
TRAIN only. Pilot 32, replay, then both full sources.

Denote the two normalized source improvements by r_i. Allow
b_A and b_B to lie on one common ray at different nonnegative
radii. Maximize min_i r_i(b_i) numerically with SLSQP.
For conditioning, measure each radius in units of the norm
of that task's separate optimum. Initialize by averaging the
two unit directions. Parameterize B by a positive ratio of
scaled radii (numerical search [0.001,1000]). Verify quality
against a bound valid on ALL rays, not only searched ratios.

Each r_i is mu_i-strongly concave with mu_i = 1/(6 d_i).
At b_i, write g_i for its gradient. Select opposite normals
h_A = g_A and h_B = -c g_A, c nonnegative minimizing
||g_B+c g_A||. If g_A is zero use zero for both. For any
two points v_i on a common ray, one h_i dot v_i is at most
zero. For this i, strong concavity and completing the square give

    r_i(v_i) <= r_i(b_i) - h_i dot b_i + ||g_i-h_i||^2/(2 mu_i).

The larger of these bounds certifies the joint optimum from
above. Require a gap <= 1e-5. Also compute it for the source
label permutation. Compare the resulting floor to the L1.276
certified floor, reporting both differences and the B/A norm
ratio. If both floors now exceed half, scale was a material
restriction where the equal-amplitude bound failed.

Use b_A for ranking and retain the L1.276 name joint for the
new method. Use column average for the original equal-amplitude
maximin, checking its old steps and hybrid results. Keep duals,
bands, permuted joint-ray, and remaining controls. Check that
using b_B instead preserves orders and report any changed FP16
actions from score binning. Do not choose between them by rank.

On the two source tasks also measure unregularized data loss
reductions from zero: continuous per-task optimum on this ray,
the common b_A prediction, then the true b_A allocation. A
non-positive last reduction when the first is positive loses
the training gain before transfer. Otherwise if source rank
counts decline despite positive realized loss reductions,
the surrogate itself is suspect. No model selection by these
diagnostics, US FIT, L1.22, reranking or deployment.
