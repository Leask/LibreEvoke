# L3.12: separate fit optimality from capacity in the locked student

2026-12-29 UTC. After the published [FIT](../l3-1-first.zh.md),
[parameter study](../l3-11-spectrum.zh.md) and
[pairwise geometry](../l3-11-response.zh.md). Before seeing epoch traces
in this study. The existing loss reduction and endpoint saturation are
known. Not a new model selection rule. No alteration of L3.4.

## Existing evidence

All 42 original heads have the same feasible set. Only the reported loss
of the same *training objective* is comparable. Use the independently
pinned tc3101 receipt, exit, log hash, done, all 42 parameter files
for existing validation and all 42 aggregate traces (9 pairs of loss
and leading singular value, epoch 0 through 8). Verify by digest and
replay twice; read into memory only. No FIT features or directions, no
text, query scores, gradient replay on real rows, held topics, CPU job
or write on Rio. Ann CPU, one math thread. Retain all traces as aggregate
numbers, not parameters. No inference on the training or sealed sets.

- Per arm, verify a common initial loss and finite admissible epochs.
  Quantify from epoch 8 vs 7 and 0, monotonicity, first observed contact
  with the ceiling, and any earlier lower loss, by head.
- For each endpoint evaluate its *own* objective at all six endpoints
  of the same arm. Recover risk by subtracting the stated protection
  then add the target protection, using squared RMS. Also compare all
  epochs of matching objective. Compute a lower bound on optimization
  regret using the best such witness, and a separate bound using Jensen
  along every same-arm endpoint pair, including zero. No averaging or
  replacing the seed models in deployment, transfer or reporting.
  Measure objective-equivalent scales, not wins. Count a strict witness
  only above 1e-10. Treat nominal radii within original validation
  tolerance as FP64 evidence, shrinking witnesses conservatively.
- Main check: both, protected, all three paired orders; also publish all
  other arms including noise. Compare the certified floor with the true
  human objective contrast at the same seed's blind endpoint. Call it
  material relative to this contrast only when it reaches its absolute
  size on each of the three orders. A small floor is not a small gap.
  Do not call late progress a forecast. Do not select epochs or models.

## Closing the other side

Check whether the actual marginalized pair loss is convex under the
linear map. If yes derive a two-sided numerical test: spectral-ball
linear oracle and a feasible chord with exact protection. The same loss
and domain, not linearized human credits, rank surrogates or per-query
optima. Verify on CPU-only artificial features with the original PyTorch
loss, independent directional derivatives, scalar optima and a known
linear oracle. Construct a saturated optimum and a saturated poor head.
Keep the real gradient side closed until a separately admitted read of
authorized FIT inputs. This does not unlock any panels or add any arms.
If optimization uncertainty remains comparable with the label signal,
do not blame capacity solely on the basis of saturation.

References: [Jaggi, 2013](https://proceedings.mlr.press/v28/jaggi13.html)
on convex certificates, [Chen et al., 2025](https://arxiv.org/abs/2506.15054)
on spectral constraints. No claim that the actual projected Adam path
is Muon or that optimizer quality predicts transfer. Distinct from
[L2.55](../l2-55-feasible.zh.md), which minimized per-topic squared errors.

## Numerical follow-up, after the first artificial run

The endpoint tangent plus a search for a feasible decrease on the
oracle chord enclosed all 24 scalar optima, but maximum bracket width
was 0.15888224133101286. Use supporting planes at the other points
already visited on the same segment, never modify the feasible trial
or request another gradient. Keep the endpoint bound separately, test
the tightened bound against the same independently solved optima, and
report a full 256 x 64 x 128 artificial run even when the bound remains
loose. This addition is post hoc; no new tc3101 evidence, disclosures,
acceptance rule or step schedule.
