# L3.14: where can the human-loss improvement come from?

2026-12-29 UTC. Exploratory reanalysis, **not** independent testing.
After [the published training table](../l3-1-first.zh.md) and
[solver audit](../l3-12-gap.zh.md), before computing this decomposition.
The loss drops, weak changes in win counts and effect of protection are
already known. [Original directions](../l3-0-anchor.zh.md) ·
[Conditional loss](../l3-0-order-signal.zh.md) ·
[Unchanged transfer decision](l3-4-paired.md).

## Falsifier

Could the *coarse-only* learner make nearly the same progress on full
human loss F without reducing the conditional order cost? Only the six
coarse endpoints supply both F and the common eligibility loss C at
the same parameter, along with the initial values. Use all six.

- Check pins of l3-1-first.json and l3-12-gap.json, tc3101 identity,
  all 42 start/end/radius records and win totals. Subtract the recorded
  quadratic guard where applicable. Never compare raw objectives from
  different arms, or equate the best observed C with a lower bound.
- At each coarse endpoint compute F decrease = C decrease plus decrease
  in F-C. Normalize the latter by 6/4 to express loss per true 3>2 pair.
  Contrast conditional direction and win counts (gain and harm).
  Is the conditional change larger than 10% of the magnitude of the F
  improvement? Label it small only if below this boundary at all six
  endpoints. Report signs even for small changes. Loss units are nats.
- Separately compare F improvement of each arm to *both* at identical
  seed and guard. For coarse call >=90% in all six a large reproducible
  **alternative** path to lowering F, never a decomposition of both.
  For protected both versus blind and noise report F differences and
  raw fine and coarse win-count differences. Do not promote a head.
- For each arm report the arithmetic residual change in F minus its
  own unpenalized objective. Only for coarse can this be called the
  conditional cost. For both it must be zero. Reproduce every protected
  versus unprotected true-loss contrast from L3.12.
- Show whether conditional progress necessarily reflects a change of
  within-tier raw margin. Validate on independently enumerated PL
  permutations and crafted counterexamples including reversed signs,
  pure shifts relative to the explicit zero and a preserved raw margin.
  Keep the single-zero, 2 x grade 3, 2 x grade 2 setting. No real
  per-row diagnostics, no reconstruction from aggregate probabilities.

## Boundary

Only already published aggregate records on Ann, one CPU thread. No raw
inputs, labels, role files, models, training, new inference or Rio jobs.
Two independent deterministic replays. If the coarse path explains a
similar-sized drop, explicitly reject using total F as a proxy for
direction learning. If not, still require a true-vs-blind comparison.
Any future same-logit diagnostic must be separate from model selection;
do not change the frozen 47 readers, scoring or sealed evaluation.

## Post hoc falsifier after aggregate replay

The initial conditional loss and the six coarse endpoints are all above
log(2), despite more wins than losses. This was **not** a pre-registered
test. Calculate a guaranteed improvement by halving every conditional
log-odds (convex cross entropy) *without any reordering*. For each
endpoint compare the bound with the observed conditional improvement.
Require a single strictly increasing transformation of all logits in
one question, not independent adjustments to incomparable pairs. Treat
the zero anchor as known only for the mathematical illustration. Do
not fit a temperature, alter F, use the transform to score, infer a
distribution shift, or attribute the same result to protected both.

## Further post hoc identification at the common origin only

The same four classifications were evaluated at zero parameters. Recover
the mean conditional log-odds at that point from first + second - 2 blind,
canceling the even part under a simultaneous sign reversal. Check
matched and both, the reverse completion and the shared starting value
across all seeds and guards. Compare against full permutation enumeration
on constructed slates. Do not subtract unlike fitted endpoints.

Use normalized channel RMS and a finite-slate variance bound to sandwich
the minimum of the frozen conditional CE along a scalar rescaling. At zero
the derivative is minus half the mean conditional log-odds; on the positive
half line it is concave. Bound the location and guaranteed value via
curvature, verify against direct numerical minimization on artificial
five-item rows, including a flat case. This only interprets a proxy;
it is not a training proposal, fitted temperature or evidence on new data.
