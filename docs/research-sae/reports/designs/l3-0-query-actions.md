# L3.0: can a budgeted joint change help when no single swap can?

[Routing](l3-0-joint.md) · [Exclusion bound](../l3-0-rank.zh.md) ·
[Work](../l3-0-posting-work.zh.md) · [Acceptance](l2-series.md)

**Scope before seeing data:** synthetic engineering tests only. No new
score on the 531, no training or change to L2.88 or j3002. Future use
on fresh TRAIN requires the original gates and another data/compute lock.

## Hypotheses and controls

1. A lookup that bans each DF-increasing substitution separately can
   miss a legal joint change. Reproduce a case requiring both changes
   to win that no single affordable change solves. Require one other
   case where each single change has zero ranking benefit but the two
   together win even without mutual financing. Preserve the unmodified
   option and report ties by preferring fewer changes.
2. Reusing the frozen top ten or hundred as opponents can overstate
   gains. Require an originally absent, unjudged opponent that enters
   under a swap and removes an apparent win. Do not assign it a grade.
3. Full-corpus, tie-inclusive replay can be shared across alternatives
   by monotone score bounds. Require exact equality of all judged
   scores and graded readouts to separate, fresh full-corpus scans on
   synthetic signed-off cases (including zero threshold, changed and
   shared ties, sparse zero, rounding-sensitive lexical contributions
   and cuts at 10, 100 and 1,000). No approximation to meet resource limits.

## Finite family, deliberately narrow

One positive wide native query with stable amplitude rank (smaller key
breaks ties), matched to the original Q64, and one frozen D192 snapshot.
Use up to eight original slots nearest the boundary and up to eight
following positive slots. Compare all equal-size deletions and insertions
of size one or two in those bands. A new key takes the weight of the
equally ranked removed key, not its native amplitude. Each support occurs
once even with equal weights. All other original weights and every lexical
term remain unchanged. Forbid additions with zero DF (would mask a
deletion). Keep all bundles with combined DF no higher than original,
including ones with an unaffordable constituent. Check against actual
posting lengths. The smaller widths and caps in unit tests are fixtures.

Maximum 1 + 64 + 784 = 849 states. This constant is not a claim that
the band is representative. Filling in a wide code from a previously
truncated Q64 is forbidden. At inference the choice must use just the
query encoding and immutable index statistics, before posting access.
The replay, counterfactual scores and judgments are offline only.

## Interpretation

A positive example establishes possibility, not prevalence. A zero
result within this restricted family does not rule out other atoms or
amplitudes. Before fitting, separate attainable, transferable and
learnable gain. Require evidence that joint changes improve over no-op,
single changes and additive choices on distinct groups, not just more
attempts. Distinguish jointly funded from jointly effective. Preserve
all regression cases and count resource effects and inactive queries.
If no joint room or no transfer, do not train the same family anyway.
Do not infer a clean negative from a missing judgment or use an oracle
action as the deployment baseline.

## Additional falsification before implementing interaction contrasts

After synthetic replay and policy checks, but before measuring contrasts:
for a fixed query, metric and exact old-to-new pairing, test if legal
utility changes can be written as a sum of per-transition utilities.
With two affordable transitions subtract both observed single changes.
Otherwise subtract the affordable partner and compare the marginal of
the same unfunded transition across different partners, leaving each
partner out of its own reference. A sole witness is unidentifiable,
never a zero measurement. Never score a forbidden single to fill a gap.

Check this characterization against an independent linear solve on small
menus. Require an example with zero score interaction and nonzero rank
contrast under different funding partners. This falsifies the shortcut
from a nonadditive metric to semantic synergy. No change to the family,
production scoring, real data access or routing.
