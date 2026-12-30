# Model Planning

Status: active model follow-up plan subordinate to the
[Product Roadmap](product-roadmap.md), the current engineering planning authority.

Updated: 2026-12-30

This document owns the detailed follow-up work removed from the Beta 1 model
technical reports ([English](technical-report-evoke-model.md),
[Traditional Chinese](technical-report-evoke-model-zh.md)). The reports retain model
design, frozen evaluation results, limitations, and broad future directions.
This plan is neither a list of shipped improvements nor a new model release
contract. It does not authorize a model replacement, index rebuild, deployment,
or change to default approximation policy.

## Research handoff: L4 (proposed, not running)

The [L4 research goal](research-sae/reports/designs/l4-goal.zh.md) replaces
further L3 tuning. Test whether offline evidence about *where* a document
answers a query improves a one-pass sparse student beyond the same examples
and teacher scores. No online teacher or extra document reads.

- [L1.308](research-sae/reports/l1-308-repeatspace.zh.md) closes the
  historical product-pool direction studies below.
- [L2 protocol](research-sae/reports/designs/l2-series.md) and
  [same-corpus comparison](research-sae/reports/l2-88c-results.zh.md):
  the exposed Bengali FIT panel is not a selection or confirmation set.
- [L3 review](research-sae/reports/l3-3-recovery-review.zh.md) and
  [closure](research-sae/reports/l3-0-progress-20261230.zh.md):
  the interrupted document stream is preserved, not accepted. No tail
  recovery, scoring of the partial corpus or opening of the reserved panels.
  L4 is a separate prospective study, not another run of the L3 heads.

## L1: Libre 01

The [L1 research plan](research-sae/reports/designs/l1-libre-01.zh.md)
starts with offline retrieval baselines. The
[L1.0 report](research-sae/reports/l1-0-frozen-retrieval.zh.md)
compares frozen sparse retrieval and BM25 fusion on the full background.
Most validation queries also occur in published training data. The
[L1.1 design](research-sae/reports/designs/l1-1-text.md) and
[text experiment report](research-sae/reports/l1-1-text.zh.md) separate
the regression panel from later UK written answers. Keep WeMM 9B as an
offline teacher. [L1.2](research-sae/reports/l1-2-rank.zh.md) tested
candidate-only rescoring under a [fixed protocol](research-sae/reports/designs/l1-2-rank.md).
Token evidence and centered distillation did not clear the transfer and
retention gates. [L1.3](research-sae/reports/l1-3-select.zh.md) then
tested selective reranking on new graded judgments under a
[locked protocol](research-sae/reports/designs/l1-3-select.md). Two
score distributions predicted change magnitude, not reliable net gain.
[L1.4](research-sae/reports/l1-4-evidence.zh.md) combined term, numeric
and atom evidence. It beat the locked two-score control by .01035 nDCG@10
on ESCI judged lists but lost .00947 against the original blend on
retrieved WANDS candidates. Keep the feature study, not the weights.
[L1.5](research-sae/reports/l1-5-shift.zh.md) retrained on retrieved
slates with incomplete judgments. A penalty on gap changes recovered
most of the WANDS loss but did not clear the locked advancement rules.
Compare the direction of corrections at matched starting margins and
matched score-change magnitude before scaling. Blind review packets
are prepared, not adjudicated.
[L1.6](research-sae/reports/l1-6-pairs.zh.md) matched initial gaps
and projected pair preferences. It did not beat the equal-amplitude
control or transfer reliably to held-out TREC passage pools. Separate
partial relevance from exact answers, and measure the discounted
gain of actual crossings. Keep the original ranking in production.
[L1.7](research-sae/reports/l1-7-utility.zh.md) tested ordinal gain,
exchange sensitivity and selective distillation. The primary arm
trailed XA even after matching FIT inversion counts. Separate ordering
among judged documents from the slots they occupy. D and XA often
propose the same first move. Check whether new text evidence can
detect shared errors before training another correction or selector.
[L1.8](research-sae/reports/l1-8-signals.zh.md) found useful joint
text evidence on product lists but a loss on judged passage pools.
Better teacher-margin imitation did not reliably improve ranking.
Test compact contextual alignment and out-of-fold residual supervision
before adding a mandatory reranker or changing the posting format.
[L1.9](research-sae/reports/l1-9-encoder.zh.md) kept inference to
independent sparse encoding and a single hybrid retrieval. A contextual
impact head improved the reduced query budget on ESCI, but residual
distillation did not separate reliably from shuffled supervision.
Keep the reranker offline only. Test whether judged boundary pairs
can be corrected by a shared encoder without breaking good margins.
[L1.10](research-sae/reports/l1-10-boundary.zh.md) found that the
boundary loss drove both sides near their lower scale limit. A fixed
BM25 coefficient change recovered similar gains without training.
Require a separately calibrated reference and a shuffled-teacher
control before crediting an encoder with improved discrimination.
The [L1.11 crossed-preference study](research-sae/reports/l1-11-cross.zh.md)
found substantial label-aware query reweighting headroom on fixed postings,
but neither crossed loss nor query-only distillation transferred reliably.
Tying atoms by token lowered the FIT upper bound by 8.49 points.
The [L1.12 atom-direction screen](research-sae/reports/l1-12-atom.zh.md)
found no CAL win over shuffled columns. Even on identical queries,
teacher gains shrank with disjoint products at matched supervision counts.
The [L1.13 three-pool screen](research-sae/reports/l1-13-consensus.zh.md)
rejected the same-sign intersection as a distillation target. Jointly
solving the two sets of constraints was more promising.
The [L1.14 allocation study](research-sae/reports/l1-14-share.zh.md)
learned some correction shares but did not reliably beat allocating
by original strength at matched signs and budget. The full FIT follow-up
did not establish a ranking gain. The
[L1.15 exchange study](research-sae/reports/l1-15-exchange.zh.md)
found a small same-query transfer effect, not a reliable gain over
within-token permutation. Abstention reduced damage but also removed
useful moves. A continuous equal-cap diagnostic left room for multiple
moves, not evidence that they transfer. The
[L1.16 joint study](research-sae/reports/l1-16-joint.zh.md)
found no reliable advantage for spreading the same mass across pairs.
A second pair helped under a common cap but spent more. A hindsight
single move with a flexible step could preserve most observed wins;
this does not show that the step is predictable. The
[L1.17 step study](research-sae/reports/l1-17-step.zh.md)
found no reliable transfer of learned activation or dose. Under one
shared decision per query and fold, adding a half step to no move
or a full step bought three additional hindsight wins in the repeat
panel; allowing the opposite sign bought another 528. These are
bounds, not learned gains. The
[L1.18 sign study](research-sae/reports/l1-18-sign.zh.md)
found more reachable wins for selected endpoints than random ones,
but the learned sign did not reliably beat the original direction.
Silence is uninformative; even separately witnessed losses in both
directions did not establish a transferable reason to stay put.
The [L1.19 residual study](research-sae/reports/l1-19-residual.zh.md)
kept the proposal unless a second product pool challenged it and a
cross-fitted correction predicted a gain. Neither batch established
ordinary non-inferiority under linked resampling or reliable dual gains.
Strict challenges contained only about 16% of sign-reachable rescues.
With the largest linked block excluded, direct dual supervision within
challenges averaged fewer than one distinct query per fold.
The [L1.20 margin study](research-sae/reports/l1-20-margin.zh.md)
expanded direct supervision but neither preserved ordinary ranking
under the specified test nor reliably improved dual ranking. Screening
by sign-crossing slack yielded 19.54% more distinct informative
query/product pairs than minimum absolute gap, without adding linked
groups. Keep the reference frozen.
The [L1.21 supervision study](research-sae/reports/l1-21-depth.zh.md)
compared one, two and four family-disjoint witnesses per known query.
Extra votes helped some ordinary comparisons, but neither matched-query
nor fixed-budget tests established dual transfer. Even with expanded
supply, only five and four linked groups had unilateral dual opportunities
in the four-witness cohorts. Exact early stopping saved about 27% of
replayed slots, not 27% of distinct judgments. The aggregate vote trend
reversed within fixed actions; repeated complementary pools alone can
produce a negative trend under shuffled preferences.
The [L1.22 fixed-pool study](research-sae/reports/l1-22-transfer.zh.md)
sealed new US large-version product families. Only 32 of 1,908 DEV
dyads had a strict reversal; seven had private preferences on both
sides. Other panels remain sealed. A privileged opposing-query signal
helped on historical FIT but its query-only student did not.
The [L1.23 document correction](research-sae/reports/l1-23-bias.zh.md)
lost 107 joint wins and did not reduce absolute common bias.
The [L1.24 lexical screen](research-sae/reports/l1-24-lexical.zh.md)
identified a scale-sensitive surrogate: shrinking scores improved loss
without changing ranks.
The [L1.25 interval fit](research-sae/reports/l1-25-interval.zh.md)
removed the incentive to shrink, but document flattening saved 130
and broke 131 joint wins.
The [L1.26 offline witness](research-sae/reports/l1-26-witness.zh.md)
improved ordinary preferences, but both intervals for the joint gain
included zero.
The [L1.27 common-atom split](research-sae/reports/l1-27-split.zh.md)
improved pooled counts but lost component and ordinary accuracy.
The [L1.28 attribution](research-sae/reports/l1-28-attribution.zh.md)
found the largest teacher loss on common atoms without two-sided
separation. Even isolated two-sided decisions did not beat placebo.
The [L1.29 field diagnostic](research-sae/reports/l1-29-fields.zh.md)
found omitted matches, but unfiltered expansion would cost 6.36x
the lexical postings and did not yield reliable joint gains.
The [L1.30 fixed-budget study](research-sae/reports/l1-30-budget.zh.md)
traced scan savings to high-DF removals. Title supervision did not beat
simple replacements.
The [L1.31 dense check](research-sae/reports/l1-31-dense.zh.md)
found an ordinary advantage of 4.39pp over the sparse hybrid but no
reliable dual advantage.
The [L1.32 private anchors](research-sae/reports/l1-32-anchor.zh.md)
improved ordinary ordering without establishing teacher specificity.
The [L1.33 local priors](research-sae/reports/l1-33-reference.zh.md)
reduced absolute common bias without changing intent contrast.
The [L1.34 training study](research-sae/reports/l1-34-discrimination.zh.md)
did not beat randomized supervision.
The [L1.35 decomposition](research-sae/reports/l1-35-polarity.zh.md)
showed that more correct reversals can coincide with lower net
orientation.
The [L1.36 bank imprint](research-sae/reports/l1-36-imprint.zh.md)
improved probe agreement, not human joint wins.
The [L1.37 transpose audit](research-sae/reports/l1-37-transpose.zh.md)
localized the drop to the top ten of the held queries.
The [L1.38 competitive frontier](research-sae/reports/l1-38-frontier.zh.md)
improved teacher top-ten agreement by 3.57pp but lost 57 human joint
wins in aggregate.
The [L1.39 feasibility replay](research-sae/reports/l1-39-ceiling.zh.md)
found ample fixed-slot capacity with privileged human labels but
lost joint accuracy under direct teacher imitation.
The [L1.40 interaction study](research-sae/reports/l1-40-interaction.zh.md)
recovered teacher direction on the true competitor rectangles.
This used the identities of human reversal examples and is not
evidence of out-of-sample improvement.
The [L1.41 mining experiment](research-sae/reports/l1-41-mining.zh.md)
identified which information mattered: supplying the query pair had
more impact than supplying the product peer.
The [L1.42 exposure control](research-sae/reports/l1-42-exposure.zh.md)
lost 6.53pp against matched random removal after excluding incident
queries.
The [L1.43 title study](research-sae/reports/l1-43-phrases.zh.md)
did not beat a prefix on lexical contrasts.
The [L1.44 encoded sketches](research-sae/reports/l1-44-synthesis.zh.md)
lost 2.74pp against the frozen hybrid.
The [L1.45 deletion study](research-sae/reports/l1-45-extract.zh.md)
retained half the privileged improvement with title matches, but
even random words benefited under a privileged activation rule.
The [L1.46 trigger study](research-sae/reports/l1-46-trigger.zh.md)
found that the student could choose a useful orientation given the
true reversal identities. These identities are not available at inference.
The [L1.47 common evidence study](research-sae/reports/l1-47-contrast.zh.md)
revealed that 628 of the 640 extra joint wins were accounted for by
more reversals in the arithmetic decomposition.
The [L1.48 conflict audit](research-sae/reports/l1-48-agreement.zh.md)
found both reversed and same-winner judgments inside 309 dyads.
Only 91 of 4,682 net ordinary losses came from matched agreements.
The [L1.49 posting role fit](research-sae/reports/l1-49-role.zh.md)
improved ordinary comparisons by 266 over scalar calibration but
put nine of ten coefficients at the lower bound and lost dual wins.
The [L1.50 calibrated fit](research-sae/reports/l1-50-calibrated.zh.md)
improved ordinary ordering over frozen, scalar and shuffled controls
but gained only seven joint wins and one net orientation.
See the [L1.21 to L1.50 decisions](research-sae/reports/l1-50-decisions.zh.md)
for the remaining acceptance and replication requirements.
The [L1.51 mass decomposition](research-sae/reports/l1-51-within.zh.md)
separated product priors from relative term weights.
The [L1.52 vote audit](research-sae/reports/l1-52-votes.zh.md)
found a position contribution to pooled wins but not macro dual
accuracy.
The [L1.53 locator](research-sae/reports/l1-53-locator.zh.md)
mapped 85.76% of the original semantic weight to title words.
The [L1.54 transfer](research-sae/reports/l1-54-semantic.zh.md)
learned consistent positional coefficients, yet lost 20 joint wins
vs frozen and 30 vs L1.50 when combined. Do not transfer them.
The [L1.55 offline teacher](research-sae/reports/l1-55-mixture.zh.md)
improved ordinary and dual component means over L1.50 by 4.57 and
3.35pp. Net orientation rose by 601 even as reversals fell by 157.
These are teacher scores on historical FIT, not student gains.
The [L1.56 student](research-sae/reports/l1-56-response.zh.md)
won 87 additional dual cases but lost one ordinary comparison over
L1.50. Its pooled net orientation was only one above shuffled targets.
In [L1.57 projection](research-sae/reports/l1-57-project.zh.md)
excluding both evaluated product-family buckets retained +0.81pp
ordinary but lost 0.84pp dual over L1.50. It is a diagnostic only.
The [L1.58 exposure test](research-sae/reports/l1-58-span.zh.md)
kept sample counts equal. All four exposure-permitting draws were
ahead on dual component mean, not pooled wins. High support on both
sides left a 2.65pp gap to the teacher.
The [L1.59 margin decomposition](research-sae/reports/l1-59-axes.zh.md)
attributed the teacher's component advantage mostly to common
preference, but its pooled net gain mostly to intent contrast.
The [L1.60 common-axis fit](research-sae/reports/l1-60-common.zh.md)
reduced teacher common-margin error by 8.83% but lost 68 dual wins
over L1.50. Random teacher signs also reduced the error.
The [L1.61 phrase substitution](research-sae/reports/l1-61-shingle.zh.md)
reduced estimated semantic-plus-phrase visits by 20.01% but deletion
alone saved 20.02%. Do not adopt the phrase channel.
The [L1.62 query-only selection](research-sae/reports/l1-62-prune.zh.md)
reduced estimated semantic visits by 12.35%, losing four joint cases
and 19 ordinary comparisons. The privileged control is not a student.
The [L1.63 feasible-set audit](research-sae/reports/l1-63-action.zh.md)
found that just 196 of 14,987 dual questions could flip joint
correctness. Even the separate per-question ceiling was 30.47%.
Treat weak-slot deletion as cost control, not the primary ranker.
See the [L1.51 to L1.63 decisions](research-sae/reports/l1-63-decisions.zh.md)
for a paired supervision protocol and the holdout boundary.
The [L1.64 mixed dyad fit](research-sae/reports/l1-64-dyad.zh.md)
lost ordinary and same-winner accuracy and did not beat the separated
control on component-average reversal wins.
The [L1.65 per-question feasibility audit](research-sae/reports/l1-65-reach.zh.md)
found a much wider semantic response space for teacher rescues, not
a transferable solution.
The [L1.66 neighbor experiment](research-sae/reports/l1-66-neighbors.zh.md)
did not transfer dense neighborhood information into better document
impacts. Keep the frequency/strength control for comparisons only.
[L1.67 peak replay](research-sae/reports/l1-67-basis.zh.md)
validated access to the full contextual input at the existing
semantic slots without altering the original postings.
The [L1.68 within-document gate](research-sae/reports/l1-68-gate.zh.md)
beat its token permutation on ordinary judgments but lost fourteen
pooled reversal wins against L1.50.
[L1.69 query-side transfer](research-sae/reports/l1-69-side.zh.md)
helped ordinary comparisons. Combining the two independently fitted
sides improved net orientation but lost pooled joint wins.
The [L1.70 calibrated replay](research-sae/reports/l1-70-slack.zh.md)
improved macro reversal wins but fell two pooled wins short of the
nine-bin control and missed L1.50 matched agreement retention.
[L1.71 direct constrained training](research-sae/reports/l1-71-refit.zh.md)
gained 179 ordinary comparisons but lost 24 reversal wins to replay.
[L1.72 query atom sensitivities](research-sae/reports/l1-72-diagonal.zh.md)
fell below both column permutations on reversal component accuracy.
[L1.73 within-grade distillation](research-sae/reports/l1-73-ties.zh.md)
outperformed shuffled targets, but not the strict-only model on pooled
directional net or L1.50 on pooled joint wins.
The [L1.74 factorial replay](research-sae/reports/l1-74-factorial.zh.md)
matched L1.70 pooled reversal wins; it did not stack the two gains.
[L1.75 ordinal scales](research-sae/reports/l1-75-ordinal.zh.md)
lost 70 reversal wins relative to L1.68 despite gaining 131 ordinary comparisons.
[L1.76 gradient transfer](research-sae/reports/l1-76-geometry.zh.md)
found that ordinary and matched agreement directions conflict at the
fitted endpoint, not at initialization, within each training split.
[L1.77 one-step training](research-sae/reports/l1-77-firststep.zh.md)
reduced training loss in every fold but lost 58 paired wins to L1.50.
[L1.78 held decisions](research-sae/reports/l1-78-crossing.zh.md)
isolated loss changes without side changes and opposite signs under
component and comparison weighting. See the
[L1.64 to L1.78 decisions](research-sae/reports/l1-78-decisions.zh.md)
for the evidence and independent panel size constraints.
[L1.79 boundary locality](research-sae/reports/l1-79-locality.zh.md)
gained 39 joint wins over the component-weighted logistic step but
lost 15 under comparison weighting. Equal step norms moved unequal mass.
[L1.80 full-slate distillation](research-sae/reports/l1-80-slate.zh.md)
beat shuffled labels by 36 joint wins but lost 34 directional net wins.
No evidence of a deployable improvement.
[L1.81 transfer audit](research-sae/reports/l1-81-capture.zh.md)
found lower teacher KL and more ordinary wins in every held block, but
no consistent strict reversal gain even in training.
[L1.82 signed quadratic features](research-sae/reports/l1-82-spectral.zh.md)
beat the unaugmented, linear and permuted feature controls on held
teacher KL in all folds, yet lost 16 joint wins to L1.50.
[L1.83 conditional transfer](research-sae/reports/l1-83-conditional.zh.md)
attributed about 90% of the component-weighted KL gain on reversal cases
to the agreement-conditional term. Exposure joins covered 14,602 of
14,987 historical reversals without testing preference direction.
[L1.84 conditional distillation](research-sae/reports/l1-84-opposite.zh.md)
lowered opposite-direction KL vs matched controls and improved 13
direction signs over L1.82, but lost 47 strict joint wins.
[L1.85 decision boundary](research-sae/reports/l1-85-threshold.zh.md)
found favorable contrast on both sides of 600/607 win transitions
vs L1.82. Common product preference offset the pooled contrast gain.
[L1.86 preference event](research-sae/reports/l1-86-event.zh.md)
lost to supervising both winners separately on event balanced accuracy.
Joint wins were one below L1.50, with 612 rescues and 613 harms.
[L1.87 expected context agreement](research-sae/reports/l1-87-kernel.zh.md)
added 46 pooled reversal wins (44 on one fold), losing 20 agreement
wins across all five folds. This was a pairwise diagnostic, not a new index.
[L1.88 rectangle accounting](research-sae/reports/l1-88-corners.zh.md)
attributed +49.95 correct but also +33.05 wrong reversals to the
zero-margin interaction. Single-corner gain depended on the biggest fold.
[L1.89 predicting exclusivity](research-sae/reports/l1-89-exclusive.zh.md)
improved query prediction. Multiplying the two probabilities lost to
column permutation on pooled loss and Brier, so no posting edits followed.
[L1.90 composition audit](research-sae/reports/l1-90-dependence.zh.md)
separated marginal prediction errors from within-hit covariance.
The [L1.79–L1.90 decision log](research-sae/reports/l1-90-decisions.zh.md)
records what failed and the next test before any ranking changes.
[L1.91 joint odds](research-sae/reports/l1-91-odds.zh.md) beat the
base on component log loss in four blocks but overpredicted exclusivity
by 4.87 points pooled. The marginal product retained lower pooled loss.
[L1.92 within-cell audit](research-sae/reports/l1-92-within.zh.md)
found a small relative selection gain but higher pooled within-cell
error than product and permuted columns. Stop fitting this proxy.
[L1.93 perfect support knowledge](research-sae/reports/l1-93-oraclehit.zh.md)
gained 183 reversal wins but lost 99 agreement wins. The tradeoff held
in all five blocks even with access to the actual competitors.
[L1.94 lexical word states](research-sae/reports/l1-94-wordstate.zh.md)
mapped all 737,367 existing title postings to pre-SAE inputs, replaying
original and calibrated lexical scores. No new terms or rankings.
[L1.95 lexical context](research-sae/reports/l1-95-wordgate.zh.md)
lost on macro reversals and to exchanging same-word contexts in
training. A title-wide scalar deserves a global scale control.
[L1.96 fixed scale decomposition](research-sae/reports/l1-96-scaleaudit.zh.md)
attributed the ordinary gain to assigning different scales to items,
not global fusion. Directional transfer outside block zero still failed.
[L1.97 shared term salience](research-sae/reports/l1-97-tiedgate.zh.md)
lost 64 joint wins and 49 directional net despite higher ordinary
accuracy. The largest block and the other four moved oppositely.
[L1.98 training source controls](research-sae/reports/l1-98-sources.zh.md)
found no monotone directional gain from extra labels in the same
components. Stop scaling the tied readout.
[L1.99 latent reserve](research-sae/reports/l1-99-reserveq.zh.md)
found 581 extra reachable reversals over deletion, 62 outside block
zero. These are per-comparison oracles, not the effect of a student.
[L1.100 one vector per query](research-sae/reports/l1-100-safeswap.zh.md)
found a feasible gold-guided solution with 321 extra joint wins and
521 extra net direction at non-increasing train DF. Not a student.
[L1.101 one-swap regression](research-sae/reports/l1-101-oneswap.zh.md)
moved 2,163 of 2,164 queries; shuffled supervision moved all.
Net direction did not beat shuffled and both metrics fell outside block 0.
See [L1.91 to L1.101 decisions](research-sae/reports/l1-101-decisions.zh.md)
for the evidence and next tests of action choice versus abstention.
[L1.102 choice versus abstention](research-sae/reports/l1-102-decision.zh.md)
failed both checks. Retire the static selector rather than tuning its
threshold; next verify the token evidence for unused query atoms.
[L1.103 peak provenance](research-sae/reports/l1-103-origins.zh.md)
aligned all 118,217 candidates; 17.13% peak outside the strongest 48
slots' token positions. This is input coverage, not ranking quality.
[L1.104 matched peak controls](research-sae/reports/l1-104-peakchoice.zh.md)
changed 1,670 decisions vs L1.101 but lost two dual wins vs no change.
Retire this readout; test whether a teacher's discrete move transfers.
[L1.105 portability](research-sae/reports/l1-105-portable.zh.md):
human-selected moves gained 162 dual wins locally but one across
families. Check overlap of the sets of useful actions, not just argmax.
[L1.106 action-set overlap](research-sae/reports/l1-106-jointmoves.zh.md):
374 queries admit a shared human improvement. Only Qwen ties evaluated
against opposite human sides cleared the proxy check; test joint wins.
[L1.107 joint tie policy](research-sae/reports/l1-107-tiepolicy.zh.md)
failed the joint screen despite beating matched expected training DF.
Do not distill the teacher votes. Count safe, entry-specific reversal
evidence across both halves before attempting further training.
[L1.108 reversal supervision supply](research-sae/reports/l1-108-witnesses.zh.md):
only two queries from one linked group admit a repeatable safe
entry-specific rescue. Even ignoring harm and the split leaves 0-17
training queries per fold with one move helping two disjoint pairs.
Retire this label. Test aggregate within-removal directions before fitting.
[L1.109 within-removal gradients](research-sae/reports/l1-109-jointgrad.zh.md)
transfer across family halves and improve held loss, but choosing the
best move misses both component-weighted reversal targets. Study the
continuous document response, not the discrete argmax.
[L1.110 query response map](research-sae/reports/l1-110-responsemap.zh.md)
beats the atom prior on entry dot product, not cosine. Dual wins fall by
14 and direction by 16. Separate length from direction before scaling.
[L1.111 response lengths](research-sae/reports/l1-111-unitresponse.zh.md)
rejects the top-decile explanation; equal length loses to the prior on
angle. Test whether distinct atoms can supply complementary evidence.
[L1.112 cross-atom evidence](research-sae/reports/l1-112-crossatom.zh.md)
misses the score-only cosine outside block 0 and loses ten dual wins
there. Do not select the shuffled controls or tune the projector.
[L1.113 legal horizon](research-sae/reports/l1-113-horizon.zh.md):
only 2.81% of source comparisons can change sign under any permitted
move. Keeping those alone reduces dual wins. Match exposure before
interpreting the contribution of the remaining gradient.
[L1.114 matched opportunity](research-sae/reports/l1-114-matchedhorizon.zh.md):
neither class qualifies at matched k. Screen the privileged activation
signal separately, keeping the full direction and equal action counts.
[L1.115 activation nulls](research-sae/reports/l1-115-triggernull.zh.md):
the gated policy misses a cost-stratified comparison. Retire it.
See [L1.102 to L1.115 decisions](research-sae/reports/l1-115-decisions.zh.md)
for the proposed document mass versus within-document contrast test.
[L1.116 document mass split](research-sae/reports/l1-116-masssplit.zh.md):
the agreement reversal between pooled and component readings occurs
within each fold. Normalizing document mass fails to restore agreement.
Trace paired losses and leverage before changing the training objective.
[L1.117 paired leverage](research-sae/reports/l1-117-leverage.zh.md):
the smallest components dominate both signs. The agreement deficit
survives any one link deletion. Test bounded whole-cell switches learned
on training rankings, not test-time component or opponent features.
[L1.118 exact switch training](research-sae/reports/l1-118-switches.zh.md):
four training folds have feasible strict gains; three lose held W. Removing
the guard changes only one decision. Audit training support and sensitivity
to links before changing objectives.
[L1.119 conditional sensitivity](research-sae/reports/l1-119-fragility.zh.md):
35/724 single-link omissions change decisions but every training fold
containing the largest link changes choice when it is omitted. Audit
upstream in-sample feedback using nested predictions.
[L1.120 nested switch training](research-sae/reports/l1-120-crossfit.zh.md):
all five training selectors find feasible words; held agreement macro
declines on all five folds. Stop same-cell search. Measure whether the
underlying document actions remain comparable across upstream fits.
[L1.121 intervention drift](research-sae/reports/l1-121-drift.zh.md):
fixing the cell map removes less than half the discrepancy. Losing the
largest block changes both volume and composition. Match reference
document counts before attributing the shift to either cause.
[L1.122 matched document counts](research-sae/reports/l1-122-rarefy.zh.md):
uniform reduction moves 3.15% of hit mass versus 15.10% after dropping
block 0. Both equal-size source contrasts survive subtracting within-source
mismatch. This is not a ranking improvement.
[L1.123 matched training sources](research-sae/reports/l1-123-sources.zh.md):
reference dominates excess reversal win disagreement in 4/4 smaller
targets, not agreement. Human training source moves continuous margins
more. All four source combinations lose agreement macro.
[L1.124 fractional calibration](research-sae/reports/l1-124-softcells.zh.md):
the joint interpolation retains agreement and ordinary rankings vs
L1.50 and improves both reversal measures, including outside block zero.
Still 23 fewer reversal wins and 28 fewer net wins than hard slack.
[L1.125 combined impact radius](research-sae/reports/l1-125-radius.zh.md):
the larger allowance increases realized movement by a factor of 2.45.
The capped control wins aggregate W/P vs hard slack but not component
averages or agreement. Stop changing movement ceilings.
[L1.126 cycle supervision](research-sae/reports/l1-126-cycles.zh.md):
projecting away both offsets in training loses to shuffled exposure on
aggregate W and P. Only 5.5–6.6% of the ordinary training shift energy
is present in the projected proxy. The preregistered >100% discrepancy
trigger did not fire.
[L1.127 response spectrum](research-sae/reports/l1-127-spectrum.zh.md):
equal-width query responses win both interaction diagnostics on the full
graph, but not its 2-core. Block zero supplies 97% of document-side
core interaction energy. No ranking claim.
[L1.128 movement-matched orientation](research-sae/reports/l1-128-orient.zh.md):
all four interaction directions fail vs global scale or sign reversal.
Retain L1.124 as a development baseline only. See the
[decision record](research-sae/reports/l1-128-decisions.zh.md).
[L1.129 Repeated positive activations](research-sae/reports/l1-129-repeats.zh.md):
All 2,164 historical queries have variable peak share within soft cells.
The exact-depth permutation changes less than half the repeated mass
in three folds; do not claim isolation from count.
[L1.130 Peak share on fixed documents](research-sae/reports/l1-130-corroborate.zh.md):
Peak share beats count but 16 of 17 additional joint successes over
soft documents come from block zero; linked agreement is not retained.
[L1.131 Off-graph training supply](research-sae/reports/l1-131-banks.zh.md):
Two disjoint banks reach 1,024 queries and 8,192 title families each.
These are development identities only. No relevance column was requested.
[L1.132 Reference bank encoding](research-sae/reports/l1-132-anchorbank.zh.md):
All four frozen pilot matrices replay exactly. The two external banks
have 91.15% DF-weighted overlap. This checks inputs, not ranking.
[L1.133 Fixed reference transfer](research-sae/reports/l1-133-supply.zh.md):
The external sources switch 358 dual outcomes vs 193 internally.
Neither retains agreement. Named-arm replays confirm the two-by-two
counts independently of the original summary. Stop changing references.
[L1.134 Assigned supervision census](research-sae/reports/l1-134-supervision.zh.md):
A and B have 339 and 326 questions with two disjoint strict pairs.
90.56% of all strict comparisons involve an Exact item. These are
ordinary preferences only, never validation or reversal outcomes.
[L1.135 Additional disjoint supervision](research-sae/reports/l1-135-inject.zh.md):
A and B lose 36 and 35 joint wins vs L1.124. Half-reversed controls
beat the true orientations on pooled W and P. Adding 256 query units
accounts for 35-62% of the training objective, not a small perturbation.
[L1.136 Exact orientation removal](research-sae/reports/l1-136-even.zh.md):
Removing only the supplementary preference sign gains 83 and 102
pooled dual wins over the true direction in A and B. The true sign
gains 748 and 626 ordinary wins, but loses 56 and 126 outside fold 0.
Neither source passes. Do not promote neutral or reversed controls.
[Decisions for L1.129-136](research-sae/reports/l1-136-decisions.zh.md).
[L1.137 Training-only orientation agreement](research-sae/reports/l1-137-contrast.zh.md):
Both banks agree on contrasts among soft cells even after removing
common gain and uniform semantic scaling in all five training metrics.
Uniform semantic scaling alone fails fold 4. This is a shared preference
on ordinary pairs, not a held-out ranking gain or an independent repeat.
[L1.138 Aggregate-preserving grid fits](research-sae/reports/l1-138-guarded.zh.md):
True A and B gain 229 and 249 ordinary comparisons vs the soft anchor
but lose 60 and 61 joint reversals, and lose linked ordinary and
agreement means. Continuous motion is over 200 times rounding error.
Actual encoded projection leakage is 4.91-7.26% of movement RMS.
[L1.139 Two-bank ordinary transfer](research-sae/reports/l1-139-reciprocal.zh.md):
Using the real context head, signed margins increase but selected
question all-pair win rates fall 0.283 and 0.334 pp. nDCG@3 also drops.
The two unseen-within-roster subsets disagree. Grid-only replay has
smaller losses, not a sign reversal. Neither direction passes.
[L1.140 Scale versus ordering](research-sae/reports/l1-140-radial.zh.md):
For guarded TRUE the scale contribution equals or exceeds the raw
margin gain on both selected banks. Standardized changes have opposite
signs. More comparisons break than recover. Do not tune normalization.
[L1.141 Rank-pair conditioned evidence](research-sae/reports/l1-141-ranknull.zh.md):
Predicting the original ranking gives a larger cross dot than using
human labels. A smaller residual survives within-rank-pair permutation
and query deletion in every training transform. Only 43-53 questions
per bank contain a baseline error. These are reused development cases.
[L1.142 Gap-adjusted correction transfer](research-sae/reports/l1-142-gaptest.zh.md):
Positive residual dots do not predict reliable correction. Adding the
cell contrasts to the two incumbent gaps improves matched discrimination
by 1.19 points A to B but loses 1.59 in reverse. Neither bank is fresh.
[L1.143 Offline title evidence beyond score gaps](research-sae/reports/l1-143-witnessgap.zh.md):
Mixtures improve actual paired ordering and nDCG@3 in both banks
on every transform. One of ten conditional error tests fails single
question deletion. Do not train a correction-only student. These
are offline teacher scores, not independent-encoder gains.
[L1.144 Historical transfer of frozen mixtures](research-sae/reports/l1-144-fixedmix.zh.md):
Both bank mixtures improve overall ordinary ranking and pooled
reversal wins. Outside fold zero they lose five reversal wins or
tie, while linked agreement regresses. Within-query placebo has more
pooled reversal wins but substantially worse net direction. Do not
transfer these weights into student targets.
[L1.145 Necessary global calibration conditions](research-sae/reports/l1-145-feasible.zh.md):
A and B separately each have feasible regions under a relaxation
that omits ordinary and placebo requirements. Their individual region
counts are not probabilities and do not establish a common setting.
[L1.146 Common multiplier infeasibility](research-sae/reports/l1-146-commonpath.zh.md):
The two exact necessary sets have no common multiplier. With a
scale-matched placebo even each individual set is empty. This rejects
global scaling on those paths, not the teacher's information or all
students. End score mixing and correction-only imitation.
[L1.147 Shared human document residuals](research-sae/reports/l1-147-cone.zh.md):
All 30 training losses fell but only 16 transferred. Reversal wins
improved by 16 versus soft cells while agreement wins fell in every
fold. Linked agreement fell from 53.861% to 49.992%. The strict
screen fails even outside the largest fold.
[L1.148 Held score chord decomposition](research-sae/reports/l1-148-chord.zh.md):
Direction accounts for about 95.5% of the linked agreement risk increase.
Dropping any one link preserves both the wrong direction and the rank
loss. A smaller common displacement along this score chord cannot fix
that convex risk. This is not a result about arbitrary model updates.
[L1.149 Source-wise common descent](research-sae/reports/l1-149-sourcesafe.zh.md):
The pooled solution already lowered 119/120 source risks. Separating
sources lowered all 120, as did the permutation. Only 12/30 held risks
fell. Outside block zero reversal wins dropped by two versus soft and
linked agreement still failed. End source constraints on this head.
[L1.150 Supervised cross-token interaction](research-sae/reports/l1-150-bilinear.zh.md):
The two first-order effects were larger than their product. The
matched pair lost 40 reversal wins and 1,829 ordinary wins. Even
the isolated diagnostic lost six reversal wins outside block 0
versus soft; the sign control gained five. Neither gate passed.
[L1.151 Pre-head zero replay](research-sae/reports/l1-151-prehead.zh.md):
The interface reproduces live outputs exactly, but 51 historical
weights differ on 30 of 2,164 queries. No atom or traffic changed;
317 semantic key scores moved. The historical zero gate failed.
[L1.152 Paired query zero](research-sae/reports/l1-152-pairedzero.zh.md):
Exactly one ordinary comparison switched from loss to win in block 0
without training. No reversal or agreement side changed. Use the paired
324,485 ordinary wins for attribution and retain the historical 324,484
as a separate reference. Strict rank equivalence failed.
[L1.153 Upstream low-rank query update](research-sae/reports/l1-153-adapt.zh.md):
All 30 held risks fell, but opposing wins fell by 19. A shuffled branch also lowered all 30. Most projection energy was constant.
[L1.154 Calibration and contextual separation](research-sae/reports/l1-154-centered.zh.md):
Positive scaling alone lowered 29/30 held risks. Retraining centered inputs gained three opposing wins but lost seven net and increased traffic.
[L1.155 Finite exchange supervision](research-sae/reports/l1-155-finiteband.zh.md):
All five training complements gained opposing wins; none of the five held blocks did. Ordinary wins rose by 46 and posting volume fell by 0.12%.
[L1.156 Capacity and training realizability](research-sae/reports/l1-156-projection.zh.md):
Full ridge gained 6 opposing wins and 6 net with ordinary and agreement retention. Both opposing macro rates fell and FIT visits increased by 7,175.
[L1.157 One original-strength exchange](research-sae/reports/l1-157-slotonly.zh.md):
Single swaps gained 5 opposing wins and 12 net, but lost one net outside the largest fold. Linked averages and total posting volume failed.
[L1.158 Exact conditional choice attribution](research-sae/reports/l1-158-attribution.zh.md):
The same-mask uniform policy averaged 3,087.85 opposing wins versus 3,091 learned. Neither outgoing nor incoming identity carried across linked groups.
[L1.159 Own-query and linked source influence](research-sae/reports/l1-159-influence.zh.md):
Direct own-query terms supplied 99.73% to 100.44% of signed gradient alignment. Only one training complement passed both external-only motion tests.
[L1.160 Cross-link agreement before projection](research-sae/reports/l1-160-concordance.zh.md):
Repeated atoms were available. Only one complement cleared both weighting controls for removal utility; no identity or context target transferred consistently.
[L1.161 Cross-link signed source transfer](research-sae/reports/l1-161-signedsource.zh.md):
Neither all preferences nor those unable to flip a comparison beat the source sign controls for either role in any training complement.
[L1.162 Orientation across linked groups](research-sae/reports/l1-162-pairkernel.zh.md):
Neither Q64 contrast nor wedge alignment exceeded grouped sign controls on any training complement, including the complement without the dominant group.
[L1.163 Native and crossed orientation](research-sae/reports/l1-163-crossspace.zh.md):
Both native within-pair directions passed in all historical complements. No cross-group representation or paired difference did.
[L1.164 Independent length calibration](research-sae/reports/l1-164-radial.zh.md):
Training loss fell but opposing double wins and net wins fell on the training side itself in every fold. Pooled held ordinary wins rose by 1,127 while opposing double wins fell by 124.
[L1.165 Background shift and stored rounding](research-sae/reports/l1-165-meanoffset.zh.md):
Of 124 lost double wins, three came from rounding. The residual after a training-background offset carried most of both the loss and the ordinary gain.
[L1.166 Local shared versus intent-specific changes](research-sae/reports/l1-166-localshift.zh.md):
Local common shifts accounted for most opposing count losses in both scopes, but their linked impact changed sign. Neither hit-template nor excess alone survived the outside-fold control.
[L1.167 Shared document correction feasibility](research-sae/reports/l1-167-offsetgraph.zh.md):
With every correct side protected, 3,122 of 5,795 isolated rescues remained individually feasible. Joint privileged constructions gained 263 wins, not a model result.
[L1.168 Feature sharing under protection](research-sae/reports/l1-168-tiegraph.zh.md):
Only 178 top-atom and 470 ordered-pair rescues had two shared endpoints, below all matched permutations. [Decision record for L1.137–168](research-sae/reports/l1-168-decisions.zh.md).
[L1.169 Protected single-posting reach](research-sae/reports/l1-169-slotbounds.zh.md):
With 25% relative moves, 131 of 1,106 one-sided errors on the smallest training complement were individually repairable. Half slack still allowed 107 versus a 22.53 conditional random expectation.
[L1.170 Concurrent fixed posting repairs](research-sae/reports/l1-170-slotpack.zh.md):
One shared codebook per training complement gained 87 / 612 / 610 / 602 / 620 opposing wins with zero previously correct sides lost. The oracle still chose the item, sign and posting.
[L1.171 Document action imitation](research-sae/reports/l1-171-slotchoice.zh.md):
The learned selector lost training wins in every fold. Historical out-of-fold W fell 10 and ordinary fell 377 despite P increasing 71. Outside fold 0, P fell 8.
[L1.172 Independent endpoints and interference](research-sae/reports/l1-172-slotaxes.zh.md):
Mean single-item W gain was -9. Joint interaction restored 8 to a two-endpoint sum of -18. No gate, rank or sign advantage survived all matched checks.
[L1.173 Finite effects as token supervision](research-sae/reports/l1-173-sloteffect.zh.md):
Historical W/P improved 6/21 over live and 3/17 outside fold 0; outside ordinary fell 44. One training complement lost W and the full count did not beat hard cells or the shuffled fit.
[L1.174 Exact conditional sign and activation controls](research-sae/reports/l1-174-signcredit.zh.md):
Joint opposing W/P beat both random-sign and visible-budget activation expectations in both scopes. Single-item W gain was negative. The interaction term was +43 in each scope.
[L1.175 Joint attribution and link concentration](research-sae/reports/l1-175-linkcredit.zh.md):
Only two new wins required both edits. The sign and gate advantages survived single-link deletion, but one linked group cost 97 ordinary comparisons.
[L1.176 Ordinary flip concentration](research-sae/reports/l1-176-lossmass.zh.md):
Of 690 ordinary losses, 664.5 were attributed to promoting the loser. The worst link had 98 losses across 17 charged items and three queries, all from promotions.
[L1.177 Shared signed posting exposure](research-sae/reports/l1-177-atomcredit.zh.md):
All 98 gross ordinary losses in the worst link involved promoting one mid-DF atom across 17 items. Across FIT, promotion credits totaled 664.5 gains and 664.5 losses.
[L1.178 TRAIN atom response centering](research-sae/reports/l1-178-atomcenter.zh.md):
Subtracting the usual atom response left a 95-win ordinary deficit in the worst link and reduced opposing W to 3,080 overall and 380 outside fold 0. [Decision record for L1.169–178](research-sae/reports/l1-178-decisions.zh.md).
[L1.179 Signed-class abstention bounds](research-sae/reports/l1-179-witness.zh.md):
Even per-row oracle cancellations of L1.173 could not beat the 33.8689% outside linked W comparator (ceiling 33.5270%). Two-link evidence left at most 8 extra W overall.
[L1.180 NOOP-relative posting nomination](research-sae/reports/l1-180-actionvalue.zh.md):
The common value head lost 10 opposing double wins, 6 net and 7 ordinary. Early feasibility with directions alone retained total W and gained 129 ordinary, but did not pass outside fold 0.
[L1.181 Token nomination reach](research-sae/reports/l1-181-tokenreach.zh.md):
One maximum per peak token retained 81.3–94.9% of protected isolated TRAIN repairs. Replayed all seven held action lists. Joint value moved 16,712 items but only 1,999 affected scored keys.
[L1.182 Selectable directional supervision](research-sae/reports/l1-182-eligible.zh.md):
All five training complements gained W. Held FIT improved W/P vs paired zero on all axes and retained ordinary and agreement. Counts still trail hard cells and shuffling. Outside W gain vanishes without fold 4.
[L1.183 Interchangeable positive labels](research-sae/reports/l1-183-substitute.zh.md):
All complements cleared the supervision gate: 37–43% of activated items have alternative labels preserving every assigned repair. Naive unions leave 16–104 repairs unprotected.
[L1.184 Fixed activation set likelihood](research-sae/reports/l1-184-setchoice.zh.md):
With the same 5,188 active items and directions, set likelihood beat singleton label coverage on four training complements but lost 11 held double wins to it. Fold 4 lost 15–16 W under every replacement head.
[L1.185 Exact conditional slot controls](research-sae/reports/l1-185-slotnull.zh.md):
Fold 4 lost 15–16 W under every refit, versus 0.26 expected loss under independent uniform replacement. Original pooled linked W/P failed the visibility-conditioned null. [Decision record for L1.179–185](research-sae/reports/l1-185-decisions.zh.md).
[L1.186 Shared atom priority](research-sae/reports/l1-186-coupling.zh.md):
Shared random ordering changed fold 4 expected W by +0.465. Relative to live, the eligible head had -40 isolated and +44 interaction W versus -23 and +8 for three refits.
[L1.187 Direct replacement audit](research-sae/reports/l1-187-bridge.zh.md):
In fold 4, 10/12 common lost wins needed compensation, and 11/12 shared a group. Outside fold 4 none of three common losses needed compensation. No loss required both replacements.
[L1.188 Incremental headroom](research-sae/reports/l1-188-headroom.zh.md):
Even per-row omniscient switches from eligible to early feasibility can add opposing wins in only 0/8/9/3/4 TRAIN links. Stop this binary gate.
[L1.189 Protected direction source](research-sae/reports/l1-189-funnel.zh.md):
After removing direct own-link evidence, sign accuracy trails the better constant by 1.20–5.28 pp on all five TRAIN complements despite 79–496 simultaneous oracle gains.
[L1.190 Direct repair-sign training](research-sae/reports/l1-190-polarityfit.zh.md):
Few products have conflicting repair signs. The document centroid still fails the link-flip control on every training complement. [Decision record for L1.186–190](research-sae/reports/l1-190-decisions.zh.md).
[L1.191 One-strict ordinal supply](research-sae/reports/l1-191-weakpairs.zh.md):
After purging original reversal keys and packing distinct query and product-family endpoints, 30–188 rows in 24–31 linked groups remain per complement. Both queries are never simultaneously new.
[L1.192 Weak direction transfer](research-sae/reports/l1-192-weaksource.zh.md):
Subtracting the tied-side gradient loses to the strict gradient in four training complements. The fifth gains 3.73 pp but trails a constant sign by 10.35 pp. None beats its grouped sign control. Do not scale this head.
[L1.193 DEV contrast inventory](research-sae/reports/l1-193-devweak.zh.md):
After dropping entire reversal dyads, the original pilot covers 27 one-strict units. Raw native margins point the right way in 23. There are 441 distinct nonpilot DEV units, not new judgments.
[L1.194 Within-unit scale-free contrast](research-sae/reports/l1-194-crossratio.zh.md):
On 441 nonpilot DEV units the native determinant scores 67.80%, versus 61.00% on winner signs and 65.19% lexical. The lexical advantage interval crosses zero. Native gains 13.5 votes on lexical ties but loses two elsewhere. No training promotion.
[L1.195 Lexical ambiguity on strict reversals](research-sae/reports/l1-195-lexgap.zh.md):
Beyond the largest block, protected edits on both-zero lexical contrasts gain only six wins on five links. On 1,334 decisive rows the incumbent beats BM25 by 11 wins but loses 26 net.
[L1.196 Semantic and lexical co-activation](research-sae/reports/l1-196-colex.zh.md):
Actual order training chose opposite polarities across folds. W and P each fall by four versus the paired zero, and the permuted source wins on both linked metrics.
[L1.197 Document backbone training](research-sae/reports/l1-197-backbone.zh.md):
Matched last-block LoRA with worst-case lexical masking changes 73% of document weights. Versus the frozen pair: +3 wins, -5 net and -10 same-winner. Outside the largest block: -2 wins. Reject both trained arms.
[L1.198 Paired checkpoint replay](research-sae/reports/l1-198-replayfit.zh.md):
On 1,332 distinct sampled reversals, both trained models improve joint and net wins in sample but not consistently on the same unseen-family cases. On full FIT, changing contrast alone loses 40 and 30 wins. Imbalance reduction accounts for the entire net surrogate benefit.
[L1.199 Cross-link term supervision](research-sae/reports/l1-199-termbridge.zh.md):
No single-word substitution repeats across links in any strict TRAIN complement. Nonliteral cross-link voting loses 1.64 to 5.88 points versus lexical direction. No synthesis.
[L1.200 Independent training identities](research-sae/reports/l1-200-locales.zh.md):
A label-blind joint identity and family closure excludes US and non-training identities. ES and JP pack 1,880 and 2,322 disjoint co-exposures respectively. They are development data, not verified reversals or new confirmation.
[L1.201 Additional disjoint reversal judgments](research-sae/reports/l1-201-supply.zh.md):
The prior blind packing contains 89 ES and 110 JP reversals. Label-informed TRAIN packing yields 421 and 530 mutually disjoint units respectively, not new validation.
[L1.202 Bilingual TRAIN codes](research-sae/reports/l1-202-crosscodes.zh.md):
All 512 reversals retain a nonzero interaction and distinct codes. The frozen sparse model orients 334 correctly but only 140 win both sides.
[L1.203 Conditional mass training](research-sae/reports/l1-203-masscurve.zh.md):
The 512-unit bilingual curve loses 9 joint and 10 net wins versus no change. Its apparent advantage over random labels coincides with 19 times less movement on the pilot.
[L1.204 Actual movement control](research-sae/reports/l1-204-matchedmotion.zh.md):
After matching stored movement per query, the apparent +11 joint edge over shuffled preferences becomes -10. All movement checks pass; no directional win.
[L1.205 Paired query mass loss](research-sae/reports/l1-205-pairedcurve.zh.md):
Natural bilateral training loses 7 W and 18 P. At matched movement it gains 2 W but loses 5 P and misses retention. Contrast alone loses W under both budgets. Retire this shared curve.
[L1.206 Repeated reversal episodes](research-sae/reports/l1-206-witnesspack.zh.md):
95 ES and 150 JP episodes use four distinct families each. Repacking without L1.202 source identities leaves just 6 and 23. Use the frozen base for diagnostics only.
[L1.207 Exact reflected atomic movement](research-sae/reports/l1-207-pairedstep.zh.md):
On 245 same-intent TRAIN episodes, human directions gain 48.5 joint wins on their own pair but just 2 on the other pair with zero net gain. Every side has shared differential support. Neither market passes.
[L1.208 Three-pair TRAIN supply](research-sae/reports/l1-208-triples.zh.md):
With six distinct families per episode the frozen greedy roster has 26 ES and 53 JP units. Neither market has any left after excluding the L1.202 and L1.207 identities. ES misses the floor; no reroll.
[L1.209 Exact supervision ceilings](research-sae/reports/l1-209-supplyloss.zh.md):
Even ignoring conflicts across product families, the triple query matching ceiling is 27 ES and 55 JP. 529 of 951 packed targets lack six shared families.
[L1.210 Separate evidence for each query](research-sae/reports/l1-210-privatepairs.zh.md):
Reserving all joint targets and excluding items rated by the other query gives 314 ES and 404 JP disjoint episodes, each with four strict private comparisons. These are TRAIN only.
[L1.211 Two private comparisons at equal movement](research-sae/reports/l1-211-separate.zh.md):
Source accuracy rises by 258 comparisons out of 2,872. On the 718 shared targets W falls from 203 to 202, P stays 107. Neither market beats every control.
[L1.212 Exact limits on paired repairs](research-sae/reports/l1-212-reachgrid.zh.md):
Knowing the target, any grid move under the old budget can repair 55 ES and 66 JP joint errors. Even choosing every source sign independently covers only 20 and 27. Human moves repair 21 and damage 22 in total.
[L1.213 Every relative weight of two sources](research-sae/reports/l1-213-rayfan.zh.md):
Even a target-aware choice of signed mixture and stopping repairs only 55 of 121 grid-repairable joint errors. Single sources already raise reach from 47 to 52. Nonnegative mixtures reach 34.
[L1.214 Transfers with local vetoes](research-sae/reports/l1-214-veto.zh.md):
Every grid repair is accessible using transfers distinguishable by the sources. Human vetoes allow 43 ES and 51 JP joint repairs versus 40.25 and 50.6875 under random signs. These are privileged ceilings.
[L1.215 Target-blind local veto](research-sae/reports/l1-215-localvote.zh.md):
At equal movement the human local rule gains 234 private comparisons, but repairs 19 joint targets and damages 19. Both markets fail the controls. End local priority tuning.
[L1.216 Independent encoding from source co-activation](research-sae/reports/l1-216-companions.zh.md):
Full training gains 2 W on JP and loses 3 on ES. Private comparisons lose 2 and 5. At initialization the preference-odd part opposes the total gradient in both directions.
[L1.217 Reflecting initial margins](research-sae/reports/l1-217-oddpair.zh.md):
Average signed margin gains turn positive in both directions. W/P gain 4/3 on JP and 1/2 on ES. The frequency control wins in JP; ES private accuracy loses one. Neither direction qualifies.
[L1.218 Frozen hybrid replay](research-sae/reports/l1-218-frozenhybrid.zh.md):
Both frozen models failed. JP gained 12 dual wins but lost on equal links;
ES lost one win. Subtracting source frequency alone moved W by 27 across banks.
[L1.219 Factorial source replay](research-sae/reports/l1-219-factorbank.zh.md):
Swapping coefficients disrupted more grid motion and more dual wins
than swapping the reference bank in both original FIT scopes. Neither
factor gives a reliable equal-link ranking gain.
[L1.220 Conditional supervision noise](research-sae/reports/l1-220-pairnoise.zh.md):
Both within-market 95th percentiles of action distance were below
the switch effect, with fixed design and bank. Strength signs were
stable, coactivation signs much less so in ES.
[L1.221 Conditional coactivation](research-sae/reports/l1-221-excess.zh.md):
Standardizing overlap against the fixed-frequency reference did not
beat raw overlap. The displaced control even won more dual cases in JP.
[L1.222 Frozen within-frequency assignments](research-sae/reports/l1-222-withinrate.zh.md):
Neither feature cleared both directions. ES to JP raw order reversal
changed 634 of 808 allocations but no dual wins. Retire further
variations of this column.
[L1.223 Finite supervision supply](research-sae/reports/l1-223-flipbudget.zh.md):
Only 106 of 718 source episodes distinguish antipodal net outcomes.
The concentration floor cleared for net but not for dual wins. Stable
net votes disagreed with actual summed margins 162 times out of 626.
[L1.224 Finite net student](research-sae/reports/l1-224-netvote.zh.md):
Direct net votes lost W/P to signed grid margins on exactly the same
exposure mask in both directions. Both private comparison totals declined.
[L1.225 Cross-episode agreement](research-sae/reports/l1-225-votecohere.zh.md):
Net vote directions described individual cases but failed leave-one-out
sign controls in both markets. Free signs per axis also failed. Stop
expanding the global vote model.
[L1.226 Query-conditioned finite transfer](research-sae/reports/l1-226-queryfield.zh.md):
A centered query-to-action field gained four and two joint wins over no movement, but reversing the actions won more in JP, and net wins stayed flat in ES. Independent replay recovered a missing archived offset after a clean rerun; no candidate passed.
[L1.227 Exact direction attribution](research-sae/reports/l1-227-signlift.zh.md):
Random orientations explain 4.5 of the six additional joint wins in expectation. Only 21 episodes change W under any choice of signs; even perfect signs add at most 15 over identity. Neither market cleared the reference.
[L1.228 Slot selection at matched movement](research-sae/reports/l1-228-slotreach.zh.md):
Oracle W ceilings progress from 218 (sign) to 225 (same locations), 273 (new locations) and 304 (variable amounts). New locations dominate local reassignment in both markets. These are not learned gains.
[L1.229 Paired contrast map](research-sae/reports/l1-229-contrastmap.zh.md):
The regularized source fit changed about two thirds of active locations but lost two joint wins in ES and four private comparisons in JP. Shuffling source document contrasts won more net cases in both markets.
[L1.230 Conditional reach of predicted locations](research-sae/reports/l1-230-chosenreach.zh.md):
Perfect reallocation within learned locations reaches 240 joint wins compared to 225 at the previous locations, but the diagonal control reaches 241. Neither market clears the controls. Retire the cross-market map.
[L1.231 Missing source contrasts](research-sae/reports/l1-231-visiblegap.zh.md):
Perfect guidance on columns with any source contrast guarantees at least 36/41 JP and 25/29 ES possible repairs even after charging the worst unseen contribution. Exposure does not prove learnability.
[L1.232 Matched preference corrections](research-sae/reports/l1-232-labeldelta.zh.md):
Specific human corrections and model-implied orientations both reached 206 joint wins. JP gained four and ES lost four. Neither market beat matched-count corrections on W and P.
[L1.233 Self exposure at equal source count](research-sae/reports/l1-233-selfgap.zh.md):
Including the query pair and products gives W 246 vs 203 unchanged, but using model directions there already gives 240. Excluding that one episode leaves 207, and ES fails before crossing markets. In-sample results cannot qualify.
[L1.234 Separating partner, products and orientation](research-sae/reports/l1-234-pairinputs.zh.md):
Giving both true inputs to the last row raised W from 203 to 241 but added 25 dual losses. Changing just that row to human orientation prevented all 25 and repaired 27 existing dual losses. Neither single input consistently dominated. These are TRAIN interventions.
[L1.235 Training-only support and correction](research-sae/reports/l1-235-splitfield.zh.md):
Equal head directions gain two dual wins vs pooled but add five dual losses. All 15 new wins of the correction-only output vs identity came from cases whose aggregate native direction was already right. No transfer gate passed.
[L1.236 Capacity on wrong-way cases](research-sae/reports/l1-236-wrongreach.zh.md):
Only 6 of 52 possible new dual wins have negative native aggregate margins. Of 96 dual losses, reassigning the raw step can rescue 35, oracle signs on correction actions rescue 12, and actual actions rescue four but add nine. Stop sign-only refinement.
[L1.237 A single new movement location](research-sae/reports/l1-237-oneentry.zh.md):
Within the 23 sign-inaccessible rescues on correction movements, five require local permutation only, nine one extra location and nine more. Random legal openings with perfect inner assignment add 1.376 vs nine. Four cases have a single useful opening. This is not a learned gain.
[L1.238 Agreement on opening utility](research-sae/reports/l1-238-opensignal.zh.md):
Private comparisons select locations with normalized shared utility +0.0646 ES and +0.0834 JP above matched capacity. Signed evidence fails in JP, especially on mistakes. The location signal is invariant to flipping labels, not a ranking gain.
[L1.239 Static and contextual head geometry](research-sae/reports/l1-239-headplace.zh.md):
Neither geometry nor static features clear the simpler controls on TRAIN. Geometry selects six potential fixes and ten at risk, the same totals as the heaviest eligible slot. These still grant an oracle inner assignment.
[L1.240 Physical one-entry replay](research-sae/reports/l1-240-physical.zh.md):
Geometry loses three W in ES and gains four in JP vs raw, but matched random landings already gain 3.681 in JP. With the largest fitting donor only four ES wins are reachable. Choosing both endpoints while protecting private comparisons permits six ES and ten JP.
[L1.241 Direct two-endpoint supervision](research-sae/reports/l1-241-edgefit.zh.md):
Continuous margins raise active training queries from 113 to 233. The model relocates 1,409/1,436 queries, with 1,179 moves on zero smooth targets. Training W/P equal raw in aggregate; neither transfer direction qualifies.
[L1.242 Stopping with fixed endpoints](research-sae/reports/l1-242-stopbound.zh.md):
Even perfect optional relocation adds zero ES and four JP dual wins over raw. Offering all six equal-movement strategies adds only three in ES. With unchanged allowed, adding smooth to unchanged/raw improves neither W nor P in either market. Retire the second-step gate.
[L1.243 First-step decision supply](research-sae/reports/l1-243-firstsupply.zh.md):
Of 1,436 queries, 26 can change a dual win. None of them has a correctness flip on either separate pair. Even fully informed decisions restricted to the 57 queries with a private flip add no W or P over either default. Retire this direct gate; do not interpret missing flips as negative supervision.
[L1.244 Disjoint graded TRAIN lists](research-sae/reports/l1-244-freshslates.zh.md):
Outside all old co-exposure queries and their eligible product families, 5,966 lists cover 94,817 distinct families. Of 335,756 strict pairs only 22,286 can be packed without product reuse. Both alternating halves are informative on 3,299 queries. No ranking gain claimed.
[L1.245 Decisions on complete lists](research-sae/reports/l1-245-listcodes.zh.md):
Of 4,096 TRAIN lists, strength vs reflection changes strict win totals on 1,593. Both disjoint halves decide on 337, agreeing on 197. Strength slightly increases mean nDCG but loses pair accuracy to unchanged on both sites.
[L1.246 Regress finite ranking changes](research-sae/reports/l1-246-intervene.zh.md):
The joint model improves both list metrics vs controls in ES only. Both utility lower tails cross zero. W/P lose to strength minus frequency in ES and reflection in JP; private accuracy fails in both. All three interaction signs disagree across sources.
[L1.247 Separate interaction drift from weak prediction](research-sae/reports/l1-247-interaction.zh.md):
The full-model probe reductions turn negative in both markets. Refit improves the direction cosine between sources from .049 to .525 but its alignment with held responses is below .010. Both list means rise slightly vs unchanged in both directions; ES loses two dual wins and JP five private comparisons. No promotion.
[L1.248 Privileged within-query transfer](research-sae/reports/l1-248-halfcross.zh.md):
Fitting each query on one set of graded families and scoring on the other gains 0.316 / 0.219 pair points and 0.172 / 0.106 head points in ES / JP. Both TRAIN screens pass, but the teacher needs labels for the same query and is not a student.
[L1.249 Signed credit distillation](research-sae/reports/l1-249-credit.zh.md):
Only 380 ES and 466 JP queries produce a nonzero credited target. Both list means increase relative to unchanged in both destinations, but each loses one dual win and private accuracy. Do not advance.
[L1.250 Attainable pair influence](research-sae/reports/l1-250-influence.zh.md):
Analytic gradients add 386 / 418 active halves and win in-sample, yet an equal vote from every normalized contrast transfers better on both metrics in both markets. Eligibility and scale change together. Reject the proposed teacher.
[L1.251 Human orientation beyond feasible flips](research-sae/reports/l1-251-farvote.zh.md):
Human far signs transfer better than native signs in both sites. Omitting far pairs entirely is harder to beat: the ES bootstrap lower bound is negative. JP passes, ES fails. These labelled TRAIN teachers are not qualified students.
[L1.252 Scale versus rotation](research-sae/reports/l1-252-turnfield.zh.md):
Only 1.25% / 1.12% of the fitted correction energy rotates the native-far prediction on the source site. Many actions change, but the mirror wins more joint cases in JP and the ES arm loses to unchanged. Do not scale.
[L1.253 Per-query representation ceiling](research-sae/reports/l1-253-spanprobe.zh.md):
The rank-10 span captures 22.62% / 22.73% of the teacher correction vs 15.93% / 15.68% in matched permuted spans. Its ranking effect fails to beat permutation consistently even with privileged per-query projection. Do not scale this readout.
[L1.254 Joint reference exclusions](research-sae/reports/l1-254-bankclosure.zh.md):
The global identity closure removes 72 / 69 rows; keep 8,120 per bank in roster order. All 64,668 target families remain separated from US items. This is a metadata audit, not validation.
[L1.255 Cross-bank coactivation](research-sae/reports/l1-255-coact.zh.md):
At rank ten, signed off-diagonal replication reaches .452 in ES and .506–.509 in JP vs .285–.287 and .375–.380 for diagonal selection. This measures document structure, not judgment transfer.
[L1.256 Coactivation ranking](research-sae/reports/l1-256-coactrank.zh.md):
Stable interaction subspaces did not beat matched single-slot selectors across both TRAIN markets and banks. Human corrections remain privileged.
[L1.257 Orientation versus leverage](research-sae/reports/l1-257-slotmix.zh.md):
Fixed-leverage sign controls exposed no portable orientation advantage. Slot leverage beat trace-matched shrinkage in JP alone. Retire this projector.
[L1.258 Per-atom contextual preference ridge](research-sae/reports/l1-258-atomridge.zh.md):
Separate supervised slopes per atom covered both markets but missed the cross-market ranking and retention gates. Reversing the primary improved JP W and P.
[L1.259 Within-market transfer at fixed targets](research-sae/reports/l1-259-marketcurve.zh.md):
Training on the same market reduced losses versus transfer but failed the controls. In JP most of the net margin change could not affect joint wins. Stop expanding the sparse interaction table.
[L1.260 Frozen decision reach](research-sae/reports/l1-260-decisionreach.zh.md):
Even privileged signs and stopping recover only 16-21% of grid-repairable groups in the four TRAIN cells. The attainable directions themselves are limiting.
[L1.261 Token intervention inventory](research-sae/reports/l1-261-tokendrop.zh.md):
5,348 of 5,532 TRAIN queries expose nonconstant token-deletion responses. 379,812 positive responses fell outside Q64. This is a measurement only.
[L1.262 Per-slot deletion sensitivity](research-sae/reports/l1-262-droppolicy.zh.md):
Both TRAIN transfers miss: 102 vs 104 double wins in JP and 99 vs 99 in ES, five fewer private hits in each. Do not expand the finite policy.
[L1.263 Token alignment on disjoint products](research-sae/reports/l1-263-tokenfield.zh.md):
Aligned responses beat scrambled ones on average but lose to the diagonal in both markets. The original human vote remains stronger than either.
[L1.264 BM25 plus unchanged semantic interventions](research-sae/reports/l1-264-lexreplay.zh.md):
Human votes improve preference accuracy outside lexical ties in all four TRAIN cells. One paired comparison to the partial teacher fails. These votes require same-query labels.
[L1.265 Scalar limits of hybrid correction](research-sae/reports/l1-265-blendbound.zh.md):
Strict same-sign recoveries minus damage account for only +0.006 to +0.041 pp. In JP word BM25, 596 of 598 individually unmatchable wins have a lexical tie. The per-half scalar oracle has higher aggregate accuracy but uses all answers.
[L1.266 Does a query-specific blend transfer?](research-sae/reports/l1-266-crossblend.zh.md):
Per-query source optima beat one matched rotation in all four TRAIN cells but do not reliably beat shared coefficients. Shared fits also miss the unlabelled reference gate. Do not distill local maxima.
[L1.267 Fixed direction transfer](research-sae/reports/l1-267-signblend.zh.md):
The JP word channel has only 95 agreements in 196 jointly decisive halves vs 102.04 expected. No cell clears the shared action control. Stop query-specific fusion tuning.
[L1.268 Diagonal projection student](research-sae/reports/l1-268-coordfit.zh.md):
A coordinate-weighted query context gained one ES joint win but lost word hybrid ranking on both destinations. Do not promote.
[L1.269 Whole-query deletion](research-sae/reports/l1-269-wholeout.zh.md):
Removing all 64 responses per query still misses hybrid retention within each site. Even training-set linear action value trails raw strength.
[L1.270 Bounded decision learning](research-sae/reports/l1-270-movespo.zh.md):
Cross-market controls failed. The solver gap was below 1% of null loss but larger than the possible gain, and the last primal iterate was worse than zero.
[L1.271 Missing evidence vs zero](research-sae/reports/l1-271-nullmask.zh.md):
Silent rows suppress the attainable training improvement even after accounting for solver error. 976 of 997 silent lists are all exact matches. Masking helps some JP ranks but fails transfer and retention.
[L1.272 All-exact sources](research-sae/reports/l1-272-exactonly.zh.md):
Same-query all-exact means beat matched donors on both word views, but not the full control set. No positive-only augmentation.
[L1.273 Fixed positive, matched competitors](research-sae/reports/l1-273-rivalmean.zh.md):
Same-query competition improves on positives alone. The matched-background screen narrowly fails in ES; no case to replace H with an unnormalized mean.
[L1.274 Conditional set supervision](research-sae/reports/l1-274-setrank.zh.md):
Conditional exact-set likelihood improved all source hybrid cells after FP16 action but neither transfer cleared retention or reversal controls. Both optimization gaps were below 8e-14.
[L1.275 Relative angular neighborhoods](research-sae/reports/l1-275-rankbands.zh.md):
JP gained seven joint wins but tied scrambled net and lost nine private comparisons. ES rose slightly on both hybrid views but lost nine net. No promotion.
[L1.276 A common improvement floor](research-sae/reports/l1-276-jointfloor.zh.md):
One shared six-band head retained at most 73.98% of both source gains on ES and 25.18% on JP. ES lost five training dual wins despite the higher floor. Neither transfer qualified.
[L1.277 Separate amplitudes on a shared ray](research-sae/reports/l1-277-rayfloor.zh.md):
The common fractions reached 88.48% and 55.33%. Both data losses still improved after movement, yet ES lost five training dual wins. No transfer pass.
[L1.278 Loss and attainable wins](research-sae/reports/l1-278-winledger.zh.md):
452 of 718 episodes cannot change W or P. These contributed 108.0% and 57.7% of net source loss reductions. Label-even contributions also exceeded half on both sources, not both transfers.
[L1.279 Attainable and sign-odd supervision](research-sae/reports/l1-279-oddmask.zh.md):
Both interventions together gained five JP dual wins and lost five ES dual wins. Both private counts fell and net wins trailed the sign permutation on both transfers. Do not scale.
[L1.280 Actual order frontier](research-sae/reports/l1-280-orderpath.zh.md):
Even the per-episode ES net ceiling was 63 vs 65 unchanged. Every common JP mix improved dual and net counts but reached at most 956 private wins vs 957. Retire this path.
[L1.281 Angular supply outside the two heads](research-sae/reports/l1-281-solidangle.zh.md):
On TRAIN the two batches of 512 sphere axes contained 27/22 ES and 8/12 JP strict successes. Neither single-task span produced one. This measures opportunity with labels, not generalization.
[L1.282 Can the center of a win region travel?](research-sae/reports/l1-282-wincap.zh.md):
The two spherical center estimates agreed (cosine .940/.976), but even shuffled labels looked stable. ES lost the training win gain at its center. Neither transfer passed the ordinary and reversal screens.
[L1.283 Unaveraged sign transfer](research-sae/reports/l1-283-pairedaxes.zh.md):
Across two banks per direction, 40 vs 70 and 46 vs 79 primary axes agreed vs disagreed. Conditional net wins fell below both reflection and uniform actions in all four cells. Do not reverse the policy: private accuracy would deteriorate further.
[L1.284 Exact sensitivity to two whole episodes](research-sae/reports/l1-284-caseimpact.zh.md):
No single omission erased the negative net sign gap. Two omissions yielded 80 and 10 exceptions for ES and none for JP. Do not prune rows or invert a global policy.
[L1.285 Continuous direction evidence on other products](research-sae/reports/l1-285-localchoice.zh.md):
Human continuous shifts supplied signs on almost all decisions but failed to beat fair orientation in W and P. Agreement with native was below half when switching sides would matter. Disagreement alone cannot establish human utility.
[L1.286 The two-sign net-win envelope](research-sae/reports/l1-286-signbound.zh.md):
Reversing the native recommendation attained the exact net ceiling of the equivariant sign-only class in every bank. Even the ceiling missed unchanged ES. Negative native missed private retention at both sites. Stop tuning sign rules.
[L1.287 Motion identity and orientation on disjoint list halves](research-sae/reports/l1-287-pickmotion.zh.md):
Both markets passed the teacher diagnostic. Holding sign fixed, the mean identity effect on strict pairs / nDCG@10 was +0.069 / +0.051 and +0.098 / +0.066 percentage points. The full unrestricted teacher was stronger. No student or holdout result.
[L1.288 Can a singleton menu reproduce the teacher?](research-sae/reports/l1-288-motionpower.zh.md):
A query-only menu reproduced positive mean identity effects but the JP paired lower bound was -0.00208 points. Ran both student pilots, withheld full student training by design. Do not resample menus.
[L1.289 Full-grid slot moments](research-sae/reports/l1-289-slotmoment.zh.md):
Teacher identity passed both markets. Query-only second moments changed unsigned allocations on 1,916 JP and 2,006 ES lists, yet matched first-moment JP dual and net wins and lost both ES counts. Neither direction retained private or ordinary performance.
[L1.290 Cross-panel moment training](research-sae/reports/l1-290-pairmoment.zh.md):
On complete TRAIN queries disagreement accounted for 79% / 91% of the small prior point gains; intervals included zero. Direct cross-panel fits lost net wins vs first moments at both destinations. Stop the seven-feature loss branch.
[L1.291 Isolating prefix and pooling role](research-sae/reports/l1-291-roleview.zh.md):
The document view retained 33-40% of centered energy outside the seven features and pre-storage QQ. Mask alone retained under 0.5%. All 5,532 TRAIN queries passed the availability gate, not a ranking test.
[L1.292 Does a second role help rank?](research-sae/reports/l1-292-rolerank.zh.md):
Positive DD coefficients changed every list allocation. DD gained four JP dual wins, tying raw reflection, and lost three ES wins. Neither direction passed ordinary and private retention. Do not adopt the extra forward pass.
[L1.293 BM25 replay on the same reversal episodes](research-sae/reports/l1-293-pairhybrid.zh.md):
All eight frozen hybrid conditions failed. In JP word BM25 204/404 episodes tied on both sides. DD gained five dual wins vs unchanged in that stratum and none net elsewhere; the seven-feature head won one more there. Do not adopt DD.
[L1.294 Mixed-grid headroom](research-sae/reports/l1-294-mixreach.zh.md):
Only 3 ES and 20 JP TRAIN episodes can go from no dual win to all four hybrid wins under the 2.5% Q64 grid, even given labels. Reproduced the different L1.212 budget separately.
[L1.295 Protected reserve exchanges](research-sae/reports/l1-295-reservemix.zh.md):
One equal-mass exchange into either shadow support with bounded reference DF supplies just 1 ES and 5 JP all-cell repairs outside the control envelope. Do not fit a single-slot selector.
[L1.296 Conditional impact calibration](research-sae/reports/l1-296-atomscale.zh.md):
A one-parameter document head trained on 97,366 ES and 134,453 JP comparisons chose positive coefficients at both sites, but both cross-market nDCG changes were negative. Scale alone reduced training loss much more.
[L1.297 Rank crossings and scale](research-sae/reports/l1-297-rankwindow.zh.md):
Direct accuracy picks opposite endpoints in ES and JP, both harmful on transfer. The old JP derivative is positive only with its semantic scale component. Rounding has a small effect.
[L1.298 Within-market transfer](research-sae/reports/l1-298-familytail.zh.md):
The fixed local heads improve mean accuracy on the remaining 268 ES and 1,602 JP TRAIN lists but JP nDCG declines. All paired intervals against raw strength include zero. Retire the curve, do not fit a market switch. The suffix is now observed.
[L1.299 Top swaps](research-sae/reports/l1-299-topcross.zh.md):
The head vote only differs from the pair vote with a nonzero held head effect on 73 ES and 113 JP half lists. Its incremental nDCG sign reverses across markets. No student.
[L1.300 Thinned competitors](research-sae/reports/l1-300-thindcg.zh.md):
Averaging over possible competitor populations makes every strict pair eligible. Neither site establishes incremental nDCG over unit human votes; JP loses pair accuracy. Do not distil the new weights.
[L1.301 Score-conditioned supervision](research-sae/reports/l1-301-scorecent.zh.md):
The query-only residual raises both nDCG point estimates over human-only but neither interval excludes zero. It loses JP pair accuracy, ES dual outcomes and both private totals. Its unallocated length is only 7.61% / 8.30% of human.
[L1.302 Refit whole source queries](research-sae/reports/l1-302-sourceboot.zh.md):
Residual nDCG beats human, calibrated and base on 128/128 transfers to JP and 94/128 to ES. Only 1 and 0 draws also satisfy retention and reversal gains. No draw selection.
[L1.303 Recurring harm and the veto ceiling](research-sae/reports/l1-303-harmledger.zh.md):
At least 96 of 128 refits repeatedly harm cells accounting for 47.7% / 66.6% of gross loss in ES / JP. Even perfect abstention can add only 2.5 ES dual wins; JP stability orders helpful above harmful at .404. No gate.
[L1.304 Pricing score disturbance](research-sae/reports/l1-304-slotprice.zh.md):
Cross-bank score-delta variance on the fixed pilot is only 49.5-50.8% of greedy. Neither price table beats uniform spreading or the matched permutations on full nDCG. Do not tune variance price.
[L1.305 Margin flow](research-sae/reports/l1-305-marginflow.zh.md):
Both prices attenuate exposed wins but also suppress more positive
than negative graded prefix mass in both markets. Do not intensify pricing.
[L1.306 Forecasting action risk](research-sae/reports/l1-306-crossrisk.zh.md):
Local covariance falls short of its diagonal in both markets. ES predicts
repairs better than losses. Stop variance pricing; no online product access.
[L1.307 Signed orthogonal graph messages](research-sae/reports/l1-307-neighborvote.zh.md):
Ordinary pair accuracy rises, but both nDCG and dual wins trail the
old residual. Target squared error rises in both transfers. No wider head.
[L1.308 Where signed preferences repeat](research-sae/reports/l1-308-repeatspace.zh.md):
Orthogonal graph agreement exceeds sham, but teacher nDCG does not
reliably beat sham. Outside X and T lies 61% / 64% of mean agreement.
Stop graph depth; the exterior component need not be learnable.

**Next offline objective:** test signed evidence outside those spans
from text and atom alignment available to independent encoders.
Separate product mix and frequency effects before larger training.
Keep L1.22 confirmation and replication panels closed until a single
independent-encoding student clears FIT ranking, retention and cost
controls. Confirm only with a locked procedure, adequate power and
separate previously unseen families.
Treat missing evidence separately from a demonstrated reason not to move.
L1 is a research series, not a package version or model migration.
Keep historical NG IDs.

### Adaptive research milestones from L1.102

The overall objective is unchanged: improve the one-pass lexical and SAE
ranker across unseen product families while preserving ordinary ranking.
A hypothesis may be replaced; the evidence needed for a claim may not.
The [L1.91 to L1.101 decisions](research-sae/reports/l1-101-decisions.zh.md)
separate action choice from abstention. Use this loop for each subsequent
milestone:

1. Identify the bottleneck from the previous receipt. State the competing
   explanations, smallest distinguishing intervention, baseline, matched
   resource controls, eligible data and decision rule before any fit.
2. Run a smoke test including the original scoring path. Expand only after
   input identities, fold separation, accounting, and replay checks pass.
   Keep failed attempts and measured costs. Use offline training tracking
   where available. Larger training runs need a repeatable signal, not
   just a better training objective.
3. Update one working hypothesis in the stage report. If a control explains
   the effect, retire that mechanism instead of sweeping the threshold.
   If the test is inconclusive, name the evidence needed to distinguish the
   alternatives. A diagnostic with gold access is never a candidate.
4. For a successful student, freeze the learner, cost envelope, tolerances,
   sample size and paired analysis before once-only family confirmation.
   Require independent replication. Do not recycle validation feedback,
   count resplits as replication, add an online reranker or change the
   product, releases or deployment. Preserve the existing data boundaries
   and defer decisions requiring new authority to the owner.

## NG Research History

December 24 archival review: the [NG88 continuation](research-sae/reports/ng0001-ng0099/ng0088-terminal-review.zh.md)
completed all 23 phases. The original admission stop remains recorded.
Full-background evaluation is complete on the exposed panel; equal-budget
training, independent validation and native cost qualification are not.

October 10 archival review: the [workspace research snapshot](research-sae/reports/milestones/research-workspace-archive-2026-10-10.md)
preserves NG80-NG88 implementation/tests and the M217-M231 reports, plus M233
preflight source without a completion claim. The M229 sidecar milestone and
M230/M231 compression negatives are research evidence, not shipped product
changes. No experiment is resumed by this documentation/archive update.

September 20: [NG87 terminal review](research-sae/reports/ng0001-ng0099/ng0087-terminal-review.zh.md)
confirms both 8192-update arms and all candidate profiles are complete.
A/PPLX improves exposed-validation hybrid nDCG from 0.670314 to 0.693741,
B/RankT5 to 0.684901, while candidate document NNZ grows 5.44x and 2.79x.
Both fail the frozen cost screen; these are not full-background results.
The requested [NG88 follow-up design](research-sae/reports/ng0001-ng0099/ng0088-quality-retention-cost-plan.zh.md)
first checks full-background transfer, then conditionally compares frozen-A
retention with PPLX continuation at the same actual output budget. Historical
compression and DF-mask failures remain explicit. The original
[first-stage execution](research-sae/reports/ng0001-ng0099/ng0088-execution.zh.md)
[stopped at resource admission](research-sae/reports/ng0001-ng0099/ng0088-progress.zh.md)
after its two Base document-encoding phases, before the continuation above.
Earlier launch records below are history, not current resource assignments.

September 18 follow-up: the user authorized
[NG87 clean-base full-std teacher A/B](research-sae/reports/ng0001-ng0099/ng0087-clean-base-teacher-ab.zh.md).
Both arms restart from the mature base with empty optimizer state, reuse sealed
NG85 inputs/targets, and train two complete epochs with the corrected derivative.
One matched order seed is admitted first. The terminal update 8192 is fixed;
all 2048 exposed validation queries are evaluated, with earlier checkpoints
restricted to a nested monitoring panel. No alpha/cost sweep, failure retry,
second seed, full-corpus inference or product change is automatically launched.
See [NG87 execution](research-sae/reports/ng0001-ng0099/ng0087-progress.zh.md).
The earlier NG85/86 records below remain historical, not current launch instructions.

September 18: [NG86 prospective std-gradient intervention](research-sae/reports/ng0001-ng0099/ng0086-std-gradient-intervention.zh.md)
is now authorized as a separate, bounded two-arm protocol. NG85 observational
replay completed with a finite, nonempty query activating only zero-RMS
coordinates at update 2840. Its drift prevents a bit-exact replay claim; the old
intervention gate is not relaxed. NG86 freezes the same B/2048 model/optimizer,
RankT5 targets, order and readout in both arms; only student-std differentiation
changes. Fixed checkpoints 2560/2816/3072 and a 640-query candidate panel
(128 fit, 512 exposed validation) separate ranking, support and stability.
Step 2816 is the primary matched comparison; no endpoint or automatic scale-up
is claimed before execution and sealed review.
The [NG86 execution record](research-sae/reports/ng0001-ng0099/ng0086-progress.zh.md)
now records both terminal training phases: the control captured the same kind
of finite zero-support failure at update 2847, whereas full-std completed 3072.
Full-std's three 640-query profiles finished, but the control profile stopped
at its conservative ETA gate after 16 base/fit rows. Its 2560/2816 checkpoints
exist; the primary paired ranking comparison and 512-query base/start anchors
were initially missing. Same-order training telemetry shows substantially less support
and scale drift; historical 64-query overlap shows partial ranking recovery,
not restoration beyond the base or dense. Next recommended work is a separate
bounded read-only evaluation continuation, not retraining, changing the frozen
attempt or selecting the best checkpoint after seeing results. The user has
now authorized the [evaluation-only continuation](research-sae/reports/ng0001-ng0099/ng0086-evaluation-continuation.zh.md).
It runs in a new immutable unit, retains the 1800-second worker cap, separates
model-load and per-row timing, and checks raw-score parity against existing
outputs before completing the original panel. The [completed paired review](research-sae/reports/ng0001-ng0099/ng0086-evaluation-results.zh.md)
now reports primary-step nDCG 0.656405 versus control 0.599128, a descriptive
paired delta +0.057277 with interval [+0.037804,+0.076601]. The base is 0.647473;
the smaller gain over base has an interval crossing zero, and document NNZ is
still 2.75x base. Dense's matched-candidate 0.745786 remains higher. The next
recommended design returns to clean-base PPLX/RankT5 training with the corrected
derivative shared by both arms, rather than another rescue of the damaged
checkpoint or alpha/cost sweep. It requires a new bounded protocol; no training
or second seed was started. Recurring polling remains paused.

September16 update: the user has separately authorized
[NG85 fixed-budget student A/B](research-sae/reports/ng0001-ng0099/ng0085-student-ab.zh.md).
This does not revise NG84's inconclusive gate. NG85 freezes16,384 four-domain
TRAIN queries, identical student-visible teacher inputs and candidate banks,
two complete epochs and two order seeds per arm. The objective compares PPLX
and RankT5 soft supervision of the same complete hybrid score. Explicit judged
negatives are absent; reliable-negative loss and cost regularization are both
zero in this quality contrast, not silently fabricated or coefficient-swept.
Validation remains previously exposed research data; locked test and production
remain untouched. The bounded campaign stops after training, before independent
full-background endpoint review and native-cost qualification. Old polling stays
paused. The NG84 history below is retained rather than retroactively rewritten.
The [NG85 execution record](research-sae/reports/ng0001-ng0099/ng0085-progress.zh.md)
records the first data-integrity stop and the new immutable attempt. FiQA empty
evidence is quarantined before model scoring, not relabeled or silently dropped
from an already evaluated score table.
After v2 stopped at GPU admission, the user authorized the v3 resource queue:
verified prepare/dense/bank outputs are reused without scientific changes.
Independent jobs use available single GPUs, at most two concurrently; pre-start
resource contention waits, while real computation failures still stop the run.
The original teacher/student budgets and endpoint gates remain unchanged.
The first real teacher canary then exceeded its frozen time budget. The v4
continuation additionally uses FP32 length-grouped teacher batches, admitted
only after raw-score parity and a 22.58% canary time reduction. Unsorted batch8
was slower and rejected. No model/loss/data/exposure or budget gate was relaxed;
teacher scoring subsequently completed all four shards (993,661 pairs).
Student B/85001 stopped after update 2,839 at query RMS normalization;
A/85001 was stopped by the matched-stage guard. No endpoint is complete.
The authorized [NG85 bounded loss diagnosis](research-sae/reports/ng0001-ng0099/ng0085-loss-diagnosis.zh.md)
replays B from its exact 2,048-step checkpoint and profiles five predetermined
checkpoints on a fixed, previously exposed candidate panel. It changes neither
the frozen objective nor the original attempt. Zero-support RMS dimensions,
scale-gradient interactions and actual ranking changes must be distinguished
before any new loss treatment or larger campaign is admitted.
The candidate panel completed and shows quality/support drift, not improvement.
Strict replay matched 740 updates exactly in its recorded statistics, then
stopped at update 2789 on a small gradient-norm mismatch before the original
failure. Its failed receipt is preserved. The separate observational replay
subsequently captured the same-step zero-support failure without changing the
objective. Its complete artifacts are verified; the new NG86 intervention is
not a relabeling of that non-bit-exact run as an exact control.
Matched-context teacher ablation is not the product dense baseline: endpoint
review must also compare normal original-text model inputs and full-text BM25,
without handicapping dense through the shared-prefix preparation.

Latest direction review, September14:
[NG research route review](research-sae/reports/designs/ng-research-route-review-20260914.zh.md).
The user first requested a historical reassessment, then explicitly authorized
the next exploration. [NG84 execution protocol](research-sae/reports/ng0001-ng0099/ng0084-task-ranking-execution.zh.md)
now freezes a bounded TRAIN-only ranking-teacher admission on Lambda2. The
matched training arms remain conditional on teacher signal and a frozen
multi-source data/training manifest; preparation is not a trained model result.
The [NG84 terminal review](research-sae/reports/ng0001-ng0099/ng0084-progress.zh.md)
has now closed all384 TRAIN-panel queries and replayed raw scores with a second
metric implementation. RankT5 macro nDCG0.825959 versus PPLX0.818364 gives
delta+0.007595, but the paired95% interval[-0.011516,+0.026883] crosses zero.
The frozen decision is `inconclusive_do_not_auto_launch`; no two-arm training,
teacher sweep, or adaptive sample extension was launched. HotpotQA/NQ gains
and FEVER losses are disclosed, not used for post-hoc teacher routing.
Canonical FiQA TRAIN preparation has separately completed:5,500 queries,
57,638 documents and14,166 known-positive memberships, with no test-qrel access
or RLHN relabels promoted to human truth. Historical exposure, matched-context
targets and independent validation are still pending. No NG84 GPU job remains
active; earlier polling stays paused. This stops at the admission decision,
not at a completed sparse-training or product-quality conclusion.
NG75-NG78 already investigated actual front-rank competitor coverage; withdraw
the repeated coverage audit as the next main research direction. A new operator
bank may need a narrow differential check, but this is not a new mechanism or
an automatic prerequisite to further research. The review recommends one bounded,
adequately trained task-ranking-supervision comparison on a mature sparse base,
with explicit generalization and native-cost decisions. This recommendation is
now instantiated by the NG84 staged protocol, not permission to reopen failed
weight/mask/projection sweeps, relax historical gates, or resume old polling.
The chronological records below retain their original evidence;
their superseded next-step proposals do not override this review.

The next-generation research target is the complete BM25-plus-semantic hybrid,
not the semantic component alone. A quality gain must survive held-out ranking
and all-positive recall checks; a cost gain needs actual index/traversal/latency
evidence, not only fewer nonzeros or smaller compressed artifacts.

On September14 the user clarified that the quality target is **overall hybrid
superiority to dense**, not superiority in every individual domain. Fix task
weights before evaluation; disclose domain losses without imposing an
every-domain-win veto. Report dense-plus-BM25 as a separate strong comparator.
This changes forward research selection, not frozen historical results.
The proposed next stage is
[NG81 overall hybrid quality/cost](research-sae/reports/ng0001-ng0099/ng0081-overall-hybrid-quality-cost-plan.zh.md):
fair TRAIN-only fusion calibration first, then matched geometry/boundary/cost
training and a separate joint-mask diagnostic. Historical M550/M1951 fusion
gains, M1329 rank-fusion failure, M1518 DF-FLOPS failure and NG71's lower-cost
direction are explicitly reviewed, not proposed as new discoveries. The user
then authorized new exploration. The bounded
[NG81-A execution contract](research-sae/reports/ng0001-ng0099/ng0081-fusion-execution.zh.md)
starts with fixed-endpoint calibration/evaluation only; new gradient training
remains conditional and polling stays paused. Broader supervision and
independent qualification follow measured evidence.
The [NG81-A execution progress](research-sae/reports/ng0001-ng0099/ng0081-fusion-progress.zh.md)
now records all eight phases closed, complete new-run mirroring and verified
inventories/hashes. All models select lexical alpha0.1. S z-score nDCG0.787832
remains below dense0.822175; its gain over S's historical profile has a paired
interval crossing zero. P calibration improves its own profile but still trails
dense. S semantic support touches99.9992% of the corpus on average despite no
exactly universal feature. This closes the bounded calibration control, not the
model-quality target. Do not reopen a finer fusion sweep: the next conditional
diagnostic is joint-mask ranking utility versus matched-work DF masking, before
freezing new training. No NG81 job or new gradient training remains active;
polling remains paused. These are exposed diagnostic results, not independent
qualification or native latency measurements.

The user then requested a careful Potion/Tokenlearn review and new parallel
exploration. [NG82's frozen review and protocol](research-sae/reports/ng0001-ng0099/ng0082-potion-review-and-execution.zh.md)
separate static-encoder speed from posting selectivity and distinguish the
historical MSE recipe from current cosine-loss code. Two bounded CPU diagnostics
have [completed and been reviewed](research-sae/reports/ng0001-ng0099/ng0082-progress.zh.md): joint
teacher-margin utility masks versus DF controls, and ordinary PCA versus
query-weighted asymmetric teacher score compression. Neither updates model
weights or accesses locked test data. No arm passes the predeclared joint gates:
DF90 masking saves only10.1% logical work with stable quality; utility-half
improves its TRAIN joint surrogate but loses0.041762 diagnostic nDCG. The
query-weighted256 target retains94.213% of its second-order objective but
pure nDCG falls to0.781213 from dense0.822175. Weighted-versus-PCA intervals
cross zero. New training remains conditional; polling remains paused.
The next plan separates same-TRAIN full-corpus proxy diagnosis, matched-capacity
boundary-weighting controls, and multi-source supervision preparation before
testing passage-level warm-up versus direct ranking on the mature base.
Do not expand individual-utility masks or a PCA/whitening grid. M401/M409 and
NG53's nonadditive-mask failure remain explicit negative controls.

The user authorized [NG83](research-sae/reports/ng0001-ng0099/ng0083-ranking-causality-protocol.zh.md).
Its [same-TRAIN replay has completed](research-sae/reports/ng0001-ng0099/ng0083-progress.zh.md):
utility-half improves joint pair loss but reduces TRAIN nDCG from0.762049 to0.683540,
with paired interval entirely below zero. The surrogate mismatch exists in-sample;
it is not only a query-generalization failure. Do not expand this pruning recipe.
The [matched score-operator control](research-sae/reports/ng0001-ng0099/ng0083-operator-execution.zh.md)
has closed its common12,288-query bank, both3,072-update fits and independently
reviewed full-corpus ranking. Boundary hybrid0.805811 versus field0.804562 has
a paired interval crossing zero; the predeclared SAE-transfer gate fails.
Both pure operators improve over PCA initialization, while global score MSE
worsens; candidate-conditioned ranking and global reconstruction are different
objectives. Boundary's TRAIN margin gain does not transfer to diagnostic margins.
No lambda sweep or immediate SAE transfer is authorized by these results. The
original next-step proposal asked whether actual top-rank competitors were
represented in the supervision bank. The latest direction review above withdraws
that as a new mainline because NG75-NG78 already addressed this failure family;
it does not retroactively change NG83's frozen result or transfer gate.
The [supervision inventory](research-sae/reports/ng0001-ng0099/ng0083-supervision-readiness.zh.md)
separates same-domain scale, source/intent diversity, positive-only labels and
publication-use restrictions. No new data download or locked-test scoring occurred.
All NG83 workers are closed, new artifacts mirrored/verified, and polling paused.

The completed first-wave execution record is the
[NG80 bottleneck campaign](research-sae/reports/ng0001-ng0099/ng0080-bottleneck-campaign.zh.md)
and its [execution ledger](research-sae/reports/ng0001-ng0099/ng0080-execution-ledger.zh.md).
The user authorized parallel small experiments on September13. Readout,
full-trunk adaptation, sparse score-field training, supervision quality/breadth,
input visibility and high-DF utility are distinct questions. Do not infer a
capacity limit from failed linear probing or infer native speed from NNZ.
The first wave uses 12,288 TRAIN queries and 1,536 gradient-excluded diagnostic
queries from the historically exposed three-domain TRAIN corpus. This is not
an independent holdout or a new multi-domain generalization claim.
The F/D training graphs have now closed. Their separately frozen
[terminal diagnostic](research-sae/reports/ng0001-ng0099/ng0080-dense-endpoints.zh.md)
must pass the exposure/serialized-moment audit before fresh full-background
ranking. Do not translate a training-loss change into a retrieval-quality gain.
The [completed F/D review](research-sae/reports/ng0001-ng0099/ng0080-dense-control-review.zh.md)
finds full-trunk nDCG0.666245 versus frozen-trunk0.500623 on the fixed
TRAIN_DIAGNOSTIC; PPLX remains0.822175. This supports adaptation in this
dense-readout setting, not sparse transfer or independent product qualification.
The [actual sparse preflight](research-sae/reports/ng0001-ng0099/ng0080-sparse-preflight.zh.md)
pins TRAIN-only scale, unchanged serving RMS, fresh document VJP and discarded
S/P optimizer canaries before a separate full-training launch. Runtime v4 has
closed calibration and both 16-update canaries, including real gradient and
reload checks; this is execution readiness, not a retrieval-quality result.
The separately frozen [full S/P training](research-sae/reports/ng0001-ng0099/ng0080-sparse-training.zh.md)
has closed all 3,072 updates per arm from the common original parent, with fresh
document VJP and complete optimizer continuation. Training is not terminal
retrieval qualification; the execution ledger tracks verified phase closure.
The separate [S/P terminal review](research-sae/reports/ng0001-ng0099/ng0080-sparse-terminal-review.zh.md)
checks all scalar derivatives, identities, exposures, checkpoint parameters and
serialized moments before endpoint evaluation. It is not an independent full
parameter-gradient replay, and does not change either frozen training run.
The [full-corpus S/P endpoint protocol](research-sae/reports/ng0001-ng0099/ng0080-sparse-endpoints.zh.md)
requires that audit before fresh initial/S/P encoding, and compares fixed
student hybrids against PPLX and a separately TRAIN-calibrated dense hybrid.
Available GPUs, not an assumption that earlier slots remain free, govern
execution.
The first actual endpoint audit failed because it reconstructed a different
FP64 target rather than the frozen FP32 CUDA target. The failed unit is
preserved. Three scalar-only CUDA probes reproduce recorded loss/gradients
exactly; the revised audit preserves the original tolerance and training.
Its 285 CPU tests pass; the full two-arm scalar/exposure/checkpoint audit has
now closed with the original tolerances. Fresh full-corpus initial/S/P encoding
also closed. Lexical preparation aborted at Python shutdown after a ClearML
repository-discovery thread error; its failed exit is not accepted despite
written results. A new V3 continuation explicitly disables that discovery and
reuses only the four sealed audit/encoding phases. It does not rerun training,
relax closure gates, or change any scoring/calibration method. Its fresh lexical
preparation, TRAIN calibration, four full-corpus ranking phases and independent
terminal review have all closed successfully. The
[completed S/P endpoint review](research-sae/reports/ng0001-ng0099/ng0080-sparse-endpoint-review.zh.md)
finds S hybrid nDCG0.786079 versus original0.770716 and dense0.822175.
The gain is concentrated in FEVER, with HotpotQA/NQ point-estimate regressions;
P has no macro gain whose paired interval excludes zero. S document NNZ is4.02x
and total lexical-plus-semantic literal DF-work is7.57x the original, not a
measured native latency ratio. No model is promoted. Independent transfer,
joint-mask utility, diverse supervision, context controls and native total cost
remain unqualified. The user paused polling; no new gradient training is active.

[NG66](research-sae/reports/ng0001-ng0099/ng0066-training-duration-review.zh.md)
found large TRAIN gains but weak exposed-DEV improvement from repeated training.
[NG68](research-sae/reports/ng0001-ng0099/ng0068-supervision-and-ranking-review.zh.md)
separates teacher/label disagreement, missing front-rank competitors, and mixed
original/LLM-derived supervision. Its blinded human-review sample has not yet
received human judgments. Source-negative does not mean judged irrelevant.

The completed controlled comparison is
[NG69 matched-exposure breadth](research-sae/reports/ng0001-ng0099/ng0069-matched-exposure-breadth-plan.zh.md):
6,144 distinct TRAIN queries once versus 1,536 queries four times, keeping the
model and training objective fixed. Teacher preparation comes first; neither
preparation nor one seed qualifies the model. New human supervision, better
ranking teachers, and bounded current-model negative mining are separate
controlled branches, not simultaneous changes. NG67 locked-test queries remain
unencoded and unscored. Consult the numbered protocol for selection, replication,
cost reporting and advancement gates before launching downstream phases.
The [execution contract](research-sae/reports/ng0001-ng0099/ng0069-execution-contract.zh.md)
records independently verified teacher targets, the fixed lexical extension,
and the bounded three-seed pipeline. A completed preparation stage is not a
quality result; all paired ranking and native cost gates still apply.
After all phases complete, [`analyze_ng69_breadth.py`](../scripts/analyze_ng69_breadth.py)
independently audits exposure/optimizer chains, all-positive rankings and sparse
counts, and applies the predeclared new-DEV breadth gate. It reports comparisons
against dense separately; passing the breadth gate is not product qualification.
All three breadth seeds have completed training. Full-background evaluation
stopped at the dense ranking cost canary, not a model correctness failure.
The [bounded CPU diagnosis](research-sae/reports/ng0001-ng0099/ng0069-dense-evaluation-cost-review.zh.md)
isolates allocation-heavy independent score verification and validates a smaller
equivalent reduction. After renewed user authorization, the separate
[evaluation-only continuation](research-sae/reports/ng0001-ng0099/ng0069-evaluation-continuation.zh.md)
reuses all 14 sealed successes and keeps the original quality/resource gates.
The original failed attempt remains unchanged and fully mirrored with SHA checks.
The [final three-seed review](research-sae/reports/ng0001-ng0099/ng0069-final-breadth-review.zh.md)
passes the breadth gate: new-DEV B-A nDCG +0.012425, paired95% interval
[0.007169,0.017956], but B remains0.039682 below dense. Document NNZ grows
2.34-2.52x versus initialization and new-DEV query-DF1.23-1.79x. Do not
directly scale or promote this CE recipe; preserve both quality and cost findings.
[NG70 provenance audit](research-sae/reports/ng0001-ng0099/ng0070-supervision-provenance-plan.zh.md)
separately resolves original versus added positive lineage on TRAIN only; it
does not create human judgments or alter the ongoing A/B evaluation.
Its [completed source/target review](research-sae/reports/ng0001-ng0099/ng0070-supervision-provenance-review.zh.md)
finds that NQ has a much larger added-positive share than HotpotQA and that
uniform multi-positive target mass reduces the original-positive label floor.
These are lineage/optimization facts, not proven label errors. Prioritize
trusted pair-level evidence and token visibility before arbitrary reweighting.

The earlier completed global-boundary pilot is
[NG71 global-boundary ranking](research-sae/reports/ng0001-ng0099/ng0071-global-boundary-ranking-plan.zh.md).
It keeps the mature NG3 initialization and complete fixed hybrid scoring,
separates corpus-witness coverage from a balanced rank-sensitive objective,
and makes cost growth and all-positive boundary harm explicit scale gates.
Its four-arm pilot has completed; conditional breadth expansion and the later
constrained-cost branch remain unexecuted. The checked-in
preparation configuration remains disabled. A separately frozen execution run
may enable the unchanged science only after source/input and accepted preparation
proofs verify; NG69's final independent review has passed. Do not modify the
frozen NG69 comparison or inspect locked-test queries to prepare NG71.
The [NG71 preparation review](research-sae/reports/ng0001-ng0099/ng0071-preparation-review.zh.md)
records completed TRAIN provenance/eligibility checks and real-base CPU/CUDA VJP,
update and reload fixtures. Configuration v2 excludes unresolved source lineage
before fixed-hash selection, not difficult or teacher-disagreeing queries.
High easy-pair saturation makes boundary-witness supervision coverage a required
diagnostic. These checks do not constitute scientific training or quality gains.
The [global step-zero preflight](research-sae/reports/ng0001-ng0099/ng0071-global-preflight-contract.zh.md)
reuses verified complete-corpus encodings on TRAIN only and independently checks
scores, head/boundary/positive ranks and uncertain witness supervision. The full
384-query step-zero manifest, all192fixed batches and four score-space objectives
passed independent replay. Head/boundary witnesses carry55-69%of absolute pair
derivative mass, but teacher conflicts still mask57-65%of head cross100priority
mass. Neither quantity is a parameter-gradient or quality guarantee. Training
chunk and A96 reference primitives, the bounded four-arm scheduler and terminal
observation/paired reviewer are implemented and locally tested. Actual scientific
execution remains distinct from these checks: require its phase receipts, not
just a successful test suite. All eight training chunks must seal before any
sentinel or exposed-DEV observation; locked test remains untouched.
The frozen `pilot-v1` completed all 29 phases on lambda2 at 00:44 UTC on September 13.
Each arm completed 192 updates / 768 exposures. The
[final four-arm review](research-sae/reports/ng0001-ng0099/ng0071-final-pilot-review.zh.md)
records full-background rankings, paired metrics, optimizer/loss audits and
cost proxies. D-A exposed-DEV nDCG is +0.008494 (95% [0.004117, 0.012889]) and
Recall +0.006994, but NQ nDCG -0.007544 violates the predeclared -0.005 domain
floor. The pilot quality gate failed; do not proceed to P2 or drop that domain.
D still trails dense by 0.045361 nDCG and 0.012668 Recall. Document NNZ is 0.9604x
initialization and query-DF 0.3706x, not a native latency or total-cost result.
Changing the loss alone hurt; the witness/objective interaction helped, while
NQ TRAIN gains did not transfer to sentinel/DEV. Next, use only frozen TRAIN
codes to separate query-side, document-side and interaction margin drift, with
NG70 provenance and unchanged full-corpus scoring. Do not launch another
training sweep before that diagnosis. Uniform-pair ablation remains necessary
before attributing future gains to rank weights. Locked test is untouched.
Tracking finalization sometimes added about five minutes and closed naturally;
worker wall time must not be confused with optimizer-loop or serving latency.
The next bounded step is the frozen
[NG72 TRAIN cross-code diagnosis](research-sae/reports/ng0001-ng0099/ng0072-retention-diagnosis-plan.zh.md).
It reuses initial/D192 encodings for four query/document combinations, requires
exact existing TRAIN rank parity, and decomposes fixed-pair margin changes.
It performs no model inference, optimizer updates, DEV or locked-test scoring;
its counterfactual attribution is not a deployable mixed-version model or a
causal training result. Runtime evidence must be recorded separately from this
pre-execution protocol.
The [completed NG72 review](research-sae/reports/ng0001-ng0099/ng0072-retention-diagnosis-review.zh.md)
records successful CPU-only closure, independent margin/metric audit and a full
19-file mirror. HotpotQA sentinel query drift offsets useful document updates;
NQ sentinel loses front-rank quality from either side. Around 70% of negative
margin change in the fixed lost-pair groups comes from weights on surviving
matching support, not disappearance of that support. Average margins and even
NQ Recall@100 improve while nDCG drops. Do not freeze one role globally or treat
NNZ control as the main remedy. Next audit existing TRAIN pair-gradient direction
and supervision coverage before selecting a minimal one-sided margin-retention
control, with a uniform-pair ablation. No new model is qualified or deployed;
the diagnostic mixed codes are not a deployment policy.

The [NG73 actual-gradient replay](research-sae/reports/ng0001-ng0099/ng0073-gradient-replay-review.zh.md)
is now complete. In NQ pilot lost pairs, only 4 of 238 exposures directly
requested margin shrink, versus 143 expansion, 61 ineligible and 30 absent;
shrink contributes only 0.00915% of supervised absolute pair-derivative mass.
This does not explain untrained sentinel drift or establish parameter-level
causality. Do not install a one-sided soft-target floor as the presumed fix.
The next controlled test is the previously required uniform-pair ablation:
same mature base, witness snapshots, teacher targets/confidence, positive
balancing, 384 TRAIN queries and 192 updates, changing only rank weights to 1.
Keep the failed NQ floor, untouched locked test and actual-total-cost goal.
This control now has a frozen [NG74 protocol](research-sae/reports/ng0001-ng0099/ng0074-uniform-control-plan.zh.md)
and a separate [execution status](research-sae/reports/ng0001-ng0099/ng0074-uniform-control-status.zh.md).
The bounded lambda2 GPU0 controller has completed all six phases, including
192 U updates and full-corpus terminal comparison. The
[NG74 review](research-sae/reports/ng0001-ng0099/ng0074-uniform-control-review.zh.md)
finds U-D exposed-DEV nDCG +0.000414 (95% [-0.002499, 0.003420]), but NQ
-0.007319; U-A NQ -0.014862 still fails the unchanged -0.005 domain floor.
Uniform weighting improves TRAIN more than sentinel/DEV and does not repair
generalization. Full 109-file Mac mirroring and independent terminal reduction
passed, with maximum numeric difference 1.39e-17 from the sealed remote review.
Do not launch a weight sweep, expand the failed pilot or claim a
native total-cost win from U's 0.957938x doc NNZ / 0.350651x query-DF proxies.
The next [NG75 design](research-sae/reports/ng0001-ng0099/ng0075-parameter-update-diagnosis-plan.zh.md)
measures actual AdamW displacement against fixed TRAIN pair-margin Jacobians
and finite changes, rather than treating raw score gradients as parameter
causality. The [completed NG75 review](research-sae/reports/ng0001-ng0099/ng0075-parameter-update-diagnosis-review.zh.md)
confirms all 388 local direction predictions and independent numerical
reduction, but the two initial rivals cover only 1 of 60 known endpoint lost
comparisons on the same 24 TRAIN sentinel queries. Local NQ mean margins
improve while those queries' endpoint front-rank quality worsens. Do not
interpret this as either solved interference or evidence to sweep retention
weights. The next [NG76 protocol](research-sae/reports/ng0001-ng0099/ng0076-endpoint-union-trajectory-plan.zh.md)
keeps the cohort, includes both complete endpoint top100 sets and all gold,
and plans bounded observation of the original D trajectory. Intermediate
union ranks are not full-corpus quality. Its [preparation status](research-sae/reports/ng0001-ng0099/ng0076-endpoint-union-trajectory-status.zh.md)
now records verified endpoint top100/gold-cutoff parity for 24 queries,
2,974 unique documents and 5,226 gold/rival pairs. The read-only observer and
historical replay controller are now implemented and separately frozen;
318 local tests and 26 remote frozen fixtures passed. The lambda2 controller
stopped its first bounded replay at step80: one document-NNZ count differs
by one, despite all first80 numeric comparisons remaining within the frozen
tolerance. The full failed run is mirrored and hash verified; no D192 phase
started. The [independent no-observer control](research-sae/reports/ng0001-ng0099/ng0076-replay-control-plan.zh.md)
tests historical reproducibility without changing loss, data or backend
settings. It completed all96 updates with every non-timing trace value,
model SHA and optimizer fingerprint exactly matching original D96; 333 local
tests and 41 remote frozen fixtures pass. The observer-related execution path
is now the main suspect, not an identified kernel cause or universal
determinism claim. The complete54-file/600,682,490-byte result mirror,
609dependencies/30source entries and full non-timing raw JSON equality are
verified onMac; source retained, not a disaster-restore test.
The next [authentic-midpoint diagnostic](research-sae/reports/ng0001-ng0099/ng0076-authentic-midpoint-plan.zh.md)
reuses original D96's complete document CSR and adds only the missing24
sentinel query encodings plus2 fixed parity controls. Its [completed review](research-sae/reports/ng0001-ng0099/ng0076-authentic-midpoint-review.zh.md)
records 26 query forwards, zero document forwards/optimizer updates,
full-corpus rankings and independent CSC/count verification of all5,592,216
scores with zero difference. The complete73-file/51,434,330-byte run/fixture
mirror and678dependencies/36source entries are verified. These8 NQ queries
already lose0.058349 nDCG byD96, partially recover0.007658 byD192, while
Recall@100 stays1 throughout. This rules out a solely second-half onset,
not identifies a causal batch/domain. Across all24 queries,307 middle top100
positions are absent from the endpoint union; pair counts are not nDCG weights.
Do not repeatedly replay or weaken exact gates when the original checkpoint
and document outputs already exist. The13-point historical trajectory is
still incomplete; this independent midpoint diagnosis is a smaller route
to the scientific question. The next [NG77 preparation plan](research-sae/reports/ng0001-ng0099/ng0077-trusted-margin-retention-plan.zh.md)
tests one-sided trusted baseline-margin retention fromstep0 on the same mature
base. Its [completed CPU preparation and independent review](research-sae/reports/ng0001-ng0099/ng0077-trusted-margin-preparation-review.zh.md)
verify 45,175 trusted anchors across all384 pilot queries/660 positives. All
trusted initial top10 comparisons already occur in D's forward pools;
rank11–100 coverage is only37–42%, and future outside-pool rivals remain a
limitation. Thus the first intervention can leave pools/data unchanged.
Original D directly shrinks892 trusted NQ margins atinitial score level,
including40 top10-rival pairs; this is not actual-update causal attribution.
Stable one-sided loss, lambda0 FP32 parity and independent scalar audit pass;
the full32-file/72,828,023-byte preparation is verified onMac andlambda2.
The fixed scientific choice remains lambda0 versuslambda1 withT1. The first
12-query no-optimizer CUDA canary stopped on query1: document support was
identical but558 values across34 documents exceeded the frozen tolerance.
All34 had different dynamic padding from their original corpus-cache groups.
The completed [batch-context diagnostic](research-sae/reports/ng0001-ng0099/ng0077-batch-context-diagnostic.zh.md)
recovers bit-exact cache values for228 documents inoriginal corpus groups
and bit-exact failed values for78 documents inpool groups. Bothcontexts match
the original forward formula; parameters/RNG are unchanged. This identifies
an invalid cross-context equivalence premise inthis canary, notthe historical
NQ quality-regression cause. Bothunits'75files/1,211,947bytes and211dependencies
are verified onMac/lambda2. The separately frozen
[context-qualified canary](research-sae/reports/ng0001-ng0099/ng0077-context-qualified-canary.zh.md)
now passes all12 unchanged D pools, same-context raw-code parity, original
score/noise limits and three-domain shared-VJP fixtures. Mean keep/D gradient
noise is2.9393e-7, below the unchanged1e-3 ceiling. All111files/7,309,388bytes,
process and ClearML closure, parents/source, and independent CPU raw-code,
scalar-score and noise review pass. Cross-context value equivalence still
fails inall12diagnostics and the original canary remains failed.
The [matched96-update protocol](research-sae/reports/ng0001-ng0099/ng0077-matched-retention-pilot.zh.md)
fixes lambda0/1, unchanged384 TRAIN exposures/all660positives, and the
768TRAIN-only endpoint identities/gates before either new outcome.
Execution is staged: close both training processes first, then freeze a
separate full-corpus endpoint controller before any new quality calculation.
Do not call the old terminal selector with its default DEV inclusion.
No GPU observer, sentinel anchors, weight sweep, automatic192/DEV, native-cost
win or held-out qualification is implied. ClearML auto repository detection
added substantial closure overhead: canary body24.74s versus phase373.40s;
budget and polling must follow full phase time, not only model forwards.
Both96-update training arms have now closed in361.06/362.07seconds, with
identical query/token/document exposure counts. Z recovers the historicalD96
parameter hash; K produces a different model. The
[separate endpoint protocol](research-sae/reports/ng0001-ng0099/ng0077-endpoint-protocol.zh.md)
adds independent Decimal/NumPy actual-loss review before fresh768-query,
full233,009-document ranking. Identical Z document cache may be reused only
with complete pinned provenance; no old384-query endpoint cache is reused.
The [final NG77 review](research-sae/reports/ng0001-ng0099/ng0077-final-retention-review.zh.md)
now records all nine endpoint phases closed, with failed predeclared quality
gates. K-Z TRAIN_SENTINEL nDCG is +0.001364 (95% [-0.000187, +0.003210]),
below the +0.005 minimum, with no Recall change. K-initial NQ nDCG is
-0.038196 and HotpotQA -0.014044; HotpotQA Recall -0.011719 also fails its
floor. Strong pilot fitting (+0.042852 macro nDCG versus initial) did not
transfer; K remains 0.064044 below dense on sentinel nDCG. The old trusted
anchor nonpositive-margin count falls only in net from 217 to 201, while
the anchor top10 displacement count stays 28. Document NNZ 0.803210x and
query-DF 0.298127x are only semantic cost proxies, not a native total-cost win.
Do not scale K, sweep lambda, drop NQ or repeat NG72's crossed-code diagnosis.
Next reuse the sealed TRAIN endpoints to contrast actual repaired/new/persistent
front-rank displacements with old pool, trusted-anchor and existing supervision
coverage. This is a bounded read-only decision audit, not new training or a
held-out claim. Use it to choose one controlled refresh, supervision-breadth or
human-judgment branch, rather than adding all three. Any new training protocol
must be frozen separately; no automatic192-step or DEV continuation is allowed.
The new [NG78 boundary-coverage protocol](research-sae/reports/ng0001-ng0099/ng0078-boundary-coverage-plan.zh.md)
freezes that read-only audit before new reductions. It uses all768 TRAIN
identities, all1,371 golds, and the complete three endpoint heads plus original
pools. Per-positive full-corpus DCG/Recall accounting must reproduce NG77;
pair transitions and supervision coverage are descriptive, not additive causal
credit. CPU-only bounded execution and independent artifact verification remain
separate from protocol readiness. No new training is authorized by this audit.
The [completed NG78 review](research-sae/reports/ng0001-ng0099/ng0078-boundary-coverage-review.zh.md)
finds17 strict-anchor repairs,1new loss and200persistent losses. On harmed NQ
Pilot positives,34of40 persistent top10 reversals were already trusted in-pool
pairs; only1was outside. Golds whose reversals were all trusted account for
78.53%of gross positive DCG loss, versus1.65%with any outside-pool reversal.
These are descriptive partitions, not causal percentages. NQ/HotpotQA Sentinel
original golds account for80.66%/97.16%of gross loss, so do not simply erase
added evaluation positives. Prioritize a separately frozen matched-exposure
query-supervision breadth comparison under the same ranking objective, not
candidate-K expansion or a retention-weight sweep. Preserve exposed sentinel
exclusion from training, all domains/golds, exact cost reporting and unchanged
quality floors. NG78 is closed and mirrored; it did not itself launch training.
The [NG79 query-breadth protocol](research-sae/reports/ng0001-ng0099/ng0079-query-breadth-plan.zh.md)
now specifies 384 distinct queries repeated four times versus 1,536 distinct
queries once, both 384 updates from fresh common NG3 initialization. Preserve
the first384 exposure prefix and every update's domain sequence; use static
initial witnesses and the original D objective. Preparation is CPU-only cached
full-corpus scoring, not new encoder inference or training. The already-exposed
TRAIN_SENTINEL stays ID/text-disjoint from gradients; no DEV/LOCKED access,
retention sweep or automatic scaling. Actual token/document work is reported,
not falsely equated by matched query exposure. Training and endpoint evaluation
have separate frozen execution contracts.
Preparation source/protocol commit is `9514f58525dd116e608a8dafba8339c387806aca`;
the immutable `NG-0079/static-witnesses-v1` input manifest is
`f6e0430ea6de939f48c76c153f2f45362d4b7a07761a33a1550e2a647d2fe87c`.
Preparation closed at2026-09-13 13:29:40UTC, with exit0, closed offline tracking
and a verified48-file mirror. The independent CPU reviewer checks selection,
all2,680 positives and scalar D supervision; original384 witness records match
exactly. A Mac mathematical replay stopped safely at the24GiB RAM floor, so
lambda2 performed that review; Mac verified every file and dependency SHA.
The [NG79 training execution contract](research-sae/reports/ng0001-ng0099/ng0079-training-execution.zh.md)
uses the unchanged forward/update/reload engine behind a separately guarded
fixed-reference schedule. Committed source regression616tests and68frozen
fixtures passed on lambda2. The training-only eight-phase graph ran on GPU0
from 14:08:06 UTC to 15:14:17 UTC on 2026-09-13. All eight phases closed with exit0,
closed process groups and closed actual-start offline tracking, not remote
ClearML synchronization. Both fresh96 prefixes exactly reproduced the historical
model and complete optimizer state before same-arm continuation. The entire
179-file, 4,779,845,422-byte output was mirrored and SHA-verified on Mac;
inventory `e60d294e5f36ea1443eabc4edb1b6bf0d2ae895d654d43cc6eaa6373c0daccff`.
This is execution evidence, not a quality gate. Input manifest for
`NG-0079/matched-breadth-384-v1` is
`fab3122d21c270dda659bef84e9e35bcaebe5d5a2ada1b8bc448437f97ef7068`.
No terminal encoding/ranking, DEV or locked-test phase is in that training graph.
The separately frozen [terminal384 endpoint contract](research-sae/reports/ng0001-ng0099/ng0079-endpoint-protocol.zh.md)
uses unchanged shared encoding/ranking engines behind narrow 384-step guards, an
independent actual-loss/optimizer-chain audit before inference, and independent
all-positive endpoint/cost-proxy review. Source `fd885dd9` passed 659 related tests;
the actual frozen endpoint unit passed 111 fixtures on lambda2. Its input SHA is
`b95b74c0e7cedd4343c7b870c2b92e8ff32a39157fba6e6df590172e84158a94`.
Only terminal384 is observed, on the original 384 Pilot/384 Sentinel plus 1,152
added TRAIN queries against all 233,009 documents. Preserve the original
768-query batch prefix, all frozen domain/Recall/NNZ/DF gates and seed79079.
The endpoint controller started at 15:25:57 UTC on lambda2. Its independent
actual-loss/exposure/optimizer-chain audit closed successfully in 245.47 seconds;
all 3,072 query exposures passed. All nine endpoint phases subsequently closed
at 17:10:49 UTC. The terminal review reports B-R Sentinel macro nDCG +0.008210
with an interval crossing zero; B remains 0.051403 below dense and NQ remains
below initialization. B document NNZ is 1.584837x initialization. Thus execution
passed, but the predeclared quality/cost gate did not. Native total cost remains
unqualified. The [post-NG79 synthesis](research-sae/reports/designs/ng-teacher-geometry-supervision-reset.zh.md)
keeps these results distinct from the newly authorized NG80 hypotheses.

## Baseline and Scope

The current package binds P2.2 ABI-v2 through
[`packaging/milestone-model.json`](../packaging/milestone-model.json) and pins
ONNX Runtime through [`packaging/onnxruntime.version`](../packaging/onnxruntime.version).
The full BEIR15/MTEB10 matrices in the reports remain P2.1 / b1.125 evidence;
they must not be relabeled as a current-package rerun. NFCorpus-bound lexical
vocabulary and calibration limit transfer claims for the bundled checkout.

Existing full-text windows, compact postings, explicit impact quantization,
semantic accelerators, and background convergence are the starting point,
not features to reimplement from the old report's checklist. Before opening a
work item, compare it with the current
[storage design](convergent-segmented-index.md),
[query semantics](query-semantics.md), and
[validation workflow](testing-and-validation.md).

## 1. Bind the Evidence Before Further Optimization

- Bind each comparison to source commit, package fingerprint, model manifest,
  tokenizer, calibration, dataset/qrels identity, index options, and query
  shape. Record exact and approximate serving modes separately.
- Complete the dense baseline's PPLX revision, embedding SHA-256, and
  VectorChord build/index manifest. Preserve provenance for the 13 reused
  BEIR rows rather than presenting them as one fresh run.
- Produce a separately labeled current-P2.2 evaluation. Begin with bounded
  differential checks, then expand to the full matrices before making new
  full-surface quality claims. Preserve the P2.1 baseline unchanged.
- Report real pooled P50/P95/P99 alongside per-dataset values. Keep encoder,
  lookup, total query, cold-start, and warm-query timings separate; include
  the dense query encoder in any end-to-end speed comparison.
- Measure 1/4/8/16 concurrency where host capacity permits, with QPS, CPU,
  RSS/shared residency, disk/I/O, cache state, and tail latency. Include
  read-only and mixed-read/write runs with maintenance active.

Deliverable: an identity-bound baseline with explicit measurement coverage and
gaps, not an inferred SLO from historical single-worker timings.

## 2. Reduce High-DF Posting Cost Without Regressing Serving

High DF is a hypothesis to measure, not an explanation for every slow query.
Start with representative high-DF and ordinary queries on MS MARCO and
qualified product corpora. Isolate compiler, filtering, traversal, cache misses,
I/O, and background publication before changing an algorithm.

- Profile query-atom DF, posting/block touches, skip and upper-bound
  effectiveness, candidate counts, shard fanout where applicable, and cache
  behavior. Compare BM25-only and unified BM25-plus-semantic paths.
- Evaluate incremental improvements to existing compact posting layouts,
  block skipping/upper-bound pruning, locality, and artifact sharing or
  deduplication. Measure memory and disk as well as query latency.
- One candidate is a derived term-local exact-bound directory under the existing
  accelerator generation: merge signed bounds into global block order and
  intersect allowed blocks before opening posting payloads. Validate it against
  current packed-reference page reuse and forward-bound structures before
  adding a new representation. Canonical postings remain score authority and
  the existing exact path remains the fallback. This is a proposal, not shipped
  functionality.
- Treat impact quantization and semantic-support/budget changes as explicit
  quality/cost experiments. Compare with existing `f32`/`u8` and alpha modes;
  do not silently turn approximate profiles into generic defaults.
- Start locally on small indexes and increase scale only after behavior is
  understood. Record root, accelerator, and serving-baseline identities,
  publication intervals, bytes rewritten, and resource use under continuous
  writes. Reuse compatible serving artifacts while bounded background work
  converges; do not introduce a serving-baseline expiry or force foreground
  rebuilds because delta exists.
- Prefer changes that reuse current roots. Require evidence and a separate
  migration decision before any full rebuild or incompatible format change.

Deliverable: a narrow measured change with an explained mechanism and
before/after behavior, not a stack of threshold adjustments. Current
maintenance and accelerator designs remain authoritative; historical research
plans are not reopened automatically.

## 3. Improve Quality and Generalization

- Evaluate independent corpora and authorized real-query samples excluded
  from policy selection. Keep a held-out set separate from calibration and
  label any reused selection surface.
- Quantify the bundled NFCorpus vocabulary/calibration boundary before
  proposing broader calibration or a replacement checkpoint. Keep one global
  policy unless a separately reviewed product contract requires otherwise.
- Measure P2.2 full-text windows on long documents against the historical
  6,000-character preparation and 512-token P2.1 limits. Record chunk/window
  aggregation, input length, inference cost, and relevance separately.
- Target the remaining NDCG/MAP/MRR gap without hiding losses in Recall@100
  or CUB@1000. Report downstream reranker gains separately from single-index
  first-stage retrieval; do not add an unreported ANN or late-fusion route.

Deliverable: independent quality evidence tied to the exact model and input
policy, with any model change versioned and qualified separately.

## Acceptance and Stop Conditions

- Exact execution optimizations preserve ranked identities and scores within
  the declared numerical contract. Filtered queries must be compared against
  the complete filtered top-k reference, not just predicate membership.
- Approximate experiments declare their trade-off in advance. Track all five
  metrics and per-dataset changes; preserve Recall@100 within a predeclared
  statistical tolerance and the CUB@1000 advantage, or document any departure
  for explicit review. Do not trade away head ranking silently.
- Set workload-specific latency/resource limits before measurement. Require
  warm-query stability while maintenance converges, no major foreground
  blocking, and no unbounded rewrite, memory, or disk growth. Stop and retain
  evidence if quality, visibility, or latency regresses materially.
- Reproduce locked model/package artifacts from their manifests. Validate
  rebuilt indexes by logical identities, scores, options, and integrity;
  identical physical index bytes are not assumed across hosts or build orders.
- A new default, model contract, or physical format needs its own review and
  qualification. Passing a local microbenchmark does not close a full-matrix
  or deployment gate.

No implementation or new benchmark is recorded as completed by this document.
As work lands, link its evidence here and update the release reports only when
new measurements justify a new report edition.
