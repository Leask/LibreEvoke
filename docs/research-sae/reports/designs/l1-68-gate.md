# L1.68: train a document impact gate in the original token basis

If L1.67 passes both coverage checks, use the 768-dimensional input
of the frozen head at the origin token, RMS-normalized per token.
Predict one bounded scalar per token, tanh(h w). For a semantic
document posting multiply by 1 + .25 times (scalar minus the within-item
mean scalar). Weight this mean by original posting mass over mapped
slots. A missing token keeps its value. This preserves each document's
mass before FP16 and holds all IDs and the lexical and semantic query
fixed. Score L1.50's real lexical contribution for each training fold.
No teacher, additional postings, competitor query or second-stage ranking.

Primary: ordinary component-balanced logistic at the frozen training
RMS of each arm with trainable nuisance gain starting at one. Secondary: equal total mass
ordinary and dual single sides. Controls on ordinary: one frozen
within-document permutation of token identities before centering
(seed 16801); a frozen 48-dimensional orthogonal random subspace;
and a document prior using only the mean scalar without centering.
Also test full token (no centering). One shared linear head, zero
initialization, Adam for 64 full passes at .003, fixed .001 times
squared head norm. Optimize on continuous postings, report only
recomputed FP16 scores. Store the fitted coefficients for replay.
Use unmodified Q64 and D384 support. This is not a transformer fine-tune.

Check full historical FIT with block 1 before expansion, all old
baselines, directional net, ordinary and matched agreement. Require
higher component and pooled dual wins and net than L1.50 and frozen,
no linked decline, component and pooled retention on ordinary and
agreement versus L1.50. Demand improvement over within-document
shuffle on both pooled and component dual wins and net before
attributing a benefit to the contextual gate. No search over step
or evaluated arms. Do not unlock independent panels here.

Also replay L1.66's frequency-strength control (no neighbors), exactly
from its saved weights. The directional net check includes the component
and pooled statistics. Record component and linked deltas. Treat any
secondary-only improvement as a hypothesis, not a successful primary.
