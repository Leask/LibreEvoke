# L1.17: direction, activation and dose

Frozen before B evaluation. Parent [L1.16](../l1-16-joint.zh.md)
3eef0f40. Same ESCI FIT, original 511 components, strict dual wins
on 14,987 reversals. Known queries only. No CAL, HOLD, test, WANDS,
new posting IDs, production model change or runtime reranker.

## One direction and three amounts

Eight family assignments (11700..11707), eight buckets. B owns
each unordered pair of buckets once (28 folds); same-bucket
reversals use the cyclic next bucket as the second. Shuffle the other
six buckets deterministically and give two each to A1, A2 and T.
Use only strict comparisons internal to each pool. Check disjoint
families. Never optimize or train against B. Every reversal counts,
including no action. Seal all A/T decisions before scoring B.

A1 chooses one signed transfer maximizing L1.16 linear utility
(normalized differences on reachable comparisons times legal
capacity). Round its legal peak DOWN to a power of two so both full
and half are representable and amounts repeat across queries.
Require both steps to be on the common FP16 grid. Do not flip the
direction or change endpoints on A2. Use zero if no direction or no
A2 comparisons. Compare A1 full even without A2, full and half on
the eligible set, an A2 strict net-win rule (ties prefer less harm,
then smaller step), and learned utility at zero, half, full.

## What is learned

Use T's strict single-side net changes per query per action divided
by its comparison count. Fit two ridge regressions jointly on the
same features, no intercept penalty, slope penalty equal to 0.10
times sample count after training-only standardization. Choose the
largest predicted utility including zero; tie toward smaller step.
Exclude the entire linked query cluster for every prediction using
five fixed cross-fit blocks. The direction and test-query features
use only A1 and A2. T provides targets for OTHER clusters only.
Exclude unavailable T from fitting, not from evaluation. Also train
without A2 features on the same rows, and with shuffled T labels
within each training block. Report coverage, number of nonzero
targets, actual activation, damage and recovery. No tuning.

## Falsification

Compute exact expected strict dual success under uniform permutation
of a query's chosen step, not independent draws for the two sides.
Group eligible query-folds by full amount and number of B appearances
(IDs only, after decisions). Thus total spend, histogram and evaluated
exposure match exactly; no-op and singleton strata remain. Separate:

- Whether: compare full on learned support against full on permuted
  support (same amount and exposure). Also evaluate all active at half.
- How much: permute only half/full within the exact learned support.
- Direction: reverse the original sign at the same chosen step.
- Negative-control diagnostic: on rejected eligible proposals only,
  compare opposite half with forward half and no move.

Main contrast is learned policy vs its full step permutation including
zeros. Advance only if gain vs frozen is at least 0.25 percentage
points, paired lower endpoints vs frozen, full, half, matched joint
permutation, A1-only learner and shuffled targets are positive, pooled
net beats frozen and matched permutation, and at least six assignments
beat matched permutation. Require separate positive paired lower bounds
and positive pooled sign vs respective placebos to claim activation
or dose discrimination. Average per original component across repeats,
4,000 paired bootstraps, linked and largest-cluster exclusion checks.
No significance claim across multiple comparisons. A positive teacher
test would still require disjoint new queries and full retrieval.

Preflight amendment before any B scoring: one linked group contains
1,638 of 2,164 queries. In the first fold the largest cross-fit block
would train on only 24 nonzero net-change targets. Repeat all three
regressions with original query components as the exclusion unit.
This is a sensitivity check, not a competing primary: it changes
both sample size and product sharing. Never substitute it for the
strict learner. No B labels enter either fit.
