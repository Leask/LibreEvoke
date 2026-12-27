# L1.15: can an atom exchange travel, and when should we abstain?

Fixed before selecting any actions. Parent: 4930e9d8,
[L1.14](../l1-14-share.zh.md). No CAL, HOLD, ESCI test or WANDS.
Keep SlideOn Q64/D384 support, BM25 coefficient and final FP16 weights.
No reranker or production change.

## Two different meanings of doing nothing

1. Primary: frozen query q. Move actual query mass from j to i, no
   sign model or trained budget. Step = 25% of the smaller weight,
   capped at the receiver's next exponent boundary and rounded down
to the common initial FP16 grid. Preserve total weight exactly.
2. Diagnostic: solve the L1.13 broad teacher on A only, retain its signs
   and total absolute relative correction, allocate by original strength
   under the L1.14 cap. This is the anchor, NOT the frozen query. Transfer
   at most 0.125 from the donor's relative correction magnitude to the
   recipient (cap 0.25, both signs nonzero). Preserve signs or reach
   zero; conserve the budget before FP16. Compare both to anchor and
   to frozen. This policy requires A labels and is not a serving model.

One directed exchange per query at most. For each recipient, consider
the four closest same-source and four closest other-source donors by
absolute log strength ratio within a factor of two. Fix random tie
priority before outcomes. Evaluate actual rounded changes, not a gradient.
For a document pair, the score gap changes by the sum of two changed
weights times their respective posting differences. Count strict wins.

## Isolation and abstention

Assign whole proxy families independently to four buckets for seeds
11500..11503. Hold out each unordered pair of buckets as B. Score a
reversal only in the fold of its two buckets (for one bucket, also hold
out its cyclic successor). Thus all 14,987 FIT reversals count exactly
once per repetition, including no supervision, no action, and same-family
cases. A may use any strict comparison whose two families are outside B.
One decision for the entire query per fold, without examining B's
competitors, labels or scores. This tests new products for known queries,
not new-query generalization. Save and seal actions before scoring B.

Maximize rescues minus damage on A, break ties by less damage then fixed
priority. One winner, nested gates; do not search for a runner-up.
- Forced: take the winner even on ties or losses, when A and moves exist.
- Positive: require strictly positive net.
- Clean: additionally require zero damage.
- Backed (primary): additionally require two rescued comparisons
  with four distinct proxy families. One repeated product is not two
  independent witnesses. Without A or a legal move use the anchor.
- Matched null: permute atom responses within source on A, keep the
  original gap and step, redo the complete selection and gates, apply
  the resulting actual exchange on B. Also compare a random legal
  exchange with exactly the real backed gate's activation pattern.
  This is a negative control, not a permutation p-value.

## Decision

Both sides of a reversal must win strictly. Report gains minus damage
over all rows; abstentions stay in denominators. Average repeats within
the original component, then components equally. Use L1.11 paired 4,000
component resamples, repetition and shared-supervision sensitivity, and
also report uniform reversal weights. Compare nested policies at matched
rows, including events that change only one side.

Only proceed to query-only distillation if direct backed beats frozen,
the matched null and the matched-action control with positive lower
95% endpoints, improves by at least 0.25 percentage points over frozen,
has positive net on at least 3 of 4 assignments and no pooled regression.
The diagnostic branch cannot rescue a failure. If blocked, diagnose
headroom, conditional harm, support and reproducibility, not a new head
or tuned threshold. A later student must hold out query components too.
