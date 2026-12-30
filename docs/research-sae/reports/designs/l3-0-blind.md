# L3.0: remove administrative side channels before direction controls

2026-12-29 UTC, locked before opening any input for this audit.
[Anchor design](l3-0-anchor.md) · [Direction loss](../l3-0-anchor.zh.md)
· [TRAIN source](l3-0-t2.md) · [Root census](../l3-0-census.zh.md)

## Question

An unordered pair is not blind if the first document is consistently
better. A shared order convention can reveal both directions from one
even if either position wins half the time. Test this **before** treating
one vs two human comparisons as a difference in available supervision.
Do not recompute eligibility, fit a predictor, use content features,
select a panel, assign train/test roles, or open a model, evaluation
split or seal. No real training or retrieval before the reference review.

## Fixed measurement

Use only the pinned T²Ranking TRAIN query and graded judgment files
and common collection in their original order. Check f3001 roots,
query and document order, corpus digest, complete ID coverage, every
judged association and grade totals. Preserve source order *within*
each question even when records are interleaved. IDs must be unique
decimal numbers in the corpus (reject numeric aliases). Do not use
content, guess shuffled order, sort by a label or report IDs.

- Primary: all 71,781 questions with a 3 vs 2 comparison, 432,425
  distinct ordered high/low ID choices. Descriptive coarse control:
  all 140,058 questions with a 2/3 vs 0 comparison, 1,606,580 choices.
  These are **raw ID** comparisons, neither family-clean nor the selected
  3,297. Do not transfer the observed rates to a future sample.
- Fixed metadata rules: earlier record within the question, smaller
  numeric passage ID, earlier location in the common collection.
  For each, report the fraction the higher grade comes first, uniform
  over pairs within a query then uniform over queries. Do not flip any
  rule after inspection. Report if corpus order is strictly numeric.
- For queries with two or more IDs on each side, also report the same
  marginal and the chance of predicting the second order by repeating
  the first on two uniformly drawn **endpoint-disjoint** comparisons.
  Average within question first. If a single fixed metadata ordering is
  encoded by the input positions, these quantify potential shortcuts.
  No causal claim about behavior of the encoder.
- Show sensitivity to excluding the largest contributing f3001
  component (by question count, tie by lowest root; no root exported).
  No confidence or independence claim. Treat deviations of >= 0.02
  from half as a practical warning, not a significance threshold.
  Regardless of measurement, prohibit IDs, original positions, seeds,
  unused signs, grades or sorted provenance in the learner interface.

For the H by L matrix of +/-1 outcomes S, the signed product numerator
over ordered disjoint pairs equals

    (sum S)^2 - sum(row sums squared) - sum(column sums squared) + H*L.

Divide by H*(H-1)*L*(L-1), then add one and halve for agreement.
Check by direct enumeration on all small synthetic permutations and on
the first 32, 256 and 4,096 eligible questions, with no subset selection
by outcome. Report exactly which denominators qualify.

## Separation

Fix two unordered pairs and their presentation once before any update.
Use independent fair left/right permutations, not one shared coin per
topic or a label-ordered seed handed to the learner. Never give the
diagnostic pair or aliases to training. For a fixed presentation, flipping
any hidden direction must leave the entire learner request, all returned
loss fields and gradients invariant. A full sign tensor passed into
controls followed by choosing just the blind scalar is not this contract.
A model may still infer relative relevance from content. This is distinct
from leaking labels through metadata.

## Limits

Synthetic and brute-force checks first. Rio L3, existing verified f3001
package and L1 virtual environment, supply.lock, one idle core, nice 15,
CUDA hidden. Require 16 GiB available RAM and storage, peak RSS < 5 GiB,
150 CPU seconds and 210 wall seconds, existing capture and waiter stable.
Check input/parent pins before use and on completion. A unique audit
directory, aggregate-only receipts and source hashes; preserve failures.
No GPU, model calls, reruns to tune a criterion or changes to parent runs.
