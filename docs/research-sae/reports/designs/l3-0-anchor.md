# L3.0: can fine depth and a human coarse control share the same topics?

Pre-score lock, 2026-12-29 UTC. [Supply](../l3-0-contexts.zh.md) ·
[Student input](../l3-0-census.zh.md) · [Graded loss](../l3-0-order-signal.zh.md)

The previous TRAIN census found 5,171 singleton query groups with at
least three distinct grade-3 and three distinct grade-2 passage families.
Its 2,747 worst-case floor cannot identify which are usable. Requiring
three separate grade-0 opponents answers a different question (916
before the token bound). Do not repeat the depth grid or compare
differently selected populations as if they were treatment arms.
[L1.21](../l1-21-depth.zh.md) warns against confounding pool composition
and depth. [L1.32](../l1-32-anchor.zh.md) held the high end fixed:
here a common 0 is only for coarse protection, never a fine endpoint.

## Locked intersection, not a selection

Use every one of the 5,171 TRAIN groups, in original order. Rebuild
their eligibility from the three i3002 passage edge lists and f3001
roots over **all** queries and documents. First count by the previous
document-only partition. Then add equality of actual student input
(role and special markers, at most 509 content tokens; the raw student
view, not the extra 768-character control). Compare exact token bytes
for every document in these outer groups including unjudged bridges,
not just the six highest-grade items. These roots already include both
token views; every such link must stay inside one root. A group with
one query is not one passage family. Do not union through the query.
Replay transitive family membership with both token and passage links.
Tokenizing only these complete groups is sufficient because f3001
already put both ends of every token match in the same outer root.

In each view, exclude entire within-query mixed-grade families including
conflicts with grade 1. Never transfer grades. Require three distinct
families each at 3 and 2, plus at least one distinct 0 family. Equivalently
there must be seven different families, with only one shared coarse
opponent. Report also the no-zero and fine-ineligible counts, families
at 0 (0, 1, 2, 3+), actual input repeats and bridges. A tempting shortcut
is to condition the third pair on its labels and then include these two
items in a coarse loss: this leaks. If trained later, exclude their
entire document families from all training, negatives, teacher scoring
for training, scale estimates and mining. Reconstruct the rest of the
frame before such an experiment. Keep these documents in the full
retrieval corpus for evaluation. This does not establish split integrity
outside the measured relation or avoid all label-based sampling bias.

At least 512 usable singleton groups after both steps supports only
designing the matched TRAIN pilot. Below that, do not use the 1-vs-2
coarse-protected contrast; no replacements, no imputed negatives.
No question subset export, sampling, assignment to roles or folds,
scoring, training, reading of reserved data, or model selection. This
does not change the L2.88 or L3.0 order or the independent criteria.

## Checks

Synthetic failure cases first. Preflight original 32, 256 and 4,096
eligible roots in order as part of one full pass. Independently check
the role counts with pure grade sets and capacity with distinct endpoints.
Check that merging never increases any pure count and no outer group
is split. Check every corpus ID, source/order hash, parent receipt,
package and tokenizer, and read back the aggregate receipt. Compare
component membership by a second graph walk. Reject any mismatch.
Fixed limits: offline Rio, one idle CPU at nice 15 under supply.lock,
no GPU, 16 GiB available RAM and disk at entry, 6 GiB peak RSS, 480
CPU and 660 wall seconds, at most 150,000 passages tokenized. Guard
the live encoder and waiter; stop on drift. Private temporary files
only under the Rio L3 scratch area, no per-row files. No rerunning
a successful study to tune eligibility.
