# L3.0f: census of directly indistinguishable TRAIN preferences

[Input contract](l3-0-visibility.md) · [Pilot](../l3-0-pilot.zh.md) ·
[Graph](../l3-0-isolation.zh.md) · [Bounds](../l3-0-concentration.zh.md)

Hypothesis: truncating a raw student sequence to 509 content tokens
identifies different inputs often enough to erase strict human contrasts.
Test on **all** 258,042 TRAIN queries, 1,613,421 judgments and 2,303,643
shared documents. A single new cross-group tie rejects the prior grouping
as sufficient. Do not use a draw of model scores, folds, DEV, TEST,
embeddings, teacher calls or any human grades outside TRAIN.

Freeze i3002 and h3001, including all hashed sources, package pins, model
protocol and private grouping and query forest. Check the previously
verified 2,561,685 assignments via the same roots digest and source order.
Unmodified query order and collection order, no dropping empty content.
Run both roles separately, compare directly to batched tokenizer calls on
each raw stripped string and the 768-character control at the same limit.
Keep byte-identical, unpadded, role-marked sequences with and without
the token limit as four *distinct* equivalence relations. Unbounded is a
counterfactual input, not a claim of model support or retrieval quality.
Verify each digest match with a second pass over the original source,
including full unbounded matches. No shared text, tokens, IDs, row results
or new private files except the readback-verified conservative roots table.

For each view report number of duplicates beyond the first, rows, lost
tokens, empty and truncated rows, different visible sequences and direct
strict comparisons on the same query (all unequal grades, 0 vs 2/3, 2 vs 3).
Separate prior equalities from *new* ones. Require raw-equal to imply
limited-equal within a view. Count overlap and both differences across
the limited views, not just net change. Report affected queries and
groups under the same final conservative partition; these counts need
not add across categories. Cross-check pair totals with a separate
count based on class membership. Keep every previous tie, separately
measure native-only, control-only and union changes on copies, and
require both union orders to produce the same minimum-ordinal roots.

**Decision before observing counts.** If window-induced equalities
affect less than 0.5% of all queries eligible for each contrast (coarse
and fine separately), they cannot by themselves explain a 0.005 average
gain among those questions even at one full normalized point each. This
bound concerns only affected questions, not other possible effects of
adding context. Do not prioritize a window extension on that mechanism.
Above the cutoff require evidence from actual errors and a competitive
lexical margin before a length ablation. In either case this is not an
estimate on a different ranking benchmark or an identification of label
noise; no ranking or labels change. No blanket permission to use these
groups as validation, training negatives or proof against contamination.

Single pinned CPU 15 on Rio, nice 12, no CUDA, local models offline,
exclusive L3 supply lock. Free disk and available memory >=16 GiB at
start. The 8,493 CPU-second conservative pilot projection plus roughly
1,100 seconds for identity, readback, labels and proof fits a 9,600 CPU
second limit. Stop at that limit, 10,800 wall seconds, 6 GiB RSS, stop
file or failed invariant. Keep partial output unconsumed. Log progress in
blocks of 100,000, no per-item examples. No new recurring job or restart.
