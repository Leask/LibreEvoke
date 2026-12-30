# L2.84: can fixed-budget mining reach the actual competition?

[Context](../l2-83-frontier.zh.md) · [Direction controls](../l2-82b-ray.zh.md)

Use exposed Bengali TRAIN FIT only. No new fitting, teacher scores,
validation, other-language materials or Hindi intervention. Source
feasibility, not a new ranking test. This study isolates sampling.
[ANCE](https://arxiv.org/abs/2007.00808) motivates retrieving training
opponents from a corpus, not treating all retrieved documents as known
negatives. [SPLADE-v3](https://arxiv.org/pdf/2403.06789) §2.1 mixes
near and farther opponents and distinguishes in-domain from transfer
gains. The following 16 + 16 rule is our hypothesis, not theirs.

## Selection, without fitted predictions

Reuse the five a7401 splits. Build a list only when a query belongs to
a training side, four lists per query per arm. Exclude that query's
judgments. Use existing TRAIN split metadata and a blind passage-key
exclusion for non-fit TRAIN edges (never grades or retrieval outcomes).
Exclude page, normalized title and normalized body aliases as in L2.66
and all aliases of a fold's held judgments. No exposure of any held
query through the same normalized question. The original training
bank lists are the actual a7401 arrays; verify disjointness too.
Re-use D192 and frozen Q64, full score including the original FP32
lexical coefficient. Break ties by original ascending passage ordinal.

- Bank: same historical 32.
- Head: highest 32 admissible positive-scoring unjudged documents.
- Band: highest 16 admissible plus 16 others closest to global rank
  100 in the unfiltered frozen list, lower ordinal rank first on ties.
  No new query features, extra student passes or online candidate lists.

Fingerprint each complete arm before looking at the fit-side ray changes.
No re-mining, scale changes or selecting by teacher grades. Report
unique passages and potential extra encodes after original cache reuse.
A query's out-of-fold predictions are used only to assess coverage;
they cannot enter list selection or become supervision.

## A different quantity than L2.83

For each binary positive rank slot use its exact expected discounted
gain and top-100 credit, divided by the original ideal and positive
count. Retain slots whose credit changes. Count only unjudged opponents
whose relative order moves in the corresponding direction; a tie has
expected precedence (j+1)/(p+1) against zero-based positive number j
in a block of p tied positives. Weight each such document by the
aligned change in its probability of beating that slot, normalized
over all aligned unjudged opponents for that slot. Multiply by absolute
slot credit change. Slots with no such opponent carry no discoverable
weight; report excluded mass too. This is exposure to useful *events*,
not causal attribution or a teacher quality score. Disclose an
eligibility ceiling allowing every safe candidate, even beyond 32.
Also report the share outside the original bank, without the filters.

Assess both Forward vs Token and Forward vs Reverse from L2.82b.
Average the four possible training sides within each topic, then
divide total covered event mass by total discoverable mass. Bootstrap
243 connected groups, 4,096 draws, seed 28201. Keep zero-event topics;
report intervals only on nonempty draws, disclose empty counts and
do not infer a recall guarantee from a small denominator. Confirm all
four endpoint hashes and the 32/256/full control checks. Test ties,
unscored positives, alias filtering, budget, and Shapley-independent
slot sums against exhaustive sorted retrieval on synthetic cases.

Head is the primary arm. Require full support and at least 50% of all
discoverable top-ten weight on both contrasts, at least 25 percentage
points above Bank with positive paired lower bounds. If this fails,
audit the exclusion ceiling and event ranks before expanding teachers.
If Head passes, choose Band instead ONLY if it also passes both gates,
loses at most five percentage points of top-ten coverage vs Head in
each comparison and gains at least ten points of top-100 coverage vs
Head in both. No recall test if there is no discoverable mass; default
to Head in that case. A pass authorizes only the chosen list for an
offline, frozen-teacher pilot. Keep the same 32-item loss, human anchors,
wrong teacher, posting supports and source-only evaluation. Never use
this as proof of improved nDCG, recall, transfer, or actual serving cost.
