# L2.68a: rank loss, not reconstruction, as a posting admission target

[Series](l2-series.md) · [Input lineage](../l2-64a-judgments.zh.md) · [Cost control](../l2-67-tile.zh.md)

## Why a different question

[L2.19](../l2-19a-allocate.zh.md) priced the length of a list.
[L2.39–40](../l2-40a-addition.zh.md) changed which keys were read.
[L2.49](../l2-49-feedback.zh.md) and [L2.50](../l2-50-frontgap.zh.md)
corrected weights **after** truncating the document support. The
[L2.64](../l2-64-prior.zh.md) document prior improved within-judgment
ordering at the expense of full retrieval. None is the same estimand as
selecting **which documents within each list to keep**, at exactly the
same work and with explicit supervision from competing ranks.
[Static pruning](https://arxiv.org/abs/2304.12702) and a recent
[cross-engine study](https://arxiv.org/html/2608.16309v1) motivate
including simple document and per-list thresholds. Those results on other
encoders do not establish retention or latency here.

## No changes of budget or online computation

Fix the pretrained D192 index, Q64 and all BM25 terms and weights.
Rank each document's semantic keys by decreasing impact then ascending
key. Let C_j be the number of times key j occurs in the ordinary top 96.
In *every* compressed variant protect each document's first 32 keys.
Each list j may fill exactly C_j minus its protected count, using its
remaining native postings only. No change to impacts, lexical side,
encoder or runtime. If k slots are available among n candidates, only
0 < k < n is an actual decision. No need to train on forced choices.
The top-96 index itself is feasible. For any future query q, semantic
visits are exactly sum(C_j for j in support(q)) for all compressed
arms. The storage condition includes keys, directory and both channels;
an implementation that retains a side table for query time fails.

## Evidence source, no evaluation

Only ANTIQUE j6401 retained human fit ratings (16,263 edges for 1,455
fit questions), j6402 Q64/D192 and j6403 lexical matrices with frozen
alpha. No readout or unused question scored, no new splits or model
selection. Full 403,666 answers. Float64 score accumulation. Assess
the observed graded nDCG@10 with gain grade minus one; missing judgments
have zero credit, never a claim of irrelevance. Order ties by expected
gain over all equal positive scores. Zero-score rows are absent.

For a judged answer d in q's top ten (including boundary ties), hold
all other scores **fixed**. Remove all contestable semantic hits of d,
leaving its protected and forced postings and lexical score. Assign

    A(q,d) = max(0, nDCG@10(full) - nDCG@10(intervention))
    credit(q,d,j) = A(q,d) * q_j d_j / sum(contestable hits q_i d_i).

Compute the remaining score directly from unaffected keys rather than
subtract nearly equal floating point values. Count negative and zero
differences separately. Include gains of *all* displaced judged items in
both rankings. For one falling document only the original top 11 and
all boundary ties are required: anyone beyond them has at least 10
unchanged predecessors. Cross-check all interventions on the first
32 questions with an independent full sort and tie handling.

The proportional allocation is a path hypothesis, not a Shapley value
or the sum of individual knockouts. Along the path adding all contestable
hits together, document score moves linearly. For a smooth utility of
that scalar score, integrating each feature derivative gives its share
times the endpoint difference by the chain rule, cf.
[Integrated Gradients](https://proceedings.mlr.press/v70/sundararajan17a.html).
Here we allocate the *positive part* of the measured step-function
endpoint difference in those shares. This preserves total positive
credit, not the order of discrete crossings. Simultaneous removal of
many documents is not additive. Only full-corpus retrieval can justify
the approximation.

Also prepare two training controls: Shuffle (permute retained grades
within each question with seed 26801 + ordinal before recomputing the
same intervention), and Grade (distribute each judged document's
grade-minus-one without considering rank, over the same hit set, even
outside top ten). Aggregate duplicate (document, key) credits by sum;
no training use of item IDs, author IDs or query text as features.

## Before fitting

Report question, answer, key and affected posting counts, fraction of
total credit retained by top 96, effective query count (squared sum
divided by sum of squared query credit) and actual directory costs.
Advance only if at least 384 distinct questions contribute positive A,
effective question count >=128, at least 512 different contestable keys
receive credit, at least 5% of positive credit falls outside top 96 and
all three arms have nonzero mass. No retuning thresholds. This checks
available training signal, **not** rank improvement. A failure closes
this particular label definition. If it passes, lock the learner and
full-corpus controls before training, with no outcome-dependent scaling.

This is CPU-only preparation. Keep private numeric targets beside an
exclusive, unique offline log on Rio. No raw text, label or ID export,
no GPU access or edit to the active queue.
