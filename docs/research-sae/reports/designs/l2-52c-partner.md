# L2.52c: does a sibling view identify important competitors?

[Source](l2-52a-views.md) · [Scoring](l2-52b-anchor.md) · [Series](l2-series.md)

Before any fitting. Query variations need not mean the same thing
([Penha et al.](https://arxiv.org/abs/2111.13057)). Dynamic opponents
are motivated by [ADORE](https://arxiv.org/abs/2104.08051) and the
[FiQA experiment](../l2-46-refresh.zh.md). The following intervention
is our hypothesis. Shared evidence does **not** make two questions
paraphrases. Do not pull their encodings together, merge their labels,
or assume that a shared competitor is judged irrelevant.

For each TRAIN question, score the entire 233,009 documents with the current
model and its fixed fold lexical scale on every update. Use 16 highest
background documents, lower ID breaking ties. Remove its gold and the
other view's IDs for that same evidence text from competition in all arms.
Only the question's original IDs are positives. Train mean log-softmax
loss per known positive against this background (do not compete positives
with each other). Use the frozen per-row temperature from L2.52b. A donor
is the frozen Q64 hybrid query, not its label or the current learner.

* Independent: 16 units of uniform competition.
* Paired: score the same IDs with the other question of the pair. For
  score s_j use weight 1 + .5 sum_k sign(s_j - s_k) / 15 in the softmax
  denominator. The sum is 16; ties have equal weight. No donor gradient.
* Sham: permute those weights over the 16 competitors, independently for
  each row and epoch. This preserves the conditional severity distribution
  rather than changing the donor and letting all-zero matches erase the
  negative control. Different training paths may later choose different
  opponents. Compare the **procedures**, not matched final slates.

One trainable query head on frozen SlideOn per-key winning normalized
token state, original relative impact, rank, DF and whether active in
Q64. One 32-unit hidden layer with GELU, zero final projection. Multiply
native impacts by exp(log(2) tanh(output)). Keep strongest 64 from 128
(ties by ID); if their DF sum exceeds the original Q64, keep its original
support with learned weights. Normalize to the initial retained mass.
Forward uses this hard decision; backward uses the dense normalized
128-key surrogate. This biased straight-through derivative is not an
exact gradient of discrete key changes. No lexical change. Single query,
no donor, second search or dense index at inference. For training only
stage columns touched by training on GPU in FP16, calculate scores in
FP64, and replay final frozen predictions by sparse FP64 scoring on CPU.
Require independent full-score, top-set and selected-score agreement on
32 then 256 paired rows at initialization. Never use a held row as a donor
to update the model. Preflight can test scoring but not optimize.

Seed 25201, AdamW .003, weight decay .01, norm clip 1, batches of 32,
four passes. Same initial parameters, shuffle, batches and updates in all
arms within each fold. No early selection. Freeze the five folds of each
arm, then evaluate held pairs and the ordinary panel once. Report retention,
support turnover, DF-work mean/p95, contributions of each source and both
views' worse nDCG. Historical TRAIN only.

Primary nDCG@10 is the equal mean of FEVER and NQ pair averages. Resample
entire pairs within each source, 4096 replicates seed 25201. To replicate,
Paired must gain >= .002 vs both Independent and Sham and >= .005 vs
both Hybrid and Semantic, all four lower bounds positive. Require no
negative source point change vs Independent; require R@100 paired lower
>= -.002 vs frozen Hybrid and Semantic, and ordinary equal-domain nDCG@10
and recall lower >= -.002 vs Hybrid. Mean and p95 work must not increase
vs Hybrid. One seed cannot be promoted. If failed, no tuning the donor
weight, number of competitors, seed or sampling on this cohort. Distinguish
ineffective supervision from a student losing the original representation.
