# L2.64c–d: learn a document prior from explicit within-question comparisons

[Input lock](l2-64a-judgments.md) · [Encoding lock](l2-64b-pass.md) · [Series](l2-series.md)

**Claim to falsify.** Judged comparisons within one thread contain a
reusable answer-quality signal over and above semantic similarity and
verbosity. A query-independent weight may matter even when a new query
adapter cannot generalize. Unlike [L2.9a](../l2-9a-prior.zh.md) we do not
subtract average affinity to unrelated queries. Like
[DeepCT](https://arxiv.org/abs/1910.10687) we want context in the inverted
index, but learn a shared scalar for every posting of a document rather than
predicting individual term frequencies. Use a
[RankNet-style pairwise loss](https://www.microsoft.com/en-us/research/publication/learning-to-rank-using-gradient-descent/).
This is a low-capacity test of the hypothesis, not a product claim.

## c. Train and freeze

Use only fit judgments retained in j6401. Use all 403,666 documents for
index statistics. Same lexical procedure as L2.54; weight alpha = 0.1 times
ratio of semantic to lexical RMS of their top ten on the 1,455 fit questions.
Freeze this value for every run including the compression control. No
selection on readout. No user/provenance features. No qrels outside the fit
role in the training calculation. Ties, other threads and unjudged passages
are not negative training examples. Use all origins; report their counts.

Hybrid H = Q64 dot D192 plus alpha times BM25. For a strict graded pair
a above b in query q, both with positive H, fit

    z(d) = log H(q,d) / 0.10 + w dot x(d)
    loss = sum weight(q,a,b) softplus(z(b) - z(a)) + 0.001 ||w||² / 2

Weight by grade difference, normalize within question, then equal
informative-question weights. Use all such pairs; report exclusions.
L-BFGS, zero start, float64, max 128 steps, infinity-norm gradient
<= 1e-5. No hyperparameter sweep. Use the mean token state and log1p
token length (untruncated). Standardize length on the uniquely retained
fit documents and add positive hinge bases at fit quartiles. Center
the length basis and pooled embedding separately and divide each block
by its RMS Euclidean norm on those fit documents. No other state.

Deploy in this **offline index experiment** by multiplying every lexical
and semantic impact of a document by exp(0.10 clip(w dot x, -1, 1)).
Round each resulting impact to FP16, saturating underflow to the least
positive FP16 on previously active keys. This preserves posting IDs, never
adds a posting, and does not require a new per-document field. Before the
clamp and rounding, ranking exactly matches z on positive scores; zero
scores remain zero. No query-time document feature, dense lookup or
reranking. Measure clipping and underflow. Freezing weights includes
writing all learned heads and per-document factors before any readout.

- **Relative**, the sole candidate: both blocks and the frozen log H offset.
- **Length**: length block only, same offset.
- **Blind**: both blocks, zero offset during fit only. It tests whether
  conditioning on existing margins contributes beyond a standalone prior.
- **Shuffle**: like Relative, permute grades within each question independently
  (NumPy default_rng seeded with 26401 and fit ordinal), then build pairs.
- Frozen Hybrid, Semantic (no words), Lexical (no semantic keys).
- Secondary cost stress: D96 by highest native D192 impacts then key ID,
  with Hybrid and with Relative (same head and multiplier). No retraining
  or reselecting. This is not eligible to substitute for the primary arm.

## d. One readout after all model files exist

Score all 485 readout queries over the full collection. Aggregate equally
over questions, with zero credit for missing answers. Report graded nDCG@10,
binary R@100 (grade >=3; zero if no positives), judged coverage@10, and
a diagnostic strict pair accuracy (tie half, question mean among those
with strict preferences, no zero-score exclusions here). Tie expectation
on positive scores at each cutoff; unreturned zero scores earn no
retrieval credit. For insight report graded nDCG@10 on known answers alone
and on the full collection excluding U0 from gain and ideal, retaining
all documents. Report how much gain the top ten lose to unjudged competition.
Report work (semantic + lexical DF sums per question, actual nonzeros,
mean/p95, 4-byte IDs and offsets, 2-byte impacts, not service bytes).
Validate against a second full-sort implementation on the first 32
questions. Paired, query bootstrap, 4,096 draws with seed 26401, 95% intervals.
Describe, do not retune, behavior on exactly this set.

A **mechanism pass** requires Relative nDCG@10 improvement >=.005
and lower bound >0 vs both Hybrid and Semantic; >=.002 and lower
bound >0 vs Length and Shuffle; recall lower bound >=−.002 vs both
frozen semantic systems. Require identical posting support and no higher
work vs Hybrid. Report against Blind separately: only attribute an advantage
to the offset if Relative also beats Blind by >=.002 with positive lower
bound. In all cases no generalization, speed, or strong dense victory
claim. Failure closes this exact candidate. A useful diagnostic would be
to distinguish learning the within-thread preference but failing full
retrieval from failing both. No label-based tuning, official test, unused
questions, or product changes.
