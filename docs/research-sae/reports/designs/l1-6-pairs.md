# L1.6: can we tell which close contests to reverse?

Lock before fitting or scoring. No change to encoders, candidates or serving.
The previous [transfer study](../l1-5-shift.zh.md) mostly learned restraint.
Distinguish a directional signal from better calibrated movement.

- Two aligned views of 4,096 ESCI FIT questions: supplied and retrieved.
  A query-view supplies pairs only if both documents are judged with distinct
  gains, the earlier starts in the top ten and initial gap is in [0,.5).
  Match keep and flip **within** query-view, gap [0,.1), [.1,.25), [.25,.5)
  and whether the second candidate is also in the first ten. Drop one-sided
  strata. Equal mass per surviving stratum and class, then per query-view.
  Never expose membership, a judgment mask or gain as input. No unknown
  negatives. Report exclusions, rank/gap mismatches and natural crossings.
- Reuse the L1.4 XA signals. A small shared network emits a scalar and
  two eight-dimensional vectors per document. Antisymmetrize the resulting
  low-rank comparison matrix. Project to a single transitive score using
  row means over valid documents (complete-graph least squares). Apply
  logistic loss to preference signs, not the original score plus residual.
  Full optimizer: AdamW .002, batch 128, six epochs, 41/43/47, no selection.
- P (primary): train through projection with matched labels. M: same
  matching but supervise edges directly. U: same projected architecture
  and query-views, balance keep vs flip across all close pairs per query
  instead of matching strata. D: additive-only matched model. B: matched
  position and initial score only. N: randomly reverse matched stratum
  labels per query-stratum once per seed. W: P with every fifth training
  example replaced by WANDS matched examples; diagnostic only. Never
  score W on WANDS. Same number of updates. Freeze all weights before
  testing. No hyperparameter search.
- Controls: initial order, L1.4 XA and L1.5 XA-P. Match FIT retrieved
  score-change RMS to XA-P separately by seed for all arms, no evaluation
  grades. Score every candidate in the list, including unjudged, at test.
  Report paired 4,000-query-bootstrap intervals, one mean across seeds
  after independent ranking. Direct edge sign and projected sign are
  diagnostics, not changes to the actual pair order. Count rescued and
  damaged known comparisons over the natural top-10-incident population.
- Exposed: retrieved ESCI test, WANDS. External L1 holdout: TREC DL
  passage 2019/20 human pools only, pooled query mean across both years.
  Keep grade 1 in linear nDCG@10; R@10 uses grade >=2. Use the full
  human-judged denominator, sparse top 100 then hybrid 20 per pool, BM25
  statistics over their union. Do not use RCP gains, external supervision
  or rerankers. Diagnostic pool study, not official TREC or proof of
  uncontaminated pretraining.
- Primary, no switching arms: on retrieved ESCI P must improve projected
  matched direction over RMS-matched XA by >=2 percentage points with
  positive paired lower bound and beat B, N and U. Require mean nDCG@10
  improvement >=.003 against the start, positive lower bound and all seeds
  positive, improvement over matched XA and R@10 loss <=.005. Also require
  nonnegative WANDS and external nDCG changes against the start and
  external projected direction above chance. Insufficient external support
  (<30 matched questions) is inconclusive, not a pass. Other contrasts
  are exploratory only. Stop and report on failure.
