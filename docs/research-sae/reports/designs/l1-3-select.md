# L1.3: when should we leave an ordering alone?

Frozen before model training or validation scoring, 2026-12-26 UTC.
[Motivation](../l1-2-rank.zh.md): W-center did not reliably beat a cheap blend.
This is a reranking experiment, not full retrieval, a package or a deployment.

- [ESCI Task 1](https://github.com/amazon-science/esci-data), all 419,653
  unique pairs in the US small training partition, 20,888 queries. Official
  test is excluded. Product title only (first 500 characters), stable product
  ID ties. Group queries by sorted case-folded alphanumeric tokens after
  NFKC; SHA-256 modulo 10: 0-6 FIT, 7 calibration, 8-9 final. Products can
  recur but there are no learned IDs or product labels as features. Use the
  fixed catalog for document frequencies. Gains E=1, S=.1, C=.01, I=0.
  IDCG@10 uses every judged candidate. Omit only zero-ideal queries from
  scoring; publish counts. This internal split is not an official test score.
- Fixed SlideOn Q64/D384 and BM25; use only two scalar scores per document
  plus transformations of their list. No online teacher, witness, new
  posting or forward vector. The starting list is z(sparse)+.2 z(BM25).
  Only the first 20 positions can be rearranged, no new candidates. Compare
  unchanged, always reordering the first 20 by one fixed mix (lexical share
  0, 1/6, 1/3, 1/2, 2/3, 1), always applying the learned scorer, and random
  routing independent of labels at the same marginal usage as selective.
- Fit a shared residual scoring head with logistic pair preference weighted
  by the absolute nDCG@10 change of exchanging the two initial positions.
  Bound residuals to 1.5 standard score units. Separately fit a query gate
  on **out-of-fold** signed gains from that exact procedure (4 FIT folds,
  disjoint query groups). Estimate positive and negative parts separately;
  switch only for predicted upside greater than 1x or 2x predicted harm.
  Use observed score shapes, not any labels, at decision time. The gate
  runs after producing the proposal; no claim of saving scorer compute.
- Seeds 41/43/47, no ensemble. AdamW .002, batch 128, width 32, 6 epochs
  scorer, 10 gate. Select one fixed mix and one gate by mean calibration
  nDCG@10 across seeds (ties: prefer less lexical, more conservative).
  Record the stronger static alternative between that fixed mix and
  always using the scorer. Freeze selection before opening final scores.
- Promotion to a second non-product study requires >=.002 absolute mean
  nDCG@10 over the locked stronger static alternative on ESCI, 95% lower
  bound above zero (4,000 paired query-group resamples), improvement in
  each seed, positive mean gain versus matched random routing, no more
  than .005 mean recall@10 loss against the static comparator, invariant
  candidate membership, and no greater than .002 mean nDCG@10 loss across
  the three L1.2 regression panels relative to the original .2 blend.
  Report the always-on and gate effects separately. No additional sweep.
  L1.2 panels are exposed controls, not another independent test.
