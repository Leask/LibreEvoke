# L1.2: one fixed candidate list, three kinds of supervision

Frozen protocol, 2026-12-26 UTC. [Previous findings](../l1-1-text.zh.md).
No database, target benchmark test, production path, or online 9B calls.

1. Reuse the signed-off L1.1 panel (SHA-256 `1e6ce907845bd1285701bb2cc7667f63285333586d0aa28eb15bc3ba5fb818cf`)
   and fresh (`d85423d84f1b2cdf19d608bfa4d2b75122c0ec5b5bcae74d88b5188b6c57f699`). FIT only:
   1,536 questions against 5,962 FIT documents. Tune: 256 questions; DEV: 512;
   both score against all 8,983 documents. These, and fresh (512 UK pairs),
   were exposed in L1.1. Independent falsification: [WANDS](https://github.com/wayfair/WANDS/tree/3b74dcf4ba29ab8ff3e6a50b5b09fc627cb882b5/dataset),
   full product catalogue, name + category only, all queries with positive
   gain, Exact=3, Partial=1, else 0. No teacher required there. Never select
   with DEV, fresh, WANDS or the locked test.
2. Frozen SlideOn Q64/D384 inner product, stable top 100 with original row
   tie-break, no positive injection. Within-list baselines: unchanged, and
   z(sparse) + 0.20 z(BM25). Fix the stronger by tune macro nDCG@10.
   Report WeMM 9B within-list as a reference, NOT an upper bound. Include
   misses in full-corpus IDCG and recall. Macro average domains, not seeds
   as independent queries. On WANDS report nonzero and Exact recall separately.
3. Keep the first winning token ordinal for each retained atom before max
   pooling. Compare P (postings, lexical and list statistics), W (P plus
   witness grouping), M (P plus one cosine of mean projected token vectors),
   WM (both); same shapes with masked columns, no train-time-only input.
   M/WM are information controls, not eligible. No additional posting lists;
   W allows at most two bytes per retained document atom in a forward view.
4. Zero-initialized residual output bounded to +/-1.5 within-list standard
   deviations, width 48, 8 epochs, AdamW 0.002, batches of 32, same permutations
   for 41/43/47. Cross each view with (a) multi-positive CE; (b) score-only
   centered matching over all 100; (c) protected head: CE plus teacher margin
   matching focused on the union of both top tens, retaining a nonzero tail
   and excluding positive conflicts, plus a hinge against damaging previously
   correct positive margins. No injected labels for queries missing positives.
   No early selection, restarts for infrastructure errors only.
5. Lock exactly one P/W arm by mean three-seed tune macro nDCG@10 (tie:
   prefer P, then arm name), including if it loses. Fixed deployment proxy
   seed 41, report all seeds, no ensemble. Open other panels only after lock.
   Promotion to larger research only if mean fresh improvement >=0.003 over
   locked baseline, fresh paired 95% lower bound >0, all three fresh deltas
   positive, DEV and WANDS nDCG deltas >=-0.002, each panel mean recall@10
   loss <=0.005, identical recall@100 and within storage limit. Use 4,000
   domain-stratified paired query resamples of seed-mean deltas. Also show
   differences to raw sparse, wins, harms, headroom and feature/scoring
   cost separately. If no independent check or a failed gate, stop. No sweeps.
   This is a ranking gate, not an end-to-end speed or deployment claim.

Data correction before training or opening scores: the WANDS TSV has
233,448 rows but 231,873 unique query/product pairs. Collapse identical
annotations, leave conflicting pairs unjudged (no gain, no IDCG entry).
Keep their documents in the corpus. No change to selection or gates.
