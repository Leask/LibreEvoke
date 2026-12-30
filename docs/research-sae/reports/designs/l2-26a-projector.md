# L2.26a: compile teacher margins into existing document postings

[Series](l2-series.md) · [L1.1](../l1-1-text.zh.md) · [M109](../m0100-m0199/sae-m109-diffsae-codex-route-analysis-report.md) · [M533/534](../m0500-m0599/ii42-m533-m534-tied-dense-product-distill-report.md) · [L2.15](../l2-15a-wins.zh.md) · [L2.23](../l2-23a-intent.zh.md)

Independent of L2.25. Before computing the new scores. L1.1 already tried a tied TopK autoencoder over WeMM with K annealing, then ranking; do not repeat it. [PUMA](https://arxiv.org/pdf/2608.25780) and [CSRv2](https://arxiv.org/pdf/2602.05735) motivate the distinction between reconstructing embeddings and training sparse similarity. Instead ask if the **existing** cheap sparse queries can address the teacher signal at all. [LoRANN §3](https://arxiv.org/pdf/2410.18926) fits inner products under a query distribution. [Anisotropic vector quantization §3](https://proceedings.mlr.press/v119/guo20h/guo20h.pdf) distinguishes score error from vector error. This test is neither a low-rank ANN index nor vector quantization. It is a per-document inverse problem with a different target, fixed sparse support, unchanged nonnegative posting format. Query code remains mSlideOn, no WeMM at query time and no dense database at retrieval.

## Locked inputs

Use only the JP A and B **historical TRAIN** cohorts defined before L2.15, 199 queries each. Both directions: freeze one side's 199 paired mSlideOn and WeMM queries as index-time probes. Fit intercepts only against that side's titles. Process each title of the other side independently, with its own cached w01 4096-d WeMM and b01 sparse vector. No target query, label, candidate list, or target-corpus statistic at encoding. Only after encoding evaluate against the other 199 queries. No tuning, no transductive updates. When roles reverse use the original sources, never the updated codes. Same b01 FIT lexical/semantic calibration. This is historical, not independent evidence. No tail, DEV, ES or seals.

Preflight clarification before solving: b01 is the model/calibration, w1501 zero is its **exact per-slate layout** for both probes and index, verified against vw1501. The b01 32-slate tensors differ at 11,156 query and 92,031 title entries (2,272,121 vs 2,272,126 document nonzeros). Both are FP16-representable. Do not mix layouts or select one by quality.

## One algebraic update

For source query i and title d define r(i,d) = WeMM cosine / w01 semantic scale minus frozen sparse dot / b01 semantic scale. Subtract each query's mean r over the **source** titles. This intercept is independent of d at retrieval, hence never stored. Keep the same b01 lexical offset in both channels; no pretending unjudged products are negatives. On each document's positive support J let X(i,j) = q(i,j) d(j) / b01 semantic scale. Solve

    a = argmin ||X a − r||² + λ ||a||²
      = Xᵀ (X Xᵀ + λI)⁻¹ r,    λ = ||X||²_F / number of nonzero columns.

This sets one common shrinkage scale per document, half response for an orthogonal column of average energy. If no column is observable, leave d unchanged. Solve all right-hand sides at once in double precision. Bound each fractional update to ±.5 after solving, not a claim of constrained optimality. Store original d(j) times (1 + bounded update), rounded to FP16, floor one positive FP16 subnormal; assert identical support and actual nonzero counts. Repeated single-document and batched outputs must agree after storage. Report solved error before/after storage on the probes and transfer to unseen queries separately.

- Aligned: r in the original order. Sole candidate.
- Prior: mean over source questions repeated for that document. Tests a query-independent correction.
- Shuffle: same residuals permuted by one cyclic derangement per source market fold (NumPy default_rng 22601 for A, 22602 for B). Mean and norm preserved.
- Interaction: subtract Prior from Aligned. Before clipping and rounding its update plus Prior must reconstruct Aligned.
- zero: unchanged. Also report pure teacher and teacher with the same b01 lexical offset, **references only**. Teacher target consistency is not a human win.

## Decision

Smoke first 32 titles of each side: finiteness, direct normal equations vs dual, independent single-title replay, support. No early selection by quality. Require at least 95% of titles with some observable atom. Only then finish all titles. Check zero against L2.15, including top-100 judged E coverage across the entire target pool, work, and document counts. Report per-list nDCG@10, strict comparisons and known E@100. Use paired query intervals, 4096 draws seed 22001; the two folds are not independent training seeds. Teacher residual MSE on target queries is computed over all target titles after per-row centering (no target-centering in the encoder).

Require Aligned to improve residual MSE on unseen questions vs zero, Prior and Shuffle in **both** directions; gain >= .001 pooled nDCG vs each of those three with lower bound >0 vs zero, both directions positive vs zero, pooled strict and known E changes >= −.002, identical work. No substitute candidate. If failed, inspect probe-vs-query transfer and the role of shared product bias. No regularization, clipping or anchor count sweep. Passing is a reason to replicate, not shipping: document-side WeMM encoding time and probe bank storage remain liabilities, and this experiment does not reduce sparse baseline posting work.
