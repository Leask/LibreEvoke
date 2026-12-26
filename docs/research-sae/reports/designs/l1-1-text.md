# L1.1: text before other modalities

This supersedes the multimodal probe in the [L1 design](l1-libre-01.zh.md).
Freeze before retrieval scoring. Treat [L1.0](../l1-0-frozen-retrieval.zh.md)
as an exposure audit, not a claim of generalization. Do not open the locked
test or change PostgreSQL. The target is the **overall** retrieval frontier:
nDCG@10 first, Recall@10 and @100 guardrails, posting work and storage.
No claim of text SOTA from a sampled or weakly labelled panel.

1. **A.** Freeze [WeMM](https://arxiv.org/abs/2612.15097) Omni 9B as the teacher;
   5B is the cost control. Pin all executable files and weights, require complete
   local BF16 loads, use the official default text processor, no added prompts,
   valid final embedding token and single/batch cosine > .998. Measure peak and
   wall time. Run one model at a time on Rio; never substitute media.
2. **B.** From the frozen NG85 inputs, sample per-domain 384 fit, 64 calibration
   and 128 previously exposed validation queries by hashed identity (FEVER, FiQA,
   HotpotQA, NQ). Include all positives and two hash-sampled background
   documents per query. Pre-score amendment: the initial build failed because
   validation lacks historical candidate arrays. Use the same sampling rule
   on every split. Share candidate background at evaluation; fit sees fit documents
   only. Normalize whitespace, cap all texts identically at 144 words / 900
   characters, merge exact normalized texts; no positives across splits.
   Compare full-vector cosine, legacy PPLX, BM25, SlideOn and SPARSEUP at
   Q64/D384. This smaller enriched pool is not comparable with L1.0 scores.
3. **C.** Add a separate source: [UK written answers](https://questions-statements-api.parliament.uk/index.html)
   tabled and answered 9-21 Dec 2026. Sample up to 512 official pairs from a
   bounded window, ungrouped substantive replies only, remove exact duplicates.
   Use paired retrieval in this corpus alone. These are weak associations, not
   exhaustive human relevance judgements or proof against all contamination.
   Freeze all choices using fit/calibration first. Transfer is read once for
   confirmation; later diagnostics must be marked exploratory.
4. **D.** Inspired by [PUMA](https://arxiv.org/abs/2608.25780), isolate loss of
   geometry: dense prefixes, random TopK and tied reconstruction SAE with
   annealed support. Keep full 9B embeddings offline, no teacher updates.
   Compare top-10 agreement and ranking, not reconstruction loss alone.
5. **E.** Keep candidates fixed within seed. Compare supervised only, old/new
   teacher listwise KL, and [OpenEmbed](https://arxiv.org/abs/2612.02432)-inspired
   positive mass vs normalized negative ordering. Include a strong frozen sparse
   student with a small impact-only update so failure from scratch does not
   rule out the teacher. Train three seeds. No validation-selected epoch.
6. **F.** Compare lexical rescue with no fusion and fixed fusion, and test
   query pruning using train-only document frequency. Before scoring, add
   a variance-per-work control: at 67% estimated work, compare ranking
   atoms by query impact times document RMS divided by DF, versus squared
   query impact times document variance divided by DF. Also halve QK and
   test max-normalized BM25 with lexical share .1 and .25. Preselect a single
   recipe per family by calibration mean nDCG@10 subject to <= .01 Recall@100
   loss vs the unmodified family, prefer lower work on ties. Freeze seeds
   and parameters; no per-domain weights. A quality promotion needs a paired
   95% interval above zero vs SlideOn with <= .01 Recall@100 loss on both
   checks. A cost candidate must save >= 25% mean DF work on both, lose at
   most .005 nDCG and .01 Recall@100, and not increase mean stored postings.
   Compare with the best dense control separately. Macro by domain, paired
   resampling within domain, fixed row-ID ties. Report training variance
   separately. Do not use an ensemble to hide extra inference cost.

Archive model inputs, logs and outputs outside Git. Only this experiment's
scripts, tests, design and report belong in Git. Log to ClearML offline when
the server cannot be reached. A successful pilot authorizes only a larger
independent test; text release requires full background and standard benchmarks.
