# L3.0s: is there enough independent human opposition to train?

Pre-registered **input** audit, not model selection or a validation run.
[Source inventory](../l3-0-inputs.json) · [Series gates](l2-series.md) ·
[Previous rule](l2-65a-article.md) · [Failure mode](../l2-76-transfer.zh.md)

Use only the eight pre-listed public MIRACL Thai and Telugu TRAIN / shared
corpus objects. The [judgment card](https://huggingface.co/datasets/miracl/miracl)
documents native-speaker negatives; [article IDs](https://huggingface.co/datasets/miracl/miracl-corpus)
are scoped to their language. The cards list Apache 2.0. Keep inputs private;
this is not authorization to redistribute Wikipedia. This is one domain, not
two replications. No official held splits, no old readouts or reserved sets,
no model scores. All new data are development-only, even the unused portion.
Teacher exposure is unknown. Do not admit to training until exposure,
tokenization and cross-source overlap are reviewed and L2.88 is read out.

## Frozen comparisons

1. Require exact published counts, Git blob / LFS lengths and identities, unique
   IDs across both shards and complete judgment references. Failure is not a
   negative experiment. No fallback to a different version. No unjudged negative.
2. Reproduce L2.65/L2.66 within each language: NFKC, casefold, collapse
   whitespace; rank distinct queries by SHA256 of 26501/ plus that string;
   floor cutpoints at 60% and 80%. Purge fit edges sharing page, nonempty
   normalized title or body with any labeled document of either other part.
   Compare raw, old purge and strict purge on exactly this split, not as
   alternative ways of qualifying. Never remove a document from search.
3. Primary stricter purge: join judged documents transitively across both
   languages by the preceding identities (namespace page IDs only), equal
   normalized teacher input after stripping title + newline + body and
   clipping to 768 characters, or normalized body character 5-gram set
   Jaccard >= 0.90. Link queries separately by normalized identity and
   the same Jaccard rule. Remove fit queries connected to a non-fit query
   and fit edges connected to a non-fit judgment. Drop both sides of
   label conflicts within a document component for a normalized fit query.
   Retain readout judgments intact. Short strings use exact matching.
   Report counts of conflicts, overlaps and removals. Similarity of
   translations or paraphrases and overlap through unlabeled background
   are NOT ruled out by this check.
4. Report number of distinct dual-grade fit topics, topics with a negative
   outside all their retained positive pages, all strict pairs and cross-page
   pairs, plus distinct questions with a negative outside the ORIGINAL positive
   pages. Also count connected components of questions through query and
   judged-document links, using all labels vs positives only, for the dual-
   grade fit subset and the entire readout separately. Report largest share
   and inverse concentration (N squared / sum of squared component sizes).
   This sensitivity is not a confidence interval or an independent sample size.
   Do not remove shared negative hubs or switch to positives-only inference.
5. Apply the old minimums to strict purge only: no missing judgments,
   >=512 distinct dual-label questions, >=384 distinct outside questions,
   >=320 distinct readout queries. Also require the original-page count
   >=384. Eligibility only for *training supply*, in fixed order Thai then
   Telugu; failure means seek other sources, not a resplit. Do not treat a
   concentrated readout as independent evidence; before any new score
   readout, require a separate power / precision design using intact groups.
   No pooling to clear a threshold. If both pass, Thai first; Telugu is
   a replication candidate for a mechanism, not an independent domain.

One CPU core, no GPU or pre-existing model data, one exclusive source writer
and immutable receipts, local inputs on Rio only. Verify the locked program,
inventory and test pin before download. Stop on identity conflict, arithmetic
or isolation failure. No classifier or teacher, score-based filtering,
cross-domain evaluation or payload publication in this step.

Before acquisition: the mixed-grade check uses the same joint graph as
isolation. Count affected normalized-query/component keys per language
and report overlapping reasons (same page, identical passage ID, normalized
body, clipped input). Different passages from one article can legitimately
disagree. The strict count is conservative; this does not change the gate.
Target one CPU core, 3 GiB process address space, 480 CPU seconds,
900 wall seconds, >=16 GiB RAM and disk available beforehand. Cache only
the eight verified files. No automatic retries on failure.

### CPU-only recovery after the first bounded run

The first scan reached its CPU limit without a result. Keep all original
inputs and comparison rules. Change only the total order of 5-grams to
put rare grams first, following the prefix-filter principle of
[Xiao et al.](https://cgi.cse.unsw.edu.au/~lxue/WWW08.pdf).
Use 2^22 frequency buckets, not a corpus-sized Python dictionary.
For a qualifying pair the intersection is at least ceil(0.9 n)
for each size n, so the first common gram lies within both prefixes
of length floor(n / 10) + 1 under any shared total order.
Collisions can increase work but cannot manufacture or remove matches:
the prefix keys and final intersection still use full Unicode strings.
Preserve the previous code manifest on Rio. Validate against brute
force, including forced CRC collisions and exact-boundary cases. Keep
the original CPU, memory and wall limits. No threshold changes.
