# L3.1a: learn the order without losing the neighbourhood

2026-12-29 UTC. Locked before assigning T2 TRAIN roles or reading real
student scores. [Why now](../l3-0-joint-results.zh.md) ·
[Series rules](l2-series.md) · [Disclosure](l3-0-disclosure.md) ·
[Frame](../l3-0-anchor.zh.md) · [Readout](l3-0-graded.md).

## Decision and estimand

In the exposed Bengali audit the same relevant passage was often already
retrieved. Maximizing individual margins traded away unrelated wins. Test
whether human distinctions between **two useful** passages transfer to
entirely unseen TRAIN questions at fixed supports. Separately ask whether
protecting other scores is necessary. Do not use Bengali to fit, select,
calibrate or rescore. No new dictionary, backbone adaptation, online
teacher, reranking, release or access to sealed material in this study.

## Single draw, no replacements

Use only the existing pinned T2 TRAIN, the complete f3001 graph, the
anchor3002 seven-endpoint rule and the tf3001 shared corpus. Reconstruct
the 5,171 outer singletons and all their document components, including
background and equality of actual student inputs. Reproduce the 3,297
eligible topics before assigning roles. Stop if any parent, source,
runtime, component count, eligibility or ordinal binding differs.

Use domain-separated SHA256 ranks of canonical JSON arrays starting with
"L3.1/train-a". Inputs are private f3001 zero-based ordinals, never model
scores, difficulty, DF, or lengths. Break hash ties by ordinal. Commit
the sampler source with the receipt before looking at any metric. Never
search for a seed. If preparation fails, preserve its attempt and reuse
the same ranks and roles. No adaptive substitution.

- Rank eligible query ordinals by "depth". First 2,048 for fitting
  (nested 32 integrity, 256 mechanism, 2,048 scaling). Remaining 1,249
  unexposed depth questions for the primary transfer readout. No
  information from those questions may enter fitting or calibration.
- Rank remaining query ordinals by "general", excluding **all** depth
  roots. Keep the first 2,048, without a grade or size filter. Reserve
  each complete represented root, including members not sampled, from
  all fitting. This is a query sample, not a root-balanced sample.
  Show effective groups and sensitivity excluding the largest sampled
  component; a dominant component cannot be evidence of generality.
- For each fit question select three pure grade-3 families and three
  pure grade-2 families **independently**, and one pure zero family.
  Use separate ranks by grade, one member per family, independently
  of judgment and corpus order. No cross-grade rank matching by any
  shared feature. Keep the third 3/2 pair and aliases out of every
  training input including calibration, structural hints and mining.
  Keep the entire corpus in actual retrieval. Use three independent
  presentation bits and the existing content canonicalizer. Freeze all
  memberships, pairings and sides across repetitions and arms.
- Store only private ordinals, hashed witnesses, encoded views and
  offsets on Rio. No raw text. No real IDs, tokens, private roles or
  per-question scores in git. Learner only receives redacted inputs
  and the appropriate direction mask. Shared inputs are identical
  across arms; the disclosure file must not contain hidden signs.
  One display order per query. Nested sets use draw ranks, not
  alphabetical order. Recheck a serialization round trip and the
  first 32 lexical slates against full-column accumulation. All
  offsets use ICU/ICU on the original text and scale 1.0 at storage.

## Experiment contract before gradients

Only query-side reweighting on frozen mSlideOn FP16 Q64/D192 support;
keep the frozen baseline and lexical channel identical. Compute scale
once from all five displayed endpoints of the 256 TRAIN prefix, no
grades: RMS centered semantic / RMS centered lexical within question.
Freeze the ratio, use one unit of centered semantic RMS as temperature,
reject a degenerate scale. This is not a claim of optimal calibration.
Compare frozen, coarse, blind M, U, V, matched (U+V)/2 and fully
disclosed, plus random independent signs. Keep initialization, batches,
updates and exposure fixed. No random negatives. Distinguish the sign
effect from cross-pair interaction and from variance reduction. Compare
a protected and an unprotected update before attributing any benefit
to neighbourhood protection. Prelock exact head, guard geometry,
numerics, stopping, seeds 31011/31013/31019 and matched training
schedule before extracting real features, not after seeing scores.

Primary contrast: full disclosure minus blind, averaged over seeds,
linear-gain full-corpus nDCG@10 on unseen depth. Also compare frozen
hybrid, report observed versus matched, matched versus mean U/V, coarse,
random, BM25 and SAE and a separately budgeted strong Dense and
Dense + BM25 reference. No claims from a candidate pool. Report
Recall@100 (grades 2/3), general retention, unknown coverage, ties,
support, drift and mean/p95 combined postings. Keep all zeros. Use
4,096 paired resamples of whole outer roots, recomputing query means.
Advance to larger supervision on a positive paired lower bound for
primary, positive improvement vs frozen, recall and general retention
lower bounds >= -0.002 and no increase in visits. If inconclusive,
estimate power and diagnose rather than switching panels. A fit-only
smoke is for correctness, never model selection. Do not open the
development readout repeatedly across prefixes. This entire study
is TRAIN-only, not either independent confirmation.

## First operation

CPU-only preparation. Single writer on Rio under L3/supply.lock,
one free CPU, nice 15, GPU hidden, offline parents. Check ClearML
connectivity; preserve offline receipt if unavailable. Require 16 GiB
available memory and free disk, stop by 900 CPU or 1,200 wall seconds,
10 GiB RSS, manual stop or failed checks. Retain all failures. Hash
code, inputs, private files, prefixes and readback; accept only after
exit, released lock and independent receipt validation. This operation
does not open the development queries for scoring, encode model
features or perform updates.
