# L3.17: what part of a rank gain comes from ordering useful documents?

2026-12-29 UTC. Offline, retrospective TRAIN diagnosis only. The
[L3.1 counts](../l3-1-first.zh.md) and the earlier [single-swap
calculation](../l3-16-resolution.zh.md) are already known. The protected
both arm beats blind on fine counts by 1/0/3 and loses coarse counts by
2/1/1. An arithmetic estimate from those counts suggests small effects.
This is **not** a new selection or a confirmatory test.

## Locked questions

1. Do the archived no-harm counts force a sign for the both minus blind
   difference in linear nDCG on the five FIT documents? Give joint lower
   and upper witnesses for seeds 31011, 31013 and 31019 sharing exactly one
   frozen ranking panel (256 lists with grades 3,3,2,2,0). Retain the four
   fine and four coarse comparisons, with half credit for ties. Check that
   each endpoint matches all these totals, including harms and frozen rates.
   Also check noise. Do not claim that the synthetic scores obey embeddings,
   training losses or any other statistic omitted from this count model.
   No conversion to a full-corpus estimate.
2. Can the original TRAIN traces measure the exact contribution of ordering
   3 vs 2, not just count pair flips? At the same support, separate gains in
   useful order from changes in useful slot positions and grade-1 credit.
   Cross the two factors in both directions and average. Report perfect
   useful-order headroom holding slot positions fixed. Include *every* depth
   topic and all seeds on the protected both-blind, noise-blind and
   both-noise contrasts. Check against the original nDCG, not a replacement
   metric. Diagnostic only, after the [original gate](l3-4-paired.md).
   No inference or decision from these extra columns.

## Controls and stops

- Exact accord within 1e-11 against independent permutations including
  mixed ties, cross-ranking terms, a cutoff tie, missing support and
  censored distractors. Reject bad rank blocks, changed support, mismatched
  grades, panel, seed/draw or source. With no useful order change the order
  component must vanish; with no slot change its complement must vanish.
  Include an order improvement wholly below the cutoff and a pure exposure
  improvement. Headroom is nonnegative, not a learnable upper bound on a
  model that can also move slots.
- Stop on replay failures or evidence of overlap with sealed or unexposed
  data. Use only pinned public aggregates and generated examples now,
  one local CPU thread, no new features, GPU, retrieval, model or experiment
  dispatch. Future use only on the independently authenticated existing
  TRAIN readout; do not modify the run package. No change to screening,
  selection, root resampling, evaluation labels or serving.
- If either sign is feasible, stop interpreting pair wins as rank gains.
  If conditional ordering has little room on the actual corpus, prioritize
  diagnosis of support and exposure over further changes to 3-vs-2 weights.
  A positive contribution alone never promotes an arm.
