# L4.20: when is a single replacement worth making?

Fixed before enumeration. Perspectrum TRAIN only; the 47 core families f
and previously exposed a/b/c (32 each). No new labels, test, deployment,
reranking, E tuning or expansion of query/document support. Keep 28 unused.
Use both frames and both directional questions per family; do not dilute
the denominator with the unchanged neutral. Keep all 2,404 documents,
three frozen heads, the L4.19 F scores, Q32 routes and multiplier B.

1. Start from all-open S, **not** F. Preserve two of its three keys; replace
   one by any unused nonzero D96 key with its own signed int8 weight, or
   do nothing. Use actual same-sign posting matches, not merit as a score.
   For each action change only that document against S. Recompute full
   nDCG@10, R@100, strict S pair losses (a tie loses), prior top-100
   positive exits and posting visits. Split nDCG by positive, known
   opposite and unjudged roles. Check canonical ties against resort and
   the original sparse scorer. Report the best isolated move as well as
   aggregate opportunity, not just support overlap.
2. Compare label-aware per-document own-only, net, and guarded net choices
   to no change. Guard: positive own and net, no S pair or top-100 positive
   loss, no total work increase. Ties prefer fewer visits then slot order;
   zero utility never moves. No unjudged-as-negative training. Replay
   the same set jointly, subtract the sum of its isolated effects. Also
   test disjoint affected queries (additivity control), and sequential
   marginal checks if needed. These are diagnostics, never serving policies.
3. Proceed only if guarded joint mean gain exceeds .001 in each of a/b/c
   and survives a conflict control in aggregate. Cross-fit on exposed
   TRAIN only: rotate each of a/b/c as the held panel, use f and one
   other for fitting and the remaining panel for calibration. Restrict
   supervised examples to fit documents; treat absence of evidence as
   unknown. Use document-only features to predict swap utility relative
   to a fixed zero no-op. Compare forced proposals, learned abstention,
   and overlap limits from fit queries only. Freeze decisions before
   joint readout. No held labels, routes, memberships or score changes
   in the inference policy. Compare isolated and joint changes for all
   documents, including effects on other families. Replay the frozen E
   mask separately as a sensitivity check.
4. Only contemplate fresh data after positive mean full nDCG contrasts
   vs S and the L4.19 R control in all three panels, pooled family paired
   bootstrap 95% lower bounds above zero for both, R@100 vs S lower bound
   at least -.002, no newly broken S pairs and no total or p95 visit
   increase vs S per panel/head. Average heads, directions and frames
   before resampling 96 held families (10,000 draws, seed 420). This is
   a development decision, not evidence of untouched generalization.
