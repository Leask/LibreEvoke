# L2.10: distinguish a shared cross-query interaction from another score offset

**Proposed next goal, not a result.** [Protocol](l2-series.md) · [L2.9a](../l2-9a-prior.zh.md) · [L2.9b](../l2-9b-order.zh.md)

Recover the part of the frozen teacher that changes **which document wins when the question changes**. No averaging a background and trying a different multiplier. No online second pass, teacher, additional posting budget, or new evaluation split.

## Avoid a false new experiment

On a fully crossed score error matrix E = student hybrid minus offline teacher, the squared contrast averaged over *independently and uniformly* sampled queries i,j and documents a,b satisfies

    mean[(E_ia − E_ib − E_ja + E_jb)^2] = 4 mean[(H_q E H_d)^2].

H removes the mean along the indicated axis. This follows by applying the scalar identity for two independent draws twice. A uniform four-corner loss is just double centering, not extra independent supervision. A single row-mean correction is also not the proposed treatment. [L1.162](../l1-162-pairkernel.zh.md) and [L1.198](../l1-198-replayfit.zh.md) already caution against extrapolating gains on scarce human reversals.

## First decision

Use only the locked 1,536 JP FIT queries and 25,865 titles. Identify actual recurring competitors across queries with different original slates, using frozen student ranks and lexical or teacher neighborhood overlap, before consulting graded outcomes. Pin the exact rule, tie policy, support target, pairing unit and decision thresholds in a separate lock before scoring. Require distinct query and document identities. Keep entire original judged lists for the eventual human readout. Never turn a cross-query missing judgment into a negative or call a teacher reversal human truth.

Train only if there are enough genuinely shared competitors and the real interactions differ meaningfully from both a matched shuffled assignment and the uniform matrix reference. Check dependence on individual popular titles, high DF, pair reuse and tied margins first. Keep a fixed human replay term across all arms. Compare the local interaction target against uniform double centering, shuffled interactions, human-only and frozen controls at matched encoder, update and serving budgets. Measure both ranking and known-positive retention; the 512 exposed development lists cannot certify a breakthrough. If support is inadequate, move to a different authorized source of repeated evidence, not a sweep of overlaps or selection on outcomes.
