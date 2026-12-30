# L3.0: sensitivity to one missing binary judgment

Locked before the L2.88 all-corpus readout. Supplement to the
[score protocol](l2-88-score.md) and [independent check](l3-0-graded.md).
A measurement diagnostic only. Do not modify labels, scoring, the list
of comparisons, inference, training, selection or any acceptance gate.

[MIRACL, p. 4](https://arxiv.org/pdf/2210.09984#page=4) describes judging
a fused pool, with additional projected material for existing languages.
The absence of a judgment is not an explicit negative. Inspired by
[Tan and Clarke, pp. 4–5](https://arxiv.org/pdf/1408.3587#page=5),
bound paired effectiveness changes. Unlike their fixed normalization for
MED-nDCG, keep the actual binary ideal for each hypothetical completion.

## Frozen comparison and intervention

Only after all parent receipt and independent score checks. Use the same
531 already exposed Bengali FIT topics, all 297,265 document IDs (even
when embedding slots coincide), same grouped draws, no sealed material.
Primary: WeMM minus Token. Secondary: WeMM_BM25 minus Hybrid. Report
both nDCG@10 and Recall@100, without selecting the better endpoint.
Grade 3 is a known positive, 1 an explicit negative. Freeze both. Allow
zero or one *previously unjudged* ID per topic to be relevant. The same
ID changes both arms. Rankings, eligibility and calibration stay fixed.

For each ID i compute raw weights a_i and b_i: average log-discount
over the tie up to ten, or fraction of the tie up to 100. Denominators
include the whole tie. Sparse scores <= 0 have no weight; dense scores
are signed. For P known positives let B be the sum of (a_i - b_i) over
them. Z(P) is the ideal discount sum through min(10, P), or P for recall.
The attainable contrasts are exactly:

    observed:       B / Z(P)
    add unknown i:  (B + a_i - b_i) / Z(P + 1)

An ID outside both cuts can still dilute a lead. Include that case only
if such an unknown ID actually exists. Fully judged topics cannot move.
Verify both observed arm metrics separately against the parent tables
(absolute tolerance 1e-12). Fail closed on disagreement.

## Predeclared summaries

- Average per-topic minimum, observed and maximum. Apply the same 4,096
  paired draws over 243 components (seed 28201) to all three endpoints.
  The descriptive resampling intervals are distinct from the uncertainty
  about labels. No probabilistic model of missingness is implied.
- Count unjudged query-ID pairs with any mass and with different raw
  weights, plus topics where an outside ID could dilute either score.
- Minimum number of affected topics that could erase the observed mean
  lead in either direction. Use zero for a mean tied within 1e-12 and
  null when even the worst case cannot do it. The largest adverse
  changes first are exact: for any m independent topic edits no subset
  of size m has a larger sum than those m extrema. Topic weights are
  uniform; clusters are for resampling, not additional edit constraints.

Endpoints are sharp **separately** within this narrow stress model. They
need not be attained together across metrics or pairs. A reversible sign
is a reason to seek independent judgments on fresh development data,
not evidence that any unjudged ID is relevant. A stable sign is not
robustness to arbitrary missingness. No ID list, relabeling or new
query selection is produced. Test by full sort and enumeration of all
single additions, including ties and zero hits, before real replay.
