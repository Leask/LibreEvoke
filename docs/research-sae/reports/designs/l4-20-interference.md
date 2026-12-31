# L4.20 conflict audit (post hoc, after j66)

The locked strict policy barely moved. The uncalibrated control gained
.001798 vs S with 17 lost strict wins and .001771 for its larger eligible
pool with 52 losses. Does packing actually help, or did it just reduce the
number of swaps? Keep those fixed proposals. For each fold/head take the
exact same number as control from eligible by descending predicted odds,
and from 128 uniform draws without replacement. Compare also query-only
or signed-key-only packing in the same order (cap at that count, report
actual count). No new model, tuning, selection or promotion. Use full-score
counterfactuals checked against sparse replay, count lost strict pairs and
interactions. Pair by family; draws are not extra claims. Count whether
the control's bad pairs are due to individually unsafe edits or combinations.
Separately test whether retaining an oracle subset of the learned first
proposals could match the exhaustive guarded opportunity. No held label
feeds back into any learned decision.
