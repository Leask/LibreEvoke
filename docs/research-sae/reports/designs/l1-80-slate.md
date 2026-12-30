# L1.80: can a document head learn from the full teacher order?

Previously we softened existing strict labels (L1.56) or supplemented
them only inside tied grades (L1.73). Neither established that teacher
geometry itself transfers to a contextual student. Remove hard-label
anchoring from the primary loss. Historical FIT only.

For each training query enumerate every unordered pair of distinct
proxy families with both teacher logits and recorded human grades.
Use the same pool even for the controls; membership but not the value of
the grade is required by the primary. Do not construct cross-query
comparisons or repeat a preference per opposing intent. Component
balanced. Missing labels are not negatives. The teacher mixture has
fold-specific human calibration from L1.55 and L1.50, not label-free.
Do not read held logits into normalization, permutation or training.

Fit L1.68's 768-parameter centered document gate plus gain for 64 Adam
steps, using sigmoid of the mixture margin as a soft label. Controls
on exactly those pairs: same teacher shuffled within queries, dense
only, Qwen only, and human order with ties set to probability 1/2.
Give the continuous controls the same weighted logit RMS as the
mixture. Retain component balance and compute student RMS on these
pairs. Report held mass transfer separately. Reproduce strict L1.68.
No new posting, serving-time teacher, or new label access.

Run block 1 before all five original blocks. Require primary FP16
reversal wins and directional net above both explicit matched human
and permutation controls, frozen, L1.50 and L1.68 (component and pooled),
nonnegative linked reversal difference to L1.50 and retention of both
ordinary and same-winner preferences versus L1.50 (component and
pooled). Other arms are diagnostic only. No confirmation panel until
the screen passes and a separate validation design is locked.
