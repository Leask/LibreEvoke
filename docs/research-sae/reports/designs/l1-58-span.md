# L1.58: matched-count projection and support span

L1.57 simultaneously removed examples and direct exposure. Replay
the fixed exclusions on historical FIT; for each query and excluded
bucket combination, draw exactly as many teacher-visible rows without
replacement from the full slate, four independent draws (seed 15801
plus query ID). A draw can see the evaluated products. Report each
arm, not an ensemble or a new replication. No model selection.
Contrast the same sample count with and without visibility, not a
causal effect of one product: sample composition changes too.

For each held product contrast v = X_a - X_b and training-centered Z
from L1.57, measure support h = v' Z' (ZZ' + lambda I)^(-1) Z v /
(v'v). Set h=0 when the design is empty or degenerate. The ridge
operator contracts each singular direction by s^2/(s^2+lambda);
h is a bounded support statistic, not a probability. No labels,
teacher scores or test merit in this statistic except the finite row
mask used for fitting. This pair-specific measurement is not a gate
for use in a query encoder.

Split sides at h=.5, a fixed majority-of-energy cutoff. For dual
require both sides above cutoff for the high bucket. On teacher/base
disagreements report changes toward teacher on both correct and
incorrect teacher directions and human changes across all sides.
Compare macro and pooled dual, net and ordinary across matched draws.
If low support alone explains the drop, prioritize data acquisition.
Otherwise examine shared product preferences versus intent contrast,
not a larger unconditional transfer. Historical diagnostic only.
