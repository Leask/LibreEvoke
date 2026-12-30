# L1.268: one-pass diagonal interactions on the frozen projection

After the failed privileged sign test (L1.267), no scalar gate.
Only L1.245 slates and L1.211 probes in TRAIN. Use the two L1.264
lexical views and their unlabelled reference scales unchanged.
Keep L1.22 panels and US FIT closed. Learn separately on each
source market before scoring the other. Reproduce 32-query fits,
report a 256-query checkpoint then use all 2,048. No tuning on
the market being scored. Do not claim fresh data or latency gains.

Take each Q64 atom's normalized SlideOn head vector v and the
strength-weighted mean u of the other 63 vectors. Use the 768
coordinate products v*u, centered over the 64 slots. Fit a shared
coefficient per coordinate. This generalizes a single weighted
cosine while keeping the document vectors and posting budget fixed.
Use squared error to the L1.251 full human priority (average two
halves of the source query); zero target also contributes curvature.
Ridge is trace(X^T X) / width. No fitted per-query scale.
For each role precompute the sum of strength-weighted vectors, then
subtract each atom's own term before dividing; no pair matrix online.

Refit on (a) full human with context coordinates rolled by half
the width, (b) atom squares without context, (c) one shared scalar
on the cosine, (d) far-native signs B in place of H. Compare also
native strength and its negative, unchanged, exact mirror of the
primary and fair independent choice of primary signs. Use L1.216
FP16 movement and tie rules, nearest-even priorities in units 2^-32.
Prove singleton replay, support preservation, equal movement and
unchanged scores on baseline arms. Do not access documents, labels
or other queries to generate any individual prediction.

Report L1.264 half-slate hybrid differences to base and pure semantic
full-list ranking. Require primary to beat each non-primary on both
hybrid means in both lexical views, and W and P in L1.211. Require
no loss of private hits vs base and strength, or pure full-list means
vs base. Both transfers required. Also report L1.251 paired screens
for the hybrid controls; failure means no escalation to US FIT.
All ranking deltas in the half-slate screen include undefined rows
as zero. Count only eligible rows in the pure full-list means.
