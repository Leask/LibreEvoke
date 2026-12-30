# L1.253: is the human correction in the query feature span?

No student fit or candidate selection. Reuse TRAIN only, original
L1.251 halves and per-half directions, and the exact L1.252 Q64
features. No US, L1.22, reranking or production. Pilot 32 per site
before scoring all 2,048, no activity selection. Preserve labels
within their source halves. Each query has its own best Euclidean
projection, not a learned or deployable policy.

Let B be the near-human far-native teacher, H all-human, C=H-B
before shared fitting. For each 64x12 feature block take its column
projector P by SVD (relative cutoff 1e-10). Use the same projector
for both halves. Permute rows of its orthonormal basis once with
seed 125301 and row number to create same-rank R. Evaluate B, H,
B+PC, B+(I-P)C, B+RC, B+(I-R)C, raw and unchanged.
Replay B and H exactly. This is an intervention on the correction
only: B itself remains privileged. Never interpret lost squared
energy as lost ranking accuracy. Projection does not maximize W.

Record projection energy shares and ranks. Measure actual held
strict accuracy and nDCG@10 differences relative to B, unchanged
and the matching permuted subspace. For each component require
positive differences on both metrics and positive paired 5th
percentiles vs B and its matched permutation in both markets, using
the L1.251 query resampler. Record the complement vs inside separately.
If neither dominates its control, do not infer a semantic subspace
from energy alone. Never use this diagnostic to qualify a student.
