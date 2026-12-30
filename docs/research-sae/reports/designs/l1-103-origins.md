# L1.103: recover the evidence behind the unused query atoms

Preparation, not training. Replay L1.99's pinned encoder, prompts, token
budget, 128-slot cap, FP16 rounding, length-stable batches and atom IDs.
Use only historical US FIT. First block 1, then the full 2,164 queries.
For the smoke test, preserve the full-run batches containing these queries
but emit only block 1. No comparison labels or teacher outcomes as features.

For each old Q64 and all positive L1.99 candidates, match by query and
atom ID. Take the first token attaining the maximum positive pre-gate
score among token top-k entries for the atom. Reconstruct each returned
score from the peak and nonnegative gate and require exact equality after
FP16. Require all candidates, all original IDs, all stored reserve
weights and no padding assignments. Report original FP16 differences
separately; abort if relative absolute error exceeds 0.1% of old mass.
Require complete smoke/full feature replay. No fallback to a different ID.

Store only project-local token indices, compact peak statistics and the
referenced encoder inputs on Rio, not raw query text. Measure activation
multiplicity, tie incidence and how often the candidate peak is absent
from the strongest 48 original slots. Use no overlap as a selection label.
If alignment fails do not train; diagnose the exact mismatch first.
