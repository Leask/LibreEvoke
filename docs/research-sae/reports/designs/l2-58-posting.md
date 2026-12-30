# L2.58: conditional atom identity from the posting matrix

[Token ceiling](../l2-57-token.zh.md) · [Fit control](../l2-56-atom.zh.md) · [L1.12](../l1-12-atom.zh.md)

Unlike the earlier encoder-direction features, derive an offline feature
from where a key actually fires. For the pinned 233,009 × 32,768
D192 matrix D, accumulate the centered document columns against 64
independent random signs per document (seed 25801). Normalize each
resulting 64-vector; exact zero maps to zero. Before normalization,
the expected projected inner product divided by 64 equals the centered
column inner product by independence. Normalization, collisions and
sampling can distort it; do not assume 64 is sufficient. Round the
normalized table to FP16 for all model inputs. Store only this table,
not document projections, as the additional input. 4 MiB for this
vocabulary. This tests capacity, not a serving implementation.

Same f5501 FIT, four epochs, initialization, optimization, KL targets
and inputs as t5601 Atom. Add a zero-initialized linear 772-to-64
map of each key's winning token and scalar features, dotted with its
fixed code before the common tanh. This provides query-dependent
distinctions, not just a frequency or key bias. No label lookup.
All arms have the same parameters, order and optimizer.

1. Posting: true document-derived code.
2. Identity: same code table deranged in blocks of 64 consecutive
   active keys sorted by DF then key ID. Use a fixed nonzero circular
   offset per block. Leave zero vectors alone. Preserves a stable
   identity and coarse frequency; cannot establish generalization.
3. Displaced: true codes, same shuffled targets as t5601.

No new cohort and no held scoring. Verify exact identity at the start,
restore both old and new weights, confirm the old training errors.
For each arm report the actual repair MSE eliminated, true per-key KL,
the part left within token groups, changes in solved vs conflict MSE,
and weight movement. Report posting feature coverage. Evaluate all
1,842 rows. An in-fit mechanism signal requires:
Posting removes >= 5% of the initial score-target MSE, >= .03 more
than Atom and Displaced, reduces true within-token KL by >= 5% vs
native and beats Displaced on that KL. To attribute this to posting
geometry, also require >= .03 more MSE removed and smaller within-token
KL vs Identity. Even both would require a separate generalization
test. Otherwise do not increase dimension, sweep seeds or open held
data. A gain shared with Identity is compatible with memorization.
