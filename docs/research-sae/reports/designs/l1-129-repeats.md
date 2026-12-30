# L1.129: test support before fitting corroboration

No ranking screen or training. Replay the L1.103 FIT query archive, not
an approximate new forward pass. Check sha256, query order, ownership,
Q64 atom order and mass against the scoring inputs. Positive activations
include prompt tokens. Depth n counts positive token hits, h is one
minus peak share, bounded by 1 - 1/n. Repetition is not independent
evidence. Check h against the count bound.

Use L1.124 bilinear shares A (training document DF and training query
mean, not document strength). Per query and cell, center h by its
mean weighted by original Q64 mass times A. Multiply the differences
by A, yielding nine columns Z with zero pre-rounding mass increment
and row L1 norm at most one. Compare to count alone (1 - 1/n), and
rotate h within query and hard DF/strength cells with or without
exact depth matching. Use a fixed random order per query and a cyclic
shift with no fixed donor where possible. Report actual changes in
repeated mass, not simply number of permuted indices.

Small fold 1 before five folds. Measure only on each excluded query
once with its train references. Report energy sum(m * ||Z||^2)/sum(m)
and within-cell variance before fractional attenuation. Require
nonzero energy for at least 75% of queries and changed h on more than
half of repeat mass under the unrestricted-depth shuffle in every fold.
If the exact-depth shuffle clears the same threshold include it as a
mandatory second placebo; otherwise do not infer value beyond depth
from the broader shuffle. No exposure to any new evaluation families.
