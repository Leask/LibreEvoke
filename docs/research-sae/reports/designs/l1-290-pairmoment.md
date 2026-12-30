# L1.290: do both halves support the same move?

TRAIN, not validation. Retain the L1.289 screens, fixed inputs,
grades, 32-list pilots then both 2048-list markets and 314/404
opposing episodes. No new split, parameter scan, US FIT or L1.22.

## Exact accounting before fitting

For each opposite-market L1.289 query-only action d and each
available unit slot RMS human axis y, define r = d.y / ||d||_1.
Use queries where both human and native halves are nonmissing.
Report all-query single-half statistics separately. For each
complete query decompose

    (r0^2 + r1^2)/2 = r0*r1 + (r0-r1)^2/2.

Compare power minus signed and native_pick on matched queries.
Report paired 5/95% quantiles under 2000 query resamples (seed
129001 plus destination). No independence claim: positive
agreement may be shared bias, and disagreement is not necessarily
noise. Do not claim better agreement from within-half fit.

## One controlled intervention

Regress the symmetric product of the two half vectors instead
of their average outer product. Use the same objective, .01
ridge, exact solve and PSD clipping as L1.289. For every arm
train on just the same complete queries. The sign head always
uses the human mean on this subset. Use exactly four updates
with the original cap, cost, FP16 and singleton checks.

1. power: H cross-half product;
2. signed: H first moment and its rank-one matrix;
3. native_pick: B cross-half product with H first moment;
4. shuffle: H cross-half product negated for a random half of
   queries (iid fair signs, seed 129011 plus source index);
5. within: matched H self-product control.

The shuffle preserves each within-half outer product, first
head and magnitude of every cross target. Compare also raw,
reflected raw, unchanged, mirror and fair. Lock both models
before opposite scoring. A student must pass every L1.289 gate
including private retention, ordinary lists, both hybrids and
resampling. Report the paired cross-product change vs the H
self-product on the destination as a diagnostic, never a gate
substitute. Run only this one full comparison regardless of
the accounting result. No follow-up loss sweep on this basis if
unsuccessful: move to auditing the availability of information
outside the seven query features.
