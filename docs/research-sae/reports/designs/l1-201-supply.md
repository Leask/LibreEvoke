# L1.201: actual two-sided supervision supply from ES and JP

Run only if L1.200 passes. This is selection of additional TRAIN data.
No sealed US, test, CAL/HOLD, new validation, embeddings or synthetic
examples. Bind the catalog and the exact labeled keys. Use only the
four cells of each cross-family rectangle; never infer a missing grade.
The first 32 prepacked units per source must replay before expansion.

ESCI E > S > C > I is the earlier experiment's convention, not an
observed point difference or a human pairwise vote. Report sensitivity
requiring E over non-E and E over I on both sides. A strict reversal
requires two distinct queries with strict opposite winners among
the very same two items. Track ties, same-winner and strict reversal
counts first for the unchanged blind packing, then for all eligible
rectangles (highly dependent). Count the query pairs that can support
two reversals on four different proxy families. Do not sum repeated
rectangles as independent training examples.

For training only, greedily pack the strict reversals by stable salted
hash order of the query and item identities without consulting model
scores. Once an item family or normalized query is used, never reuse
it within a packing. Also build a separate E/non-E packing as a
sensitivity analysis; it may overlap, never pool with the main one.
Require at least 32 mutually disjoint strict units per source to
attempt a later directional learning pilot. Use equal source counts,
capped at 256 per locale. This is a small training gate, not a power
calculation. Do not loosen exclusion or manufacture labels on failure.
