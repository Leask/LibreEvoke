# L1.202: usable extra supervision under the pinned English encoder?

Use L1.201 TRAIN packing only. Select its first 256 units per source
in the stored order. Never sort by winner. Original query/product
order, titles up to 500 characters, pinned SlideOn with original
prompts, batches of 16 within chunks of 32 units. Reproduce the
first chunk per market before saving the full training codes. Use
the existing Q64 and D384 (or shorter) cut, then FP16. No new reads
of grades. Verify all four inner products with a separate sparse
calculation. Inventory equal query or document codes and the sign of
the correctly oriented difference-in-differences, strict dual wins
and both-wrong counts. These are training inputs, not test results.

Require positive finite weights on occupied slots, exactly 64 query
slots, 1 to 384 product slots, at least 90% of the units in EACH
source with nonzero interaction contrast and distinct query and
product codes. No quality selection; even a weak orientation is
relevant for testing how much direct supervision brings. If numerical
support passes, use both complete prefixes at equal weight. Do not
choose between them by training scores.
