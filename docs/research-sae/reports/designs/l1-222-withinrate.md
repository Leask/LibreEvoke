# L1.222: does coactivation ordering matter within equal frequencies?

Historical ES and JP TRAIN diagnostics only. Freeze L1.217 full
and L1.221 full, including their coefficient magnitudes, query bank
and training scale. Run each against the opposite market. Pilot on
the first 32 evaluation episodes of each, not a smaller bank.

Use source frequency midrank within each query as exact count blocks.
Keep strength and frequency fixed. For the third feature compare:

- actual assignment;
- block mean replacing within-block distinctions;
- reverse ordering within each block, breaking ties by atom ID;
- dropping the entire column, without refitting either remaining weight.

Reversal preserves every block's multiset of third values and minimizes
its scalar product with the original ordering. It is a stress control,
not an upper bound on action or ranking changes. Block means need not
preserve the weight-based center, but global shifts have no effect on
the grid allocator. Include unchanged queries. Verify the exact original
steps, margins, FP16, and matched nonzero movement. Count affected slots,
queries, one-sided margin changes and sign changes, W repairs/losses and
P changes, all relative to the actual assignment.

For a feature to merit further within-frequency work require that actual
strictly beats both mean and reversed assignments in W and P in both
directions, retaining private comparisons versus identity. Report the
drop counterfactual separately; it removes between-frequency information
too. If both features fail, stop engineering variations of this column.
Keep all confirmation and replication data closed.
