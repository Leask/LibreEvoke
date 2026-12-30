# L1.265: which repairs are beyond scalar fusion?

No fits or new arms. Replay L1.264 per-row BM25 scores, scales, fixed
semantic supports, interventions, and every held ranking. TRAIN only.
Run the first 32 before all 2,048. Do not use US, L1.22 or held
labels for choosing any student. This is an oracle accounting test.

For a graded strict comparison let s and l be the unmodified raw
semantic and lexical score differences in preferred order. Count
repairs and damage by the nine sign cells. The primary statistic is
net paired wins where s and l agree strictly: incremental correct
on both-negative plus incremental correct on both-positive (losses
are negative), divided by all strict pairs of each half, zero if
undefined. Exclude ties from this numerator. Average the two halves
before query means. Require H above unchanged, strength, H's mirror
and B on that statistic with positive paired fifth percentiles from
the original query resampler, for every lexical view and site. A
failed gate is not overturned by counting all flips without weights.

Separately give the scalar model all the answers. On each held half
maximize the number of correct strict pairs under any nonnegative
blend of the original two scores, first among all comparisons and
then among just those H got right. Use rational breakpoints from
the stored score operands; endpoints and exact ties can never beat
both neighboring open cells for strict-only accuracy. Group equal
breakpoints. Store no maximizing ratio. Count H wins individually
impossible (both nonpositive), extra incompatible wins, and halves
where H beats the oracle in total. Report the difference in weighted
rates for all arms. These are limitations of fixed-score scalar
fusion, not of learned encoders, and not a claim about nDCG.
