# L1.233: separate self exposure from within- and cross-market transfer

TRAIN mechanism test only. Do not select among maps, redefine splits
as validation, or use L1.22 reserved labels. Reuse L1.229's unit
contrasts, centered ridge, unit regularization and assignment. Remove
the L1.226 learned budget provider. Use the original L1.216 transfer
on raw weights as priority, computed separately for each query.
Reassign that exact signed multiset or its negative, without changing
the Q64 support or FP16 values' representability.

For each of all 718 previously used TRAIN episodes fit three maps:
inside, outside, across. Use 313 episodes per fit, one less than the
smaller market. Outside uses the next 313 whole episodes in frozen
roster order with wraparound. Inside changes only the last source,
replacing it with the current episode, a deliberately contaminated
capacity control. Across uses 313 from the other market starting at
the following index with wraparound. No source selection by score.
Use the selected source mean and Gram submatrix only. Score both
query sides with the same fitted map, each without the other input.
Never train on the private products. Pilot the first 32 destination
episodes in each direction using the same source rule and replay.

For each map compare human and native implied orientation as in
L1.232. Also reverse only the memorized row in inside, keep remaining
rows fixed. Include raw transfer and original no move. Replay W, P,
private correct, repairs and losses from signed margins. Verify
per-query movement, membership, dual residual, single-query isolation
and source-only centering. Count strict improvements over native on
both W and P, then separately require strict gains over original and
raw transfer plus private retention versus original.

If inside fails to beat native and the self reversal on both W and P
in both markets, test expressivity before blaming transfer. If inside
passes this direction test but outside fails versus native in either
market, do not attribute failure solely to locale. Next test a
shared, label-independent representation for transferring corrections
rather than another identity ridge map. Only if both inside and
outside pass directional tests while across fails should local
supervision acquisition become the priority. No promotion regardless
of counts; windows overlap heavily, and are not replications.
