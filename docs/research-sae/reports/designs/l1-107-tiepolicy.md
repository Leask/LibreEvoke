# L1.107: does averaging tied teacher actions preserve joint wins?

Historical FIT, exactly the L1.105 two halves and within-half panels.
Smoke on block 1, then all five blocks. Qwen acts only on the opposite
half in a privileged diagnosis, never at serving. Lock L1.106 and
L1.105. No student, new labels, threshold choice or verification panel.

For each query/source half take all positive maximum Qwen strict-vote
changes on all observed pairs. No move when none. Draw one uniformly,
shared across the query's evaluated products. Different queries draw
independently. Integrate rather than sample: per strict side sum actual
win and loss probabilities over actions, multiply across distinct
queries on dual and agreement rows, and report expected W and W minus
double loss. This is NOT ordering by mean scores or a slot mixture.
Replay deterministic first, first removal and baseline vs L1.105.

Compare uniform ties to first, tied removals alone, all legal moves,
same removal with uniform legal entry, and a training DF matched
alternative. For each tied winner preserve removal. Use another entry
at equal training DF, otherwise interpolate the two closest bracketing
DF levels in expectation. If no bracket keep the original. Share mass
equally within a chosen level. Report mean probability of replacements,
expected DF and held DF changes per evaluated query/half. This controls
expected training scans, not mass, latency or executed held scans.

Before training require expected dual W and P higher pooled and by
component vs no move, first, tied removal, legal, conditional and DF
controls; both higher pooled outside fold zero vs no move; ordinary
and agreement nondecreasing pooled and component vs no move. If not,
retire this surrogate for direct distillation. This screen is not an
independent replication or a deployable query.
