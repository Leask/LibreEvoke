# L1.154: separate common drift from query discrimination

Use only the five historical FIT blocks and L1.153 paired head,
documents, objectives, traffic and holdouts. Reproduce every held
L1.153 updated score from its saved coefficients. On each training
complement split that clipped residual into its training-token mean
applied to all tokens (constant) and the unamplified remainder
(complement). They add before rounding, not after selection.
These are attribution controls, not alternative candidates.

The only student centers X by its training-token mean before solving
and applying the L1.153 rank-one step. Recompute the singular direction,
training RMS and clipping, with the same 0.01 step. Use the same centered
calculation on permuted inputs within each query for a control. The
permutation preserves between-query context. Reverse sign and freeze
identities exactly as before. Inspect the centered projection after
clipping; no claim of zero mean after clipping or FP16.

Report loss changes at the frozen training scale. To test scalar drift,
also apply the positive ratio of each arm's training ordinary-margin
RMS to baseline to ALL baseline scores, and separately divide each
arm's complete score by this ratio. These are diagnostics; a positive
constant does not change order within a block. Compare signs and
magnitudes, not only number of improving objectives.

Use the unchanged L1.153 screen in both scopes and additionally require
strict W and P dominance over prior, constant and complement at all
weightings. Only the centered model can pass. Confirm the small pilot
on fold 1 exactly, then pool. No reranking, no new labels, no opening
of confirmation or replication. If ordinary or smooth gains survive
without actual opposing wins, investigate discontinuous exchanges
rather than tuning the learning rate.
