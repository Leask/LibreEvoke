# L1.97: Can the lexical and SAE channels share a notion of importance?

L1.96 closes the title-wide route. L1.68 and L1.95 have different
errors, each producing 768-dimensional frozen SlideOn document
representations. Jointly train a single vector for both, centered
independently within each channel. No average prior, no support
changes and no query modification. Only lexical states for lexical
slots and SAE peaks for semantic slots. Full .25 residual coefficient
per channel; all two-channel arms get the same bound. Actual changes
may differ and are measured on held documents. Do not infer equal
movement from equal parameter counts.

Historical FIT only. First block 1, then five blocks. Use L1.50 as
baseline and L1.68's general objective, normalization, penalty and
64 Adam steps with gain. Compare a fixed random feature permutation
only on the lexical branch of the shared head (same parameter count
and compute), joint untied heads (twice the coefficients, penalty on
mean squared vector norm), and stacking both original independently
fitted heads. Replay original L1.68 and L1.95 single-channel outcomes.
Always round lexical values to float32 and semantic to float16 and
rescore; use deterministic execution with CUBLAS_WORKSPACE_CONFIG=:4096:8.

Require higher reversal wins and signed net than L1.50, both singles,
stack, untied and permutation on pooled and component means, positive
pooled W/P delta vs L1.50 outside block 0. Require no loss to L1.50
in ordinary or agreement on component or pooled. Otherwise do not
advance tied training. Even success requires deliberate equal movement,
multiple seeds, fresh data and independent replication.
