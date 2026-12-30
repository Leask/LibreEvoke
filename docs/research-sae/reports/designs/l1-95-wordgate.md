# L1.95: Teach lexical weights using the frozen SAE encoder

Do not change semantic postings. A title word such as a brand or
model can denote either the item itself or a compatible accessory.
L1.50 used lexical metadata and coarse position; L1.68 learned a
contextual gate only for semantic hits. Test a residual to the former
using hidden states of the actual words, including lexical postings
with no FIT query hit. No new tokens or scoring operation.

Historical FIT only. L1.94 states, L1.50 per-fold base as stored in
float32. Use the L1.68 document gate with mass centering over aligned
lexical slots only, preserving other slots, then round to float32.
One shared 768-vector, .25 times the difference of a tanh and its
within-document weighted mean. Fit with L1.68 general preferences,
component weighting, gain, Adam, normalization and 64 steps.
Small block 1, then all five. Check every held lexical baseline and
every calibrated document's mass, positivity, no change in inventory,
and report absolute movement. Treat inference as independent encoding,
not as a claim of tested PostgreSQL or time savings.

Controls: identical fit with slots shuffled within each title; shuffle
the states of the SAME term across training documents only, applying
that learned head to real held titles (a test of whether preserving
word identity suffices); average-only and uncentered L1.68 controls.
Use the original semantic-gate L1.68 outcomes as reference. All heads
are fit, not equal output movements. Require higher W and P vs L1.50
and both permutations, both pooled and component means, no losses
to L1.50 on ordinary and same-winner panels in either weighting.
Also check the largest-block sensitivity. Do not advance alternate
arms based on held results. A pass calls for replicated matched-output
controls, not immediate opening of confirmation panels.

Motivation: independent term importance at indexing in
[DeepCT](https://arxiv.org/abs/1910.10687), individual term impact
in [DeepImpact](https://arxiv.org/abs/2104.12016) and the distinction
between term weighting and expansion in
[uniCOIL](https://arxiv.org/abs/2106.14807). No DocT5Query, new terms,
or replication of their benchmarks. Use CUBLAS_WORKSPACE_CONFIG=:4096:8.
