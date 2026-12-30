# L3.21c: can a fixed lookup explain the query effect?

2026-12-29 UTC. Descriptive follow-up **after** [the original
contrast](l3-21-support.md) on the same 629 triples (496 vs 448 own wins).
No claim of an independent test, no fit, no retuning, no extra data or approval.
Freeze before looking at the new scores. This ends the experiment on these
examples. Keep all four cells, all judgments and the original gate unmodified.
A separate process must reproduce the full L3.21b results before using its
in-memory postings. No saving the texts, per-query outputs or features.

[L1.259](../l1-259-marketcurve.zh.md) tested a learned response vs atom
averages. Here ask about the **native frozen** response on a fixed hypothesis;
do not learn an atom table or infer that a conditional residual can be trained.
Documents never change. Use the same all-other-query baseline and gains.
Native minus flat query on unchanged documents is the total contrast here;
it differs from the symmetric allocation in L3.21b.

## Interventions

1. Change each active query amplitude to the mean **share of active mass**
   for that atom in *other* queries activating it. Multiply shares by
   2^32, round nearest-even to positive integer units before taking means,
   and round the means likewise. Use the nearest integer to 2^32 / 64
   for singletons. Require exactly 64 positive keys on every query.
   Contrast native minus this lookup, lookup minus flat query.
2. Singletons have no comparable context. Repeat retaining their own
   rounded share. Also report the self-inclusive all-queries lookup as
   a descriptive sensitivity, not a deployable estimate. Report singleton
   slots, mass, direct work, pair exposure, and fraction touching a singleton.
3. Rarity-only control: replace amplitude by log((N+1)/(df+.5)), df from
   the 1,258 document codes, same quantization. Report native minus rarity
   and rarity minus flat. No tuning or use of query-document judgments.
4. For every replacement, restore the original query sum conceptually;
   this positive scalar cancels for within-query semantic comparisons.
   Exact integer products with document amplitudes scaled by 2^24.
   Verify all aligned pair preferences against direct independent intersections
   and check the rounded native-only comparison. Report any changed preferences
   from quantization. Include work by DF bands <=1%, (1%,10%], >10%, including
   zero DF. No masking, lexical retuning or fitted response.
5. Evaluate via own, all other questions and their difference. Intervals
   for lookups **condition on fixed tables** (do not estimate table variance
   or generalization). Report known supports and contradictions entering
   top 10/100, separate from pair order. A full score advantage for native
   under all three lookup definitions and over rarity would motivate testing
   context preservation on fresh TRAIN; if stable means capture most of it,
   do not ascribe it primarily to contextual reasoning. No formal promotion.

Ann one CPU thread, <=420 s, peak <=6 GiB. No inference reruns after this
independent audit, no new Rio work, no production changes.

## 22:36 UTC: failed arithmetic audit, before any L3.21c readout

The second full inference reproduced L3.21b exactly (including all estimates
and fingerprints). The auxiliary audit then exited 1 in study at the combined
positivity/worst-case integer check. No auxiliary results were returned.
The error did not prove overflow and did not distinguish the two guards.
Weights are in memory only. Keep the failure, code digests and original lock.
One explicitly **post-failure** diagnostic recovery is allowed here to finish
the interrupted calculation. This is not an unchanged first attempt, an
additional statistical replicate, or permission to reroll a result. Require
the exact same L3.21b digest again. Do not repeat after this recovery.

Keep positivity mandatory. If max(A) max(D) 64 exceeds signed 64-bit, use
three base-32768 blocks with proved safe dot products and arbitrary-precision
recombination. If actual sums exceed int64 use their per-query order and exact
tie groups. Keep all controls, the same source, precision, deadline, colexical
definition, independent aligned-score audit and reporting plan. No new contrasts.
