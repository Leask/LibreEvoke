# L1.226: query-conditioned finite action field

The free-axis global rule failed. Test whether the direction varies
predictably with a query's atom identities. No new corpus, features at
the slot level, neighbor selection or reranking. Use the same source
bank for all destination encodings, without other destination queries.
Use frozen L1.223 TRAIN margins and L1.224 and L1.217 references.
Pilot first 32 episodes of both markets with full source bank, replay
before full fits. No condition selected from destination results.

Each side votes from its own signed margin: contrast the strict
win-minus-loss sign between actual opposite grid actions and require
agreement under reversed tie order. Each active side averages its
signed unit directions. Give each active episode mass one split
equally among its active sides. Zero-signal sides get no mass.

Use L2-normalized weighted Q64 identity vectors x. Fit the weighted
cross-covariance between x and the three-dimensional side average.
At test use the centered query times this fixed matrix as the raw
priority direction with no additive global rule. Zero norm uses
the global direction (or deterministic ID order if even that is zero);
count fallbacks. Only source-bank summaries enter slot features.
Cache all fitted matrices, offsets, target directions and decisions.

Controls: support indicators only, sorted weights without identities,
a fixed vocabulary permutation at test, constant centered offset,
source average alone, balanced whole-episode sign reversals, and
same exposed directions with grid margin signs instead of sign-win
contrasts. Last control tests the implementation: for single sides
the votes must coincide whenever a win comparison changes, so check
that identity rather than require the primary to beat a duplicate.
As a separate real margin control, use signs of all finite differences
with no exposure filter. Keep physical reverse, zero, and all earlier
L1.224 references. Match nonzero movement per query exactly.

Gate on strict W and P gains over every distinct method and no loss
of private correct count vs identity, separately in both directions.
Require nonzero learned covariance and verify exact single-query
replay. Do not count concordant votes or fitted objective as ranking
progress. Do not open confirmation or replication.
