# L3.0: materialize the isolation graph before training

[Scope and pins](l3-0-t2.md) · [Passage protocol](l3-0-passage.md) ·
[Prior limitations](../l3-0-concentration.zh.md) · [Gates](l2-series.md)

Hypothesis: grouping only through judged documents misses connections
through unjudged background. An unjudged near copy may be the bridge
between two independently judged texts even if these do not themselves
satisfy Jaccard >= 0.90. Even without such a bridge it is not safe to mine
a near copy of a held-out passage into a different training fold.

Before this extension require successful z3003, replayed checks and
>=5,000 clean triple components. No other sources, new downloads, models,
rankings, mining, label changes, training, split decisions, DEV or TEST.
Use the same normalization, Jaccard, C++ executable, query variants,
x3001 cohorts and exclusions; keep non-target topics in the graph.
Do not use proximity to transfer a label. The shared training collection
is already pinned and only used on Rio. This is not certification of
source, topic, teacher or student independence.

## Coverage and tests

- In collection order alternate judged documents between A and B. C is
  every remaining document. Keep original collection order within each
  union. Compute full text and 768-character input separately. For each
  view run exactly AB, AC, BC. No run exceeds the verified judged size.
  Each off-diagonal pair belongs to one of these sets, each within-block
  pair to two. Require the two within-block edge sets to match **exactly**
  even though the prefix order can change. Include each edge once per
  view. Include all exact full and prefix aliases, even for short texts.
- AB must reproduce z3003 edge order digests, work counts, same-topic
  grade counts, joins and every subgroup measure, not just match the
  number of components. This replay is needed because z3003 retained
  only aggregate receipts. No encoder runs. Pool edges only after the
  correct views match. Recheck the input bytes and parent chain.
- First test synthetic transitive bridges, singleton and empty roles,
  order changes, diagonal disagreements, loss of an edge, invalid
  parents, and compare small random graphs with direct enumeration.
  On Rio take the first 512 rows of each block and require all six
  pilot joins to match exhaustive sets for both full and clipped text.
  Keep original <512 MiB pilot child cap. Stop at any inconsistency.
- For each primary and clean triple cohort report group/singleton counts,
  two largest masses and squared mass at the z3003 endpoint, after exact
  aliases via C, and after each complete new view. Account separately
  for directly adjacent and transitively attached background. Preserve
  the original count gate (5,000 clean triple components) and flag
  expansion vs z3003 at +1 percentage point in largest triple mass or
  +10% squared mass. Even one union of two judged groups prohibits using
  the judged-only partition as a general training isolation rule.
  If few or no unions, do not claim all overlap has been excluded.

## Private reusable artifact

Store the minimum row ordinal in each component as a little-endian
uint32 array, all query rows in first TRAIN qrel occurrence order, then
all collection rows in source order. Roots at or above the query count
have **no attached query**, not a relevance grade. Bind exact input hashes,
row counts, row-order digests, private artifact hashes and graph code to
the receipt. Save sorted ordinal-only near edges per view for subsequent
audit and replay without another corpus join. Never commit these files.
Verify idempotent root assignments and complete endpoint equality; no
raw IDs, raw text or per-example results in logs or tracked documents.
A subsequent training run must additionally check encoder-specific input
identity and source exclusions; this file is a lower bound on required
links, not a fold assignment or approval for unrestricted mining.

Rio L3, single supply writer, one CPU, CUDA disabled. Require >=16 GiB
free storage and available RAM. Parent <=3 GiB AS, native <=8 GiB AS,
<=3,300 total CPU seconds, <=4,200 wall seconds. Stop if any single join
exceeds 1,000,000 edges; this is an abort, never a truncation rule.
No partial consumption without final success receipt. Keep failures and
an aggregate offline receipt if tracker unavailable.
