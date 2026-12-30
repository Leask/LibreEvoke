# L3.0x: shared evidence or shared dependence?

[Concentration bounds](../l3-0-concentration.zh.md) ·
[Historical reversals](../l1-211-separate.zh.md) ·
[Multi-question supply](../l2-51-supply.zh.md) ·
[TRAIN protocol](l3-0-t2.md)

Before any additional graph inspection, use only the exact three cached
files of t3002/u3001. No scores, no new corpus, no raw IDs in output,
no new labels, no model fitting or inference. No split assignment.
This is a TRAIN supply decision. No confirmation or replication claim.

1. Reproduce u3001 on all TRAIN, including non-target bridges. Reconcile
   sizes, squared mass, singletons and runner-up bounds for the original
   primary and clean triple (0,2,3) cohorts. Count positive-bearing and
   negative-only document reuse separately, never equate unjudged with 0.
2. The 8,517 clean triples connected through exact PID alone precede most
   of the observed concentration. On this fixed PID component, quantify
   all topics, shared documents, co-labeled grades and max degree. Is
   a single document necessary to connect a majority? For *each* shared
   PID measure the largest remaining block of target queries if that
   one vertex were absent. Flag a single bottleneck if the minimum is
   at most half the original. Also count largest block when connecting
   only through direct target-to-target PID reuse. If that block is at
   most half, non-target bridges matter. These are diagnostics, not
   ways to redefine isolation or to delete any edge in the real graph.
   Test weighted low-link against exhaustive deletion on small graphs.
3. Separately, how much genuine opposite ordering is available? Count
   two different normalized TRAIN queries preferring opposite orders
   of exactly the same two PIDs. Require both sides explicitly graded
   2/3 vs 0 (coarse) or both graded 3 vs 2 (fine), never mix the two
   contrasts. Exclude direct mixed or empty inputs as in u3001. Use
   all clean TRAIN topics, not only triples. Count reversed PID pairs,
   participating questions and distinct connected groups; combinations
   of queries are not units. As a looser diagnostic count single PIDs
   receiving both levels across queries. Reuse [L2.51](l2-51-supply.md)'s
   256-group scale screen for each contrast, as a necessary condition
   for a sizeable auxiliary stream, NOT evidence that a reversal loss
   improves retrieval. Do not pool the two. If below, keep the graded
   within-query signal; do not manufacture query swaps as negatives.
4. Starting from the full original PID + full + prefix graph, add
   normalized query character 5-gram set Jaccard >= .90 (L3.0s).
   Short queries can have zero or very few grams. Then also connect
   exact nonempty Unicode alphanumeric compact forms, then a conservative
   sensitivity: single insertion, deletion or substitution on the compact
   forms, both lengths >=8. No transpositions. These are possible leakage
   links, not evidence of equivalent intent. Recompute both cohorts after
   each step. Require squared mass never to fall, and group count not to
   rise. Count reversal groups before and after these possible links.
   This is NOT an audit of near-duplicate passages or cross-source
   isolation. Further merging cannot rescue an inadequate group count.
5. One private Rio L3 supply writer with CPU affinity 1, no GPU, <=6 GiB
   address space, <=600 CPU seconds, <=900 wall seconds. Require 16 GiB
   free disk and available memory. Validate original receipts, train
   hashes, collection identity, package and all bounds. Stop on error;
   no automatic retries. Offline aggregate receipt if ClearML unavailable.
