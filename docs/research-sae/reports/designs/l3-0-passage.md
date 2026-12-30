# L3.0z: do passage duplicates change the usable training units?

[TRAIN graph](../l3-0-graph.zh.md) · [Risk](../l3-0-concentration.zh.md) ·
[Conventions](l3-0-text.md) · [Join method, §3](https://archives.iw3c2.org/www2008/papers/pdf/p131-xiaoA.pdf#page=3)

Lock before looking at new text pairs. Only the three hashed TRAIN inputs
and common collection from x3001. No model, score, split, evaluation inputs,
network download or text/individual ID output. This is a development source
for Chinese passage supervision, not an independent product collection.

1. Verify x3001 and replay its primary and clean triple counts at every
   identity stage including compact/edit links. Keep all 258,042 topics,
   including non-target and ambiguous bridges, and all 1,554,600 judged
   PIDs. Unjudged collection background is outside this claim.
2. In that order add edges on (a) normalized full passages, (b) normalized
   first 768 original stripped characters, as in u3001. For each view join
   **all** PID pairs with nonempty 5-codepoint shingle sets and exact
   Jaccard >= 9/10. Short texts retain their existing exact edges.
   These are possible leakage links only. Keep the original cohorts;
   never map labels between PIDs, drop edges, or train on near-pair labels.
3. A common total order and a prefix of floor(n/10)+1 distinct shingles
   are sufficient: the first common shingle for a match is preceded by
   at most n-floor(0.9*n) nonshared items, in fact n-ceil(0.9*n).
   Verify sizes, bucket-overlap upper bound and finally exact intersection
   (19*intersection >= 9*(m+n)). Hash collisions must not drop a match
   or create an edge. Compare with an independent Python set oracle on
   adversarial and seeded random inputs, including deliberate collisions.
4. For each view record edges, effective topic merges, leading and second
   group masses, singletons, squared mass, and a digest over edge indices.
   Also count within-topic pairs with different labels (2/3 vs 0 and
   3 vs 2 separately). Report these, not automatic relabeling. Recheck
   monotone merges, both cohorts, and the >=5,000 clean-triple group
   supply screen of u3001. Flag material expansion if the largest clean
   triple group grows by >=1 percentage point of all clean triples over
   the x3001 endpoint or squared mass grows by >=10%. If either, no
   random split or single pooled precision claim; require whole-component
   transfer diagnostics. Even if neither, never split connected topics;
   this cannot establish independent sources, teacher exposure or power.
5. One supply writer, CUDA disabled, one Rio core, no persistent text
   intermediate. Require 16 GiB free storage and available RAM. Cap native
   address space at 8 GiB and parent at 3 GiB; total CPU <=2,400 seconds,
   wall <=3,000 seconds. Before scaling, check 32,768 judged documents in
   collection order in both views with the same binary, and exhaustively
   compare edges within the first 384 in each view. Require peak native
   resident memory <512 MiB on the pilot, at most 100,000 matched pairs
   per pilot, and linear CPU projection of the native join for both views
   <=1,500 seconds. This is a work screen, not an extrapolated result.
   Fail closed on anomalies or resource limits. No partial conclusions.
   Only aggregate offline receipts if the internal tracker is unavailable.
