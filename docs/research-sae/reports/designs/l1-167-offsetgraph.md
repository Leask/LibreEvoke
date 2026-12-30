# L1.167: feasibility of a common document shift

Historical cross-fitted live scores only. This is a privileged
diagnostic on already scored FIT rows. No proposal, margin, offset or
target identity may be exported for learning on a held fold. No
independent panels. Replay fold 1 then all five disjoint folds.

Use one unrestricted additive scalar c per document, shared by all
queries. A currently strict human win with margin m>0 is kept iff

    c(loser) - c(winner) < m.

Make a directed edge winner to loser of length m. Keep the tightest
duplicate. Use three nested protection graphs: (1) every currently
correct side of opposing pairs, (2) also every correct side of
agreeing pairs, (3) also all currently correct ordinary comparisons.
Preserve even correct individual sides, not only double wins.

For an unsolved opposing pair with signed margins m1,m2, a common
shift between its two documents is possible in isolation iff their
sum is positive. It then has one failed side with shortfall r>=0,
requiring c(winner)-c(loser)>r. It is individually feasible under
the protection graph iff distance(loser,winner)>r. Distinguish
directly blocked and longer-path-only cases. Classify slack within
1e-10 as borderline and exclude it from constructive claims. All
distances have a finite direct bound from the other intent.

Also exhibit a simultaneous lower bound under all protection edges.
Select one strictly feasible edge per weakly connected component:
largest number of individually feasible rescues on that ordered
document pair, then least shortfall, then loser/winner ID. Let
D be its distance. Use c(v) = (1+r/D)/2 times distance from the
loser capped at D in its component. Zero elsewhere. Check all actual
rankings, including the targeted wins, after addition. Do not persist
the actual offsets. Count all incidental double wins. The lower and
upper bounds are not the joint optimum or the capacity of an encoder.

Report by fold and pooled with and without the largest fold.
If at least half of the isolated rescues remain individually feasible
under full protection and a simultaneous witness exists in both
scopes, investigate how much of the ceiling needs exact identities.
Otherwise focus first on conflicts or intent-dependent encodings.
No tuned threshold or online reranking.
