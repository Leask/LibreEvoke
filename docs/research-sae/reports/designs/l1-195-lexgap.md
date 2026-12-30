# L1.195: is missing lexical contrast a useful training target?

Historical FIT only. Start with block 1, then replay all five blocks.
Use actual opposite strict judgments in canonical order qA,qB,rB,rA.
Partition by the original BM25 from L1.23, not the arm misleadingly
named lexical (a hybrid). R = (qA-qB)+(rB-rA), C = qA*rB-qB*rA.
Zero within 1e-12 of total absolute operands. Distinguish both zero,
only C zero (including a zero row or column), only R zero, neither
zero. These are score ambiguities, not absence of textual evidence.

Replay the frozen L1.182 eligible hybrid including calibrated lexical
scores. Measure baseline W and P, where P=W minus both-wrong. Within
each stratum count protected opposing opportunities on idle products,
from L1.170 fixed inward FP16 25% edits, one posting per item, at
most half the per-endpoint margin to preserve earlier wins on all
three tasks. Count distinct individual reachable rows and links.
Pack each stratum separately with the stationary-peer rule. Recompute
the actual rankings from postings, check every previously correct
side and report within-stratum W/P gains. Do not add independent
oracle assignments. Never feed actions, scores or labels to a learner.

Stop training targeted to lexical ambiguity unless, outside block 0,
the both-zero stratum has simultaneous gains on at least ten linked
groups and improves net direction. Count raw and calibrated overlap
and zero-row/column degeneracy for interpretation only. The gate tests
one protected action family, not feasibility of arbitrary ranking.
