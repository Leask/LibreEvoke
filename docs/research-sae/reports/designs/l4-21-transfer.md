# L4.21: does the useful swap transfer?

Before reading frame deltas: only reuse the 143 exposed Perspectrum TRAIN
families of L4.20. Keep the remaining 28, dev/test, F, H, B, Q32/D96, S,
signs and int8 amplitudes untouched. One insertion for one deletion or no-op,
all 2,404 documents, three postings per document. No online cost model,
query-dependent index selection, extra reranker, or product changes.

1. Split the prior score banks into the two original frame blocks. Check
   each sum of isolated effects and work against j62, and S against the
   same full sparse scorer. Frames share judgments; this is a paired
   transfer diagnostic, NOT new labels or independent user traffic.
2. In each source frame, choose at most one edit per document with own
   and net nDCG@10 strictly positive, no broken strict S pair or top-100
   positive exit. Maximize net with ties favoring fewer visits then slot
   order. Repeat requiring non-increasing work per document. Replay the
   exact same edits in the opposite frame, including simultaneous effects;
   report targets surviving, reversing and going quiet, by direction.
   Compare a matched-document least merit sacrifice and uniform legal swap.
   Also match the dropped slot and the source work change when possible.
   Distinguish saving a label from actually preserving gain magnitude.
3. Average both directions and three frozen seeds per family. Use 10,000
   paired bootstrap draws (seed 421) over 96 previously exposed a/b/c
   families. Core f is not evaluation. Proceed to training only for
   positive opposite-frame joint mean in both directions and pooled
   lower bound above zero vs S and vs matched-document random. Otherwise
   localize routing vs rank and stop before student optimization.
4. If supported, lock a separate credit/risk student and budget rules
   before fitting. Rotate a:fb:c, b:fc:a, c:fa:b (held:fit:calibration).
   Use no held requests, outcomes or IDs to construct the serving policy.
   Keep unobserved distinct from harmful. Cost should not erase gain
   targets. Compare with no-op, L4.20 and per-document cost caps on the
   same proposals. Measure actual cost and safety jointly on held frames,
   not sums of independently successful edits.
5. Require nDCG@10 improvement vs S and historical R on all three panels,
   both pooled paired 95% lower limits positive; recall vs S lower limit
   >= -.002; zero new S pair losses, no S top-100 positive exits and no
   visit total/p95 increase per head/panel. Demonstrating allocation
   additionally requires benefit over the corresponding local-cost cap.
   Even a pass only warrants prospective confirmation; no new groups here.
