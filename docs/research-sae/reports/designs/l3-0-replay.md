# L3.0 implementation lock: eligibility, attribution and full rescans

[Hypotheses](l3-0-joint.md) · [Reference](l2-88-score.md) ·
[Verifier](../../../../scripts/l3_verify.py) · [Runner](../../../../scripts/l3_joint_run.py)
· [Ledger](../../../../scripts/l3_attribution.py) · [Witness replay](../../../../scripts/l3_frontier.py)

This supplement was fixed before observing L2.88c. It does not admit any
new data, training, selection or evaluation on reserved splits. The only
inputs are the previously specified Bengali development material. Use
the existing verified L2 package from its own directory so its input
paths remain unchanged. Never run from an incomplete directory or an
unverified receipt. Hash the L3 package separately. Use an unused run
name, a single CPU, CUDA disabled, and the same nonblocking L2 GPU lock.
No unattended launch off a partial score file. At 32, 256 and 531
topics require full prefix readback. A failed run preserves its evidence.

## Checks before diagnostic readout

1. Pin an explicitly reviewed d8802 receipt, code map, d8801 parent and
   L2.88a mapping. Use only the document field from the original supply
   to reproduce the clipping flags. Use equal slot IDs for duplicate
   teacher prefixes, not equal scores. Verify the seven table hashes and
   four means, all 21 paired contrasts, wins, losses and intervals.
2. Check the group vector directly, not only derived intervals. A reversal
   of two singleton group IDs preserved the bootstrap quantiles of a
   symmetric synthetic draw set. An initial negative test for intervals
   alone failed to detect this; both group identity and intervals are now
   tested, including a separate changed-membership case.
3. Check every original Q64 row, lexical multiplier, D192 work, original
   Token box membership and strict preference. Use the original addition
   order to replay hybrid scores. The two ledgers must reproduce the
   committed nDCG and recall differences within 1e-12 per topic. Do not
   compare undocumented reranking pools.

## Interpretation fixed before scores

* Token wins above 1e-10 are protected. Token itself must satisfy them
  and have the original total mass and centered-box range. A fixed
  lexical win of 5e-9 is a valid strict witness, not a robust 1e-8 LP
  classification. Keep it in the LP. A control upper bound inconsistent
  with that witness stops the run.
* Before classifying a margin apply a conservative cancellation screen:
  add 64 times float64 epsilon times (constraints + dimensions + 1)
  times (maximum absolute lexical offset + total mass times maximum
  absolute semantic difference) to the 1e-8 threshold. Borderline cases
  become unresolved, never promoted. This is not interval arithmetic.
* Per topic and cutoff, retain the joint solution and also solve each
  challenged positive with **all** protections and only its own new
  rivals. Only the joint solution can count as jointly feasible. Save
  witnesses, dual mixtures, bounds and rescan evidence on the research
  node. No learned parameter is produced.
* Partition positive opportunity mass once per system and constraint
  family. No reciprocal rival for this positive means no attribution,
  even with large credit change or other challenges in that topic.
  A single blocked pair and a within-positive joint conflict are distinct.
  Between-positive conflict requires a blocked union with every positive
  subset feasible. If a sibling itself is blocked, do not blame its
  feasible neighbour. Unresolved cases retain their denominator.
* For feasible unions, gain/flat/harm refer to the full **topic** metric
  after rescoring the same collection, not a per-rival outcome. A gain
  is not the amount of recovered opportunity. Report per-positive credits,
  new rivals entering the cutoff (including ties), signed aggregate change
  and conditional mean changes of both ranking metrics and strict preference.
  No positive gain is implied by the mere presence of a feasible solution.
* Support categories and clipping/prefix flags are overlapping views,
  never additive across partitions. Report original negative mass and net
  separately. Bootstrap the same connected groups in pairs, pooling
  numerator and denominator within each draw; report any zero-denominator
  draws and never replace them. All intervals here are descriptive.
  Category contrasts are not independent tests or training eligibility.

## Stop this mechanism

If the full teacher has no reliable primary advantage, do not use
conditional preference agreement to declare its labels authoritative.
If feasibility improves only for hand-picked witnesses, no new model has
been learned. No more parameter selection on these 531 topics. Decide the
next training contrast only after reviewing the paired full-corpus
reference, attribution, independent data supply and exposure checks.
