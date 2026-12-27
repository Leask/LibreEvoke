# L1.16 addendum: separate extra mass from a second selected pair

Post-hoc diagnostic after failure of the primary four-pair gate. The
two-pair prefix at a shared upper bound was promising but spent more.
No new model, primary gate change, retuning on B, or held-out split.
Reuse 11600..11607 for identity checks; repeat on 11620..11627 within
the same FIT population. Save all extra A-only policies before replay.

Let F be the first disjoint linear move, S the second, m1 the realized
mass of F, and m2 that of F+S. Compare two controls in both directions:
- At m1: shrink F+S in proportion to grid units, rounding the second
  pair to nearest even grid count. Report any reversion to one pair.
- Amendment before any matched fold completed: the first attempt
  correctly rejected the assumption that every m2 fits a single
  FP16-symmetric pair. Use H=min(m2, second largest grid capacity).
  Preserve F, trim only S to H-m1, and compare against the best
  feasible single at H. When H=m1 keep F exactly. Do not drop any
  cases. Decompose the original difference into spending more with
  one pair, redistributing at H, and using the excess m2-H.

Also score S alone, F-S (same atoms and magnitudes), and F plus a
random legal second pair disjoint from F with the identical moved mass.
No additional action when S is absent. Test the joint indicator contrast
Y(F+S)-Y(F)-Y(S)+Y(0); a useful second action alone need not imply
positive interaction. Report strict dual wins, both weighting schemes,
paired component intervals and influence of extreme components.

No claim of shared-budget synergy unless both matched contrasts survive
the new assignments, both macro and pooled, and reversed/random controls
support a directional effect. Even positive diagnostics require separate
new-query validation. Repetitions do not make FIT independent.
