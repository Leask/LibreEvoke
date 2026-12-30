# L1.169: one real posting under simultaneous protection

Use only the training side of each historical FIT fold; pilot the
smallest complement (exclude 0), then replay it exactly. Recompute
that fold's lexical plus D384 inner products. Do not import any
held repair labels or groupings. Overlapping complements are not
independent, and counts are never summed.

Fix Q64, document support and lexical scores. Allow one existing
positive document posting to move at most 25% of its current value,
rounded INWARD to finite positive FP16. No document mass constraint.
For an opposing rectangle, a positive posting cannot rescue two
failed sides: they need the same document moved in opposite directions.
When exactly one side fails, consider increasing the winner or
decreasing the loser on each atom hit by that query. For each
action intersect its allowed move with the margins of every strict
correct side in ordinary, agreeing and opposing tasks. A change in
score must preserve at least min(old margin, 1e-12) of every correct
margin. Require a new win by more than 1e-12. These are conservative
numerical witnesses, not a claim about ties in another backend.

Record successive reachability: any hit, enough unprotected relative
range, enough protected range, an actual FP16 action. Use the largest
admissible movement for each atom and sign. Check every successful
action by rescoring its affected keys from the changed sparse row;
verify the protections and both target signs. An action is evaluated
alone, never sum its wins as jointly deployable.

Rebuild the unlimited common document offset graph (L1.167) only on
this training side. Compare individual rescue sets including cases
where even isolated common shift is impossible. Record sensitivity
to allowing half the protected slack per endpoint for future
concurrent moves. For each target grant an oracle the better item
and direction, then take the exact expected success when choosing
uniformly among actual hits on that item (empty means zero).
Only pursue a shared policy if each complement has at least ten
linked groups with real rescues and strictly more than twice this
conditional uniform expectation. This is selection headroom, not
generalization. No model, independent panel or product change.
