# L1.211: two private sources versus one on a paired target

Use every packed L1.210 TRAIN episode if the floor passed both
markets. No L1.208 substitution and no new outcome reads. Keep the
frozen SlideOn prompts and FP16 Q64 / at most D384 title setup.
Encode all text independently with targets in manifest order. First
16 episodes per market, replayed exactly inside the full run.

For each question separately, from its four private products form two
unsigned slot responses (first minus second in each pair; item order
is unrelated to the winner). Center each response over the 64 active
slots and normalize to unit Euclidean length. By conservation the
centering changes no direction. Use a zero vector for no signal.
Calculate the L1.207 grid maximizers for the two individual responses
A and B and for A+B, A-B. Trim positive and negative quanta greedily
to the common feasible movement for that query (minimum over the
four, using no labels, peer, target, or scores of the target).
Preserve ties, failures and zero budgets as observations. Never flip
ties using target labels. Check exact stored mass, support, and
per-coordinate symmetric bounds after FP16.

Primary method uses the simultaneous assignment indicated by both
private grades. Reversing both must negate the step exactly. Controls:

* No change. Also reflect the complete supervised step.
* One source only: mean of the two single-source decisions, sampled
  independently per query. Do not pick the better source.
* Exposure-only null: enumerate all four assignments of the private
  preferences independently for each query. Average over the 16 joint
  outcomes, not the average score.
* Native: assign each private pair by the frozen semantic score on
  that pair, preferring the first at zero.

Measure strict double wins W, both wrong, P = W minus both wrong on
the target, and single-side correct counts. Also report the two-source
step's changes on source comparisons. Require strict gains on W and P
versus each control per market, before any student. Report target
episodes untouched by L1.202 and L1.207 separately. No substitution
of the subset for the primary analysis. These are mechanism checks
with known queries, not independent training or generalization proof.
