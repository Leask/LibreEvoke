# L1.214: can local transfers respect both preferences?

Use only the 718 L1.211 TRAIN episodes, L1.212 certified upper bounds,
and L1.213 global mixtures. Replay the first 16 episodes separately
per market. This measures opportunity with known targets, not a model.
The budget is an upper bound, not forced use as in the L1.213 fan.
Do not infer that the difference is from localization alone.

Each quantum moves from i to j. Classify by the changes to both
private preference margins (human signs on the private sources):

* distinct: at least one source response changes in either direction;
* any: at least one source strictly improves;
* veto: at least one strictly improves and neither is made worse.

For a privileged target, maximize its correct-direction margin
under the same integer capacities and movement cap. Allow identity.
Only consider strictly positive target gains; all other edges can be
removed without worsening the optimum. Bound donor and receiver
capacities separately, with gross movement limited before netting.
Opposite flows at one slot cancel on storage; do not require their
net shortcut to be an allowed edge. This is an optimistic transfer
model, not per-slot independent predictions.

Save exact integer primal and dual certificates for every solve.
For any and veto, repeat for all four possible sign combinations.
Average strict joint and side repair counts over the independent
Cartesian sign assignments, never average margins then threshold.
Only optimize sides that start wrong or tied and are grid-repairable.

Compare the local veto envelope to the L1.213 human nonnegative
envelope and to sign-averaged local veto. Only if human veto has
strictly more joint repairs than both, per market, try a target-blind
veto selector. Otherwise report whether the shortfall is in structural
reach or sign specificity. A target-aware optimum is not training
supervision for validation and does not allow opening a new panel.
