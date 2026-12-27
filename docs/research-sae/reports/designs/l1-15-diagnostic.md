# L1.15 diagnostic: repeating assignments and separating regret

After [the primary screen](l1-15-exchange.md) failed. No new threshold,
student, retrieval split or promotion. Evaluate the direct policy only.

1. Freeze the original gates, candidates, tie priority and FP16 semantics.
   Repeat the same FIT assignment protocol with seeds 11520..11531.
   Regenerate the response permutation per query per assignment within
   the same token to assess null sensitivity. One independent random
   legal action per decision as before. Select and persist ALL these
   moves before evaluating the diagnostic repetitions. This is not a
   new corpus. Check direction, intervals and pooled counts separately.
2. Bound headroom on the original panel. For each side independently,
   allow either no-op or any legal candidate, using B outcomes. This
   optimistic bound can choose different actions for one query across
   different opponents. Also allow only no-op or the actual A-proposed
   action on each side, first unrestricted then gated. Attribute missed
   attainable wins to proposal, gate or failure to veto a harmful action.
   Count lost baseline wins separately. These are not deployable scores.
3. Count repeated rescues and damage by identical reversal, and report
   disjoint evidence strata on individual sides. For the strict gate,
   assign the saved side-level action a cost of losing one existing
   win vs rescuing one previous loss. Show the break-even cost ratio;
   do not fit an operating threshold on these results.
