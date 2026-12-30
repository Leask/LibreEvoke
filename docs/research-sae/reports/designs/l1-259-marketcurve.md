# L1.259: remove the market change without moving the scoring target

Use L1.258 unchanged. Fix the L1.211 TRAIN probes at 314 ES and
404 JP reversal groups throughout. L1.244 excluded their endpoint
queries and product components even within the same site. Replay
each source prefix (32, 256, 2048 queries, same list order; these
are equal query counts, not equal numbers of annotated products)
against BOTH fixed targets. Do not change the training loss,
movement, controls, zero point, or orientation after scoring.

Use only source IDs and the two teacher responses to fit. Compile
one model per source and size before evaluating either target.
Run the 32-prefix fixture first and require exact replay of its
full outputs. At 2048 require exact dual, offsets, cross-market
signals, actions and all W/P/private counts from L1.258.
Report the full control table, non-null slots, repairs and losses.
For direction diagnose the mean signed change of the shared margin
as a fraction of the exact maximum legal transfer on that comparison.
Zero available change counts zero. No substitution for actual ranking.

At 2048 require the same-site primary to beat every local control
and the matched foreign primary on BOTH W and P on each target.
Require no private loss versus unchanged, raw and the matched foreign
primary. Also require both W and P to exceed the same-site 32 result.
Do not pick the best size. Call this a market-specific signal only
if both targets pass. It is neither general retention nor confirmation.
If not, stop expanding this atom table. US FIT and L1.22 remain closed.
