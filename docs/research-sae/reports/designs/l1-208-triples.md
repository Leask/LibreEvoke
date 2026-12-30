# L1.208: three product witnesses per intent pair

Use only L1.200/201 TRAIN manifests and grades. Require a strict
preference reversal on each of three edges covering six distinct
proxy families for one query pair. Replay the L1.206 priority order;
it does not see the winner's direction. Within a query pair examine
edges in that order, seeking the first edge with a later compatible
two-edge matching. Remove duplicate unordered family edges after their
first occurrence. This finds an exact feasibility answer for that
pair. Across query pairs greedily consume queries and families once.
Do not optimize the packing based on observed quality or reroll it.

Reproduce the L1.206 double census. Replay a 256-pair prefix before
full counts. Track reuse separately against the L1.202 training
prefixes, L1.207 primary episodes and their union. As a sensitivity
count only, repack excluding that union. Never pool the two packs.
All labels were previously available; this is not confirmation.

Keep the prior small mechanism-study floor of 32 primary episodes per
market, not a power claim. Above it, on the full primary pack compare
two sources against one on the same third pair, rotating all three
targets and retaining the query pair as the unit. Below it, leave the
rosters unchanged and audit what limits the available supervision.
