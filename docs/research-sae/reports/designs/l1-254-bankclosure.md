# L1.254: joint identity audit before document coactivation

No labels, score computation, training or panel reads. Start with
the L1.131 US bank inventory, L1.132 document codes and the first
2,048 ES/JP TRAIN lists per market in L1.244. Check code archive
identity, product and query ID separation, order, normalized query
exclusions and raw identity membership. Pilot 32 queries per bank
and locale before committing to the full joint closure.

Recompute L1.200 components over all three product catalogs using
the pinned L1.22 title/color rule, not restricted to the earlier
US subset. Require exact original ES/JP family IDs and no link to
any US row. Check against the full L1.22 graph by identity only.
Never access verification panel allocations or judgments.

Keep an original bank row only when its entire global component is
US-only, avoids the earlier graph universe and all US small or
non-TRAIN identities, avoids mixed product IDs, and contains exactly
one of the original 16,384 bank entries. Drop every ambiguous copy
symmetrically. Save bit flags and global family numbers in roster
order. Take the first equal number of clean rows per bank with no
replacement or label choice. Require at least 4,096 in each bank.
Never overwrite prior matrices. Any later comparison using these
banks must recompute bank-dependent features if membership changed.
The two references share a data source, not independent replication.
