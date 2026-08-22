# CQ-3 full PubMed same-root qualification

These SQL fixtures qualify the filtered exact-BMP scorer against one immutable
current-format PubMed root. They intentionally use one physically dispersed
0.6%, 10%, and 50% filter generated from `pmid` so baseline and candidate
binaries see identical TID sets.

Run them only through `scripts/qualify_same_root_binary_ab.py`. The runner uses
a private mount namespace, guards the production postmaster and installed
library, refuses an active index build, and restores the isolated baseline.

The comparison is accepted only when all three filters return 50 hits, every
rank has the same document ordinal and `float8send(score)` bytes, candidate
work remains bounded, and repeated-query memory reaches a plateau. These are
physical qualification fixtures, not application-level Commons predicates;
the full Commons matrix remains a separate CQ-7 gate.
