# L1.22: permanent product holdouts after L1.21

Catalog first, without relevance. Use only the US training rows outside
the ESCI small version. Exclude small-version query groups and product
IDs including its test metadata. Block proxy families linked to old
products in the union of old and considered candidate products. Reuse
L1.13 title normalization, color stripping and 0.8 core Jaccard closure.
This is not a guarantee of real SKU independence or of no pretraining
overlap.

Each unit has two distinct queries and 2-8 shared products in B. Select
by overlap length and seeded order, not by preference. Allocate up to
six private A products per query after B is sealed. Queries and all
product families occur in only one unit and no A family occurs in B.
Group units by B size and minimum A support, balance across four panels.
DEV may be used for development. VERIFY and REPEAT are separate
one-look confirmation panels, never training inputs. RESERVE remains
unopened. If the design fails, do not recycle these panels as evidence
of replication. This is a fixed judged-slate test, not full retrieval.

First check the number and distribution of available units. Start with
a small DEV subsample and smoke the exact frozen score and labels. Only
then expand DEV, with a separate algorithm lock before either
confirmation panel. Test general pair ordering and joint correctness
on preference reversals separately, not a pooled proxy or training
loss. Use equal weight per eligible dyad, paired uncertainty by dyad,
report the numbers of wins and harms. No inference-time reranker,
new postings or production changes.
