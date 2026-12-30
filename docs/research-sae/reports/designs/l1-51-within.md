# L1.51: isolate whole-product versus within-product weighting

No new fit or held panel. Replay the out-of-block coefficients of
L1.50 ordinary training and its fitted scalar k, and preserve all
score inputs and precision. For a product take its mean learned
multiplier m over all existing lexical title postings weighted by
the original document-side BM25 weights, not just terms in judged
queries. A token's multiplier t decomposes as m * (t/m). Cross
these two factors against k and 1, respectively. Thus k*t/m is the
within-only comparator and m the document-only comparator.
Within-only need not be within the original multiplier bounds; no
clipping except the usual float32 storage. Report the range.
Also permute triples within documents with the original L1.49
fixed permutation and the same coefficients, not a new fit.

Require exact frozen, learned and scalar pooled replay. Decompose
the gain over k in actual human wins and signed net using the
two possible introduction orders, averaged. Include full vs
document-only paired intervals. If the within component dominates
ordinary improvements, study which roles carry it before changing
the semantic encoder. If the average product prior dominates,
do not attribute the result to learning specific matching terms.
