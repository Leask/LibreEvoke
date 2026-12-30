# L1.30: title reconstruction as posting supervision

Keep historical FIT only. Original BM25 query and IDF, sparse
semantics, title weights and relative scale are fixed. Keep all
four field windows and the exact L1.29 token vocabulary. Use other
folds' titles as self-supervision without query, relevance, teacher
or opposing intent. For a word present in any metadata field, train
a smoothed probability of appearing in the original title. Compute
coverage on all field words including title hits; at evaluation
make only non-title words eligible.

Use field-presence bits and binned training field document frequency
as the cell prior (20 observations of global title-hit probability).
Within each cell and word add 8 observations of the cell prior.
Hold one document family block out at a time. No feedback from
evaluation. Freeze replacement budget per document to the minimum
of two, floor(original title posting count / 8), and candidate count.
Remove highest training title-DF entries first; identical removals
across arms. Add one posting of unit weight per replacement.
Alternatives: field-cell alone, structured-first then more fields
then rare, random, same-cell shuffled word prediction, deletion
without replacement. No lexical retuning. Count post-change entries,
exact observed query posting lengths within held blocks, and retained
vs lost lexical matches. No database index.

Block 1 then the same five folds. Require component and linked
95% lower bounds positive vs frozen on strict dual success, positive
outside-largest and pooled changes, ordinary retention (-0.50pp on
both lower bounds and pooled), and separation from all cheap controls
before any new verification. More scanned postings must be disclosed,
not hidden by equal document weights. A spurious win from deletion
alone does not demonstrate learned selection.
