# L1.94: Bridge contextual states to the existing lexical inventory

L1.93 discourages using unconditional discriminability. The next
question is whether a document encoder can recognize a useful word
in its title context, including across different occurrences of a
word, before knowing the query. L1.50 used coarse lexical roles.
L1.68 learned gates at semantic peaks. Do not add postings, new terms,
another query encoder or interactions at query time.

Before any training: reconstruct FIT-only BM25 matches and role IDs
on the original lexical vocabulary, first on the 222 block 1 reversal
documents, then all 44,477. Check the raw mixed lexical contribution
to 1e-10 absolute against FIT and terminal role-weighted scores
against L1.49's implementation for the same L1.50 parameters on
every included row. Retain all document slots including non-matches.

Use the frozen L1.67 document encoder before its SAE projection.
Join token spans to a unique casefolded word occurrence after removing
the prompt; average all unambiguous pieces across occurrences of one
term in the item, no expansion. Drop ambiguous spans from the average;
preserve original slots when unaligned. No label or query in this map.
Require at least 75% of lexical slots and 85% of the query-weighted
lexical mass represented on both runs. Verify persisted features and
source fingerprints before learning. No independent labels.
