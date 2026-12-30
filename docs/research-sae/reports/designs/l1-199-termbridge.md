# L1.199: recurring substitutions and off-diagonal term transport

Use only historical FIT TRAIN complements. First exclude block 0
(the smallest TRAIN complement); retain this replay even on failure.
Then enumerate all five complements, not independent trials. Do not
open any other panel. Count distinct query pairs with shared context
and exactly one different token on each side in binary bags. Does
the unordered replacement recur on another link? Also count coverage
for the less restrictive case of one repeated exclusive query word.

Test a broader mechanism on all TRAIN reversals, not just replacements.
Give the two queries signs + and -, respectively. Give the document
winning for that query the same sign. Remove shared words separately
on each side, using existing casefolded word tokens and binary presence.
Then exclude ALL words of both queries from document evidence. Form a
unit outer product of signed query words and remaining signed title
words, or zero when empty. Do not learn verbatim matches. For each
target row, take its dot product with the sum of all other link vectors
(component means averaged within link). Never use target-link votes.
The sign is a directional diagnostic, not a deployable student.
Require all links to be disjoint by query and document ID.

Lexical baseline: sign of the sum of two correctly oriented BM25
margins, absolute tolerance 1e-12. Compare to this sign plus one
equal vote given by the held-link score sign (same tolerance),
taking sign again. A tie earns half. Compare row and hierarchical
link means, and count how many rows have any cross-link coordinate
regardless of cancellation. Against 511 random source-link sign
flips, keep the targets and lexical signals fixed. Seed 119901 plus
excluded block. Require actual gains above zero and the higher
empirical 95th percentile for both weightings, and strictly positive
link gain after removing any single target link's contribution
(without refitting), in all five TRAIN complements. This is a
descriptive screen, not a test of significance. Do not generate
synthetic labels or fit a student on failure.
