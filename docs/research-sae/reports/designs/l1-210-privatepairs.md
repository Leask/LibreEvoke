# L1.210: separate source judgments per question

New training-data diagnostic after L1.208 failed its floor. Keep the
951 strict paired L1.201 targets, in the original order. Do not
select targets by their winner or any predictions. Require only the
target pair to be graded by both queries. Supervision for each query
uses two other strict pairs, each rated for that query alone relative
to the other member of the episode. Never label missing entries.

Reconstruct the L1.200 label-free global proxy closure and verify
the prior rosters. Before reading any new grade reserve the families
of ALL L1.201 primary targets and L1.207 primary episodes. Remove any
source family observed by the peer. Read ES and JP train judgments
only at remaining keys. Choose strict pairs by L1.206 fixed hash on
question and ordered product IDs, ignoring orientation. Greedily pack
in prior target order, never reusing a family across episodes. Within
an episode require ten distinct families. Log drops before and after
global packing. Report reuse of L1.202 or L1.207 questions and target
families; these are not fresh tests even without direct overlap.

First process the first 32 targets per market; demand exact replay of
the packed prefix. Require at least 32 fully packed episodes in each
market before any frozen-query test. This does not change the ban on
using the failed repeated-joint roster. Do not score held panels.
