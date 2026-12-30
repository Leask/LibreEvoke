# L1.61: exchange expensive weak semantic slots for ordered phrase evidence

L1.60 reduced a teacher error without improving human crossed
preferences. Change what can be matched. Keep L1.50 unigram and
original human FIT reference; no teacher, retrieval-time context or
extra pass. Historical FIT block 1 then five blocks. No new labels.
A two-token conjunction adds information about local order absent
from a bag of independent unigram hits.

On either side take distinct adjacent pairs of different original
casefolded word tokens in first appearance order. Select at most 3
query and 8 title pairs and no more than a quarter of active semantic
slots. The feature is a disjoint exact ordered key. Within the
weakest quarter of positive semantic weights replace, per side, the
slots with highest opposing training frequency (ties: smaller weight,
then ID). Preserve other FP16 values. Take unit document phrase
weights and fit one nonnegative FP16-rounded query coefficient using
an ordinary component-balanced logistic with nuisance gain. Score
as a single augmented sparse inner product plus L1.50 lexical.
A zero coefficient is an unused reserved slot, not an active posting.

Controls: L1.50, frozen, deletion alone, same budget with document
pair order reversed and refit, same ordered features added without
deletion (not cost-matched), and joint ordinary/dual-side training
with the same slots. Measure distinct dictionary keys, matched
evidence and sum of DF per distinct query within each evaluation
block separately. This does not measure latency or bytes.

Require positive component and pooled dual wins and net, nonnegative
ordinary changes over L1.50 and frozen, linked non-regression,
and better ordinary and dual than deletion and reverse. Require
semantic-plus-phrase scan estimate not to increase and no additional
slots on either side. If not, compare omission cost against unbudgeted
evidence before considering a different slot allocation.
