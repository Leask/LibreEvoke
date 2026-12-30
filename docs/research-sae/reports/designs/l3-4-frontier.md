# L3.4t: exact sparse readout by prefix thresholds

Offline CPU screen only. No TRAIN query, label, learned matrix, sealed set,
Rio job, change to any frozen reader, production code or selection rule.
This is not a proposal to use a top-k proxy for retrieval or to prune postings.

## Hypothesis and controls

[L3.4p](../l3-4-accum.zh.md) removes much of the semantic accumulation cost.
The common sparse scorer still transposes, tests and partitions all positive
entries of every column. A full prefix with K positive scores lower-bounds
the final Kth score; the threshold only increases. Compare each entry to
the *previous block's own column threshold*. Record all positive counts,
all judged rows (including misses), boundary equality and the strictly higher
scores. Only the last group needs a copy and partition. Before filling, use
zero and do not count ties at zero. Reuse the frozen merge, cutoff, graded
readout and trace functions. Never use this for signed Dense.

Reference: L3.4p producer with unmodified L3.4 readout. Candidate: identical
producer with a checked, single-threaded FP64 compactor. No reductions across
columns. Preserve the exact visit counts. Compare canonical bytes, including
traces, to each other and [L3.4m](../l3-4-load.json). Check prefixes against
a direct positive-score sort with spill, including new ties, rising threshold,
empty support, adjacent doubles and irregular chunks; test trace capacity
above 1000 and reject invalid inputs. One disagreement rejects the candidate.

## Measurement before any selection

Use seed 34073 and the four L3.4m generated cases in order, each in a fresh
process: 2,303,643 rows x 45 columns, 42 generated diagonal heads, Q64,
D192, unchanged seven synthetic judgments. Warm both paths one block.
Measure three alternating pairs per case, reversing initial order on odd
case indices. Include production of scores, validation, rank and trace, exclude
setup and digest comparisons. Report wall, process CPU, producer wall and
peak process RSS. Count submitted values separately from posting work.
Require each case's median paired wall ratio (reference / candidate) >= 1.10,
RSS < 3 GiB and process experiment < 120 s. Expose order sensitivity with
four further readout-only controls on four blocks of 65,536 x 45: increasing,
decreasing, shuffled, all equal. Three alternating pairs each. Reject as a
general replacement if any control's median ratio < 0.90. Do not retune.
Even a pass permits only a separate host parity experiment; no switch here.
Retain failed outcomes. No inference about quality, online speed, actual
TRAIN distribution or Dense cost from the generated workloads.
