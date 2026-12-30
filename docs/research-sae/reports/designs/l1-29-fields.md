# L1.29: what evidence was absent from the title?

Historical FIT only, same five product-family blocks, no privileged
teacher. Recover exact product IDs using L1.13's raw train ordering
and validate against every title and the frozen lexical vectors. Read
brand, color, bullets and description only for FIT products. No
external requests. Keep text in RAM; persist only aggregate results.

Measure extra query token matches in those fields, using the same
casefold and tokenization, only if absent from the title. Freeze
the inherited query IDF and alpha; clip each field to 2,000 input
characters and strip markup. Each new term can vote at most once
in the union. Report structured fields, prose fields and their union.
Control: each document's combined terms shuffled
by document within the same block (length buckets); independent of
query and preferences. Keep query and original score unchanged.

This is explicitly an added-evidence diagnostic. Count affected
comparisons, correctable cases, new distinct document terms and
emitted term mass. Compare one fixed alpha unit and L1.25 interval
training for an additive coefficient between 0 and 4. Use the same
training budget and ordinary retention across all arms. Block 1
first, then all five if >=5 affected dual comparisons and >=1pp
of dual components potentially recoverable at the coefficient cap.
Always preserve the frozen result. Do not open any new evaluation.
Even good results do not qualify: a subsequent student must work
with equal posting budgets, matched evidence and strong controls.
If missing words cannot plausibly explain ranking errors, do not
spend GPU time encoding long text without a different hypothesis.
