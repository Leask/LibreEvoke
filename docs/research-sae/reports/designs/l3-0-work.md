# L3.0w: what does recovering a lexical key cost?

[Observability pre-registration](l3-0-lex.md) · [Identity](l3-0-text.md).
Pre-registered after v3001 and before full-library counts. The native
simple-query probe is not the P2 SAE compiler. This is an input and
workload audit, not a comparison of learned retrieval systems.

Keep v3001's exact hash-ordered TRAIN questions, all 2,042 common usable
rows, same cyclic control and same 2,303,643 passages, including aliases.
Recheck the binary, corpus SHA and question order; independently reproduce
positive and placebo intersections as well as grade counts before accepting
the workload statistics. Never choose topics, thresholds, weights or
training targets by these outcomes.

1. Hold the document side fixed for PI vs II. Count unique per-document
   incidence of each actual queried term (including absent keys), and
   total doc/term incidences over the corpus. RR is the old segmentation
   alternative, a different index. No vocabulary pruning. These are exact
   DF sums, not compressed bytes, skipped postings or measured latency.
2. For each arm report mean, median and nearest-rank p95 of per-topic
   sum of DF over distinct query keys, zero-support fraction, and fraction
   of touches from keys occurring in at least 1%, 10%, 50% of passages.
   Report aggregate contribution of the most costly 1% of distinct requested
   keys ordered by number of topics times DF. Keep counts only, no words.
   Reconcile topic totals with the term-centric sum. No heldout questions.
3. Hypothesis: additional support is expensive and concentrated.
   Flag the problem for a future single-pass discrimination / cost
   contrast only if II mean and p95 exceed PI, and >=50% of all II
   work is on keys in >=10% of the corpus. Otherwise do not nominate
   high DF based on visibility. Do not mask or discard terms here.
   No actual model scoring before L2.88.
4. One CPU on Rio, same private supply writer lock, no GPU, 3 GiB
   address space, 2,700 CPU seconds, 3,600 seconds wall. Stop on
   mismatched replay, insufficient headroom (<16 GiB disk or RAM),
   or projected scanning CPU time >2,600 seconds at 32,768 passages.
   Store no token strings; report progress every 100,000 passages.
   Offline receipts only if internal monitoring unavailable.
