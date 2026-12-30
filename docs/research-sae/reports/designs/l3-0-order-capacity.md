# L3.0: how much human preference survives arbitrary document offsets?

2026-12-29 UTC. TRAIN **supply** check, not learning or scoring. No score
files, model, ranking evaluation, data split, or change to the Bengali
run. Before inspecting longer directed cycles, freeze this protocol.

## Why this differs

[Exact reversals](../l3-0-graph.zh.md) on T2 are too rare. [L1.126](../l1-126-cycles.zh.md)
projected features onto a signed cycle space. Signed projection can
implicitly reverse labels. [L1.167](../l1-167-offsetgraph.zh.md) constrained
score shifts given measured scores. Instead count the maximum **nonnegative**
weight of human preferences that can cancel *every* document offset,
irrespective of any model. Not another training projection, subtraction
of a mean query or claim that document priors are harmful.

## Evidence contract

- Only t3002 TRAIN and its fixed u3001 common collection. Recheck hashes,
  role order and f3001 roots. Replay six u3001 alias exclusions independently;
  retain the original roots including every bridge and unjudged competitor.
  No transfer of judgments across similar passages.
- Fix all non-conflicting questions for each view: coarse 2/3 over 0,
  fine 3 over 2, joint 3 over 2 over 0 including transitive comparisons.
  Exclude 1 and unjudged from **contrasts**, not from the corpus. Include
  each distinct ordered human edge within its question exactly once.
  Per eligible question split one unit uniformly over its strict pairs.
  Joint is a sensitivity check, not an extra source of independent data.
- For each view check raw question and pair counts. Reconcile direct
  coarse/fine reversals with x3001 (105/35 pairs, 193/69 questions).
  An edge can carry positive balanced weight only inside a nontrivial
  strongly connected component. Count all such edges, questions, f3001
  roots, weights and largest-root concentration. Report the same after
  excluding the largest contributor, without remaking or splitting groups.
- Maximize sum of edge flows with inflow = outflow at every document
  and 0 <= flow <= equal-question capacity. Collapse parallel edges by
  adding capacities. Any optimum can be split back proportionally.
  Compare the bidirectional-only feasible solution (twice the smaller
  capacity per unordered pair), and also solve after **removing both
  directions of every directly opposed pair** with capacities unchanged.
  This isolates order evidence requiring paths longer than two. The
  difference between optimal and direct weight alone does not do so.
- Independent certificate: sum of capacity times positive part of
  (1 - document potential difference) upper bounds the optimum. Verify
  flow and capacity feasibility within 1e-8, objective gap <= 1e-7 times
  max(1, objective). Cross-check directed components by two algorithms.
  No per-document result leaves memory. Check small graphs by exhaustive
  integral flows, reverse-only, DAG, longer cycle, overlapping cycles,
  duplicates across questions, position permutation and grouped cases.
- Pre-existing 256 distinct group floor still applies to each source.
  Even with enough roots, require at least 1% of eligible question mass
  balanced and no root over 25% of that balance before considering a
  primary source. Necessary planning constraints, not significance or
  performance thresholds. If missed, do not train a cycle-only model or
  open further graph variants. Keep human orders as human orders.
- One idle-priority CPU core on Rio under L3 supply.lock, offline, hidden
  GPU, 6 GiB RSS, 16 GiB minimum free memory and disk, <=480s child.
  Synthetic checks, nested first 32/256/4096 TRAIN rows, then all rows.
  Stop on failed invariants, timeout or an unverified input. No output of
  individual text, scores, identifiers, membership or grades. Archive
  only aggregate counts, certificates and reproduction metadata.
