# L3.0h: verify connectivity before token preflight

[Input protocol](l3-0-visibility.md) · [Prelocked sampling and budget](../l3-0-visibility-log.zh.md)
· [Producer](l3-0-isolation.md) · [Graph replay](../../../../scripts/l3_isolation_replay.py)
· [Pilot](../../../../scripts/l3_visibility_pilot.py)

**Prerequisites.** Only the authenticated i3002 TRAIN successor, after
successful exit, no writer or failure, verified receipt and binary
readback, and the unchanged z3003 parent. Retain all stages and prelocked
resource limits. Stop if supply drops below 5,000 clean triple groups.
No fold selection, inferred labels, model weights, scores or sealed input.

**Why another check?** A root count and even an exact histogram can miss
a wrong assignment. Four query roots 0,0,2,2 and 0,1,0,1 have identical
group sizes but different ties. Authentic file hashes establish which
output was saved, not that the generating algorithm is correct.

Recompute the original TRAIN query variants from normalized text, in file
order, without the document graph. Keep only actual successful edges in
this independent forest. Reconstruct all qrels and replay the stored
document edges, verifying the alias file byte for byte. Use union by size,
not the original minimum-id union, and canonicalize at comparison time.
Check both cohorts and the all-query count at each cumulative background
step, the union counts, then *every* query and document assignment. Any
mismatch blocks tokenization. This proves connectivity **given** the
stored near edges and original query rules; it does not prove that the
rules capture every semantic near match. No second native similarity join.

The only new private file is query.bin, sorted little-endian uint64 query
ordinal edges (larger ordinal in the high word). Bind to query order,
producer, package, edge count and hash. No text, corpus identifiers,
per-row token data or parameter search. Use only after complete exit.

**Pilot.** First check synthetic edge cases. Use unnormalized, stripped
text for both roles, preserving embedded tabs and original order. Compute
statistics only at the predeclared sizes, with pointwise equality against
both batched tokenizer calls. The largest stage estimates total CPU as
the sum of each role's CPU per item times its corpus count. Report twice
that estimate plus acquisition and graph replay cost, **not** measured
full-corpus cost. Expect about 2-4 CPU minutes for source verification
and graph replay based on x3001. The prior single CPU, 600 CPU seconds,
900 wall seconds and 6 GiB peak RSS limits include replay. A failure stops
this run, never skips a hard record. The full pass needs its own prelock.
