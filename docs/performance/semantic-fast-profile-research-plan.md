# Semantic Fast Profile Research Plan

Date: 2026-08-27

## Goal

`CSG-SEMANTIC-FAST-1` establishes whether one explicit approximate profile can
make large II42 semantic indexes materially smaller and faster without adding
another index, authority, or maintenance lifecycle.

The profile combines two independent publication transforms:

1. document alpha-mass pruning shortens the authoritative semantic posting
   root and reduces total index bytes;
2. retained-term mass pruning shortens each selected term's derived
   accelerator candidate list and reduces candidate, cluster, and forward-row
   work.

The exact profile remains the default. The fast profile may be promoted only
as an explicit quality-for-cost choice with measured quality limits.

## Evidence Boundary

The fixed document profile `alpha=0.50` is already admitted as a research
candidate. On PubMed 500K it reduced index bytes by 20.03%, p50 by 15.03%, p95
by 14.68%, accelerator references by 42.01%, and forward bytes by 16.64%.
Across shared15 it improved macro latency and retrieval metrics, but NFCorpus
regressed. It therefore cannot become the universal default.

Document-side alpha applied only while deriving accelerator candidates is
closed. On FIQA 20K it left candidate references and opened clusters exactly
unchanged because the later per-term top-64 retention had already removed the
same low-impact occurrences.

The next experiment must act after that top-64 selection. It is not another
document-alpha sweep.

## Mathematical Contract

For selected term `t`, let its retained accelerator list contain positive
impacts sorted in descending order:

```text
c(t, 1) >= c(t, 2) >= ... >= c(t, n), n <= 64
```

For a fixed retained mass `beta`, keep the shortest prefix `m` satisfying:

```text
sum(i=1..m, c(t, i)) >= beta * sum(i=1..n, c(t, i))
```

The derived candidate set is the union of these shortened lists for query
terms selected by the existing accelerator. Candidate documents retain exact
forward-row scoring. The packed posting root remains the fallback authority.

This transform is approximate because a removed candidate may have ranked in
the exact result after contributions from several query terms. It must never
be described as an exact bound or exact top-k proof.

## Implementation Constraints

- Use the existing accelerator directory, generation, WAL, retirement,
  reclamation, and worker publication path.
- Do not add a sidecar index or a second maintenance lifecycle.
- Do not change lexical postings, packed-root authority, CRUD, or semantic
  completion.
- Keep the experiment behind a hidden startup-fixed A/B control.
- Record the retained mass and resulting reference count in benchmark output.
- Preserve deterministic fallback and report fallback rate and tail latency.
- Do not train or change the model in this phase.

## Scale Ladder

### Gate 1: local 20K structural A/B

Compare retained mass `1.0` with one fixed candidate, `0.50`, using the same
binary, fixture, query set, repetitions, and route settings.

Admission requires all of:

- retained references decrease by at least 20%;
- at least one of scored documents or forward bytes decreases by 10%;
- accelerator p50 improves by at least 10%;
- mean O@100 against the exact route drops by no more than 0.01;
- minimum O@100 drops by no more than 0.05;
- no new fallback, cancellation, RSS, or lifecycle failure.

Failure stops this publication transform. Do not tune `beta` on the same
fixture to rescue it.

### Gate 2: Elm medium-root qualification

Only after Gate 1 passes, run a qrels-bearing medium surface on Elm. Require:

- reproducible physical-work and p50/p95 reductions;
- no material macro NDCG@10, MAP@100, Recall@100, or MRR@20 regression;
- no single-row regression larger than the declared fast-profile budget;
- stable hot RSS, cancellation, restart, and accelerator republication.

### Gate 3: interaction test

Run one 2x2 comparison:

| Root document alpha | Accelerator retained mass |
| --- | --- |
| 1.00 | 1.00 |
| 0.50 | 1.00 |
| 1.00 | 0.50 |
| 0.50 | 0.50 |

This determines whether root-size savings and candidate-work savings are
additive, redundant, or harmful together. Do not expand to a parameter grid.

### Gate 4: broad validation

Only an admitted 2x2 candidate proceeds to shared15 and a large-root physical
surface. Report per-row quality, index bytes, retained references, clusters,
scored documents, forward bytes, fallback rate, p50/p95, and RSS.

## Stop Conditions

Stop retained-term mass pruning if any of the following occurs:

- retained references fall but scored documents, forward bytes, and latency
  remain flat;
- candidate quality exceeds the Gate 1 loss budget;
- gains depend on corpus-specific `beta` values;
- the route requires a second artifact lifecycle or backend-sized state;
- a medium-root result does not reproduce the local physical-work reduction.

If the retained-list experiment fails, preserve document alpha `0.50` as the
only admitted approximate index-time profile and move future work to a new
impact-organized posting layout rather than another pruning threshold.

## Completion

The goal is complete when the route is either rejected at a declared gate or
has a same-binary 2x2 report establishing index-size, native-query-cost, and
retrieval-quality effects with one recommended explicit profile.

## Gate 1 Outcome

The retained-term transform was rejected on 2026-08-27. It reduced examined
retained references by 39.9% and owned candidate bytes by 21.0%, but residual
candidate generation remained effectively unchanged. Documents scored fell
only 1.6%, query bytes fell 0.17%, p50 improved only 0.82%, and p95 regressed
9.3%. Mean O@100 declined by 0.001875 and minimum O@100 by 0.03.

The result fails the declared physical-work and latency gates. Gate 2 and the
2x2 interaction test must not run. Document alpha `0.50` remains the only
admitted approximate profile from these two pruning axes. Any next structural
experiment must reduce or reorganize the residual candidate source itself.
