# SAE M21 Runtime Evidence-Atom Mainline Report

Date: 2026-05-17

## Decision

M21 is now centered on the source-blind evidence-atom payload family:

```text
EATMH001 full doc-row payload
EATMH002 compact doc-row payload
```

The canonical runtime SQL contract is:

```text
psql_bm25s_evidence_atom_query_by_id(
    generation_table,
    generation_id,
    query_atoms[],
    query_weights[],
    k,
    doc_tids
)
```

`UBMXM001` remains useful as a source-aware embedded-query research/control
payload, but it is not the mainline API for the next engineering phase.

## Implemented Harness

The new M21 harness is:

```text
scripts/research_sae_m21_runtime_evidence_atom_parity.py
```

It builds `EATMH001/EATMH002` payloads, emits runtime query atom arrays from
the existing query atom builder, and compares:

```text
Python EvidencePayload.query
standalone C evidence payload reader
PostgreSQL psql_bm25s_evidence_atom_query_by_id
```

The report includes:

- top-k parity;
- tie-tolerated parity;
- score delta;
- candidate docs;
- candidate postings;
- rerank doc terms;
- memory bytes;
- generation cache hits.

The runner defaults to the local full15 root:

```text
/Volumes/Betty/Tmp/psql_bm25s_sae_beir15_shared
```

It can also be run against smaller dataset subsets for smoke checks.

## Smoke Result

Command:

```bash
PYTHONPATH=scripts python3 \
  scripts/research_sae_m21_runtime_evidence_atom_parity.py \
  --datasets scifact \
  --max-queries 2 \
  --output-dir /Volumes/Betty/Tmp/psql_bm25s_sae_reports/m21-runtime-evidence-smoke \
  --temp-postgres
```

Result:

```text
Python/C/PG parity smoke passed
```

Smoke output:

| Payload | PG strict exact | PG tied exact | PG mean ms | Candidate docs | Candidate postings | Rerank terms | Cache hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `head16` | 1.0000 | 1.0000 | 3.2557 | 669.0000 | 952.0000 | 123261.0000 | 1 |
| `head16_doc128` | 1.0000 | 1.0000 | 1.6604 | 669.0000 | 952.0000 | 85415.0000 | 1 |

The existing PostgreSQL regression smoke also passed:

```bash
PYTHONPATH=scripts python3 \
  scripts/test_research_sae_evidence_atom_pg_generation.py \
  --temp-postgres \
  --library ./psql_bm25s.dylib
```

Result:

```text
PostgreSQL EATMH001/EATMH002 evidence-atom smoke passed
```

## M20 Real-Corpus Position

The existing M20 efficiency runner remains the correct path for real
arxiv/pubmed/commons artifacts:

```text
scripts/research_sae_m20_efficiency_matrix.py
```

Until qrels or defensible proxy-qrels exist, real-corpus output must stay
efficiency-only:

```text
quality_claim_allowed = false
```

The next M20 work is data preparation, not a new ranking claim.

## M26 Side Track

The new M26 simulation runner is:

```text
scripts/research_sae_m26_dynamic_budget_sim.py
```

It implements post-hoc adaptive query/doc/head budget simulation over existing
artifacts. It does not train a model.

Smoke command:

```bash
PYTHONPATH=scripts python3 \
  scripts/research_sae_m26_dynamic_budget_sim.py \
  --datasets scifact \
  --max-queries 2 \
  --output-dir /Volumes/Betty/Tmp/psql_bm25s_sae_reports/m26-dynamic-budget-smoke
```

Result:

```text
dynamic budget simulation smoke passed
```

The smoke is not a quality conclusion. It only validates that the side-track
runner can generate quality/cost rows before any expensive adaptive-k training.

## Next Commands

Full M21 benchmark:

```bash
PYTHONPATH=scripts python3 \
  scripts/research_sae_m21_runtime_evidence_atom_parity.py \
  --output-dir /Volumes/Betty/Tmp/psql_bm25s_sae_reports/m21-runtime-evidence-full15 \
  --temp-postgres
```

Full M26 simulation without the exhaustive fixed sweep:

```bash
PYTHONPATH=scripts python3 \
  scripts/research_sae_m26_dynamic_budget_sim.py \
  --output-dir /Volumes/Betty/Tmp/psql_bm25s_sae_reports/m26-dynamic-budget-full15
```

Full M26 fixed sweep, expected to be more expensive:

```bash
PYTHONPATH=scripts python3 \
  scripts/research_sae_m26_dynamic_budget_sim.py \
  --fixed-sweep \
  --output-dir /Volumes/Betty/Tmp/psql_bm25s_sae_reports/m26-dynamic-budget-full15-sweep
```
