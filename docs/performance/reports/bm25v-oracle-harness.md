# BM25v Oracle Harness

Status: Phase 0 smoke complete

Branch: `bm25v`

## Scope

This report records the first executable BM25v benchmark/oracle harness. The
harness is intentionally independent of PostgreSQL so the correctness gate can
run before any BM25v index engine exists.

Implemented entry points:

- `scripts/benchmark_bm25v_oracle.py`
- `scripts/test_bm25v_oracle.py`

The harness currently supports:

- deterministic synthetic fixture;
- local BEIR `corpus.jsonl` / `queries.jsonl` fixture mode;
- exact BM25 scoring over title/body fields;
- deterministic pseudo-vector generation for BEIR rows;
- exact vector scoring by cosine similarity;
- exact weighted fused-score oracle;
- candidate-window simulation;
- filter checks for synthetic queries;
- JSON output with latency and quality sections.

## Why This Matters

BM25v is trying to remove fixed hybrid candidate windows as the correctness
boundary. The first harness proves that the failure mode is measurable:

```text
small candidate windows can miss exact fused top-k rows even when each
individual source looks reasonable.
```

That is the engineering reason to build adaptive frontier expansion later.

## Commands

Smoke tests:

```bash
python3 scripts/test_bm25v_oracle.py
```

Synthetic Tier 0/Tier 1 style run:

```bash
python3 scripts/benchmark_bm25v_oracle.py \
  --docs 5000 \
  --candidate-ks 3,10,50,100 \
  --repeats 10 \
  --output /tmp/bm25v_oracle_5000.json
```

BEIR-jsonl pseudo-vector run:

```bash
python3 scripts/benchmark_bm25v_oracle.py \
  --dataset-mode beir \
  --beir-dataset scifact \
  --docs 1000 \
  --query-limit 20 \
  --candidate-ks 10,50 \
  --repeats 2 \
  --output /tmp/bm25v_oracle_beir_scifact.json
```

## Smoke Results

### Synthetic Fixture

Shape:

- documents: `5000`
- queries: `5`
- repeats: `10`
- candidate windows: `3`, `10`, `50`, `100`

Observed results:

| candidate_k | mean recall@k | mean NDCG@k | queries with misses | mean latency |
| ---: | ---: | ---: | ---: | ---: |
| `3` | `0.02` | `0.5067` | `5/5` | `7.2336 ms` |
| `10` | `0.26` | `0.9179` | `5/5` | `7.1542 ms` |
| `50` | `0.76` | `0.9975` | `3/5` | `7.2687 ms` |
| `100` | `1.00` | `1.0000` | `0/5` | `7.2243 ms` |

Exact oracle latency:

- mean: `10.3933 ms`
- p95: `19.9039 ms`

### BEIR `scifact` Pseudo-Vector Fixture

Shape:

- documents: `1000`
- queries: `20`
- repeats: `2`
- candidate windows: `10`, `50`

Observed results:

| candidate_k | mean recall@k | mean NDCG@k | queries with misses |
| ---: | ---: | ---: | ---: |
| `10` | `0.785` | `0.9882` | `18/20` |
| `50` | `1.000` | `1.0000` | `0/20` |

Exact oracle latency:

- mean: `19.6083 ms`

## Current Limitations

- The BEIR mode uses deterministic pseudo-vectors generated from text hashes.
  It is useful for oracle mechanics, not for external semantic-quality claims.
- PostgreSQL extension execution is not wired into this harness yet.
- The branch-versus-`main` comparison runner is still pending.
- No certified pruning is implemented yet; candidate-window miss detection is
  deliberately approximate-mode analysis.

## Next Step

The next development step is to add a PostgreSQL-backed comparison mode:

- load the same fixture into a temporary database;
- create current `psql_bm25s` indexes;
- run current BM25 and hybrid helpers;
- compare SQL results against this exact fused oracle;
- emit the same JSON quality schema.

After that, the benchmark can become the gate for the Phase 1 exact internal
fusion prototype.
