# BM25v Branch-Versus-Main Harness

Status: Phase 0 orchestration smoke complete

Branch: `bm25v`

## Scope

This report records the branch-versus-`main` comparison runner for BM25v
benchmark work.

Implemented entry point:

- `scripts/benchmark_bm25v_compare_main.py`

The runner currently:

- resolves a baseline ref and candidate ref;
- can create detached worktrees for each ref;
- can run an optional install command inside each worktree;
- runs `scripts/benchmark_bm25v_postgres.py` once per side;
- stores per-side raw JSON and stdout;
- emits a compact comparison JSON with latency ratios and quality deltas.

This is the guardrail that prevents BM25v work from quietly regressing the
existing PostgreSQL benchmark path while new fusion ideas are being tested.

## Usage

Orchestration smoke, using the currently installed PostgreSQL extension for
both sides:

```bash
python3 scripts/benchmark_bm25v_compare_main.py \
  --docs 100 \
  --candidate-ks 10 \
  --repeats 1 \
  --output /tmp/bm25v_compare_smoke.json \
  --output-dir /tmp/bm25v_compare_smoke
```

Extension-level comparison, installing each ref before its side runs:

```bash
python3 scripts/benchmark_bm25v_compare_main.py \
  --main-ref main \
  --branch-ref HEAD \
  --install-command 'make clean && make install' \
  --docs 1000 \
  --vector-source pgvector-exact \
  --candidate-ks 10,50 \
  --repeats 3
```

When `vchord` is installed, use `--vector-source vectorchord-rq` to compare
the VectorChord source against the branch's exact oracle output.

The install-command mode is the intended mode for real branch-vs-main
performance gating. The no-install mode only validates orchestration and JSON
comparison logic.

## Smoke Result

No-install smoke result:

- baseline ref: `main`
- candidate ref: `HEAD`
- documents: `100`
- candidate windows: `10`
- repeats: `1`
- vector source: `sql-array`
- install command: none

Observed comparison:

| candidate_k | path | latency ratio | recall delta | NDCG delta |
| ---: | --- | ---: | ---: | ---: |
| `10` | BM25 fusion | `1.0766` | `0.0000` | `0.0000` |
| `10` | hybrid score-minmax | `0.8978` | `0.0000` | `0.0000` |

Because no install command was provided, both sides used the same currently
installed extension. The equal quality numbers are expected. This smoke only
proves that the comparison machinery works.

## Next Step

Use install-command mode for real extension-level comparisons when BM25v starts
changing executable extension code. For the current design branch, the next
research step is to measure the VectorChord-backed vector source on a host
where `vchord` is installed.
The runner already supports `--vector-source pgvector-exact`, which should be
used as the exact dense-vector control when VectorChord ANN recall is evaluated.
It also accepts `--vector-source vectorchord-rq` for environments with the
`vchord` extension installed.
