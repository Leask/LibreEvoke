# SAE M80-A1 Trainable Dense Student Report

Date: 2026-05-21

Status: trainable SentenceTransformer/Snowflake-backed dense-student entrypoint
implemented and smoke-validated. This is the real M80-A1 training harness, not
yet a promoted Stage-A model.

## Summary

M80-A1 now has a trainer that can run the intended Stage-A dense representation
step:

```text
M80-A0 candidate rows
  -> SentenceTransformer / Snowflake text encoder
  -> projection head
  -> normalized dense query/doc vectors
  -> multi-positive candidate CE
  -> dense-teacher KL
  -> optional embedding-shape distillation
```

The script is:

```text
scripts/research_sae_m80_trainable_dense_student.py
```

It supports:

- `frozen`, `last_n`, and `full` encoder training modes;
- `truncate`, `linear`, and `mlp` projection heads;
- Snowflake query prefix default: `query: `;
- `eager`, `sdpa`, or `flash_attention_2` attention selection;
- default Snowflake-safe config overrides:
  `use_memory_efficient_attention=false` and `unpad_inputs=false`;
- batched candidate rows with variable candidate counts;
- multi-positive candidate CE and dense-teacher KL;
- source-family metrics for collapse/overfit diagnosis.
- `--no-save-checkpoint` for load/smoke runs that should not materialize a
  full 1GB+ model state.
- chunked text encoding via `--encode-batch-size`, which is required because
  each candidate row can contain up to 64 documents.

## Why The Snowflake Override Matters

The first Snowflake local smoke failed before training because the cached
Snowflake remote model code tried to enable memory-efficient attention and
asserted that `xformers` must be installed. That is the wrong default for CPU
or ordinary Mac smoke tests.

The trainer now follows the safer `diffsae-codex` pattern:

```text
if Snowflake and disable_memory_efficient_attention:
    use_memory_efficient_attention = false

if Snowflake and disable_unpad_inputs:
    unpad_inputs = false
```

Spark or other NVIDIA hosts can explicitly choose `flash_attention_2` and
re-enable optimized paths if the container has the required libraries.

## Smoke Runs

### MiniLM trainable-path smoke

Command:

```bash
PYTHONPATH=scripts python3 scripts/research_sae_m80_trainable_dense_student.py \
  --corpus-dir /Volumes/Betty/Tmp/psql_bm25s_sae_m80/neutral-stage-a-smoke-small \
  --output-dir results/sae/m80/trainable-dense-student-minilm-smoke \
  --model-id sentence-transformers/all-MiniLM-L6-v2 \
  --no-trust-remote-code \
  --encoder-train-mode frozen \
  --projection-mode linear \
  --output-dim 128 \
  --epochs 1 \
  --batch-rows 1 \
  --max-train-rows 4 \
  --max-eval-rows 4 \
  --device cpu \
  --no-save-checkpoint
```

Result:

| Metric | Value |
| --- | ---: |
| Train rows | 4 |
| Eval rows | 4 |
| Trainable parameters | 49,280 |
| Recall@10 | 0.5781 |
| MRR | 0.6382 |
| NDCG@10 | 0.6577 |

### Snowflake load/eval smoke

Command:

```bash
PYTHONPATH=scripts python3 scripts/research_sae_m80_trainable_dense_student.py \
  --corpus-dir /Volumes/Betty/Tmp/psql_bm25s_sae_m80/neutral-stage-a-smoke-small \
  --output-dir results/sae/m80/trainable-dense-student-snowflake-load-smoke \
  --model-id Snowflake/snowflake-arctic-embed-m-v2.0 \
  --encoder-train-mode frozen \
  --projection-mode linear \
  --output-dim 256 \
  --epochs 0 \
  --batch-rows 1 \
  --max-train-rows 1 \
  --max-eval-rows 1 \
  --device cpu \
  --no-save-checkpoint
```

Result:

| Metric | Value |
| --- | ---: |
| Train rows | 1 |
| Eval rows | 1 |
| Trainable parameters | 196,864 |
| Recall@10 | 0.3125 |
| MRR | 1.0000 |
| NDCG@10 | 1.0000 |

This only proves the Snowflake entrypoint loads and scores successfully after
the attention config fix. The one-row metric is not a quality claim.

## Next Step

The next meaningful run should be on Spark:

```text
model = Snowflake/snowflake-arctic-embed-m-v2.0
train_mode = last_n
projection = linear or mlp
corpus = /Volumes/Betty/Tmp/psql_bm25s_sae_m80/neutral-stage-a-v0
rows = all available M80-A0 candidate rows first, then scaled source expansion
```

Acceptance evidence for the Spark run must include:

- validation candidate recall/MRR/NDCG;
- source-family deltas;
- teacher-neighborhood overlap;
- checkpoint selected by validation robustness, not final epoch alone;
- follow-up M80-A2 sparse-tax evaluation before any Stage-B ranking work.
