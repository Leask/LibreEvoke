# RankStage-L P0 Eval Freeze Report

- Generated at: `2026-07-02T23:32:51.700242+00:00`
- Manifest id: `rankstage-l-eval-daa989a56bf74e3a`
- Git SHA: `unknown`

## Surface Summary

| surface | rows | queries | unique docs | depth ok | split train/val/test | hit cohort | boundary 51-100 | pool miss |
|---|---:|---:|---:|---|---|---:|---:|---:|
| qa_heldout | 5769 | 5769 | 16303 | True | 4559/592/618 | 5146 | 103 | 86 |
| mix_dev_fullold | 10110 | 10110 | 287700 | True | 8118/1031/961 | 9415 | 122 | 113 |

## Input Files

### qa_heldout
- `candidate_rows`: `/home/huoju/leask/runs/ii42-qa-m7-stage2-budgeted-union-v1/candidate_roots/qa_heldout/B800/candidate_rows.jsonl` exists=True symlink=False sha256=`5386586e7620e718d79c4bbc8b339c42aed0a7bc417d5de901ed3a7d69d246c0`
- `candidate_metadata`: `/home/huoju/leask/runs/ii42-qa-m7-stage2-budgeted-union-v1/candidate_roots/qa_heldout/B800/candidate_metadata.jsonl` exists=True symlink=False sha256=`e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`
- `documents`: `/home/huoju/leask/runs/ii42-qa-m7-stage2-budgeted-union-v1/candidate_roots/qa_heldout/B800/documents.jsonl` exists=False symlink=True sha256=`missing`
- `queries`: `/home/huoju/leask/runs/ii42-qa-m7-stage2-budgeted-union-v1/candidate_roots/qa_heldout/B800/queries.jsonl` exists=False symlink=True sha256=`missing`
- `quality_qrels`: `/home/huoju/leask/runs/ii42-qa-m7-stage2-budgeted-union-v1/candidate_roots/qa_heldout/B800/quality_qrels.json` exists=False symlink=True sha256=`missing`
- `summary`: `/home/huoju/leask/runs/ii42-qa-m7-stage2-budgeted-union-v1/candidate_roots/qa_heldout/B800/m130_candidate_rows_summary.json` exists=True symlink=False sha256=`3a778a5a9dc01eed8907f194c5ecfddac4d830933b5b5e2e46f8187b10fa9fa8`

### mix_dev_fullold
- `candidate_rows`: `/home/huoju/leask/runs/ii42-qa-m7-stage2-budgeted-union-v1/candidate_roots/mix_dev_fullold/B800/candidate_rows.jsonl` exists=True symlink=False sha256=`c0cea9ae5ae11dc2f5c6b6e80663fbc11d024b26a3d3f7c17582b06fe4cfeedc`
- `candidate_metadata`: `/home/huoju/leask/runs/ii42-qa-m7-stage2-budgeted-union-v1/candidate_roots/mix_dev_fullold/B800/candidate_metadata.jsonl` exists=True symlink=False sha256=`e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`
- `documents`: `/home/huoju/leask/runs/ii42-qa-m7-stage2-budgeted-union-v1/candidate_roots/mix_dev_fullold/B800/documents.jsonl` exists=False symlink=True sha256=`missing`
- `queries`: `/home/huoju/leask/runs/ii42-qa-m7-stage2-budgeted-union-v1/candidate_roots/mix_dev_fullold/B800/queries.jsonl` exists=False symlink=True sha256=`missing`
- `quality_qrels`: `/home/huoju/leask/runs/ii42-qa-m7-stage2-budgeted-union-v1/candidate_roots/mix_dev_fullold/B800/quality_qrels.json` exists=False symlink=True sha256=`missing`
- `summary`: `/home/huoju/leask/runs/ii42-qa-m7-stage2-budgeted-union-v1/candidate_roots/mix_dev_fullold/B800/m130_candidate_rows_summary.json` exists=True symlink=False sha256=`5fbbf7979d8a37ee81b0d6d85bac389627ee44d9c114ecfa4acdb98d3e0cf399`

## Notes

- Split assignment is deterministic by `sha256(query_id) % 1000`: train < 800, validation < 900, else test.
- Cohorts are derived from the B800/RRF candidate order and positive labels in `candidate_rows.jsonl`.
- Broken `documents.jsonl` / `queries.jsonl` symlinks are recorded but do not block P0/P1 candidate-order evaluation.

