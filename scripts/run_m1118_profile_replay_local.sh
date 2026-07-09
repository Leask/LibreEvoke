#!/usr/bin/env bash

set -euo pipefail

EXPORT_ROOT=${EXPORT_ROOT:-/Volumes/Betty/Tmp/ii42-m1000/m1118-shared5-profile-export-v1}
RANKINGS_DIR=${RANKINGS_DIR:-$EXPORT_ROOT/rankings}
OUT_PREFIX=${OUT_PREFIX:-ii42-m1118-shared5}

candidate_glob="$RANKINGS_DIR/*_candidate_scores.jsonl"
query_glob="$RANKINGS_DIR/*_queries.jsonl"

python3 scripts/audit_m1110_candidate_score_profile_replay.py \
    --candidate-glob "$candidate_glob" \
    --query-glob "$query_glob" \
    --output-json "$OUT_PREFIX-profile-replay.json" \
    --output-md "$OUT_PREFIX-profile-replay-report.md"

python3 scripts/audit_m1114_boundary_trace_profile_oracle.py \
    --candidate-glob "$candidate_glob" \
    --query-glob "$query_glob" \
    --output-json "$OUT_PREFIX-boundary-trace-profile-oracle.json" \
    --output-md "$OUT_PREFIX-boundary-trace-profile-oracle-report.md"

python3 scripts/train_m1115_rank_geometry_profile_selector.py \
    --candidate-glob "$candidate_glob" \
    --query-glob "$query_glob" \
    --output-json "$OUT_PREFIX-rank-geometry-profile-selector.json" \
    --output-md "$OUT_PREFIX-rank-geometry-profile-selector-report.md"

python3 scripts/audit_m1116_rank_geometry_lodo.py \
    --candidate-glob "$candidate_glob" \
    --query-glob "$query_glob" \
    --output-json "$OUT_PREFIX-rank-geometry-lodo.json" \
    --output-md "$OUT_PREFIX-rank-geometry-lodo-report.md"

python3 scripts/audit_m1117_base_alt_blend_replay.py \
    --candidate-glob "$candidate_glob" \
    --query-glob "$query_glob" \
    --output-json "$OUT_PREFIX-base-alt-blend-replay.json" \
    --output-md "$OUT_PREFIX-base-alt-blend-replay-report.md"
