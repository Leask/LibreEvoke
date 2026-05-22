#!/usr/bin/env bash
set -euo pipefail

RUN=${RUN:-/home/huoju/leask/runs/m97-stage-a-validation-v0}
REPO=${REPO:-/home/huoju/leask/psql_bm25s_sae}
CORPUS=${CORPUS:-/home/huoju/leask/data/psql_bm25s_sae_m81/large-stage-a-v0-stable}
DENSE=${DENSE:-/home/huoju/leask/data/psql_bm25s_sae_m81/dense-cache-v0-stable-sharded}
IMG=${IMG:-leask/psql-bm25s-sae:pytorch26.03-aim}
RUN_PYTHON_FULLSCAN=${RUN_PYTHON_FULLSCAN:-0}
M20_MAX_QUERIES=${M20_MAX_QUERIES:-20}

M90=${M90:-/home/huoju/leask/runs/m90-k1024-checkpoint-interp-v0/checkpoints/interp_alpha_0.35.pt}
M93=${M93:-/home/huoju/leask/runs/m93-k768-teacher025/m80_sparse_sae.best.pt}
M96=${M96:-/home/huoju/leask/runs/m96-k512-checkpoint-interp-v0/checkpoints/interp_alpha_0.35.pt}

mkdir -p "$RUN"
cd "$REPO"

DENSE_ARGS=()
for dense_dir in "$DENSE"/documents/shard* "$DENSE"/queries/shard*; do
    DENSE_ARGS+=(--dense-cache-dir "$dense_dir")
done

run_docker() {
    docker run --rm --gpus all --ipc=host --user "$(id -u):$(id -g)" \
        -v "$REPO:/workspace" \
        -v /home/huoju/leask/data:/home/huoju/leask/data \
        -v /home/huoju/leask/runs:/home/huoju/leask/runs \
        -v /home/huoju/leask/aim:/workspace/leask/aim \
        -e PYTHONPATH=/workspace/scripts \
        -w /workspace "$IMG" "$@"
}

{
    echo "START m97 stage-a validation $(date -u +%FT%TZ)"
    run_docker python3 scripts/research_sae_m97_stage_a_cost_ranking.py \
        --corpus-dir "$CORPUS" \
        "${DENSE_ARGS[@]}" \
        --output-dir "$RUN" \
        --profile "m90_k1024=$M90" \
        --profile "m93_k768=$M93" \
        --profile "m96_k512=$M96" \
        --split eval \
        --device cuda \
        --batch-size 512 \
        --sae-weights 0.25,0.5,1.0,2.0 \
        --payload-head-size 16

    if [[ "$RUN_PYTHON_FULLSCAN" == "1" ]]; then
        echo "RUN reusable bm25-vs-sae m96 matrix $(date -u +%FT%TZ)"
        run_docker python3 scripts/research_sae_bm25_sae_matrix_report.py \
            --data-root "$RUN/m21_payload_root" \
            --datasets m97_stage_a_eval \
            --run-name m96_k512 \
            --output-dir "$RUN/reusable-bm25-sae-m96" \
            --top-k 100 \
            --repeat 1 \
            --warmup 0 \
            --sae-weight 1.0
    else
        mkdir -p "$RUN/reusable-bm25-sae-m96"
        cat > "$RUN/reusable-bm25-sae-m96/skipped-python-fullscan.md" <<'EOF'
# Skipped Python Full-Posting Scan

M97 already reports candidate-surface BM25/M93/M96 ranking evidence.
The reusable Python full-posting scanner is disabled by default because it
measures a deliberately naive non-product path and can take minutes on this
materialized surface. Set `RUN_PYTHON_FULLSCAN=1` to run it explicitly.
EOF
    fi

    echo "RUN reusable m20 m96 physical matrix $(date -u +%FT%TZ)"
    run_docker python3 scripts/research_sae_m20_efficiency_matrix.py \
        --data-root "$RUN/m21_payload_root" \
        --datasets m97_stage_a_eval \
        --run-name m96_k512 \
        --output-dir "$RUN/reusable-m20-m96" \
        --head-sizes 16 \
        --doc-row-budgets 512 \
        --strategies scan \
        --max-queries "$M20_MAX_QUERIES" \
        --candidate-subset-queries "$M20_MAX_QUERIES" \
        --sae-weight 1.0

    echo "DONE m97 stage-a validation $(date -u +%FT%TZ)"
} | tee "$RUN/driver.log"
