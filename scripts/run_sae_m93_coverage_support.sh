#!/usr/bin/env bash
set -euo pipefail

RUN=${RUN:-/home/huoju/leask/runs/m93-coverage-support-v0}
REPO=${REPO:-/home/huoju/leask/psql_bm25s_sae}
CORPUS=${CORPUS:-/home/huoju/leask/data/psql_bm25s_sae_m81/large-stage-a-v0-stable}
DENSE=${DENSE:-/home/huoju/leask/data/psql_bm25s_sae_m81/dense-cache-v0-stable-sharded}
DENSE_CKPT=${DENSE_CKPT:-/home/huoju/leask/runs/m80-a1-snowflake-last2-truncate768-lr5e6-e2-savebest/trainable_dense_student.best.pt}
M90=${M90:-/home/huoju/leask/runs/m90-k1024-checkpoint-interp-v0/checkpoints/interp_alpha_0.35.pt}
IMG=${IMG:-leask/psql-bm25s-sae:pytorch26.03-aim}

mkdir -p "$RUN"
cd "$REPO"

DENSE_ARGS=()
for dense_dir in "$DENSE"/documents/shard* "$DENSE"/queries/shard*; do
    DENSE_ARGS+=(--dense-cache-dir "$dense_dir")
done

run_one() {
    local name="$1"
    local active="$2"
    local teacher_weight="$3"
    local out="/home/huoju/leask/runs/$name"

    echo "START $name active=$active teacher=$teacher_weight $(date -u +%FT%TZ)"
    rm -rf "$out.tmp" "$out"

    docker run --rm --gpus all --ipc=host --user "$(id -u):$(id -g)" \
        -v "$REPO:/workspace" \
        -v /home/huoju/leask/data:/home/huoju/leask/data \
        -v /home/huoju/leask/runs:/home/huoju/leask/runs \
        -v /home/huoju/leask/aim:/workspace/leask/aim \
        -e PYTHONPATH=/workspace/scripts \
        -w /workspace "$IMG" \
        python3 scripts/research_sae_m80_sparse_preservation.py \
            --corpus-dir "$CORPUS" \
            --dense-checkpoint "$DENSE_CKPT" \
            "${DENSE_ARGS[@]}" \
            --output-dir "$out.tmp" \
            --latent-dims 8192 \
            --active-dims "$active" \
            --sparse-checkpoint "$M90" \
            --sparse-teacher-checkpoint "$M90" \
            --sparse-teacher-weight "$teacher_weight" \
            --eval-every-epoch 1 \
            --selection-metric stage_a_closure_gate \
            --select-best-eval \
            --device cuda \
            --candidate-sampling sequential \
            --max-text-records 120000 \
            --epochs 8 \
            --batch-size 384 \
            --candidate-batch-rows 8 \
            --learning-rate 2e-4 \
            --candidate-kl-weight 4.0 \
            --pairwise-rank-weight 0.5 \
            --reconstruction-weight 0.25 \
            --aim-repo /workspace/leask/aim \
            --aim-experiment sae-m93 \
            --aim-run-name "$name" \
            --aim-tags m93 spark coverage-support "k$active" "teacher$teacher_weight" \
            --aim-no-terminal-logs \
        2>&1 | tee "$RUN/$name.train.log"
    mv "$out.tmp" "$out"

    local cal="$RUN/calibration-$name"
    rm -rf "$cal"
    mkdir -p "$cal"
    docker run --rm --gpus all --ipc=host --user "$(id -u):$(id -g)" \
        -v "$REPO:/workspace" \
        -v /home/huoju/leask/data:/home/huoju/leask/data \
        -v /home/huoju/leask/runs:/home/huoju/leask/runs \
        -v /home/huoju/leask/aim:/workspace/leask/aim \
        -e PYTHONPATH=/workspace/scripts \
        -w /workspace "$IMG" \
        python3 scripts/research_sae_cache_calibration_grid.py \
            --corpus-dir "$CORPUS" \
            --sparse-checkpoint "$out/m80_sparse_sae.best.pt" \
            "${DENSE_ARGS[@]}" \
            --output-dir "$cal" \
            --candidate-batch-rows 8 \
            --device cuda \
            --config baseline:0,0,0,0 \
            --config rawp001:0.001,0,0,0 \
            --config rawp003:0.003,0,0,0 \
            --config rawp005:0.005,0,0,0 \
            --config rawm001:-0.001,0,0,0 \
            --config overp002:0,0.02,0,0 \
            --aim-repo /workspace/leask/aim \
            --aim-experiment sae-m93 \
            --aim-run-name "$name-calibration" \
            --aim-tags m93 spark coverage-support calibration "k$active" \
            --aim-no-terminal-logs \
        2>&1 | tee "$RUN/$name.calibration.log"
    echo "DONE $name $(date -u +%FT%TZ)"
}

summarize() {
    python3 - <<PY
import json
import pathlib

root = pathlib.Path("$RUN")
rows = []
for path in sorted(root.glob("calibration-*/metrics.json")):
    run_name = path.parent.name.replace("calibration-", "")
    data = json.loads(path.read_text())
    for result in data["results"]:
        tax = result["overall_tax"]
        miss = (
            max(0.0, -0.006 - tax["recall_at_10"])
            + max(0.0, -0.020 - tax["mrr"])
            + max(0.0, -0.015 - tax["ndcg_at_10"])
        )
        rows.append(
            (
                result["passed"],
                miss,
                run_name,
                result["name"],
                result["failures"],
                tax["recall_at_10"],
                tax["mrr"],
                tax["ndcg_at_10"],
            )
        )

for row in sorted(rows, key=lambda item: (not item[0], item[1]))[:30]:
    print(row)
PY
}

{
    echo "START m93 coverage support $(date -u +%FT%TZ)"
    run_one m93-k640-teacher025 640 0.25
    run_one m93-k640-teacher015 640 0.15
    run_one m93-k768-teacher025 768 0.25
    summarize
    echo "DONE m93 coverage support $(date -u +%FT%TZ)"
} | tee "$RUN/driver.log"

