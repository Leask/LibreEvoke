#!/usr/bin/env bash
set -euo pipefail

RUN=${RUN:-/home/huoju/leask/runs/m94-k768-to-k512-v0}
REPO=${REPO:-/home/huoju/leask/psql_bm25s_sae}
CORPUS=${CORPUS:-/home/huoju/leask/data/psql_bm25s_sae_m81/large-stage-a-v0-stable}
DENSE=${DENSE:-/home/huoju/leask/data/psql_bm25s_sae_m81/dense-cache-v0-stable-sharded}
DENSE_CKPT=${DENSE_CKPT:-/home/huoju/leask/runs/m80-a1-snowflake-last2-truncate768-lr5e6-e2-savebest/trainable_dense_student.best.pt}
M93=${M93:-/home/huoju/leask/runs/m93-k768-teacher025/m80_sparse_sae.best.pt}
IMG=${IMG:-leask/psql-bm25s-sae:pytorch26.03-aim}

mkdir -p "$RUN"
cd "$REPO"

DENSE_ARGS=()
for dense_dir in "$DENSE"/documents/shard* "$DENSE"/queries/shard*; do
    DENSE_ARGS+=(--dense-cache-dir "$dense_dir")
done

run_one() {
    local name="$1"
    local teacher_weight="$2"
    local out="/home/huoju/leask/runs/$name"

    echo "START $name teacher=$teacher_weight $(date -u +%FT%TZ)"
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
            --active-dims 512 \
            --sparse-checkpoint "$M93" \
            --sparse-teacher-checkpoint "$M93" \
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
            --aim-experiment sae-m94 \
            --aim-run-name "$name" \
            --aim-tags m94 spark k512 from-k768 "teacher$teacher_weight" \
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
            --aim-experiment sae-m94 \
            --aim-run-name "$name-calibration" \
            --aim-tags m94 spark k512 from-k768 calibration \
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
        beir = result["by_family_tax"].get("beir15_current_eval_surface", {})
        broad = result["by_family_tax"].get("broad_generated_query_surface", {})
        large = result["by_family_tax"].get("large_supervised_split_surface", {})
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
                beir.get("recall_at_10"),
                broad.get("recall_at_10"),
                large.get("recall_at_10"),
            )
        )

for row in sorted(rows, key=lambda item: (not item[0], item[1]))[:40]:
    print(row)
PY
}

{
    echo "START m94 k768 to k512 $(date -u +%FT%TZ)"
    run_one m94-k512-from768-teacher025 0.25
    run_one m94-k512-from768-teacher015 0.15
    run_one m94-k512-from768-teacher010 0.10
    run_one m94-k512-from768-teacher035 0.35
    summarize
    echo "DONE m94 k768 to k512 $(date -u +%FT%TZ)"
} | tee "$RUN/driver.log"

