#!/usr/bin/env bash
set -euo pipefail

RUN=${RUN:-/home/huoju/leask/runs/m96-k512-checkpoint-interp-v0}
REPO=${REPO:-/home/huoju/leask/psql_bm25s_sae}
CORPUS=${CORPUS:-/home/huoju/leask/data/psql_bm25s_sae_m81/large-stage-a-v0-stable}
DENSE=${DENSE:-/home/huoju/leask/data/psql_bm25s_sae_m81/dense-cache-v0-stable-sharded}
BASE=${BASE:-/home/huoju/leask/runs/m94-k512-from768-teacher015/m80_sparse_sae.best.pt}
TARGET=${TARGET:-/home/huoju/leask/runs/m94-k512-from768-teacher025/m80_sparse_sae.best.pt}
IMG=${IMG:-leask/psql-bm25s-sae:pytorch26.03-aim}

mkdir -p "$RUN"
cd "$REPO"

DENSE_ARGS=()
for dense_dir in "$DENSE"/documents/shard* "$DENSE"/queries/shard*; do
    DENSE_ARGS+=(--dense-cache-dir "$dense_dir")
done

interpolate() {
    local out="$RUN/checkpoints"
    rm -rf "$out"
    mkdir -p "$out"

    docker run --rm --gpus all --ipc=host --user "$(id -u):$(id -g)" \
        -v "$REPO:/workspace" \
        -v /home/huoju/leask/runs:/home/huoju/leask/runs \
        -e PYTHONPATH=/workspace/scripts \
        -w /workspace "$IMG" \
        python3 scripts/research_sae_checkpoint_interpolate.py \
            --base-checkpoint "$BASE" \
            --target-checkpoint "$TARGET" \
            --output-dir "$out" \
            --alpha 0.05 \
            --alpha 0.10 \
            --alpha 0.15 \
            --alpha 0.20 \
            --alpha 0.25 \
            --alpha 0.30 \
            --alpha 0.35 \
            --alpha 0.40 \
            --alpha 0.45 \
            --alpha 0.50 \
        2>&1 | tee "$RUN/interpolate.log"
}

calibrate_one() {
    local name="$1"
    local checkpoint="$RUN/checkpoints/$name.pt"
    local out="$RUN/calibration-$name"

    echo "CALIBRATE $name $(date -u +%FT%TZ)"
    rm -rf "$out"
    mkdir -p "$out"

    docker run --rm --gpus all --ipc=host --user "$(id -u):$(id -g)" \
        -v "$REPO:/workspace" \
        -v /home/huoju/leask/data:/home/huoju/leask/data \
        -v /home/huoju/leask/runs:/home/huoju/leask/runs \
        -v /home/huoju/leask/aim:/workspace/leask/aim \
        -e PYTHONPATH=/workspace/scripts \
        -w /workspace "$IMG" \
        python3 scripts/research_sae_cache_calibration_grid.py \
            --corpus-dir "$CORPUS" \
            --sparse-checkpoint "$checkpoint" \
            "${DENSE_ARGS[@]}" \
            --output-dir "$out" \
            --candidate-batch-rows 8 \
            --device cuda \
            --config baseline:0,0,0,0 \
            --config overp002:0,0.02,0,0 \
            --config overp004:0,0.04,0,0 \
            --config overp006:0,0.06,0,0 \
            --config overp008:0,0.08,0,0 \
            --config overp010:0,0.10,0,0 \
            --config rawm001_overp008:-0.001,0.08,0,0 \
            --config rawm001_overp010:-0.001,0.10,0,0 \
            --aim-repo /workspace/leask/aim \
            --aim-experiment sae-m96 \
            --aim-run-name "$name-calibration" \
            --aim-tags m96 spark k512 checkpoint-interp calibration \
            --aim-no-terminal-logs \
        2>&1 | tee "$RUN/$name.calibration.log"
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
        beir = result["by_family_tax"].get(
            "beir15_current_eval_surface",
            {},
        )
        broad = result["by_family_tax"].get(
            "broad_generated_query_surface",
            {},
        )
        large = result["by_family_tax"].get(
            "large_supervised_split_surface",
            {},
        )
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

for row in sorted(rows, key=lambda item: (not item[0], item[1]))[:60]:
    print(row)
PY
}

{
    echo "START m96 k512 checkpoint interpolation $(date -u +%FT%TZ)"
    interpolate
    for name in \
        interp_alpha_0.05 \
        interp_alpha_0.10 \
        interp_alpha_0.15 \
        interp_alpha_0.20 \
        interp_alpha_0.25 \
        interp_alpha_0.30 \
        interp_alpha_0.35 \
        interp_alpha_0.40 \
        interp_alpha_0.45 \
        interp_alpha_0.50
    do
        calibrate_one "$name"
    done
    summarize
    echo "DONE m96 k512 checkpoint interpolation $(date -u +%FT%TZ)"
} | tee "$RUN/driver.log"
