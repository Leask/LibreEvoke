#!/usr/bin/env bash
set -euo pipefail

if (( $# < 9 || ( $# - 4 ) % 5 != 0 )); then
    cat >&2 <<'EOF'
Usage:
  run_p2_semantic_queue_spark.sh WAIT_PID WAIT_MANIFEST WAIT_DATASET WAIT_ROWS \
    DATASET DOCUMENTS QUERIES QRELS EXPECTED_ROWS [DATASET ...]
EOF
    exit 2
fi

wait_pid=$1
wait_manifest=$2
wait_dataset=$3
wait_rows=$4
shift 4

repo=${P2_REPO:-/home/huoju/leask/dev/ii42-m327-work}
run_root=${P2_RUN_ROOT:-/home/huoju/leask/runs/ii42-p2-beir15-native-v1}
default_model_path=/home/huoju/leask/hf_cache/hub/
default_model_path+=models--ibm-granite--granite-embedding-30m-sparse/
default_model_path+=snapshots/ad82b1fd09541c998c8d45045d601c51fdb8a9b7
model_path=${P2_MODEL_PATH:-$default_model_path}
calibration_root=${P2_CALIBRATION_ROOT:-/home/huoju/leask/runs/ii42-m1914-granite-fixed-support-v1/calibration}
python_path=${P2_PYTHON_PATH:-/home/huoju/leask/runs/ii42-m1900-paper-native-learned-sparse-v1/venv/bin/python}
container_image=${P2_CONTAINER_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}

validate_manifest() {
    local manifest=$1
    local dataset=$2
    local expected_rows=$3

    python3 - "$manifest" "$dataset" "$expected_rows" <<'PY'
import json
from pathlib import Path
import sys

path = Path(sys.argv[1])
dataset = sys.argv[2]
expected_rows = int(sys.argv[3])
payload = json.loads(path.read_text(encoding='utf-8'))
if payload.get('contract', {}).get('dataset') != dataset:
    raise SystemExit(f'manifest dataset mismatch: {path}')
shards = payload.get('documents', {}).get('shards', [])
rows = sum(int(shard['row_count']) for shard in shards)
if rows != expected_rows:
    raise SystemExit(
        f'manifest row mismatch: {path}: {rows} != {expected_rows}'
    )
print(
    f'[p2-queue] verified dataset={dataset} rows={rows} '
    f'shards={len(shards)}',
    flush=True,
)
PY
}

echo "[p2-queue] waiting for pid=${wait_pid}" >&2
tail --pid="$wait_pid" -f /dev/null
validate_manifest "$wait_manifest" "$wait_dataset" "$wait_rows"

while (( $# > 0 )); do
    dataset=$1
    documents=$2
    queries=$3
    qrels=$4
    expected_rows=$5
    shift 5

    output_dir="${run_root}/semantic-shards/${dataset}"
    manifest="${output_dir}/manifest.json"
    log="${run_root}/${dataset}-semantic.log"
    if [[ -f "$manifest" ]]; then
        validate_manifest "$manifest" "$dataset" "$expected_rows"
        continue
    fi
    for input in "$documents" "$queries" "$qrels"; do
        if [[ ! -s "$input" ]]; then
            echo "missing queue input: ${input}" >&2
            exit 1
        fi
    done

    echo "[p2-queue] starting dataset=${dataset}" >&2
    command=(
        docker run --rm --gpus all --ipc=host
        --ulimit memlock=-1 --ulimit stack=67108864
        --user "$(id -u):$(id -g)"
        -v /home/huoju/leask:/home/huoju/leask
        -w "$repo"
        "$container_image"
        "$python_path" scripts/prepare_p2_b1125_semantic_shards.py
        --dataset "$dataset"
        --model-path "$model_path"
        --documents "$documents"
        --queries "$queries"
        --qrels "$qrels"
        --calibration-root "$calibration_root"
        --output-dir "$output_dir"
        --document-batch-size 4
        --query-batch-size 16
        --document-shard-size 20000
        --device cuda
        --progress-every 2000
    )
    cd "$repo"
    "${command[@]}" 2>&1 | tee "$log"
    validate_manifest "$manifest" "$dataset" "$expected_rows"
done

echo '[p2-queue] complete' >&2
