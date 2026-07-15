#!/usr/bin/env bash
set -euo pipefail

repo=${P2_REPO:-/home/huoju/leask/dev/ii42-m327-work}
data_root=${P2_DATA_ROOT:-/home/huoju/leask/runs/ii42-p2-mteb10-data-v1}
run_root=${P2_RUN_ROOT:-/home/huoju/leask/runs/ii42-p2-mteb10-native-v1}
default_model_path=/home/huoju/leask/hf_cache/hub/
default_model_path+=models--ibm-granite--granite-embedding-30m-sparse/
default_model_path+=snapshots/ad82b1fd09541c998c8d45045d601c51fdb8a9b7
model_path=${P2_MODEL_PATH:-$default_model_path}
calibration_root=${P2_CALIBRATION_ROOT:-/home/huoju/leask/runs/ii42-m1914-granite-fixed-support-v1/calibration}
python_path=${P2_PYTHON_PATH:-/home/huoju/leask/runs/ii42-m1900-paper-native-learned-sparse-v1/venv/bin/python}
container_image=${P2_CONTAINER_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}

tasks=(
    FiQA2018 57638
    TRECCOVID 171332
    ArguAna 8674
    CQADupstackGamingRetrieval 45301
    CQADupstackUnixRetrieval 47382
    SCIDOCS 25657
    ClimateFEVERHardNegatives 47416
    FEVERHardNegatives 163698
    HotpotQAHardNegatives 225621
    Touche2020Retrieval.v3 303732
)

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
    raise SystemExit(f'manifest row mismatch: {path}: {rows} != {expected_rows}')
print(
    f'[p2-mteb10] verified dataset={dataset} rows={rows} '
    f'shards={len(shards)}',
    flush=True,
)
PY
}

mkdir -p "$run_root"
cd "$repo"

for ((index = 0; index < ${#tasks[@]}; index += 2)); do
    dataset=${tasks[index]}
    expected_rows=${tasks[index + 1]}
    dataset_root="${data_root}/${dataset}"
    output_dir="${run_root}/semantic-shards/${dataset}"
    manifest="${output_dir}/manifest.json"
    log="${run_root}/${dataset}-semantic.log"

    if [[ -f "$manifest" ]]; then
        validate_manifest "$manifest" "$dataset" "$expected_rows"
        continue
    fi
    for input in \
        "$dataset_root/documents.input.jsonl" \
        "$dataset_root/queries.input.jsonl" \
        "$dataset_root/quality_qrels.json"; do
        if [[ ! -s "$input" ]]; then
            echo "missing MTEB10 input: ${input}" >&2
            exit 1
        fi
    done

    echo "[p2-mteb10] starting dataset=${dataset}" >&2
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
        --documents "$dataset_root/documents.input.jsonl"
        --queries "$dataset_root/queries.input.jsonl"
        --qrels "$dataset_root/quality_qrels.json"
        --calibration-root "$calibration_root"
        --output-dir "$output_dir"
        --document-batch-size 4
        --query-batch-size 16
        --document-shard-size 20000
        --device cuda
        --progress-every 2000
    )
    "${command[@]}" 2>&1 | tee "$log"
    validate_manifest "$manifest" "$dataset" "$expected_rows"
done

echo '[p2-mteb10] complete' >&2
