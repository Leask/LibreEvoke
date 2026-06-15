#!/usr/bin/env bash

set -euo pipefail

SOURCE_ROOT="${SOURCE_ROOT:-/home/huoju/leask/runs/ii42-m307-posting-surface-v1}"
STRICT_ROOT="${STRICT_ROOT:-/home/huoju/leask/runs/ii42-m307-posting-surface-no-forced-v1}"
SCORER_ROOT="${SCORER_ROOT:-/home/huoju/leask/runs/ii42-m307-posting-scorer-v1}"
WORK_ROOT="${WORK_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-${WORK_ROOT}/psql_bm25s_sae}"
DOCKER_IMAGE="${DOCKER_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
SPLITS="${SPLITS:-fever_dev_160 fiqa_dev_120 hotpotqa_dev_160 msmarco_dev_160 nfcorpus_dev_120 quora_dev_166}"

mkdir -p "${STRICT_ROOT}/validation"

write_split_env() {
    local split="$1"
    local summary="${SOURCE_ROOT}/validation/${split}/posting_surface_summary.json"
    local output="${STRICT_ROOT}/validation/${split}/spec.env"
    python3 - "${summary}" "${output}" <<'PY'
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
args = summary['args']
output = Path(sys.argv[2])
output.parent.mkdir(parents=True, exist_ok=True)
lines = [
    f"DATASET={args['dataset']}",
    f"DATASET_ROOT={args['dataset_root']}",
    f"QRELS_PATH={args['qrels_path']}",
    f"CHECKPOINT={args['checkpoint']}",
]
output.write_text('\n'.join(lines) + '\n', encoding='utf-8')
PY
}

run_split() {
    local split="$1"
    write_split_env "${split}"
    # shellcheck disable=SC1090
    source "${STRICT_ROOT}/validation/${split}/spec.env"
    echo "[m307_no_force] split=${split} dataset=${DATASET} $(date -Is)"
    NO_FORCE_POSITIVES=1 \
    QRELS_PATH="${QRELS_PATH}" \
    CHECKPOINT="${CHECKPOINT}" \
    CANDIDATE_K=300 \
    DOC_BATCH_SIZE=4096 \
    ENCODE_BATCH_SIZE=4096 \
    DOC_ACTIVE_K=64 \
    QUERY_ACTIVE_K=80 \
    "${REPO_ROOT}/scripts/run_ii42_m307_posting_surface_dataset.sh" \
        "${DATASET}" "${DATASET_ROOT}" "${STRICT_ROOT}/validation/${split}"
}

for split in ${SPLITS}; do
    summary="${STRICT_ROOT}/validation/${split}/posting_surface_summary.json"
    if [ -s "${summary}" ]; then
        echo "[m307_no_force] reuse split=${split}"
    else
        run_split "${split}"
    fi
done

docker run --rm --gpus all --ipc=host \
    --user "$(id -u):$(id -g)" \
    -v "${WORK_ROOT}:${WORK_ROOT}" \
    -w "${REPO_ROOT}" \
    "${DOCKER_IMAGE}" \
    bash -lc "PYTHONPATH=scripts python3 \
        scripts/research_sae_m307_eval_posting_scorer.py \
        --surface-root '${STRICT_ROOT}/validation' \
        --scorer-checkpoint '${SCORER_ROOT}/m307_posting_scorer_best.pt' \
        --output-json '${SCORER_ROOT}/no_forced_eval.json' \
        --device cuda"
