#!/usr/bin/env bash

set -euo pipefail

TRAIN_ROOT="${TRAIN_ROOT:-/home/huoju/leask/runs/ii42-m307-posting-surface-v1/train}"
VALIDATION_ROOT="${VALIDATION_ROOT:-/home/huoju/leask/runs/ii42-m307-posting-surface-no-forced-v1/validation}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/home/huoju/leask/runs/ii42-m307-lodo-scorer-v1}"
WORK_ROOT="${WORK_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-${WORK_ROOT}/psql_bm25s_sae}"
DOCKER_IMAGE="${DOCKER_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
CLEARML_CONFIG="${CLEARML_CONFIG:-${WORK_ROOT}/container-home/clearml.conf}"
HOLDOUTS="${HOLDOUTS:-fever fiqa hotpotqa msmarco nfcorpus quora}"

mkdir -p "${OUTPUT_ROOT}"

dataset_from_split() {
    python3 - "$1" <<'PY'
import sys
name = sys.argv[1]
for suffix in ('_train', '_dev', '_test'):
    if suffix in name:
        print(name.split(suffix, 1)[0])
        raise SystemExit
print(name)
PY
}

prepare_fold_roots() {
    local holdout="$1"
    local fold_root="${OUTPUT_ROOT}/fold-${holdout}"
    local fold_train="${fold_root}/train"
    local fold_validation="${fold_root}/validation"
    rm -rf "${fold_train}" "${fold_validation}"
    mkdir -p "${fold_train}" "${fold_validation}"

    for split_path in "${TRAIN_ROOT}"/*; do
        [ -d "${split_path}" ] || continue
        split="$(basename "${split_path}")"
        dataset="$(dataset_from_split "${split}")"
        if [ "${dataset}" = "${holdout}" ]; then
            continue
        fi
        ln -s "${split_path}" "${fold_train}/${split}"
    done

    for split_path in "${VALIDATION_ROOT}"/*; do
        [ -d "${split_path}" ] || continue
        split="$(basename "${split_path}")"
        dataset="$(dataset_from_split "${split}")"
        if [ "${dataset}" != "${holdout}" ]; then
            continue
        fi
        ln -s "${split_path}" "${fold_validation}/${split}"
    done

    if ! find "${fold_train}" -mindepth 1 -maxdepth 1 -type l | grep -q .; then
        echo "empty LODO train root for ${holdout}" >&2
        exit 1
    fi
    if ! find "${fold_validation}" -mindepth 1 -maxdepth 1 -type l | grep -q .; then
        echo "empty LODO validation root for ${holdout}" >&2
        exit 1
    fi
}

run_fold() {
    local holdout="$1"
    local fold_root="${OUTPUT_ROOT}/fold-${holdout}"
    local fold_train="${fold_root}/train"
    local fold_validation="${fold_root}/validation"
    local fold_out="${fold_root}/scorer"
    mkdir -p "${fold_out}"

    docker run --rm --gpus all --ipc=host \
        --user "$(id -u):$(id -g)" \
        -e CLEARML_CONFIG_FILE=/container-home/clearml.conf \
        -e CLEARML_WEB_HOST=http://100.116.110.26:8080 \
        -e CLEARML_API_HOST=http://100.116.110.26:8008 \
        -e CLEARML_FILES_HOST=http://100.116.110.26:8081 \
        -v "${WORK_ROOT}:${WORK_ROOT}" \
        -v "$(dirname "${CLEARML_CONFIG}"):/container-home:ro" \
        -w "${REPO_ROOT}" \
        "${DOCKER_IMAGE}" \
        bash -lc "python3 -m pip install --quiet --user clearml && \
            PYTHONPATH=scripts python3 \
            scripts/research_sae_m307_train_posting_scorer.py \
            --train-root '${fold_train}' \
            --validation-root '${fold_validation}' \
            --output-dir '${fold_out}' \
            --epochs 300 \
            --batch-size 40 \
            --hidden-dim 96 \
            --score-mode residual \
            --residual-alpha 0.35 \
            --eval-every 25 \
            --device cuda \
            --clearml-task-name 'ii42-m307-lodo-${holdout}'"
}

for holdout in ${HOLDOUTS}; do
    summary="${OUTPUT_ROOT}/fold-${holdout}/scorer/m307_posting_scorer_summary.json"
    if [ -s "${summary}" ]; then
        echo "[m307_lodo] reuse holdout=${holdout}"
        continue
    fi
    echo "[m307_lodo] start holdout=${holdout} $(date -Is)"
    prepare_fold_roots "${holdout}"
    run_fold "${holdout}" 2>&1 | tee "${OUTPUT_ROOT}/fold-${holdout}.log"
done

python3 - "${OUTPUT_ROOT}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = {}
for summary in sorted(root.glob('fold-*/scorer/m307_posting_scorer_summary.json')):
    holdout = summary.parents[1].name.removeprefix('fold-')
    payload = json.loads(summary.read_text(encoding='utf-8'))
    rows[holdout] = {
        'model': payload['model'],
        'base': payload['baselines']['base'],
        'sae': payload['baselines']['sae'],
        'bm25': payload['baselines']['bm25'],
        'best_epoch': payload['train']['best_epoch'],
        'train_examples': payload['train']['train_examples'],
        'validation_examples': payload['train']['validation_examples'],
    }
output = {
    'train_root': str(Path(sys.argv[1])),
    'holdouts': rows,
}
(root / 'm307_lodo_summary.json').write_text(
    json.dumps(output, indent=2, sort_keys=True) + '\n',
    encoding='utf-8',
)
print(json.dumps(output, indent=2, sort_keys=True))
PY
