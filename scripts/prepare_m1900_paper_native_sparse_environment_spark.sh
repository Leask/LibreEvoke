#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1900-paper-native-learned-sparse-v1}"
VENV="${VENV:-${RUN_ROOT}/venv}"
MODEL_PATH="${MODEL_PATH:-${RUN_ROOT}/models/distilbert-base-uncased}"
MODEL_REVISION="${MODEL_REVISION:-12040accade4e8a0f71eabdb258fecc2e7e948be}"

mkdir -p "${RUN_ROOT}" "$(dirname "${MODEL_PATH}")"
if [[ ! -x "${VENV}/bin/python" ]]; then
    docker run --rm \
        -v /home/huoju/leask:/home/huoju/leask \
        "${IMAGE}" \
        python -m venv --system-site-packages "${VENV}"
fi

docker run --rm \
    -v /home/huoju/leask:/home/huoju/leask \
    "${IMAGE}" \
    "${VENV}/bin/python" -m pip install \
        --disable-pip-version-check \
        'transformers==4.51.3' \
        'clearml==2.1.10'

if [[ ! -s "${MODEL_PATH}/model.safetensors" ]]; then
    docker run --rm \
        -v /home/huoju/leask:/home/huoju/leask \
        "${IMAGE}" \
        "${VENV}/bin/python" -c \
        'from huggingface_hub import snapshot_download; import sys; snapshot_download(repo_id="distilbert/distilbert-base-uncased", revision=sys.argv[1], local_dir=sys.argv[2], allow_patterns=["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "vocab.txt", "special_tokens_map.json"])' \
        "${MODEL_REVISION}" "${MODEL_PATH}"
fi

docker run --rm \
    -v /home/huoju/leask:/home/huoju/leask \
    "${IMAGE}" \
    chown -R "$(id -u):$(id -g)" "${VENV}" "${MODEL_PATH}"
printf '%s\n' "${MODEL_REVISION}" > "${MODEL_PATH}/REVISION"
docker run --rm \
    -v /home/huoju/leask:/home/huoju/leask \
    "${IMAGE}" \
    "${VENV}/bin/python" -m pip freeze \
    > "${RUN_ROOT}/environment.freeze.txt"
sha256sum "${RUN_ROOT}/environment.freeze.txt" \
    > "${RUN_ROOT}/environment.freeze.sha256"

docker run --rm --gpus all --ipc=host \
    -v /home/huoju/leask:/home/huoju/leask \
    "${IMAGE}" \
    "${VENV}/bin/python" -c \
        'import clearml, scipy, torch, transformers; print(clearml.__version__); print(scipy.__version__); print(torch.__version__); print(transformers.__version__); print(torch.cuda.is_available())'

test -s "${MODEL_PATH}/model.safetensors"
test "$(cat "${MODEL_PATH}/REVISION")" = "${MODEL_REVISION}"
