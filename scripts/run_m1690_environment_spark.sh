#!/usr/bin/env bash
set -euo pipefail

IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}
RUN_ROOT=${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1690-sparse-foundation-v1}
VENV=${VENV:-${RUN_ROOT}/venv}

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

docker run --rm \
    -v /home/huoju/leask:/home/huoju/leask \
    "${IMAGE}" \
    "${VENV}/bin/python" -m pip freeze \
    > "${RUN_ROOT}/environment.freeze.txt"

docker run --rm --gpus all --ipc=host \
    -v /home/huoju/leask:/home/huoju/leask \
    "${IMAGE}" \
    "${VENV}/bin/python" -c \
        'import clearml, torch, transformers; print(clearml.__version__); print(torch.__version__); print(transformers.__version__); print(torch.cuda.is_available())'

sha256sum "${RUN_ROOT}/environment.freeze.txt" \
    > "${RUN_ROOT}/environment.freeze.sha256"
