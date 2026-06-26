#!/usr/bin/env bash
set -Eeuo pipefail

export PYTHONUNBUFFERED=1

RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/mteb-m394-m395-robustness-v1}"
BASE_ROOT="${BASE_ROOT:-/home/huoju/leask/runs/mteb-m393-tail-bm25-v1}"
PYTHON="${PYTHON:-/home/huoju/venvs/te-cu13/bin/python}"
SCRIPT="${SCRIPT:-${BASE_ROOT}/scripts/research_sae_m393_mteb_tail_bm25_eval.py}"
SEEDS="${SEEDS:-393 1393 2393}"
BLEND_ALPHAS="${BLEND_ALPHAS:-0.00,0.03,0.05,0.08,0.10,0.15}"
TOP_K="${TOP_K:-1000}"

mkdir -p "${RUN_ROOT}"

echo "==== M394/M395 MTEB robustness start $(date -Is) ===="
echo "host=$(hostname) user=$(whoami) pid=$$"
echo "run_root=${RUN_ROOT}"
echo "base_root=${BASE_ROOT}"
echo "script=${SCRIPT}"
echo "seeds=${SEEDS}"
echo "blend_alphas=${BLEND_ALPHAS}"

for seed in ${SEEDS}; do
    output_root="${RUN_ROOT}/seed${seed}"
    echo "==== seed ${seed} start $(date -Is) ===="
    "${PYTHON}" "${SCRIPT}" \
        --output-root "${output_root}" \
        --seed "${seed}" \
        --blend-alphas "${BLEND_ALPHAS}" \
        --gate-policies \
        --top-k "${TOP_K}"
    echo "==== seed ${seed} done $(date -Is) ===="
done

echo "==== M394/M395 MTEB robustness done $(date -Is) ===="
