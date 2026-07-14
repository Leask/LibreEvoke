#!/usr/bin/env bash
set -euo pipefail

RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1900-paper-native-learned-sparse-v1}"
SOURCE_DIR="${SOURCE_DIR:-${RUN_ROOT}/source}"
SAE_SPLADE_ROOT="${SAE_SPLADE_ROOT:-${RUN_ROOT}/official/sae_splade}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/audit}"
PYTHON="${PYTHON:-python3}"

required=(
    "${SOURCE_DIR}/scripts/audit_m1900_paper_native_sparse_artifacts.py"
    "${SAE_SPLADE_ROOT}/pyproject.toml"
    "${SAE_SPLADE_ROOT}/uv.lock"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1900 audit input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1900 audit: %s\n' "${OUTPUT_DIR}" >&2
    exit 73
fi

cd "${SOURCE_DIR}"
"${PYTHON}" scripts/audit_m1900_paper_native_sparse_artifacts.py \
    --sae-splade-root "${SAE_SPLADE_ROOT}" \
    --output-dir "${OUTPUT_DIR}"

test -s "${OUTPUT_DIR}/m1900-artifact-audit.json"
test -s "${OUTPUT_DIR}/m1900-artifact-audit.md"
