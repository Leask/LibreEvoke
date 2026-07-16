#!/usr/bin/env bash
set -euo pipefail

RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1960-historical-selftrain-replay-v1}"
SOURCE_ROOT="${SOURCE_ROOT:-${RUN_ROOT}/source}"
RECOVERED_ROOT="${RECOVERED_ROOT:-${RUN_ROOT}/recovered/msmarco}"
CHECKPOINT="${CHECKPOINT:-${RUN_ROOT}/checkpoints/bm25sae_stageb_best.pt}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-/home/huoju/leask/diffsae-codex}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
DOCKER_BIN="${DOCKER_BIN:-docker}"
VERIFY_SCRIPT="${VERIFY_SCRIPT:-${SOURCE_ROOT}/scripts/verify_m1960_historical_embedding_artifact.py}"
EXPORT_SCRIPT="${EXPORT_SCRIPT:-${SOURCE_ROOT}/scripts/export_m1960_m190_checkpoint_surface.py}"
SURFACE_VERIFY_SCRIPT="${SURFACE_VERIFY_SCRIPT:-${SOURCE_ROOT}/scripts/verify_m1960_surface_manifest.py}"
M110_EVAL_SCRIPT="${M110_EVAL_SCRIPT:-${SOURCE_ROOT}/scripts/research_sae_m110_full_corpus_index_eval.py}"
SAE_COMMON_SCRIPT="${SAE_COMMON_SCRIPT:-${SOURCE_ROOT}/scripts/research_sae_common.py}"
REMOTE_VALIDATION="${REMOTE_VALIDATION:-${RUN_ROOT}/provenance/msmarco_recovered_remote_validation.json}"

EXPECTED_DOCUMENT_ROWS=8841823
EXPECTED_DOCUMENT_SIZE=66063233827
EXPECTED_DOCUMENTS_SHA256="fa6e515b03add6cff23d3e4f19c91b7061f5b805dfeefaabbad94057dca9c4ba"
EXPECTED_QUERY_ROWS=43
EXPECTED_QREL_PAIRS=4102
EXPECTED_QUERY_ID_DIGEST="ac460c58cd20175c656beb801d67729baa9ca72faf65ad02707b3bd70d87ffac"
EXPECTED_QUERIES_SHA256="b95b63fe5824909712ce6aa8d3417849db5cd2d714a41200d25eb8290b030555"
EXPECTED_QRELS_SHA256="f1d6165470bf61df7f0aecc6664bfc521509aa61edf42079b8cbfebf46279512"

for path in \
    "${RECOVERED_ROOT}/documents.jsonl" \
    "${RECOVERED_ROOT}/queries.jsonl" \
    "${RECOVERED_ROOT}/quality_qrels.json" \
    "${RECOVERED_ROOT}/official_prepare_summary.json" \
    "${CHECKPOINT}" \
    "${VERIFY_SCRIPT}" \
    "${EXPORT_SCRIPT}" \
    "${SURFACE_VERIFY_SCRIPT}" \
    "${M110_EVAL_SCRIPT}" \
    "${SAE_COMMON_SCRIPT}" \
    "${DIFFSAE_ROOT}/src/diffsae"
do
    if [[ ! -e "${path}" ]]; then
        printf 'missing recovered MSMARCO input: %s\n' "${path}" >&2
        exit 66
    fi
done

mkdir -p \
    "${RUN_ROOT}/logs" \
    "${RUN_ROOT}/provenance" \
    "${RUN_ROOT}/surfaces"

printf '[m1960-recovered] verifying historical M150 artifact\n'
"${PYTHON_BIN}" "${VERIFY_SCRIPT}" \
    --documents "${RECOVERED_ROOT}/documents.jsonl" \
    --queries "${RECOVERED_ROOT}/queries.jsonl" \
    --qrels "${RECOVERED_ROOT}/quality_qrels.json" \
    --prepare-summary "${RECOVERED_ROOT}/official_prepare_summary.json" \
    --output-json "${REMOTE_VALIDATION}" \
    --dataset msmarco \
    --expected-document-rows "${EXPECTED_DOCUMENT_ROWS}" \
    --expected-document-size "${EXPECTED_DOCUMENT_SIZE}" \
    --expected-documents-sha256 "${EXPECTED_DOCUMENTS_SHA256}" \
    --expected-query-rows "${EXPECTED_QUERY_ROWS}" \
    --expected-qrel-pairs "${EXPECTED_QREL_PAIRS}" \
    --expected-query-id-digest "${EXPECTED_QUERY_ID_DIGEST}" \
    --expected-queries-sha256 "${EXPECTED_QUERIES_SHA256}" \
    --expected-qrels-sha256 "${EXPECTED_QRELS_SHA256}" \
    --embedding-dim 1024 \
    --sample-every 100000 \
    --progress-every 1000000

printf '[m1960-recovered] exporting M190 TopK64/TopK80 surface\n'
"${DOCKER_BIN}" run --rm \
    --gpus all \
    --ipc=host \
    -v "${SOURCE_ROOT}:/workspace:ro" \
    -v "${DIFFSAE_ROOT}:/diffsae:ro" \
    -v "/home/huoju/leask/runs:/home/huoju/leask/runs" \
    -e "PYTHONPATH=/diffsae/src:/workspace/scripts" \
    -w /workspace \
    "${IMAGE}" \
    python3 scripts/export_m1960_m190_checkpoint_surface.py \
        --dataset msmarco \
        --dataset-root "${RECOVERED_ROOT}" \
        --checkpoint "${CHECKPOINT}" \
        --output-root "${RUN_ROOT}/surfaces" \
        --device cuda \
        --document-batch-size 2048 \
        --query-batch-size 512 \
        --document-active-k 64 \
        --query-active-k 80 \
        --input-dim 1024 \
        --feature-dim 16384 \
        --query-k3 8

printf '[m1960-recovered] validating exported surface\n'
"${PYTHON_BIN}" "${SURFACE_VERIFY_SCRIPT}" \
    --surface-dir "${RUN_ROOT}/surfaces/msmarco" \
    --dataset msmarco
