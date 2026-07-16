#!/usr/bin/env bash
set -euo pipefail

RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1960-historical-selftrain-replay-v1}"
INPUT_ROOT="${INPUT_ROOT:-/home/huoju/leask/runs/ii42-p2-beir15-data-v1/msmarco}"
MODEL_PATH="${MODEL_PATH:-/home/huoju/leask/runs/ii42-m1918-parent-continuation-v1/models/pplx-embed-v1-0.6B}"
CHECKPOINT="${CHECKPOINT:-${RUN_ROOT}/checkpoints/bm25sae_stageb_best.pt}"
SOURCE_ROOT="${SOURCE_ROOT:-${RUN_ROOT}/source}"
MATERIALIZED_ROOT="${MATERIALIZED_ROOT:-${RUN_ROOT}/materialized/msmarco}"
IMAGE="${IMAGE:-ii42-m1960-pplx:26.03}"
DOCUMENT_BATCH_SIZE="${DOCUMENT_BATCH_SIZE:-256}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-256}"
EXPECTED_DOCUMENTS="${EXPECTED_DOCUMENTS:-8841823}"
EXPECTED_QUERIES="${EXPECTED_QUERIES:-43}"

EMBED_SCRIPT="${SOURCE_ROOT}/scripts/research_sae_m130_st_embed_jsonl.py"
EXPORT_SCRIPT="${SOURCE_ROOT}/scripts/export_m1960_m190_checkpoint_surface.py"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-/home/huoju/leask/diffsae-codex}"

for path in \
    "${INPUT_ROOT}/documents.input.jsonl" \
    "${INPUT_ROOT}/queries.input.jsonl" \
    "${INPUT_ROOT}/quality_qrels.json" \
    "${MODEL_PATH}/model.safetensors" \
    "${CHECKPOINT}" \
    "${EMBED_SCRIPT}" \
    "${EXPORT_SCRIPT}" \
    "${DIFFSAE_ROOT}/src/diffsae"
do
    if [[ ! -e "${path}" ]]; then
        echo "missing M1960 MSMARCO input: ${path}" >&2
        exit 1
    fi
done

actual_documents="$(wc -l < "${INPUT_ROOT}/documents.input.jsonl")"
actual_queries="$(wc -l < "${INPUT_ROOT}/queries.input.jsonl")"
if [[ "${actual_documents}" -ne "${EXPECTED_DOCUMENTS}" ]]; then
    echo "MSMARCO document count mismatch: ${actual_documents}" >&2
    exit 1
fi
if [[ "${actual_queries}" -ne "${EXPECTED_QUERIES}" ]]; then
    echo "MSMARCO query count mismatch: ${actual_queries}" >&2
    exit 1
fi

mkdir -p "${MATERIALIZED_ROOT}" "${RUN_ROOT}/logs" "${RUN_ROOT}/surfaces"
ln -sfn "${INPUT_ROOT}/documents.input.jsonl" \
    "${MATERIALIZED_ROOT}/documents.input.jsonl"
ln -sfn "${INPUT_ROOT}/queries.input.jsonl" \
    "${MATERIALIZED_ROOT}/queries.input.jsonl"
ln -sfn "${INPUT_ROOT}/quality_qrels.json" \
    "${MATERIALIZED_ROOT}/quality_qrels.json"

docker run --rm --gpus all --ipc=host \
    -v "${RUN_ROOT}:${RUN_ROOT}" \
    -v "${INPUT_ROOT}:${INPUT_ROOT}:ro" \
    -v "${MODEL_PATH}:/model:ro" \
    -v "${SOURCE_ROOT}:/workspace:ro" \
    -v "${DIFFSAE_ROOT}:/diffsae:ro" \
    -e PYTHONPATH=/diffsae/src:/workspace/scripts \
    -w /workspace \
    "${IMAGE}" \
    bash -lc "
set -euo pipefail
python3 - <<'PY'
import sentence_transformers
import transformers

assert sentence_transformers.__version__ == '5.5.0'
assert transformers.__version__ == '5.8.1'
print(
    'm1960 embedding dependencies '
    f'sentence_transformers={sentence_transformers.__version__} '
    f'transformers={transformers.__version__}',
    flush=True,
)
PY
python3 scripts/research_sae_m130_st_embed_jsonl.py \
    --input '${MATERIALIZED_ROOT}/documents.input.jsonl' \
    --output '${MATERIALIZED_ROOT}/documents.jsonl' \
    --model-id /model \
    --batch-size '${DOCUMENT_BATCH_SIZE}' \
    --device cuda \
    --trust-remote-code \
    --max-seq-length 512 \
    --max-text-chars 6000 \
    --resume \
    --progress-every 10000
python3 scripts/research_sae_m130_st_embed_jsonl.py \
    --input '${MATERIALIZED_ROOT}/queries.input.jsonl' \
    --output '${MATERIALIZED_ROOT}/queries.jsonl' \
    --model-id /model \
    --batch-size '${QUERY_BATCH_SIZE}' \
    --device cuda \
    --trust-remote-code \
    --max-seq-length 512 \
    --max-text-chars 6000 \
    --resume \
    --progress-every 100
test \"\$(wc -l < '${MATERIALIZED_ROOT}/documents.jsonl')\" \
    -eq '${EXPECTED_DOCUMENTS}'
test \"\$(wc -l < '${MATERIALIZED_ROOT}/queries.jsonl')\" \
    -eq '${EXPECTED_QUERIES}'
python3 scripts/export_m1960_m190_checkpoint_surface.py \
    --dataset msmarco \
    --dataset-root '${MATERIALIZED_ROOT}' \
    --checkpoint '${CHECKPOINT}' \
    --output-root '${RUN_ROOT}/surfaces' \
    --device cuda \
    --document-batch-size 2048 \
    --query-batch-size 512 \
    --document-active-k 64 \
    --query-active-k 80 \
    --input-dim 1024 \
    --feature-dim 16384 \
    --query-k3 8
"
