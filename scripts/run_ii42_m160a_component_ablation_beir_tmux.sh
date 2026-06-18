#!/usr/bin/env bash

set -euo pipefail

DATASETS=${DATASETS:-"scifact nfcorpus trec-covid"}
RUN_ROOT=${RUN_ROOT:-/home/huoju/leask/runs/ii42-m160a-latent-bm25-component-ablation-v1/beir-b2-broad-step12000-local}
SOURCE_ROOT=${SOURCE_ROOT:-/home/huoju/leask/runs/ii42-m160a-next-beir-b2-broad-step12000-local-v1/all-test}
CHECKPOINT=${CHECKPOINT:-/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall020-broad-step12000-v1/bm25sae_stageb_best.pt}
DIFFSAE_DIR=${DIFFSAE_DIR:-/home/huoju/leask/diffsae-codex}
WORK_ROOT=${WORK_ROOT:-/home/huoju/leask}
REPO_ROOT=${REPO_ROOT:-/home/huoju/Work/II-42-dev}
DOCKER_IMAGE=${DOCKER_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}

DOC_ACTIVE_K=${DOC_ACTIVE_K:-96}
QUERY_ACTIVE_K=${QUERY_ACTIVE_K:-96}
MAX_DF_RATIO=${MAX_DF_RATIO:-0.12}
TOP_K=${TOP_K:-100}
DEVICE=${DEVICE:-cuda}
SPARSE_INDEX_BACKEND=${SPARSE_INDEX_BACKEND:-auto}
HEAD_PRUNE_FRACS=${HEAD_PRUNE_FRACS:-"0.001 0.01"}
IDF_TOPK_ALPHAS=${IDF_TOPK_ALPHAS:-"0.25 0.5 0.75 1.0"}
IDF_TOPK_HEAD_QUOTAS=${IDF_TOPK_HEAD_QUOTAS:-"0 8 12"}
TAXONOMY_POLICY=${TAXONOMY_POLICY:-S7_full_bm25_head_prune_0p01}

mkdir -p "$RUN_ROOT"

MANIFEST="$RUN_ROOT/run_manifest.txt"
{
    echo "started_at=$(date -Is)"
    echo "datasets=$DATASETS"
    echo "run_root=$RUN_ROOT"
    echo "source_root=$SOURCE_ROOT"
    echo "checkpoint=$CHECKPOINT"
    echo "docker_image=$DOCKER_IMAGE"
    echo "doc_active_k=$DOC_ACTIVE_K"
    echo "query_active_k=$QUERY_ACTIVE_K"
    echo "max_df_ratio=$MAX_DF_RATIO"
    echo "head_prune_fracs=$HEAD_PRUNE_FRACS"
    echo "idf_topk_alphas=$IDF_TOPK_ALPHAS"
    echo "idf_topk_head_quotas=$IDF_TOPK_HEAD_QUOTAS"
    echo "taxonomy_policy=$TAXONOMY_POLICY"
} > "$MANIFEST"

for DATASET in $DATASETS; do
    ROOT="$SOURCE_ROOT/$DATASET"
    OUT="$RUN_ROOT/$DATASET"
    LOG_PATH="$OUT/component_ablation.log"
    mkdir -p "$OUT"
    {
        echo "== $(date -Is) component-ablation $DATASET =="
        echo "root=$ROOT"
        echo "out=$OUT"
    } | tee "$LOG_PATH"
    docker run --rm --gpus all --ipc=host \
        --user "$(id -u):$(id -g)" \
        -v "$WORK_ROOT:$WORK_ROOT" \
        -v "$REPO_ROOT:$REPO_ROOT" \
        -v "$DIFFSAE_DIR:/diffsae-codex" \
        -w "$REPO_ROOT" \
        "$DOCKER_IMAGE" \
        bash -lc "
set -euo pipefail
PYTHONPATH=scripts:/diffsae-codex/src python3 \
    scripts/research_sae_m160_latent_bm25_component_ablation.py \
    --corpus-root '$ROOT' \
    --checkpoint '$CHECKPOINT' \
    --baseline-eval-json '$ROOT/eval/m110_full_corpus_index_eval.json' \
    --baseline-rankings '$ROOT/eval/m110_full_corpus_rankings.jsonl' \
    --output-dir '$OUT' \
    --doc-active-k '$DOC_ACTIVE_K' \
    --query-active-k '$QUERY_ACTIVE_K' \
    --max-df-ratio '$MAX_DF_RATIO' \
    --top-k '$TOP_K' \
    --head-prune-fracs $HEAD_PRUNE_FRACS \
    --include-idf-topk \
    --idf-topk-alphas $IDF_TOPK_ALPHAS \
    --idf-topk-head-quotas $IDF_TOPK_HEAD_QUOTAS \
    --taxonomy-policy '$TAXONOMY_POLICY' \
    --write-rankings \
    --write-taxonomy \
    --sparse-index-backend '$SPARSE_INDEX_BACKEND' \
    --device '$DEVICE'
" 2>&1 | tee -a "$LOG_PATH"
    echo "== $(date -Is) done $DATASET ==" | tee -a "$LOG_PATH"
done

docker run --rm --ipc=host \
    --user "$(id -u):$(id -g)" \
    -v "$WORK_ROOT:$WORK_ROOT" \
    -v "$REPO_ROOT:$REPO_ROOT" \
    -w "$REPO_ROOT" \
    "$DOCKER_IMAGE" \
    bash -lc "
set -euo pipefail
PYTHONPATH=scripts python3 scripts/research_sae_m160_readiness_dashboard.py \
    --component-root '$RUN_ROOT' \
    --output-dir '$RUN_ROOT/dashboard' \
    --label b2-beir-local-triad
" 2>&1 | tee "$RUN_ROOT/dashboard.log"

docker run --rm --ipc=host \
    --user "$(id -u):$(id -g)" \
    -v "$WORK_ROOT:$WORK_ROOT" \
    -v "$REPO_ROOT:$REPO_ROOT" \
    -w "$REPO_ROOT" \
    "$DOCKER_IMAGE" \
    bash -lc "
set -euo pipefail
PYTHONPATH=scripts python3 scripts/research_sae_m160_query_gate_eval.py \
    --component-root '$RUN_ROOT'
" 2>&1 | tee "$RUN_ROOT/query_gate.log"

echo "finished_at=$(date -Is)" >> "$MANIFEST"
echo "dashboard=$RUN_ROOT/dashboard/m160_readiness_dashboard.md" >> "$MANIFEST"
echo "query_gate=$RUN_ROOT/query_gate/m160_query_gate_eval.md" >> "$MANIFEST"
