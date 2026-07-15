#!/usr/bin/env bash
set -euo pipefail

repo=${P2_REPO:-/Users/leask/Documents/II/psql_bm25s_sae}
run_root=${P2_RUN_ROOT:-/Volumes/Betty/Tmp/ii42-p2-mteb10-native-v1}
semantic_root=${P2_SEMANTIC_ROOT:-${run_root}/semantic-shards}
runtime_root=${P2_RUNTIME_ROOT:-/Volumes/Betty/Tmp/ii42-p2-runtime/semantic-v1}
model_root=${P2_MODEL_ROOT:-${run_root}/model-checkouts}
python_path=${P2_PYTHON_PATH:-python3}
base_schema=${P2_BASE_SCHEMA:-ii42_broad10}
p2_schema=${P2_SCHEMA:-ii42_p2_mteb10}
build_schema=${P2_BUILD_SCHEMA:-ii42_p2_build}
tablespace=${P2_TABLESPACE:-ii42_m603_betty}

tasks=(
    FiQA2018 docs_fiqa2018
    TRECCOVID docs_treccovid
    ArguAna docs_arguana
    CQADupstackGamingRetrieval docs_cqadupstackgamingretrieval
    CQADupstackUnixRetrieval docs_cqadupstackunixretrieval
    SCIDOCS docs_scidocs
    ClimateFEVERHardNegatives docs_climatefeverhardnegatives
    FEVERHardNegatives docs_feverhardnegatives
    HotpotQAHardNegatives docs_hotpotqahardnegatives
    Touche2020Retrieval.v3 docs_touche2020retrieval_v3
)

safe_name() {
    printf '%s' "$1" \
        | tr '[:upper:]' '[:lower:]' \
        | sed -E 's/[^a-z0-9]+/_/g; s/^_+//; s/_+$//'
}

validate_completed_result() {
    local dataset=$1
    local publish_manifest=$2
    local result_json=$3

    "$python_path" - "$dataset" "$publish_manifest" "$result_json" <<'PY'
import json
from pathlib import Path
import sys

dataset = sys.argv[1]
publication = json.loads(Path(sys.argv[2]).read_text(encoding='utf-8'))
result = json.loads(Path(sys.argv[3]).read_text(encoding='utf-8'))
if publication.get('dataset') != dataset or publication.get('published') is not True:
    raise SystemExit(1)
if len(publication.get('generations', [])) != int(
    publication.get('source_partitions', -1),
):
    raise SystemExit(1)
if result.get('dataset') != dataset or result.get('product') != 'P2.1':
    raise SystemExit(1)
if result.get('query_mode') != 'native_text_sharded_generation':
    raise SystemExit(1)
if int(result.get('candidate_k', 0)) != 1000:
    raise SystemExit(1)
if len(result.get('per_query', [])) != int(
    result.get('summary', {}).get('query_count', -1),
):
    raise SystemExit(1)
PY
}

mkdir -p \
    "$run_root/source-logs" \
    "$run_root/publish-logs" \
    "$run_root/eval-logs" \
    "$run_root/sources" \
    "$run_root/publish" \
    "$run_root/p2-results" \
    "$model_root"
cd "$repo"

for ((index = 0; index < ${#tasks[@]}; index += 2)); do
    dataset=${tasks[index]}
    base_doc_table=${tasks[index + 1]}
    key=$(safe_name "$dataset")
    semantic_dir="${semantic_root}/${dataset}"
    source_root="${run_root}/sources/${key}"
    source_manifest="${source_root}/manifest.json"
    publish_manifest="${run_root}/publish/${key}.json"
    result_json="${run_root}/p2-results/${key}.json"
    result_md="${run_root}/p2-results/${key}.md"

    if [[ ! -s "$semantic_dir/manifest.json" ]]; then
        echo "missing P2 semantic manifest: ${semantic_dir}" >&2
        exit 1
    fi
    if \
        [[ -s "$source_manifest" ]] \
        && [[ -s "$publish_manifest" ]] \
        && [[ -s "$result_json" ]] \
        && validate_completed_result \
            "$dataset" "$publish_manifest" "$result_json"; then
        echo "[p2-mteb10-native] verified complete dataset=${dataset}" >&2
        continue
    fi

    echo "[p2-mteb10-native] source dataset=${dataset}" >&2
    "$python_path" scripts/prepare_p2_b1125_streaming_pg.py \
        --dataset "$dataset" \
        --semantic-dir "$semantic_dir" \
        --output-root "$source_root" \
        --atom-relation "${build_schema}.mteb10_${key}_p21_full" \
        --base-schema "$base_schema" \
        --base-doc-table "$base_doc_table" \
        --id-policy exact \
        --tablespace "$tablespace" \
        --progress-every 100000 \
        2>&1 | tee "$run_root/source-logs/${key}.log"

    echo "[p2-mteb10-native] publish dataset=${dataset}" >&2
    "$python_path" scripts/publish_p2_b1125_sharded_pg.py \
        --dataset "$dataset" \
        --source-manifest "$source_manifest" \
        --semantic-runtime-dir "$runtime_root" \
        --base-schema "$base_schema" \
        --p2-schema "$p2_schema" \
        --tablespace "$tablespace" \
        --model-root "$model_root" \
        --reuse-checkout \
        --reuse-existing \
        --publish \
        --output "$publish_manifest" \
        2>&1 | tee "$run_root/publish-logs/${key}.log"

    echo "[p2-mteb10-native] evaluate dataset=${dataset}" >&2
    "$python_path" scripts/evaluate_p2_sharded_product_pg.py \
        --dataset "$dataset" \
        --publish-manifest "$publish_manifest" \
        --base-schema "$base_schema" \
        --candidate-k 1000 \
        --progress-every 100 \
        --output-json "$result_json" \
        --output-md "$result_md" \
        2>&1 | tee "$run_root/eval-logs/${key}.log"
done

echo '[p2-mteb10-native] complete' >&2
