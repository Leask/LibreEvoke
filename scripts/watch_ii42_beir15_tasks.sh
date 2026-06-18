#!/usr/bin/env bash
set -u

ROOT="${II42_WATCH_ROOT:-/Users/leask/Documents/II/psql_bm25s_sae}"
LOG="${II42_WATCH_LOG:-/Volumes/Betty/Tmp/ii42-beir15-watchdog.log}"
INTERVAL_SECONDS="${II42_WATCH_INTERVAL_SECONDS:-600}"

mkdir -p "$(dirname "$LOG")"

timestamp() {
    date '+%Y-%m-%dT%H:%M:%S%z'
}

local_indexed_count() {
    if [[ ! -d "$ROOT" ]]; then
        echo 0
        return
    fi
    (
        cd "$ROOT" &&
            python3 scripts/build_ii42_beir15_pg.py manifest 2>/dev/null |
            awk '
                BEGIN { count = 0 }
                $2 == "indexed" { count++ }
                END { print count + 0 }
            '
    ) || echo 0
}

print_local_manifest_tail() {
    if [[ -d "$ROOT" ]]; then
        (
            cd "$ROOT" &&
                python3 scripts/build_ii42_beir15_pg.py manifest 2>/dev/null |
                tail -16
        ) || true
    fi
}

guard_local_build() {
    echo '-- local build guard --'
    if ssh spark-1 'tmux has-session -t ii42_climate_strict_filter_s1' \
        2>/dev/null; then
        echo 'local strict climate-fever filter running; defer build restart'
        return
    fi
    if tmux has-session -t ii42_climate_strict_sync_build \
        2>/dev/null; then
        echo 'local strict climate-fever sync/build running; defer restart'
        return
    fi
    if [[ ! -f /Volumes/Betty/Tmp/ii42-beir15-pg-build/logs/climate-fever.done ]]; then
        if ssh spark-1 \
            'test -f /home/huoju/leask/runs/ii42-m310b-official-roots-v1/climate-fever/documents.strict.jsonl' \
            2>/dev/null; then
            local strict_local
            strict_local=/Volumes/Betty/Tmp/ii42-beir15-pg-staging/climate-fever/.strict-docs-synced
            if [[ ! -f "$strict_local" ]]; then
                echo 'sync strict climate-fever documents to local staging'
                rsync -a --partial --append-verify --info=progress2 \
                    spark-1:/home/huoju/leask/runs/ii42-m310b-official-roots-v1/climate-fever/documents.strict.jsonl \
                    /Volumes/Betty/Tmp/ii42-beir15-pg-staging/climate-fever/documents.jsonl &&
                    touch "$strict_local"
            fi
        fi
    fi
    if tmux has-session -t ii42_beir15_pg_build 2>/dev/null; then
        echo 'local build session alive'
        return
    fi

    indexed="$(local_indexed_count)"
    echo "local build session missing; indexed=${indexed}"
    if [[ "$indexed" -lt 15 ]]; then
        echo 'restart local build'
        tmux new-session -d -s ii42_beir15_pg_build \
            "cd \"$ROOT\" && bash scripts/run_ii42_beir15_pg_build.sh"
    fi
}

guard_local_prefetch() {
    echo '-- local prefetch guard --'
    if tmux has-session -t ii42_beir15_pg_prefetch 2>/dev/null; then
        echo 'prefetch session alive'
        return
    fi

    if [[ ! -f /Volumes/Betty/Tmp/ii42-beir15-pg-staging/msmarco/documents.jsonl ]]; then
        echo 'prefetch missing and msmarco not ready; restart sync'
        tmux new-session -d -s ii42_beir15_pg_prefetch \
            "cd \"$ROOT\" && python3 scripts/build_ii42_beir15_pg.py sync --datasets fever climate-fever msmarco"
    else
        echo 'prefetch session missing but msmarco documents present'
    fi
}

guard_remote_dense() {
    echo '-- remote dense guards --'

    ssh spark-1 '
        out=/home/huoju/leask/runs/ii42-m310b-dense-baseline-v1/fever/m110_full_corpus_index_eval.json
        if [ -f "$out" ]; then
            echo "spark-1 fever complete"
        elif tmux has-session -t ii42_m310b_dense_missing_streaming_s1 2>/dev/null; then
            echo "spark-1 fever running"
        else
            echo "spark-1 fever missing; restarting"
            tmux new-session -d -s ii42_m310b_dense_missing_streaming_s1 /home/huoju/leask/tmp/m310b_dense_missing_streaming_s1.sh
        fi
    ' 2>&1 || echo 'spark-1 guard failed'

    ssh spark-2 '
        out=/home/huoju/leask/runs/ii42-m310b-dense-baseline-v1/hotpotqa/m110_full_corpus_index_eval.json
        if [ -f "$out" ]; then
            echo "spark-2 hotpotqa complete"
        elif tmux has-session -t ii42_m310b_dense_hotpot_s2 2>/dev/null; then
            echo "spark-2 hotpotqa running"
        else
            echo "spark-2 hotpotqa missing; restarting"
            tmux new-session -d -s ii42_m310b_dense_hotpot_s2 /home/huoju/leask/tmp/m310b_dense_hotpot_s2.sh
        fi
    ' 2>&1 || echo 'spark-2 guard failed'

    ssh spark-1 '
        canonical=/home/huoju/leask/runs/ii42-m310b-dense-baseline-v1/hotpotqa/m110_full_corpus_index_eval.json
        fallback=/home/huoju/leask/runs/ii42-m310b-dense-baseline-v1/hotpotqa_s1_fallback/m110_full_corpus_index_eval.json
        if [ -f "$canonical" ]; then
            echo "spark-1 hotpotqa canonical complete"
        elif [ -f "$fallback" ]; then
            echo "spark-1 hotpotqa fallback complete"
        elif tmux has-session -t ii42_m310b_dense_hotpot_s1_fallback 2>/dev/null; then
            echo "spark-1 hotpotqa fallback running"
        else
            echo "spark-1 hotpotqa fallback missing; restarting"
            tmux new-session -d -s ii42_m310b_dense_hotpot_s1_fallback \
                /home/huoju/leask/tmp/m310b_dense_hotpot_s1_fallback.sh
        fi
    ' 2>&1 || echo 'spark-1 hotpotqa fallback guard failed'

    if ssh spark-1 \
        'test -f /home/huoju/leask/runs/ii42-m310b-dense-baseline-v1/hotpotqa_s1_fallback/m110_full_corpus_index_eval.json' \
        2>/dev/null; then
        if ! ssh spark-1 \
            'test -f /home/huoju/leask/runs/ii42-m310b-dense-baseline-v1/hotpotqa/m110_full_corpus_index_eval.json' \
            2>/dev/null; then
            echo 'promote spark-1 hotpotqa fallback to canonical dense result'
            ssh spark-1 '
                base=/home/huoju/leask/runs/ii42-m310b-dense-baseline-v1
                rm -rf "$base/hotpotqa"
                cp -a "$base/hotpotqa_s1_fallback" "$base/hotpotqa"
            '
        fi
    fi

    if ssh asa \
        'test -f /home/leask/dev/runs/ii42-m310b-dense-baseline-v1/hotpotqa/m110_full_corpus_index_eval.json' \
        2>/dev/null; then
        if ! ssh spark-1 \
            'test -f /home/huoju/leask/runs/ii42-m310b-dense-baseline-v1/hotpotqa/m110_full_corpus_index_eval.json' \
            2>/dev/null; then
            echo 'sync ASA hotpotqa dense result to spark-1'
            ssh spark-1 \
                'mkdir -p /home/huoju/leask/runs/ii42-m310b-dense-baseline-v1'
            ssh asa \
                'tar -C /home/leask/dev/runs/ii42-m310b-dense-baseline-v1 -cf - hotpotqa' |
                ssh spark-1 \
                    'tar -C /home/huoju/leask/runs/ii42-m310b-dense-baseline-v1 -xf -'
        fi
    fi

    if ssh spark-2 \
        'test -f /home/huoju/leask/runs/ii42-m310b-dense-baseline-v1/hotpotqa/m110_full_corpus_index_eval.json' \
        2>/dev/null; then
        if ! ssh spark-1 \
            'test -f /home/huoju/leask/runs/ii42-m310b-dense-baseline-v1/hotpotqa/m110_full_corpus_index_eval.json' \
            2>/dev/null; then
            echo 'sync spark-2 hotpotqa dense result to spark-1'
            ssh spark-1 \
                'mkdir -p /home/huoju/leask/runs/ii42-m310b-dense-baseline-v1'
            ssh spark-2 \
                'tar -C /home/huoju/leask/runs/ii42-m310b-dense-baseline-v1 -cf - hotpotqa' |
                ssh spark-1 \
                    'tar -C /home/huoju/leask/runs/ii42-m310b-dense-baseline-v1 -xf -'
        fi
    fi

    local dense_count
    dense_count="$(ssh spark-1 '
        find /home/huoju/leask/runs/ii42-m310b-dense-baseline-v1 \
            -maxdepth 2 -name m110_full_corpus_index_eval.json |
            wc -l
    ' 2>/dev/null | tr -d '[:space:]' || true)"
    if [[ "$dense_count" == "15" ]]; then
        if ! ssh spark-1 \
            'test -f /home/huoju/leask/runs/ii42-m310b-cached-scaleup-v1/dense_gap_matrix_current.json' \
            2>/dev/null; then
            echo 'generate M310 dense gap matrix on spark-1'
            ssh spark-1 '
                cd /home/huoju/Work/II-42-dev-official-eval &&
                    PYTHONPATH=scripts python3 scripts/research_sae_m310_dense_gap_matrix.py \
                        --m310-base /home/huoju/leask/runs/ii42-m310b-cached-scaleup-v1 \
                        --dense-base /home/huoju/leask/runs/ii42-m310b-dense-baseline-v1 \
                        --output-json /home/huoju/leask/runs/ii42-m310b-cached-scaleup-v1/dense_gap_matrix_current.json \
                        --output-md /home/huoju/leask/runs/ii42-m310b-cached-scaleup-v1/dense_gap_matrix_current.md \
                        >/home/huoju/leask/logs/ii42_m310b_dense_gap_matrix_current.log 2>&1
            ' || echo 'M310 dense gap matrix generation failed'
        fi
    fi
}

print_compact_status() {
    echo '-- compact status --'
    print_local_manifest_tail
    ssh spark-1 '
        find /home/huoju/leask/runs/ii42-m310b-dense-baseline-v1 \
            -maxdepth 2 -name m110_full_corpus_index_eval.json |
            wc -l |
            awk "{ print \"dense-complete spark-1-visible=\" \$1 }"
    ' 2>/dev/null || true
    ssh spark-2 '
        find /home/huoju/leask/runs/ii42-m310b-dense-baseline-v1 \
            -maxdepth 2 -name m110_full_corpus_index_eval.json |
            wc -l |
            awk "{ print \"dense-complete spark-2-visible=\" \$1 }"
    ' 2>/dev/null || true
}

all_ready() {
    local indexed
    local dense_count

    indexed="$(local_indexed_count)"
    dense_count="$(ssh spark-1 '
        find /home/huoju/leask/runs/ii42-m310b-dense-baseline-v1 \
            -maxdepth 2 -name m110_full_corpus_index_eval.json |
            wc -l
    ' 2>/dev/null | tr -d '[:space:]' || true)"

    [[ "$indexed" == "15" ]] &&
        [[ "$dense_count" == "15" ]] &&
        ssh spark-1 \
            'test -f /home/huoju/leask/runs/ii42-m310b-cached-scaleup-v1/dense_gap_matrix_current.json' \
            >/dev/null 2>&1
}

while true; do
    {
        echo "===== watchdog $(timestamp) ====="
        guard_local_build
        guard_local_prefetch
        guard_remote_dense
        print_compact_status
        if all_ready; then
            echo "READY: local BEIR15 indexes and M310 dense matrix complete"
            exit 0
        fi
    } 2>&1 | tee -a "$LOG"
    sleep "$INTERVAL_SECONDS"
done
