#!/usr/bin/env bash
set -euo pipefail

REPO=${REPO:-/home/huoju/leask/psql_bm25s_sae}
RUNS_ROOT=${RUNS_ROOT:-/home/huoju/leask/runs}
OFFICIAL_ROOT=${OFFICIAL_ROOT:-"$RUNS_ROOT/ii42-m190-m150-fusionnorm-strictscale-v1-official-full-corpus-gate/all-test"}
BLEND_ROOT=${BLEND_ROOT:-"$RUNS_ROOT/ii42-m213-natural-source-scorer-lodo-10ds-blend-v1"}
OUT_ROOT=${OUT_ROOT:-"$RUNS_ROOT/ii42-m215-noharm-gate-v1"}
SESSION=${SESSION:-ii42_m215_noharm_gate_v1}
LOG=${LOG:-/home/huoju/leask/logs/$SESSION.log}
IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}
DATASETS=${DATASETS:-"nfcorpus,scifact,arguana,scidocs,fiqa,trec-covid,webis-touche2020,cqadupstack,quora,nq"}
HARM_WEIGHT=${HARM_WEIGHT:-160.0}
GAIN_WEIGHT=${GAIN_WEIGHT:-40.0}
TEXT_HASH_DIM=${TEXT_HASH_DIM:-0}

mkdir -p /home/huoju/leask/logs /home/huoju/leask/container-home
rm -rf "$OUT_ROOT"
tmux kill-session -t "$SESSION" >/dev/null 2>&1 || true
docker rm -f "$SESSION" >/dev/null 2>&1 || true

cat > "$RUNS_ROOT/m215_noharm_gate_container.sh" <<'INNER'
#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=/workspace/scripts

python3 scripts/research_sae_m215_noharm_binary_gate.py \
    --rankings-root "$OFFICIAL_ROOT" \
    --blend-root "$BLEND_ROOT" \
    --output-dir "$OUT_ROOT" \
    --datasets "$DATASETS" \
    --strategies base,0p20 \
    --top-k 100 \
    --hidden-dim 64 \
    --epochs 900 \
    --lr 8.0e-4 \
    --weight-decay 1.0e-3 \
    --positive-margin 0.002 \
    --neutral-weight 0.20 \
    --gain-weight "$GAIN_WEIGHT" \
    --harm-weight "$HARM_WEIGHT" \
    --expected-utility-weight 0.20 \
    --dataset-balance \
    --text-hash-dim "$TEXT_HASH_DIM" \
    --thresholds 0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90 \
    --max-allowed-drop 0.001 \
    --collapse-weight 8.0 \
    --device auto
INNER
chmod +x "$RUNS_ROOT/m215_noharm_gate_container.sh"

uid_num=$(id -u)
gid_num=$(id -g)

tmux new-session -d -s "$SESSION" \
    "docker run --rm --name $SESSION --gpus all --ipc=host --shm-size 4g \
        --user $uid_num:$gid_num \
        -e DATASETS='$DATASETS' \
        -e OFFICIAL_ROOT='$OFFICIAL_ROOT' \
        -e BLEND_ROOT='$BLEND_ROOT' \
        -e OUT_ROOT='$OUT_ROOT' \
        -e HARM_WEIGHT='$HARM_WEIGHT' \
        -e GAIN_WEIGHT='$GAIN_WEIGHT' \
        -e TEXT_HASH_DIM='$TEXT_HASH_DIM' \
        -v /home/huoju/leask/container-home:/container-home \
        -v /home/huoju/leask:/home/huoju/leask \
        -v $REPO:/workspace \
        -w /workspace \
        $IMAGE bash $RUNS_ROOT/m215_noharm_gate_container.sh \
        2>&1 | tee $LOG"

echo "started $SESSION $LOG $OUT_ROOT"
