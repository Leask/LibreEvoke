#!/usr/bin/env bash
set -Eeuo pipefail

cd /home/huoju/leask/q1_train_scripts

export MODE=train
export TRAIN_STEPS=2000
export TRAIN_EVAL_EVERY=500
export TRAIN_BATCH_SIZE=24
export TRAIN_SAVE_STEPS=500,1000,1500,2000
export INIT_LABEL=old_init
export INIT_CHECKPOINT=/home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-cont-e3-v1/bm25sae_stagea_best.pt

echo "==== E1 weighted started $(date -Is) ===="
RUN_PREFIX=ii42-rlt-sae-q1data-e1-old_init \
RUN_SUFFIX=weighted-v1 \
LINEAGE_SUFFIX="weighted sampling" \
WEIGHTED_ROW_SAMPLING=1 \
./q1_stageb_d1_gpu0.sh \
  > /home/huoju/leask/logs/q1data_e1_old_init_b2000_weighted_gpu0.log 2>&1
echo "==== E1 weighted finished $(date -Is) ===="

echo "==== E2 weighted noharm started $(date -Is) ===="
RUN_PREFIX=ii42-rlt-sae-q1data-e2-old_init \
RUN_SUFFIX=weighted-noharm-v1 \
LINEAGE_SUFFIX="weighted sampling + bm25 noharm" \
WEIGHTED_ROW_SAMPLING=1 \
LOSS_FINAL_BM25_NOHARM=0.05 \
LOSS_SAE_BM25_NOHARM=0.02 \
BM25_NOHARM_MIN_POSITIVE=0.75 \
BM25_NOHARM_MARGIN=0.05 \
BM25_NOHARM_TOP_NEGATIVES=16 \
./q1_stageb_d1_gpu0.sh \
  > /home/huoju/leask/logs/q1data_e2_old_init_b2000_weighted_noharm_gpu0.log 2>&1
echo "==== E2 weighted noharm finished $(date -Is) ===="

echo "==== E5 weighted v2 started $(date -Is) ===="
TRAIN_ROOT=/home/huoju/leask/runs/ii42-rlt-sae-q1-data-v1/embedded_candidate_roots/q1_train_pplx_candidate_root_weighted_v2 \
RUN_PREFIX=ii42-rlt-sae-q1data-e5-old_init \
RUN_SUFFIX=weighted-v2-v1 \
LINEAGE_SUFFIX="row weight v2 + weighted sampling" \
STAGE_B_ROWS_LABEL=q1-data-v1:pplx:candidate80:row-weight-v2 \
WEIGHTED_ROW_SAMPLING=1 \
./q1_stageb_d1_gpu0.sh \
  > /home/huoju/leask/logs/q1data_e5_old_init_b2000_weighted_v2_gpu0.log 2>&1
echo "==== E5 weighted v2 finished $(date -Is) ===="
