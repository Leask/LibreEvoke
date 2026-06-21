# RLT-SAE Q1 系列训练实验回溯报告

日期：2026-06-21

来源记录：

- 主实验日志：`RLT-SAE-Q1_3-stage1.md`
- 关键训练/评估脚本：`scripts/research_sae_m130_bm25sae_stage_b_train.py`、`scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh`、`scripts/run_ii42_m310b_cached_gate_dataset.sh`
- 当前最佳 checkpoint：
  `/home/huoju/leask/runs/ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-b500-v1/bm25sae_stageb_best.pt`

## 结论

当前 RLT-SAE Q1 系列最可靠的单一主策略 checkpoint 是 **M438a**。
它不是“稳定全面超过 old m310b”的最终解，但它是目前新的
q64/d96 + m310-style 主策略分支里 official M310-style surface 平均
NDCG@10 最高的 checkpoint。

M438a 的主策略 `lin_latent1_bm250p75_sae1` official surface 结果：

| dataset | ndcg@10 | mrr@20 | map@100 | recall@100 |
|---|---:|---:|---:|---:|
| SciFact | 0.746767 | 0.720240 | 0.706835 | 0.972667 |
| NFCorpus | 0.360265 | 0.567998 | 0.172259 | 0.332125 |
| FIQA | 0.490466 | 0.577648 | 0.424867 | 0.786893 |
| average | 0.532499 | 0.621962 | 0.434654 | 0.697228 |

相对 M431a，M438a 平均提升：

| metric | M431a | M438a | delta |
|---|---:|---:|---:|
| ndcg@10 | 0.532201 | 0.532499 | +0.000298 |
| mrr@20 | 0.621170 | 0.621962 | +0.000792 |
| map@100 | 0.433899 | 0.434654 | +0.000755 |
| recall@100 | 0.695871 | 0.697228 | +0.001357 |

相对 old m310b：M431a/M438a 已经把 FIQA、NFCorpus 做到超过 old
m310b fixed policy，并在三域平均上达到同一级别；但 SciFact 仍低于 old
m310b，尤其 NDCG/MRR/MAP 的 top-rank 精度没有追回。因此不能宣称已经找到
“稳定超过 old”的方式。

## 最短可复现轨迹

要复现当前最佳 M438a，最短有效轨迹是：

1. M332 A13 Stage-A：old-only pairwise gate 得到 A13 init。
2. M332 A13 q96/d192 Stage-B：得到 q96 teacher。
3. M427a：从 A13 init 做 q64/d96 m310-aligned focused FIQA-gap repair。
4. M428a：从 M427a 做 C6/base clean-CE recovery。
5. M436a：构造 SciFact train-split wide policy-pair rows。
6. M438a：从 M428a 用 NDCG-aware row-pair loss 训练 500 steps。
7. M438a official M310-style surface：用统一主策略验收。

### 1. A13 Stage-A init

A13 的关键改动是把 A12 的 broad pairwise / broad bridge-heavy 收窄成
old-only pairwise gate：

- `weight_coverage_dense_kl=0.05`
- `weight_coverage_old_pairwise=0.01`
- `coverage_pairwise_old_only_only=true`
- `coverage_old_only_multiplier=8.0`
- `weight_coverage_complement_ce=0.0`
- `weight_first_positive=0.0`
- `coverage_bridge_heavy_multiplier=1.0`
- `coverage_bridge_loss_ratio_multiplier=0.0`

复现依据：

```text
host script:
  /home/huoju/leask/logs/ii42_m332_a13_oldonly_pairwise_a6p50_stagea_v1.host.sh
output:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-oldonly-pairwise-a6p50-stagea-v1
checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-oldonly-pairwise-a6p50-stagea-v1/bm25sae_stagea_latest.pt
resume checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m323-reset-progress-a6p50/bm25sae_stagea_best_reset_progress.pt
coverage root:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m330-teacher-v2-a11latest-v1
```

如果重新跑，不要直接覆盖原 run；应使用同一 host script 的参数，新建
`RUN_NAME`/`SESSION_NAME`/`OUTPUT_DIR`。

### 2. A13 q96/d192 teacher

M427a 使用的 q96 teacher 是：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt
```

复现命令记录：

```text
INIT_LABEL=m332_a13_latest_q96d192
INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-oldonly-pairwise-a6p50-stagea-v1/bm25sae_stagea_latest.pt
Q1_STEPS=2000
Q1_QUERY_FEATURE_K=96
Q1_DOC_FEATURE_K=192
STAGE_C_RUN=ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1
SESSION=ii42_rlt_sae_q1_m332_a13_latest_q96d192_b2000_clean_ce_v1
SKIP_FULL_EVAL=1
scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

该分支证明 A13 的训练信号可以和 q96/d192 active profile 叠加。它超过
old q32 reference，但不是当前最终部署形态。

### 3. M427a focused repair from init

M427a 从 A13 Stage-A init 开始，使用 m310-style latent scorer：
`binary/raw/l0/b=0.0`，并用 A13 q96/d192 teacher 做 rank/positive repair。

```text
env BASE_RUN=ii42-rlt-sae-q1-m347-fiqa-q96-gap-v1 \
  TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m347-fiqa-q96-gap-v1-candidate-rows \
  EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  INIT_LABEL=m427a_init_q64d96_m310aligned_fiqagap_probe \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-oldonly-pairwise-a6p50-stagea-v1/bm25sae_stagea_latest.pt \
  Q1_STEPS=500 \
  Q1_EVAL_EVERY=250 \
  Q1_BATCH_SIZE=10 \
  Q1_EVAL_BATCH_SIZE=64 \
  Q1_CANDIDATE_K=160 \
  Q1_FEATURE_K=64 \
  Q1_QUERY_FEATURE_K=64 \
  Q1_DOC_FEATURE_K=96 \
  Q1_WEIGHTED_ROW_SAMPLING=1 \
  STAGE_C_MAX_DF_RATIO=1.0 \
  STAGE_C_RUN=ii42-rlt-sae-q1-m427a-init-q64d96-m310aligned-fiqagap-b500-probe-v1 \
  SESSION=ii42_rlt_sae_q1_m427a_init_q64d96_m310aligned_fiqagap_b500_probe_v1 \
  SKIP_FULL_EVAL=1 \
  Q1_EXTRA_TRAIN_ARGS="--teacher-checkpoint /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt --teacher-query-feature-k 96 --teacher-doc-feature-k 192 --loss-teacher-kl 0.0 --loss-teacher-rank-pairwise 0.05 --teacher-rank-positive-k 8 --teacher-rank-negative-k 32 --teacher-rank-margin 0.0 --loss-teacher-positive-ce 0.05 --teacher-positive-k 1 --teacher-positive-temperature 0.2 --latent-bm25-tf-transform binary --latent-bm25-query-transform raw --latent-bm25-length-mode l0 --latent-bm25-b 0.0" \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

结果：

```text
checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m427a-init-q64d96-m310aligned-fiqagap-b500-probe-v1/bm25sae_stageb_best.pt
step500 selection: 1.784843
step500 bm25+sae mrr@20: 0.826988
judgement: PASS first-slice candidate gate
```

### 4. M428a base-root recovery

M428a 从 M427a 切回 C6/base candidate root，clean CE recovery，保留
q64/d96 和 m310-style scorer。

```text
env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
  TRAIN_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows \
  EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  INIT_LABEL=m428a_m427a_q64d96_m310aligned_base_recover \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m427a-init-q64d96-m310aligned-fiqagap-b500-probe-v1/bm25sae_stageb_best.pt \
  Q1_STEPS=500 \
  Q1_EVAL_EVERY=250 \
  Q1_BATCH_SIZE=10 \
  Q1_EVAL_BATCH_SIZE=64 \
  Q1_CANDIDATE_K=160 \
  Q1_FEATURE_K=64 \
  Q1_QUERY_FEATURE_K=64 \
  Q1_DOC_FEATURE_K=96 \
  STAGE_C_MAX_DF_RATIO=1.0 \
  STAGE_C_RUN=ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1 \
  SESSION=ii42_rlt_sae_q1_m428a_m427a_q64d96_m310aligned_base_recover_b500_v1 \
  SKIP_FULL_EVAL=1 \
  Q1_EXTRA_TRAIN_ARGS="--latent-bm25-tf-transform binary --latent-bm25-query-transform raw --latent-bm25-length-mode l0 --latent-bm25-b 0.0" \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

结果：

```text
checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt
step500 selection: 1.7854781747
step500 bm25+sae mrr@20: 0.8276230693
step500 bm25+sae hit@20: 0.9578551054
judgement: PASS candidate gate
```

M429a repeat12 clean replay 和 M430a no-harm replay没有延续 M428a 的收益；
当前从-init 主链应停在 M428a，再进入 surface/pair 修复。

### 5. M436a train-split SciFact pair rows

先构造 wide policy-pair source rows：

```text
python3 scripts/build_q1_mined_hard_v1.py build-mined-root \
  --base-root /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows \
  --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-train-scifact-wide-policy-pair-source-rows-v1 \
  --rankings-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m434-m428a-train-scifact-m311-v1 \
  --leakage-role train \
  --output-split train \
  --datasets scifact \
  --candidate-k 160 \
  --source-top-k 160 \
  --max-positives-per-row 8 \
  --row-weight-scale 4.0 \
  --max-row-weight 8.0
```

source rows 摘要：

```text
base_rows: 8897
overlay_rows: 808
categories:
  already_good_retention: 690
  high_score_false_positive: 58
  missed_positive: 60
heldout_query_overlap: 0
```

再构造 explicit pair rows：

```text
python3 scripts/research_sae_m434_policy_teacher_rows.py \
  --input-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-train-scifact-wide-policy-pair-source-rows-v1 \
  --output-root /home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-train-scifact-wide-policy-pairs-s4-rows-v1 \
  --candidate-k 160 \
  --bm25-weight 0.35 \
  --no-rewrite-dense-scores \
  --emit-row-pairwise-preferences \
  --max-pairwise-negatives 16 \
  --pairwise-require-negative-above-positive
```

pair rows 摘要：

```text
total_rows: 9705
scifact rows after overlay: 1617
rows_with_explicit_pairs: 267
explicit_pair_preferences: 1835
pair_weight_share: 0.139057
dense rewrite: disabled
```

### 6. M438a NDCG-aware row-pair training

M438a 从 M428a 出发，用 M436a pair rows 加入 NDCG/top-rank aware explicit
row-pair loss。关键新增项是：

```text
--loss-row-pairwise-preference 0.5
--row-pairwise-margin 0.05
--row-pairwise-rank-weight-mode ndcg_gap
--row-pairwise-rank-weight-alpha 4.0
--row-pairwise-rank-weight-top-k 10
```

完整命令：

```text
env BASE_RUN=ii42-m160a-stageb-direct-c6-official-dense-miss-v1 \
  TRAIN_ROWS=/home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-train-scifact-wide-policy-pairs-s4-rows-v1 \
  EVAL_ROWS=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows \
  INIT_LABEL=m438a_m428a_wide_policy_pairs_ndcggap \
  INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt \
  Q1_STEPS=500 Q1_EVAL_EVERY=250 Q1_BATCH_SIZE=10 Q1_EVAL_BATCH_SIZE=64 \
  Q1_CANDIDATE_K=160 Q1_FEATURE_K=64 Q1_QUERY_FEATURE_K=64 Q1_DOC_FEATURE_K=96 \
  SAVE_CHECKPOINT_STEPS=250,500 \
  STAGE_C_RUN=ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-b500-v1 \
  SESSION=ii42_rlt_sae_q1_m438a_m428a_wide_policy_pairs_ndcggap_b500_v1 \
  SKIP_FULL_EVAL=1 Q1_WEIGHTED_ROW_SAMPLING=1 \
  Q1_EXTRA_TRAIN_ARGS="--latent-bm25-tf-transform binary --latent-bm25-query-transform raw --latent-bm25-length-mode l0 --latent-bm25-b 0.0 --loss-final-hard-pairwise 0.05 --loss-sae-hard-pairwise 0.01 --loss-row-pairwise-preference 0.5 --row-pairwise-margin 0.05 --row-pairwise-rank-weight-mode ndcg_gap --row-pairwise-rank-weight-alpha 4.0 --row-pairwise-rank-weight-top-k 10 --loss-teacher-kl 0.0 --loss-teacher-rank-pairwise 0.0 --loss-teacher-positive-ce 0.0 --hard-pairwise-top-negatives 32" \
  scripts/run_ii42_rlt_sae_q1_matched_stageb_clean_ce_tmux.sh
```

结果：

```text
best checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-b500-v1/bm25sae_stageb_best.pt
best step: 500
selection: 1.7855267524719238
bm25+sae mrr@20: 0.8274922966957092
bm25+sae hit@20: 0.9580344557762146
candidate gate miss: about -0.000003
```

虽然 candidate gate 形式上差约 `3e-6`，但 M438a 的 official surface
提升真实存在，因此 candidate gate 不能再单独决定 promotion。

### 7. M438a official M310-style surface

M438a 用和 M426/M431a 相同的 M310-style cached gate 验收：

```text
tmux new-session -d -s ii42_rlt_sae_q1_m438a_m310style_surface_diag_v1 \
  'bash -lc '"'"'set -euo pipefail; RUN_ROOT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-m310style-surface-diagnostic-v1; mkdir -p /home/huoju/leask/logs; for DATASET in scifact nfcorpus fiqa; do DATASET_ROOT=/home/huoju/leask/runs/ii42-m310b-official-roots-v1/${DATASET}; OUTPUT_BASE=${RUN_ROOT}/${DATASET}_q64d96_surface; CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-b500-v1/bm25sae_stageb_best.pt ENCODE_DOC_FEATURE_K=96 ENCODE_QUERY_FEATURE_K=64 DOC_ACTIVE_K=96 QUERY_ACTIVE_K=64 LATENT_WEIGHT=0.35 CACHE_PREFIX=m438a_${DATASET}_q64d96 WORK_ROOT=/home/huoju REPO_ROOT=/home/huoju/Work/II-42-dev DIFFSAE_ROOT=/home/huoju/leask/diffsae-codex scripts/run_ii42_m310b_cached_gate_dataset.sh "${DATASET}" "${DATASET_ROOT}" "${OUTPUT_BASE}"; done'"'"' 2>&1 | tee /home/huoju/leask/logs/ii42_rlt_sae_q1_m438a_m310style_surface_diag_v1.log'
```

输出：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-m310style-surface-diagnostic-v1/{scifact,nfcorpus,fiqa}_q64d96_surface/cache_hit/m310_eval.json
```

## 有效方法

### A13 old-only pairwise gate 是 Stage-A 的有效改进

A13 证明 old signal 不能靠 naive KL 或 broad bridge-heavy 直接吸收，
但 old-only positive / old-only pairwise 是有效子信号。A13 default
q32/d64 已明显超过 A11，并接近 old；A13 q96/d192 可以在 full-corpus
上超过 old q32 reference。

保留约束：

- old-only pairwise 可以用；
- broad old-teacher pairwise 不要直接放大；
- old-only rows 权重可以高，但 pairwise loss 必须 gate 到 old-only flag。

### active-k/profile 是核心容量因素

q32/d64 与 q96/d192/q64/d96 的差别不是简单 eval 噪声。M335、M419/M420、
M424/M426、M431/M438 都说明：更高 query/doc active budget 能释放旧信号，
尤其是 FIQA/NFCorpus 的 bridge 和 source-fusion 表现。

保留约束：

- active-k 必须在 encode 阶段生效；只在 eval 阶段改参数是无效的。
- q64/d96 是当前较优成本点；q96/d96/q96/d128 可以做容量验证，但不是
  当前最优性价比默认路径。

### m310-style scorer 设计是主要正贡献

M423-M426 证明 m310b 的几个设计迁移后有效：

- latent BM25 binary term frequency；
- query transform 用 raw；
- length mode 用 l0；
- `b=0.0`，不做长度归一化；
- 不再依赖 hard DF cap；
- 用 posting surface/source-fusion 做 final validation。

这些不是单纯 eval trick。M427-M431 从 init 把 m310-style scorer 前置到训练
后，FIQA/NFCorpus 明显提升，说明训练与 eval scorer 对齐是有效方向。

### focused repair + base recovery 是稳定模式

M348/M352 先证明 focused FIQA repair 可以修复目标 gap，但会伤标准 gate。
M427a/M428a 把这个模式迁移到 q64/d96+m310-style 后成功：

- M427a focused repair 通过 first-slice gate；
- M428a base-root clean CE recovery 保留修复并恢复标准候选性能；
- 后续 M429/M430 反而没有继续变好。

以后做 targeted repair 时应保留这个两段式结构：先 focused repair，再回
base root recovery。

### NDCG-aware row-pair loss 可以把 top-rank 信号推入主策略

M437a 的普通 row-pair loss 有效但不够稳定。M438a 的 `ndcg_gap` rank
weight 证明 top-rank/NDCG-aware pair loss 能提升 deployable main policy，
不是只提升 additive 或 diagnostic policy。

保留约束：

- 只看 candidate gate 会误杀 M438a；
- explicit row-pair preference 要以 official/full-corpus surface 验收；
- alpha=4.0 当前有效但偏重，后续需要更好的 heldout proxy，而不是只调 alpha。

## 已证伪或应丢弃的方向

| 方向 | 结论 | 处理 |
|---|---|---|
| A1-A5 直接 recipe rollback | 没有恢复 old 优势 | 丢弃 |
| high-DF/macro mass restoration alone | 只能解释敏感性，不能单独追平 old | 只保留为诊断 |
| naive old score KL / dense_scores teacher | old 在候选内并非全局更好，KL 信号弱 | 丢弃为主线 |
| q96 teacher -> q32 KL distillation | M338/M339 未通过 gate | 丢弃 |
| rank-pair teacher imitation standalone | candidate 有早期 bump，但 full-corpus 不稳 | 不作为主线 |
| focused FIQA gap-only training without recovery | 能修目标，但不稳 | 只保留两段式约束 |
| repeat12 clean replay / 0.03 no-harm replay | M429/M430 未超过 M428a | 不延续 |
| router / domain policy / policy router | 用户明确判定真实应用难 route，是刷分技巧 | 不作为最终方案 |
| post-hoc additive/fixed policy sweep | 可诊断，但不是 deployable 主策略成功 | 只保留诊断 |
| M439 residual/excess BM25 fusion | Hit@20 升，MRR/selection 大幅降 | 丢弃 |
| M440 strict D1 top-rank filters | 当前 160-candidate builder 下 overlay rows 为 0 | 丢弃当前实现 |
| M440f failure-only mining | candidate gate 很好，但 official surface 退化 | 作为 proxy 反例保留 |
| candidate gate 作为 promotion gate | M441 显示与 official NDCG 排序 1/6 一致 | 废弃为 promotion gate |
| same train-split surface proxy | 比 candidate 好，但仍只有 3/6 一致且偏训练集 | 不作为 promotion gate |

## SciFact 为什么仍是瓶颈

SciFact 的特殊点不在 recall。M431a/M438a 的 SciFact recall 已经与 old
同级，M438a SciFact Recall@100 达到 0.972667。差距主要在 top-rank：
正例是否排在前 10，尤其 NDCG/MRR/MAP。

M431a 与 old m310b 的对比曾显示：

```text
M431a vs old m310b cache_hit best fixed:
  FIQA     +0.043328 ndcg / +0.051564 mrr / +0.039585 map / +0.024268 recall
  NFCorpus +0.019131 ndcg / +0.029135 mrr / +0.011877 map / +0.012049 recall
  SciFact  -0.045345 ndcg / -0.042725 mrr / -0.043736 map / -0.007333 recall
```

这说明主问题不是候选召回，而是 SciFact top-rank precision。M438a 已经把
SciFact NDCG 从 M431a 的 0.745682 提到 0.746767，但离 old m310b 仍有明显
距离。

当前判断：

- m310b 的 SciFact NDCG 优势主要不是 rerank 后处理单独产生，而是 scorer /
  posting surface / source-fusion 与训练数据分布共同形成的 top-rank 排序优势；
- 当前训练已经能学到一小段 NDCG-aware 增益；
- 但现有 candidate rows/proxy 与 official full-corpus 排序不一致，导致继续
  训练很容易优化错目标。

## Evaluation 与 promotion 约束

M441 是当前最重要的实验管理结论。

四个 checkpoint 的排序：

| source | ranking |
|---|---|
| candidate selection | M440f > M437a > M438a > M428a |
| official average NDCG | M438a > M428a > M437a > M440f |
| train-split average NDCG | M437a > M438a > M440f > M428a |

proxy 与 official average NDCG 的 pairwise agreement：

| proxy | agreed pairs | total pairs | agreement |
|---|---:|---:|---:|
| candidate selection | 1 | 6 | 0.166667 |
| train-split NDCG | 3 | 6 | 0.500000 |

因此：

- candidate gate 只能作为 smoke/debug，不再作为 promotion gate；
- 同训练 split 的 full-corpus proxy 也不够干净；
- 下一步必须先做 M442 heldout full-corpus proxy，再做更多训练；
- final promotion 必须看 official M310-style surface 的单一主策略，而不是
  router、domain policy、additive policy。

## 当前最佳与基线关系

### 已经超过的目标

- A13 q96/d192 已超过 old q32 reference；
- M431a/M438a 在 FIQA/NFCorpus 上超过 old m310b fixed policy；
- M438a 是当前 q64/d96 m310-style 单一主策略分支平均 NDCG 最好 checkpoint。

### 还没有超过的目标

- 没有找到稳定全面超过 old m310b 的方式；
- SciFact NDCG/MRR/MAP 仍低于 old m310b；
- M438a 是当前 best，不是最终 SOTA/替代 old 的充分证明。

## 后续实验约束

下一阶段不应继续盲目训练。先做 M442：

1. 用 official dev qrels 构造 heldout full-corpus proxy；NFCorpus/FIQA 直接用
   dev，SciFact 用稳定 query-hash 从 train qrels 划出 heldout。
2. 后续所有 mined rows 必须排除 heldout query。
3. 对 M428a/M437a/M438a/M440f 跑同一 M310-style heldout surface。
4. 只有当 heldout proxy 能把 M438a 排在 M440f 前面，并且不明显偏爱
   train-overfit variant，才用它作为下一批训练 gate。
5. 如果 M442 仍不对齐，后续训练只能小批量跑 official surface，不再相信本地
   candidate/train proxy。

## 清理原则

先不删除可复现链路上的 checkpoint 和 rows。可以先清理可再生的大型 surface /
cache 文件，再清失败分支 checkpoint。

### 必须保留

```text
最佳 checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-b500-v1/bm25sae_stageb_best.pt

M438a 训练记录:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-b500-v1/bm25sae_stageb_summary.json
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-b500-v1/events.jsonl
  /home/huoju/leask/logs/ii42_rlt_sae_q1_m438a_m428a_wide_policy_pairs_ndcggap_b500_v1.host.sh

M428a base checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt

M427a focused checkpoint:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m427a-init-q64d96-m310aligned-fiqagap-b500-probe-v1/bm25sae_stageb_best.pt

A13 init and q96 teacher:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-oldonly-pairwise-a6p50-stagea-v1/bm25sae_stagea_latest.pt
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1/bm25sae_stageb_best.pt

M436a rows needed to reproduce M438a:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-train-scifact-wide-policy-pair-source-rows-v1
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m436a-m428a-train-scifact-wide-policy-pairs-s4-rows-v1

M310 official roots:
  /home/huoju/leask/runs/ii42-m310b-official-roots-v1/{scifact,nfcorpus,fiqa}

M438a official eval JSON:
  /home/huoju/leask/runs/ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-m310style-surface-diagnostic-v1/{scifact,nfcorpus,fiqa}_q64d96_surface/cache_hit/m310_eval.json
```

### 第一批可清理：M441 可再生 posting surface/cache

M441 目录约 146G，主要用于证明 proxy mismatch。报告和 JSON summary 已足够
保留结论，大型 `posting_surface.jsonl` 可再生，优先清理。

保留：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-m441-train-surface-proxy-v1/m441_proxy_alignment_summary.json
/home/huoju/leask/runs/ii42-rlt-sae-q1-m441-train-surface-proxy-v1/m441_proxy_alignment_summary.md
/home/huoju/leask/runs/ii42-rlt-sae-q1-m441-train-surface-proxy-v1/**/m310_eval.json
/home/huoju/leask/runs/ii42-rlt-sae-q1-m441-train-surface-proxy-v1/logs/*
```

可删：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-m441-train-surface-proxy-v1/**/posting_surface.jsonl
/home/huoju/leask/runs/ii42-rlt-sae-q1-m441-train-surface-proxy-v1/**/posting_surface_summary.json
/home/huoju/leask/runs/ii42-rlt-sae-q1-m441-train-surface-proxy-v1/**/cache_miss
/home/huoju/leask/runs/ii42-rlt-sae-q1-m441-train-surface-proxy-v1/**/cache_hit
```

注意：如果删除整个 `cache_hit`/`cache_miss`，必须先把 `m310_eval.json`
拷贝到轻量归档位置，或保留对应 JSON 文件。

已执行清理记录：

```text
date: 2026-06-21
action:
  find /home/huoju/leask/runs/ii42-rlt-sae-q1-m441-train-surface-proxy-v1 \
    -name posting_surface.jsonl -delete
deleted:
  23 posting_surface.jsonl files under M441 train-split proxy output
preserved:
  m441_proxy_alignment_summary.{json,md}
  12 m310_eval.json files
  command/manifest logs
  all checkpoints outside M441 proxy output
disk:
  before df: 852G used, 18G available, 99%
  after df: 708G used, 162G available, 82%
  M441 proxy directory: 146G -> 985M
```

### 第二批可清理：失败训练分支 checkpoint

这些分支已有 summary/events 记录，checkpoint 不再作为后续 init：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-m439a-m428a-wide-policy-pairs-ndcggap-residual-b500-v1
/home/huoju/leask/runs/ii42-rlt-sae-q1-m439b-m428a-wide-policy-pairs-ndcggap-excess-b500-v1
/home/huoju/leask/runs/ii42-rlt-sae-q1-m438b-m428a-wide-policy-pairs-ndcggap-a2-b500-v1
/home/huoju/leask/runs/ii42-rlt-sae-q1-m440f-m428a-failureonly-policy-pairs-ndcggap-b500-v1
```

其中 M440f 应先保留 `summary/events/m310_eval` 作为 proxy 反例证据，再删
bulk checkpoint/surface。

已执行清理记录：

```text
date: 2026-06-21
action:
  deleted top-level *.pt files from:
    /home/huoju/leask/runs/ii42-rlt-sae-q1-m439a-m428a-wide-policy-pairs-ndcggap-residual-b500-v1
    /home/huoju/leask/runs/ii42-rlt-sae-q1-m439b-m428a-wide-policy-pairs-ndcggap-excess-b500-v1
    /home/huoju/leask/runs/ii42-rlt-sae-q1-m438b-m428a-wide-policy-pairs-ndcggap-a2-b500-v1
    /home/huoju/leask/runs/ii42-rlt-sae-q1-m440f-m428a-failureonly-policy-pairs-ndcggap-b500-v1
deleted:
  12 checkpoint files:
    bm25sae_stageb_best.pt
    bm25sae_stageb_step250.pt
    bm25sae_stageb_step500.pt
  across 4 failed training branches
preserved:
  bm25sae_stageb_summary.json
  events.jsonl
  log/host scripts under /home/huoju/leask/logs
disk:
  failed training dirs: 4 x 769M -> 4 x 52K
  df after cleanup: 705G used, 165G available, 82%
```

### 不建议现在清理

```text
M332/A13, M427a, M428a, M436a, M438a
M424/M426/M431a official eval summaries
M310 official roots
RLT-SAE-Q1_3-stage1.md
scripts/research_sae_m130_bm25sae_stage_b_train.py
scripts/research_sae_m434_policy_teacher_rows.py
scripts/research_sae_m441_proxy_alignment_report.py
scripts/run_ii42_rlt_sae_q1_m441_train_surface_proxy_tmux.sh
scripts/run_ii42_rlt_sae_q1_m441_finalize_eval_tmux.sh
```

## 最终判断

RLT-SAE Q1 系列已经证明了几件事：

- 新架构不是“天然追不上 old”。A13 + higher active profile、m310-style
  scorer、focused repair + recovery 都能真实提升 full-corpus 表现。
- 旧架构表现更好的一大原因是训练步数/数据量/active profile/source-fusion
  组合更强，不是单一 eval bug。
- 后续真正的 blocker 是 SciFact top-rank precision 与 promotion proxy
  失配。M438a 已经显示 NDCG-aware row-pair loss 能修一部分，但本地
  candidate/train proxy 会把优化方向带偏。
- 当前最佳可复现路径是：
  **A13 Stage-A -> A13 q96 teacher -> M427a -> M428a -> M436a rows -> M438a -> official M310-style surface**。
- 稳定超过 old m310b 的方式还没有找到；继续训练前必须先完成 heldout
  full-corpus proxy。
