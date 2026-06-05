# M160A Simple C6 消融实验计划

日期：2026-06-04

本文档定义围绕 `simple_c6` 的两批消融实验。目标不是重新堆回复杂 C6，而是
在 simple C6 的干净目标上逐项恢复一个机制，判断每个 loss 或训练设置对
sparse score geometry 的边际贡献。

## 1. 固定基线

所有实验默认使用同一份 C6 official dense-miss rows、同一个 broad Stage-B
initializer、同一个 fixed-profile eval。这样比较结果才主要反映 loss 或训练
设置本身，而不是数据、初始化或部署参数差异。

```text
baseline_name=simple_c6
baseline_checkpoint=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-loss-v1/bm25sae_stageb_best.pt

init_checkpoint=/home/huoju/leask/runs/bm25sae-m160a-latest-stageb-direct-v1/bm25sae_stageb_best.pt
train_rows=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows
eval_rows=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-eval-candidate-rows
eval_corpus=/home/huoju/leask/runs/m130-pplx-all-data-eval-corpus

n_features=16384
feature_k=96
steps=9000
eval_every=1000
candidate_k=160
batch_size=10
fusion_normalize_sae=true
weighted_row_sampling=true
initial_sae_scale=1.0
initial_bm25_scale=0.45
freeze_fusion_scales=true
```

simple C6 的 baseline loss：

```text
loss_multi_ce=1.0
loss_recall=0.0
loss_single_ce=0.0
loss_teacher_kl=0.0
loss_complement=0.0
loss_final_hard_pairwise=0.0
loss_sae_hard_pairwise=0.0
loss_reconstruction=0.0
loss_k_budget=0.0
loss_scale_regularization=0.0
```

## 2. 统一运行模板

建议所有 run 都用新的 `STAGE_C_RUN` 命名，并从 broad Stage-B 重新开始，而不
是从 simple C6 checkpoint 继续训练。这样每个实验都是 clean ablation。

命名规则：

```text
ii42-m160a-stageb-direct-c6-simple-ablate-{batch}-{factor}-{value}-v1
```

例如：

```text
ii42-m160a-stageb-direct-c6-simple-ablate-b1-teacherkl015-v1
ii42-m160a-stageb-direct-c6-simple-ablate-b1-complement025-v1
```

运行模板：

```bash
STAGE_C_RUN=<run_name> \
SESSION=<run_name> \
INIT_CHECKPOINT=/home/huoju/leask/runs/bm25sae-m160a-latest-stageb-direct-v1/bm25sae_stageb_best.pt \
STAGE_C_STEPS=9000 \
STAGE_C_EVAL_EVERY=1000 \
STAGE_C_TRAIN_EXTRA_ARGS="<loss args>" \
scripts/run_ii42_m160a_stageb_direct_c6_official_dense_miss_local_continue.sh
```

每个实验的 `<loss args>` 都必须显式列出所有 loss 权重，避免继承复杂 C6 的
默认参数。

通用 simple args：

```text
--fusion-normalize-sae
--weighted-row-sampling
--freeze-fusion-scales
--initial-sae-scale 1.0
--initial-bm25-scale 0.45
--loss-recall 0.0
--loss-single-ce 0.0
--loss-multi-ce 1.0
--loss-teacher-kl 0.0
--loss-complement 0.0
--loss-final-hard-pairwise 0.0
--loss-sae-hard-pairwise 0.0
--loss-reconstruction 0.0
--loss-k-budget 0.0
--loss-scale-regularization 0.0
--selection-hit-k 20
--selection-hit-weight 1.3
--selection-mrr-weight 0.8
--selection-scale-drift-weight 0.0
```

## 3. Batch 1: 高信息量单点消融

Batch 1 的目标是先判断每类辅助项的方向。每个实验只改变一个因素，训练
`9000` steps。第一批不做组合实验。

### 3.1 B1-TK: simple + teacher KL

```text
run=ii42-m160a-stageb-direct-c6-simple-ablate-b1-teacherkl015-v1
loss_teacher_kl=0.15
其他 loss 维持 simple baseline
```

目的：

- 测试 dense teacher geometry preservation 是否有益；
- 判断 dense ordering 保护是在提升泛化，还是牵制 qrel ranking。

重点观察：

- `MRR@20` / `MAP@100` 是否下降；
- `BM25+SAE R@100` / `SAE R@1000` 是否提升；
- dense-hit miss 是否减少；
- Spearman/Jaccard 是否更接近 dense。

预期解释：

- 如果 recall 提升但 MRR/MAP 下降，teacher KL 更像 recall-control；
- 如果 MRR/MAP 和 SAE@1000 同时提升，说明 simple 可能需要少量 dense
  geometry anchor。

### 3.2 B1-CP: simple + complement loss

```text
run=ii42-m160a-stageb-direct-c6-simple-ablate-b1-complement025-v1
loss_complement=0.25
其他 loss 维持 simple baseline
```

目的：

- 测试 BM25 弱处是否需要单独补；
- 观察 complement 是否能继续降低 dense-hit/BM25+SAE-miss。

重点观察：

- `BM25+SAE R@100`；
- dense-hit / BM25+SAE-miss；
- `SAE R@1000`；
- postings touched 和 top1% postings share。

预期解释：

- 如果 R@100 提升但 fanout 大幅增加，complement 是覆盖增强但 serving 成本高；
- 如果 MRR/MAP 不掉且 fanout 不升，则 complement 值得 batch 2 扩展。

### 3.3 B1-RC: simple + recall loss

```text
run=ii42-m160a-stageb-direct-c6-simple-ablate-b1-recall050-v1
loss_recall=0.50
其他 loss 维持 simple baseline
```

目的：

- 测试 differentiable retrieval mask 的 coverage 约束是否还缺；
- 判断 simple 是否已经足够覆盖，还是需要 recall auxiliary。

重点观察：

- `SAE R@100` / `SAE R@1000`；
- query hit@1000；
- `BM25+SAE R@100`；
- top1% postings share / doc DF Gini。

预期解释：

- 如果 SAE@1000 提升但 postings 明显增加，recall loss 是覆盖换成本；
- 如果 SAE@1000 和 MRR/MAP 同时提升，recall loss 可能是最值得恢复的项。

### 3.4 B1-FH: simple + final hard pairwise

```text
run=ii42-m160a-stageb-direct-c6-simple-ablate-b1-finalhard010-v1
loss_final_hard_pairwise=0.10
其他 loss 维持 simple baseline
```

目的：

- 测试是否能进一步压低 top negative；
- 验证 simple 当前的优势是否还能通过 hard-negative ordering 增强。

重点观察：

- `MRR@20` / `MAP@100`；
- atom positive-negative margin；
- negative shared-atom contribution；
- first positive rank bucket。

预期解释：

- 这是 Batch 1 中最可能强化 simple 优势的实验；
- 如果它提升 MRR/MAP 且不增加 fanout，应优先进入 Batch 2 做强度 sweep。

## 4. Batch 1 的评估和对比

每个 Batch 1 checkpoint 完成后，都加入同一个 fixed-profile full eval matrix：

```text
eval_output_root=/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1
doc_active_k=96
query_active_k=96
max_df_ratio=0.12
score_fusion_sae_weight=1.0
score_fusion_bm25_weight=0.45
top_k=100
```

### 4.1 脚本化执行

Batch 1 的四个单点消融由脚本统一调度：

```bash
scripts/run_ii42_m160a_simple_c6_ablation_batch1.sh
```

默认顺序为 `b1-finalhard010`、`b1-teacherkl015`、`b1-complement025`、
`b1-recall050`。每个 run 都从 broad Stage-B initializer 启动，默认
`steps=9000`、`eval_every=1000`、`candidate_k=160`、`batch_size=10`，并显式
写出完整 simple loss 参数。

Dry-run 查看命令和参数，不启动训练：

```bash
DRY_RUN=1 scripts/run_ii42_m160a_simple_c6_ablation_batch1.sh
```

只启动第一个实验：

```bash
ONLY=b1-finalhard010 scripts/run_ii42_m160a_simple_c6_ablation_batch1.sh
```

full-corpus eval 默认集中写入
`$RUNS_ROOT/ii42-m160a-simple-c6-ablation-fixed-eval-v1/<run_key>`，也可以用
`EVAL_MATRIX_ROOT` 覆盖。每个非 dry-run 会在对应 `OUTPUT_DIR` 写入
`ablation_metadata.txt`，记录 `run_key`、`run_name`、`init_checkpoint`、
训练/评估 rows、`eval_output`、训练步数和 loss 参数。完成 fixed-profile eval
后，可直接对 `EVAL_MATRIX_ROOT` 生成汇总矩阵：

```bash
python3 scripts/research_sae_m160_ablation_matrix.py \
  --eval-root /home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1
```

Batch 1 每个 run 都做三层评估：

1. full-corpus fixed-profile eval；
2. rankings-artifact PAE probe；
3. follow-up geometry probe。

必须与以下 checkpoint 同表比较：

```text
broad_stageb
complex_c6
simple_c6
B1-TK
B1-CP
B1-RC
B1-FH
```

Batch 1 的胜出标准：

- 主指标：`MRR@20`、`MAP@100`；
- 次指标：`BM25+SAE R@100`、`SAE R@100`、`SAE R@1000`；
- 成本指标：postings touched、top1% postings share、doc DF Gini；
- 稳定性指标：active atom Jaccard、SAE top100 Jaccard；
- 判别性指标：atom margin、negative shared-atom contribution。

建议判定规则：

```text
主 checkpoint 候选:
  MRR@20 或 MAP@100 超过 simple_c6，
  且 SAE R@1000 不低于 simple_c6 0.002 以上，
  且 postings touched 不高于 simple_c6 10% 以上。

recall-control 候选:
  BM25+SAE R@100 或 SAE R@1000 明显超过 simple_c6，
  但 MRR@20/MAP@100 下降。

淘汰:
  MRR@20/MAP@100 下降，
  SAE@1000 不升，
  fanout/postings 增加。
```

## 5. Batch 2: 强度 sweep、初始化和训练形态确认

Batch 2 在 Batch 1 后运行。目标是确认方向、查找最小有效权重，并检查 simple
结论是否依赖训练步数、初始化或 frozen scale。

Batch 2 不建议一次性全跑所有组合。先跑单因素 sweep，再根据结果只组合
Batch 1 的胜出项。

### 5.1 Teacher KL 强度 sweep

```text
run=ii42-m160a-stageb-direct-c6-simple-ablate-b2-teacherkl005-v1
loss_teacher_kl=0.05

run=ii42-m160a-stageb-direct-c6-simple-ablate-b2-teacherkl030-v1
loss_teacher_kl=0.30
```

对比 B1 的 `teacher_kl=0.15`，判断 teacher anchor 的剂量曲线。

解释重点：

- `0.05` 有效、`0.30` 伤排序：只需要极弱 dense anchor；
- `0.30` 才有效：simple 可能过度偏离 dense geometry；
- 三者都不如 simple：teacher KL 不应恢复。

### 5.2 Complement 强度 sweep

```text
run=ii42-m160a-stageb-direct-c6-simple-ablate-b2-complement010-v1
loss_complement=0.10

run=ii42-m160a-stageb-direct-c6-simple-ablate-b2-complement050-v1
loss_complement=0.50
```

对比 B1 的 `complement=0.25`。

解释重点：

- 如果 complement 越高，R@100 越高但 fanout 越高，应把它定位为
  recall-control；
- 如果 `0.10` 就有效且成本低，可以考虑作为 simple+small-complement 主线。

### 5.3 Recall loss 强度 sweep

```text
run=ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall020-v1
loss_recall=0.20

run=ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall100-v1
loss_recall=1.00
```

对比 B1 的 `recall=0.50`。

解释重点：

- 检查 SAE@1000 的提升是否单调；
- 检查 high recall 是否通过高 DF atoms 实现；
- 如果 `0.20` 足够，优先低权重。

### 5.4 Hard pairwise sweep

```text
run=ii42-m160a-stageb-direct-c6-simple-ablate-b2-finalhard005-v1
loss_final_hard_pairwise=0.05

run=ii42-m160a-stageb-direct-c6-simple-ablate-b2-finalhard020-v1
loss_final_hard_pairwise=0.20

run=ii42-m160a-stageb-direct-c6-simple-ablate-b2-saehard010-v1
loss_sae_hard_pairwise=0.10
```

注意 `final_hard_pairwise` 和 `sae_hard_pairwise` 要分开跑，不能在第一轮合并。

解释重点：

- `final_hard_pairwise` 作用在 BM25+SAE fused scores，更贴近最终排序；
- `sae_hard_pairwise` 直接作用在 SAE scores，更能测试 sparse geometry 本体；
- 如果 SAE-hard 提升 SAE-only 但伤 fusion，需要谨慎。

### 5.5 Fusion scale 消融

```text
run=ii42-m160a-stageb-direct-c6-simple-ablate-b2-unfreeze-scale-v1
freeze_fusion_scales=false
loss_scale_regularization=0.0
initial_sae_scale=1.0
initial_bm25_scale=0.45
```

可选第二个 scale run：

```text
run=ii42-m160a-stageb-direct-c6-simple-ablate-b2-unfreeze-scale-reg001-v1
freeze_fusion_scales=false
loss_scale_regularization=0.01
target_sae_scale=1.0
target_bm25_scale=0.45
```

目的：

- 诊断 simple 的收益是否还能被全局 calibrator 放大；
- 不建议直接用 unfreeze 结果替代 frozen 主 checkpoint，除非 SAE-only 也同步提升。

解释重点：

- 只提升 BM25+SAE，不提升 SAE-only：主要是 calibrator 效果；
- SAE-only 同时提升：scale 变化可能影响训练轨迹，不只是后处理。

### 5.6 Reconstruction 小权重

```text
run=ii42-m160a-stageb-direct-c6-simple-ablate-b2-recon001-v1
loss_reconstruction=0.001

run=ii42-m160a-stageb-direct-c6-simple-ablate-b2-recon005-v1
loss_reconstruction=0.005
```

目的：

- 测试 reconstruction 是否能改善 local continuity / atom stability；
- 判断 reconstruction 是否会把 geometry 拉回相似性而损害 qrel ranking。

解释重点：

- 如果 continuity 改善但 MRR/MAP 下滑，不应进入主模型；
- 如果 reconstruction 小权重能降低 fanout 且不伤排序，可进一步保留。

### 5.7 训练步数消融

这组可以不重训前半段，而是优先使用训练中保存的 step checkpoint。如果没有
step checkpoint，再按相同配置重跑短步数。

```text
simple_c6_step3000
simple_c6_step6000
simple_c6_step9000
simple_c6_step12000
```

目的：

- 判断 simple 是否在 9000 steps 前已经达到主要收益；
- 检查 12000 steps 是否过训或继续提升；
- 比较 best 与 latest 的差异。

解释重点：

- 如果 6000 已接近 9000，后续 ablation 可以缩短；
- 如果 12000 提升 SAE@1000 但 MRR/MAP 下降，说明需要 early stopping；
- 如果 latest 明显差于 best，主线必须按 eval-best checkpoint 选型。

### 5.8 初始化消融

```text
run=ii42-m160a-stageb-direct-c6-simple-ablate-b2-init-stagea-cont-e3-v1
init_checkpoint=/home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-cont-e3-v1/bm25sae_stagea_best.pt
loss=simple baseline

run=ii42-m160a-stageb-direct-c6-simple-ablate-b2-init-complex-continue-v1
init_checkpoint=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1/bm25sae_stageb_best.pt
loss=simple baseline
```

目的：

- 测试 broad Stage-B 是否是 simple C6 的必要中间阶段；
- 测试复杂 C6 能否被 simple objective 继续“拉回”更好的 ranking geometry。

解释重点：

- Stage-A init 明显差：broad Stage-B 是必要中间层；
- Stage-A init 接近 broad init：可以考虑压缩训练 pipeline；
- complex continue 不能超过 broad init simple：复杂 C6 已经把 geometry 推到不利局部；
- complex continue 超过 simple：说明复杂 C6 的 coverage 可被 simple objective 修正。

## 6. Batch 2 的评估策略

Batch 2 run 数更多，评估分两层：

第一层，所有 Batch 2 checkpoint 都做 fixed-profile full eval：

```text
BM25+SAE R@100
MRR@20
NDCG@10
MAP@100
SAE R@100
postings touched
```

第二层，只对以下 checkpoint 做完整 follow-up geometry probe：

```text
每类 sweep 中最好的一个
任何超过 simple_c6 的 checkpoint
任何 R@100 明显高但 MRR/MAP 下降的 recall-control candidate
任何 postings/fanout 异常升高的 checkpoint
```

这样可以避免把最重的 geometry probe 花在明显淘汰的 run 上。

Batch 2 最终对比表建议包括：

```text
simple_c6
complex_c6
B1 winner(s)
B2 sweep winner(s)
B2 unfreeze-scale
B2 best init-ablation
```

## 7. 最终选择规则

主 checkpoint 的选择优先级：

```text
1. MRR@20 / MAP@100
2. SAE R@100 / SAE R@1000
3. BM25+SAE R@100
4. atom margin 与 negative shared-atom contribution
5. postings touched / top1% postings share / doc DF Gini
6. local continuity 是否显著劣化
```

具体规则：

- 如果某个 ablation 同时超过 simple 的 MRR@20、MAP@100，并保持 SAE@1000 和
  fanout 不退化，它可以替代 simple 作为主 checkpoint；
- 如果某个 ablation 只提高 R@100 或 SAE@1000，但明显降低 MRR/MAP，它作为
  recall-control checkpoint；
- 如果某个 ablation 只靠 unfreeze scale 提升 BM25+SAE，不提升 SAE-only 和
  atom margin，它不算 geometry 改善；
- 如果某个 ablation 提升指标但 top1% postings share 或 postings touched
  大幅上升，需要按 serving 成本单独评估，不能直接定为主线。

推荐最终产物：

```text
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/ablation_matrix.json
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/ablation_matrix.md
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-geometry-v1/
docs/research-reports/ii42-m160a-simple-c6-ablation-results-report.zh.md
```

## 8. 推荐执行顺序

第一批按以下顺序跑：

```text
1. B1-FH final_hard_pairwise=0.10
2. B1-TK teacher_kl=0.15
3. B1-CP complement=0.25
4. B1-RC recall=0.50
```

理由：

- final hard pairwise 最可能增强 simple 当前的 false-positive 抑制优势；
- teacher KL 最能回答 dense geometry 是否应该保留；
- complement 和 recall 更偏 coverage，需要同时看 fanout。

第二批按 Batch 1 结果调整顺序：

```text
1. 对 Batch 1 胜出项做强度 sweep；
2. 跑 unfreeze scale，判断 calibrator 上限；
3. 跑 step 消融，确认 9000 是否必要；
4. 跑 reconstruction 小权重；
5. 跑 initialization 消融。
```

如果 Batch 1 没有任何实验超过 simple，则 Batch 2 仍然值得跑，但重点从
“寻找更好主模型”转为“确认 simple 为什么已经足够好”。

基于 Batch 1 full eval 和 geometry/probe 准备，Batch 2 的实际执行优先级调整为：

```text
1. b2-recall020
2. b2-recall100
3. b2-teacherkl005
4. b2-recall050-teacherkl005
5. b2-finalhard005
6. b2-complement010
7. b2-teacherkl030
8. b2-complement050
9. b2-finalhard020
10. b2-saehard010
11. b2-recon001
12. b2-recon005
13. b2-unfreeze-scale
14. b2-unfreeze-scale-reg001
```

执行上不建议一次性跑满 14 个。先顺序跑前 4 个 recall/teacher-KL
强度与组合项；如果其中出现 MRR/MAP、SAE-only recall 或 geometry 指标优于
`simple_c6` 且 fanout 不退化，再继续跑第 5-6 个 hard/complement 低权重项。
第 7 个之后作为按结果触发的确认项：只有当低权重方向有效、需要剂量曲线或
scale/reconstruction 解释时再继续。

## 9. 执行记录

### 2026-06-04: Batch 1 脚本与 B1-FH 启动

已完成脚本化准备：

```text
scripts/run_ii42_m160a_simple_c6_ablation_batch1.sh
scripts/research_sae_m160_ablation_matrix.py
```

本地验证：

```text
bash -n scripts/run_ii42_m160a_simple_c6_ablation_batch1.sh
python3 scripts/research_sae_m160_ablation_matrix.py --help
DRY_RUN=1 ONLY=b1-finalhard010 scripts/run_ii42_m160a_simple_c6_ablation_batch1.sh
RUNS_ROOT=/tmp/ii42-m160a-metadata-review ONLY=b1-finalhard010 METADATA_ONLY=1 scripts/run_ii42_m160a_simple_c6_ablation_batch1.sh
git diff --check
```

均已通过。`METADATA_ONLY=1` 验证了 metadata 写入，不进入 Docker，不启动训练。

已启动第一组实验：

```text
run_key=b1-finalhard010
run_name=ii42-m160a-stageb-direct-c6-simple-ablate-b1-finalhard010-v1
started_at=2026-06-04T20:22:52Z
container=ii42_m160a_simple_c6_ablation_b1_finalhard010_v1
container_id=2d284b75274ccadf785f9555aaec9fe2a17d5baf89bc9847c4fbe72ab8f8aa9d
clearml_task_id=b689624fef484010914e86910abb1b2a
checkpoint_output=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-ablate-b1-finalhard010-v1
fixed_eval_output=/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b1-finalhard010
log=/home/huoju/leask/logs/ii42_m160a_simple_c6_ablation_b1_finalhard010_v1.log
status_file=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-ablate-b1-finalhard010-v1/ablation_run_status.txt
```

当前训练已写出 step 1 eval event 和 `bm25sae_stageb_best.pt`。step 1 的
C6 candidate-row validation 指标仅用于确认训练入口和参数有效，不作为
full-corpus 决策依据：

```text
step=1
eval/all bm25_sae_model mrr@20=0.836670
eval/all sae_model mrr@20=0.827494
scale_sae=1.0
scale_bm25=0.45
loss_final_hard_pairwise=0.357478
weighted_loss=3.547795
```

等待 `9000` steps 完成后，需要执行：

```text
1. 确认 fixed_eval_output 下生成 m110_full_corpus_index_eval.json、
   m110_full_corpus_rankings.jsonl、bm25sae_miss_taxonomy.json。
2. 用 scripts/research_sae_m160_ablation_matrix.py 对 EVAL_MATRIX_ROOT 生成
   ablation_matrix.json/md。
3. 将 b1-finalhard010 与 simple_c6、complex_c6、broad_stageb 同表比较。
4. 若无启动/训练异常，再顺序启动 b1-teacherkl015。
```

### 2026-06-04: B1-FH full-corpus eval 完成

`b1-finalhard010` 已完成 9000 steps 训练和 fixed-profile full-corpus eval。
完成确认时间：`2026-06-04T21:24:41Z`。

完成证据：

```text
checkpoint_output=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-ablate-b1-finalhard010-v1
fixed_eval_output=/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b1-finalhard010
fixed_eval_files:
  m110_full_corpus_index_eval.json
  m110_full_corpus_rankings.jsonl
  bm25sae_miss_taxonomy.json
log=/home/huoju/leask/logs/ii42_m160a_simple_c6_ablation_b1_finalhard010_v1.log
```

已生成矩阵：

```text
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/ablation_matrix.json
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/ablation_matrix.md
```

同表关键指标：

```text
checkpoint        bm25+sae_mrr@20  bm25+sae_map@100  bm25+sae_ndcg@10  bm25+sae_recall@100  sae_mrr@20  sae_map@100  sae_recall@100  sae_postings_touched
broad_stageb      0.278353         0.141236          0.206638          0.311401             0.264802    0.140091     0.294293        2241564.8
complex_c6        0.297991         0.150403          0.224911          0.335390             0.292244    0.154109     0.327902        2318260.8
simple_c6         0.334185         0.159863          0.241635          0.333443             0.330938    0.161333     0.337832        2093146.4
b1-finalhard010   0.333534         0.156416          0.239282          0.336446             0.327758    0.158634     0.337644        2089921.6
```

初步读法：

- `b1-finalhard010` 的 `BM25+SAE R@100` 高于 `simple_c6`（0.336446 vs
  0.333443），但 `MRR@20`、`MAP@100`、`NDCG@10` 均略低于 `simple_c6`。
- `SAE R@100` 与 `simple_c6` 基本持平（0.337644 vs 0.337832），但
  `SAE MRR@20` 和 `SAE MAP@100` 略低。
- postings touched 略低于 `simple_c6`（2089921.6 vs 2093146.4），没有观察到
  fanout 增加。
- 这一轮事实更接近“轻微 coverage 增益、排序指标小幅回落、成本不升”的形态；
  需要等待其他 Batch 1 单点实验同表后再做最终判断。

### 2026-06-04: B1-TK 启动

已确认 `b1-teacherkl015` 不存在同名运行中容器，且没有既有 checkpoint/fixed-eval
完成结果；随后启动下一组：

```text
command=ONLY=b1-teacherkl015 scripts/run_ii42_m160a_simple_c6_ablation_batch1.sh
run_key=b1-teacherkl015
run_name=ii42-m160a-stageb-direct-c6-simple-ablate-b1-teacherkl015-v1
started_at=2026-06-04T21:25:07Z
container=ii42_m160a_simple_c6_ablation_b1_teacherkl015_v1
container_id=096f1e02c4bb
checkpoint_output=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-ablate-b1-teacherkl015-v1
fixed_eval_output=/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b1-teacherkl015
log=/home/huoju/leask/logs/ii42_m160a_simple_c6_ablation_b1_teacherkl015_v1.log
status=running at launch confirmation
```

`b1-teacherkl015` 随后也已完成 9000 steps 训练和 fixed-profile full-corpus eval。
完成确认时间：`2026-06-04T22:24:02Z`。启动命令前台会话已自然退出，Docker
列表中已无同名容器，推测容器由脚本自动清理。

完成证据：

```text
fixed_eval_output=/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b1-teacherkl015
fixed_eval_files:
  m110_full_corpus_index_eval.json
  m110_full_corpus_rankings.jsonl
  bm25sae_miss_taxonomy.json
matrix_status=ablation_matrix.json/md 已重新生成并包含 b1-teacherkl015
```

full-corpus 矩阵当前行：

```text
b1-teacherkl015  bm25+sae_mrr@20=0.327621  bm25+sae_map@100=0.158093  bm25+sae_recall@100=0.337710  sae_mrr@20=0.331884  sae_map@100=0.161397  sae_recall@100=0.340037  sae_postings_touched=2072236.0
```

初步读法：

- `b1-teacherkl015` 提高了 SAE-only 指标：`SAE R@100` 高于 `simple_c6`
  （0.340037 vs 0.337832），`SAE MRR@20` 也略高（0.331884 vs 0.330938）。
- `BM25+SAE R@100` 也高于 `simple_c6`（0.337710 vs 0.333443）。
- 但 `BM25+SAE MRR@20` 明显低于 `simple_c6`（0.327621 vs 0.334185）。
- 这更像 coverage / SAE-only 增益，而不是 fused ranking 主模型候选；需要等待
  Batch 1 其余单点实验后再做最终判断。

### 2026-06-04: 矩阵脚本修正

发现 `research_sae_m160_ablation_matrix.py` 自动扫描 `eval_root` 时会把
`ablation_matrix.json` 当作 checkpoint，导致 `ablation_matrix.md` 出现错误的
`ablation_matrix` 空指标行。已修正为：自动扫描 `eval_root` 时只收集子目录
checkpoint；显式 `--checkpoint NAME=DIR_OR_JSON` 仍支持直接指向 JSON 文件。

修正后已重新生成：

```text
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/ablation_matrix.json
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/ablation_matrix.md
```

截至 Batch 1 全部完成后，最终矩阵只包含：

```text
broad_stageb
complex_c6
simple_c6
b1-finalhard010
b1-teacherkl015
b1-complement025
b1-recall050
```

### 2026-06-04: B1-CP 启动

已确认 `b1-complement025` 不存在同名运行中容器，且
`/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b1-complement025`
下没有既有完整 fixed-eval 结果；随后启动下一组：

```text
command=ONLY=b1-complement025 scripts/run_ii42_m160a_simple_c6_ablation_batch1.sh
run_key=b1-complement025
run_name=ii42-m160a-stageb-direct-c6-simple-ablate-b1-complement025-v1
started_at=2026-06-04T22:27:52Z
container=ii42_m160a_simple_c6_ablation_b1_complement025_v1
container_id=df9ed9abe2c1
checkpoint_output=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-ablate-b1-complement025-v1
fixed_eval_output=/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b1-complement025
log=/home/huoju/leask/logs/ii42_m160a_simple_c6_ablation_b1_complement025_v1.log
status=running at 2026-06-04T22:30:17Z
```

step 1 已写出：

```text
step=1
eval/all bm25_sae_model mrr@20=0.836856
eval/all sae_model mrr@20=0.827371
```

`b1-recall050` 未启动，仍保持单 GPU 顺序执行。

`b1-complement025` 随后完成 9000 steps 训练和 fixed-profile full-corpus eval。
完成确认时间：`2026-06-04T23:26:00Z`。训练 best event 为 step 8000，容器由脚本
自动清理。

完成证据：

```text
fixed_eval_output=/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b1-complement025
fixed_eval_files:
  m110_full_corpus_index_eval.json
  m110_full_corpus_rankings.jsonl
  bm25sae_miss_taxonomy.json
matrix_status=ablation_matrix.json/md 已重新生成并包含 b1-complement025
```

full-corpus 矩阵当前行：

```text
b1-complement025  bm25+sae_mrr@20=0.313863  bm25+sae_map@100=0.152032  bm25+sae_recall@100=0.333885  sae_mrr@20=0.313042  sae_map@100=0.156114  sae_recall@100=0.330193  sae_postings_touched=2056813.5
```

初步读法：

- 相比 `simple_c6`，`b1-complement025` 的 `BM25+SAE R@100` 基本持平且略高
  （0.333885 vs 0.333443）。
- `BM25+SAE MRR@20`、`MAP@100`、`NDCG@10` 均低于 `simple_c6`
  （0.313863/0.152032/0.229881 vs 0.334185/0.159863/0.241635）。
- SAE-only 指标也低于 `simple_c6`：`SAE MRR@20=0.313042`、`SAE MAP@100=0.156114`、
  `SAE R@100=0.330193`，均低于 `simple_c6` 的 0.330938/0.161333/0.337832。
- postings touched 低于 `simple_c6`（2056813.5 vs 2093146.4），没有观察到 fanout
  增加；这一轮事实更像成本略降、R@100 不变、排序和 SAE-only 指标下降。

### 2026-06-04: B1-RC 启动

已确认 `b1-recall050` 不存在同名运行中容器，且
`/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b1-recall050`
下没有既有完整 fixed-eval 结果；随后启动最后一组 Batch 1：

```text
command=ONLY=b1-recall050 scripts/run_ii42_m160a_simple_c6_ablation_batch1.sh
run_key=b1-recall050
run_name=ii42-m160a-stageb-direct-c6-simple-ablate-b1-recall050-v1
container=ii42_m160a_simple_c6_ablation_b1_recall050_v1
container_id=6f2b9ff0ca40
checkpoint_output=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-ablate-b1-recall050-v1
fixed_eval_output=/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b1-recall050
log=/home/huoju/leask/logs/ii42_m160a_simple_c6_ablation_b1_recall050_v1.log
nohup_log=/home/huoju/leask/logs/ii42_m160a_simple_c6_ablation_b1_recall050_v1.nohup.log
status=running at step 1 confirmation
```

step 1 已写出：

```text
step=1
eval/all bm25_sae_model mrr@20=0.836763
eval/all sae_model mrr@20=0.827566
```

`b1-recall050` 随后完成 9000 steps 训练和 fixed-profile full-corpus eval。
完成确认时间：`2026-06-05T00:28:06Z`。容器由脚本自动清理。

完成证据：

```text
fixed_eval_output=/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b1-recall050
fixed_eval_files:
  m110_full_corpus_index_eval.json
  m110_full_corpus_rankings.jsonl
  bm25sae_miss_taxonomy.json
matrix_status=ablation_matrix.json/md 已重新生成并包含 b1-recall050
```

full-corpus 矩阵当前行：

```text
b1-recall050  bm25+sae_mrr@20=0.333505  bm25+sae_map@100=0.159701  bm25+sae_ndcg@10=0.242293  bm25+sae_recall@100=0.337679  sae_mrr@20=0.330465  sae_map@100=0.161971  sae_recall@100=0.340495  sae_postings_touched=2105688.4
```

初步读法：

- `b1-recall050` 是 Batch 1 中最接近 `simple_c6` 的变体。
- 相比 `simple_c6`，`BM25+SAE MRR@20` 略低（0.333505 vs 0.334185），
  `BM25+SAE MAP@100` 也极小幅低于 `simple_c6`（0.159701 vs 0.159863）。
- 但 `BM25+SAE NDCG@10` 和 `R@100` 高于 `simple_c6`
  （0.242293/0.337679 vs 0.241635/0.333443），SAE-only 的 `MAP@100`
  和 `R@100` 也更高（0.161971/0.340495 vs 0.161333/0.337832）。
- postings touched 高于 `simple_c6`（2105688.4 vs 2093146.4），增幅约 0.6%；
  成本上升很小，但这说明 recall loss 的收益主要来自更宽的 sparse 命中面，而不是
  更低 fanout 的表达。

### 2026-06-05: Batch 1 当前结论

当前 full-corpus 对比矩阵：

```text
checkpoint        bm25+sae_mrr@20  bm25+sae_map@100  bm25+sae_ndcg@10  bm25+sae_recall@100  sae_mrr@20  sae_map@100  sae_recall@100  sae_postings_touched
broad_stageb      0.278353         0.141236          0.206638          0.311401             0.264802    0.140091     0.294293        2241564.8
complex_c6        0.297991         0.150403          0.224911          0.335390             0.292244    0.154109     0.327902        2318260.8
simple_c6         0.334185         0.159863          0.241635          0.333443             0.330938    0.161333     0.337832        2093146.4
b1-finalhard010   0.333534         0.156416          0.239282          0.336446             0.327758    0.158634     0.337644        2089921.6
b1-teacherkl015   0.327621         0.158093          0.239911          0.337710             0.331884    0.161397     0.340037        2072236.0
b1-complement025  0.313863         0.152032          0.229881          0.333885             0.313042    0.156114     0.330193        2056813.5
b1-recall050      0.333505         0.159701          0.242293          0.337679             0.330465    0.161971     0.340495        2105688.4
```

阶段性判断：

- `simple_c6` 仍然是 fused ranking 的主基线：`BM25+SAE MRR@20` 和
  `MAP@100` 仍最高。
- `b1-recall050` 是最值得进入第二批组合实验的单项改动：它几乎保持
  `simple_c6` 的 fused MRR/MAP，同时提升 `NDCG@10`、`R@100`、SAE-only
  `MAP@100/R@100`。
- `b1-finalhard010` 适合作为“覆盖面略增但排序略降”的对照，不宜单独替代
  `simple_c6`。
- `b1-teacherkl015` 对 SAE-only 和召回有帮助，但 fused MRR 损失较明显；
  若继续探索，更适合作为低权重组合项，而不是单独主线。
- `b1-complement025` 的主要价值是降低 postings/fanout；但排序质量下降较大，
  不建议作为主线，除非下一阶段目标转向极限存储/查询成本。

### 2026-06-05: Batch 1 PAE / geometry probe 结果

已生成 rankings-artifact PAE-style geometry matrix：

```text
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-geometry-v1/pae_rankings_top100/geometry_matrix.json
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-geometry-v1/pae_rankings_top100/geometry_matrix.md
```

这一步只读取 fixed-profile full eval 的 `m110_full_corpus_rankings.jsonl`、
`m110_full_corpus_index_eval.json` 和 miss taxonomy，不重新编码 checkpoint。
它用于回答 dense geometry 是否被保留、dense-hit miss 是否减少、fused rank
是否稳定。

关键 PAE 指标：

```text
checkpoint        dense_preserve  dense_hit_miss  pair_inv  dense_fused_jaccard  sae_postings
simple_c6         0.777907        0.021445        0.302617  0.326791            2093146.4
b1-finalhard010   0.779066        0.015801        0.300975  0.325537            2089921.6
b1-teacherkl015   0.772398        0.021445        0.301720  0.325352            2072236.0
b1-complement025  0.768049        0.016930        0.304261  0.327081            2056813.5
b1-recall050      0.783995        0.018059        0.299897  0.326992            2105688.4
```

读法：

- `b1-recall050` 的 dense positive preservation 最高（0.783995），pairwise
  inversion 也最低（0.299897），说明它最像是在保持 simple 的排序面同时扩大
  覆盖；这支持它进入 Batch 2。
- `b1-finalhard010` 的 dense-hit miss rate 最低（0.015801），但 MAP/NDCG
  回落，说明 hard pairwise 修正了一部分 dense 可召回但 fused 漏掉的点，同时没有
  改善整体排序精度。
- `b1-teacherkl015` 的 dense preservation 低于 `simple_c6`，这与“teacher KL
  必然更贴近 dense”不同；实际更像增加了 SAE-only 覆盖，但融合排序面没有被稳定住。
- `b1-complement025` postings 最低，但 dense preservation 和 fused MRR 都弱；
  它不是质量主线。

随后对四个 Batch 1 checkpoint 复用
`scripts/research_sae_m160_followup_geometry_probe.py` 跑了更重的 checkpoint
probe。该 probe 重新加载 checkpoint、编码 993,336 docs / 886 queries，并计算
SAE@1000 coverage、local continuity、atom utility、DF Gini / top1% postings
share。输出目录：

```text
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-geometry-v1/followup/b1-finalhard010
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-geometry-v1/followup/b1-teacherkl015
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-geometry-v1/followup/b1-complement025
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-geometry-v1/followup/b1-recall050
```

与历史 `simple_c6` follow-up probe 对齐后的关键指标：

```text
checkpoint        sae_r100  sae_r1000  query_hit100  query_hit1000  rank_drift  atom_jacc  top1_df_share  sae_margin  fused_margin
simple_c6         0.337832  0.495963   0.759594      0.872460       87.259      0.147477   0.146050       0.099585    0.125346
b1-finalhard010   0.337644  0.494553   0.760722      0.869074       71.195      0.147137   0.145283       0.099195    0.124273
b1-teacherkl015   0.340037  0.497201   0.766366      0.874718       77.002      0.147081   0.144790       0.099922    0.126686
b1-complement025  0.330193  0.484601   0.751693      0.866817       70.976      0.155574   0.146297       0.102521    0.124950
b1-recall050      0.340495  0.496008   0.759594      0.866817       75.508      0.145243   0.145972       0.099190    0.124806
```

补充判断：

- `b1-teacherkl015` 的 SAE@1000、query hit@100/1000、fused atom margin 都最好；
  它证明 teacher KL 对覆盖和 atom utility 有正贡献。但 fused MRR@20 只有
  0.327621，说明这个权重下会牺牲最终排序，Batch 2 只能降权或与 recall 组合验证。
- `b1-recall050` 的 SAE R@100 最高（0.340495），full eval 的 NDCG@10/R@100
  也最好之一；它虽然 SAE@1000 没超过 teacher KL，但更接近 `simple_c6` 的
  fused MRR/MAP，是当前最实用的单点候选。
- `b1-finalhard010` 和 `b1-complement025` 都显著降低 local first-positive rank
  drift，但这没有带来 MRR/MAP 优势。这里的“更平滑”更像局部邻域变窄或排序幅度
  被压平，不应单独作为主模型选择依据。
- top1% doc atom postings share、DF Gini、doc live atoms 在几组之间变化很小；
  Batch 1 的差异主要来自 query-side atom activation 和排序 loss，而不是严重的
  atom 容量利用塌缩。

当前建议：

- Batch 2 优先跑 `simple + recall` 的强度 sweep 或小组合：
  `loss_recall=0.25/0.50/0.75`，以及 `loss_recall=0.50 + teacher_kl=0.05`。
- 暂不优先扩大 complement loss；它的 full eval 和 deep coverage 都没有支持质量主线。
- hard pairwise 可以作为低权重辅助项保留一个组合实验，但不应替代 recall 作为
  Batch 2 的第一优先级。

### 2026-06-05: Batch 2 runner 与 B2-RC020 / B2-RC100 结果

已新增 Batch 2 调度脚本：

```text
scripts/run_ii42_m160a_simple_c6_ablation_batch2.sh
```

验证：

```text
bash -n scripts/run_ii42_m160a_simple_c6_ablation_batch2.sh
DRY_RUN=1 ONLY=b2-recall020 scripts/run_ii42_m160a_simple_c6_ablation_batch2.sh
DRY_RUN=1 ONLY=b2-unfreeze-scale-reg001 scripts/run_ii42_m160a_simple_c6_ablation_batch2.sh
RUNS_ROOT=/tmp/ii42-m160a-b2-metadata-review ONLY=b2-recall020 METADATA_ONLY=1 scripts/run_ii42_m160a_simple_c6_ablation_batch2.sh
git diff --check
```

均已通过。脚本默认按 Batch 1 结论后的优先级执行前 14 个 Batch 2 run，但实际
建议先顺序跑前 4 个 recall/teacher-KL 相关项，再根据 full eval 决定是否继续。

`b2-recall020` 已完成 9000 steps 训练和 fixed-profile full-corpus eval。训练
best checkpoint 选在 step 8000：

```text
run_key=b2-recall020
loss_recall=0.20
best_step=8000
candidate_row_best_metric=1.925371
candidate_row_best_bm25_sae_mrr@20=0.838542
candidate_row_best_sae_mrr@20=0.830017
checkpoint_output=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall020-v1
fixed_eval_output=/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-recall020
```

完成产物：

```text
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-recall020/m110_full_corpus_index_eval.json
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-recall020/m110_full_corpus_rankings.jsonl
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-recall020/bm25sae_miss_taxonomy.json
```

full-corpus 关键指标：

```text
checkpoint     bm25+sae_mrr@20  bm25+sae_map@100  bm25+sae_ndcg@10  bm25+sae_recall@100  sae_mrr@20  sae_map@100  sae_recall@100  sae_postings_touched
simple_c6      0.334185         0.159863          0.241635          0.333443             0.330938    0.161333     0.337832        2093146.4
b1-recall050   0.333505         0.159701          0.242293          0.337679             0.330465    0.161971     0.340495        2105688.4
b2-recall020   0.335317         0.162296          0.243443          0.342193             0.323431    0.161897     0.342714        2064638.2
```

初步读法：

- `b2-recall020` 是目前 full-corpus 主指标最强的 checkpoint：BM25+SAE
  `MRR@20`、`MAP@100`、`NDCG@10`、`R@100` 都超过 `simple_c6`。
- 相比 B1 的 `recall=0.50`，低权重 `recall=0.20` 明显更好：融合排序和
  recall 同时提升，postings touched 也更低。
- SAE-only 的 `MRR@20` 低于 `simple_c6` / `b1-recall050`，但 `SAE R@100`
  最高；这说明 `recall=0.20` 更像改善覆盖和 BM25+SAE 融合面，而不是单独提升
  SAE top-rank 排序。
- postings touched 低于 `simple_c6`（2064638.2 vs 2093146.4），所以当前结果
  不是靠 fanout 增大换质量。

执行中发现 `run_ii42_m160a_stageb_direct_c6_official_dense_miss_local_continue.sh`
原来的 Docker 内部脚本用单引号 `bash -lc '...'` 包装，在 full eval 和 taxonomy
都已写出后仍可能返回 `127`。已改为 quoted heredoc 包装；训练逻辑不变，后续
run 不应再因 shell 包装在成功后误报失败。

随后已继续跑 `b2-recall100`，用于确认 recall loss 剂量曲线的高权重端是否
退化。

`b2-recall020` 的 PAE rankings matrix 和 follow-up geometry probe 已完成：

```text
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-geometry-v1/pae_rankings_top100_batch2/geometry_matrix.json
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-geometry-v1/followup/b2-recall020/m160_followup_geometry_probe.json
```

关键 geometry 指标：

```text
checkpoint     dense_preserve  dense_hit_miss  pair_inv  sae_r100  sae_r1000  query_hit100  query_hit1000  top1_df_share  doc_df_gini
simple_c6      0.777907        0.021445        0.302617  0.337832  0.495963   0.759594      0.872460       0.146050       0.723062
b1-recall050   0.783995        0.018059        0.299897  0.340495  0.496008   0.759594      0.866817       0.145972       0.723477
b2-recall020   0.779646        0.018059        0.302005  0.342714  0.497294   0.760722      0.874718       0.144841       0.721157
b2-recall100   0.790664        0.012415        0.300337  0.342335  0.502183   0.761851      0.871332       0.145781       0.724306
b2-teacherkl005 0.777907        0.018059        0.302083  0.337596  0.498053   0.762980      0.874718       0.146110       0.722892
```

补充读法：

- `b2-recall020` 的 SAE R@100 / R@1000 都是当前最高，且 top1% postings share
  和 doc DF Gini 低于 `simple_c6`；因此它不是靠高 DF atom 或更大 fanout 硬换
  recall。
- dense preservation 介于 `simple_c6` 和 `b1-recall050` 之间，pairwise inversion
  接近 `simple_c6`；说明它不是更贴近 dense 排序，而是在保持 simple 排序面附近
  改善 sparse 覆盖。
- SAE-only MRR@20 下滑仍是风险：`b2-recall100` 已部分恢复 SAE top-rank，
  但未保留 fused MRR/MAP；后续更值得看小 teacher-KL 或 recall+teacher 组合
  能否同时满足两边。

`b2-recall100` 也已完成 9000 steps 训练、fixed-profile full-corpus eval、
PAE rankings probe 和 follow-up geometry probe。训练 best checkpoint 选在
step 7000：

```text
run_key=b2-recall100
loss_recall=1.00
best_step=7000
candidate_row_best_metric=1.925678
candidate_row_best_bm25_sae_mrr@20=0.839218
candidate_row_best_sae_mrr@20=0.831182
candidate_row_final_step=9000
candidate_row_final_metric=1.924975
candidate_row_final_bm25_sae_mrr@20=0.838922
candidate_row_final_sae_mrr@20=0.832339
checkpoint_output=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall100-v1
fixed_eval_output=/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-recall100
```

完成产物：

```text
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-recall100/m110_full_corpus_index_eval.json
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-recall100/m110_full_corpus_rankings.jsonl
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-recall100/bm25sae_miss_taxonomy.json
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-geometry-v1/pae_rankings_top100_batch2/geometry_matrix.json
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-geometry-v1/followup/b2-recall100/m160_followup_geometry_probe.json
```

加入 `b2-recall100` / `b2-teacherkl005` 后的 full-corpus 关键指标：

```text
checkpoint     bm25+sae_mrr@20  bm25+sae_map@100  bm25+sae_ndcg@10  bm25+sae_recall@100  sae_mrr@20  sae_map@100  sae_recall@100  sae_postings_touched
simple_c6      0.334185         0.159863          0.241635          0.333443             0.330938    0.161333     0.337832        2093146.4
b1-recall050   0.333505         0.159701          0.242293          0.337679             0.330465    0.161971     0.340495        2105688.4
b2-recall020   0.335317         0.162296          0.243443          0.342193             0.323431    0.161897     0.342714        2064638.2
b2-recall100   0.333326         0.160237          0.244303          0.341054             0.326586    0.162461     0.342335        2104957.9
b2-teacherkl005 0.328928        0.159568          0.240117          0.336966             0.325272    0.161263     0.337596        2075139.6
```

`b2-recall100` 的读法：

- 候选集 selection metric 在 step 7000 反超 `b2-recall020`，但 full-corpus
  fused `MRR@20` / `MAP@100` / `R@100` 都低于 `b2-recall020`；候选集更好
  没有稳定外推到全语料融合排序。
- `b2-recall100` 的 `NDCG@10` 和 SAE-only `MRR@20` / `MAP@100` 高于
  `b2-recall020`，说明高 recall 权重确实改善了一部分 top-rank SAE 几何；
  但 BM25+SAE 的最终排序没有受益。
- PAE rankings probe 显示 `b2-recall100` 更接近 dense：
  dense preservation `0.790664`、dense-hit miss rate `0.012415`、pairwise
  inversion `0.300337` 都优于 `b2-recall020`。这反而说明在当前融合面上，
  “更像 dense”不是充分条件；`b2-recall020` 更可能在 sparse coverage 与
  BM25 互补之间取得了更好的平衡。
- follow-up probe 显示 `b2-recall100` 的 SAE `R@1000=0.502183` 明显更高，
  但 `query_hit@1000=0.871332` 低于 `b2-recall020` 的 `0.874718`，
  且 top1% postings share / doc DF Gini 回升到 `0.145781` / `0.724306`。
  这更像把深层覆盖推远、推散了，而不是稳定提升每个 query 的可命中面。

阶段结论：在已完成的 recall weight 剂量点中，`loss_recall=0.20` 仍是当前
最佳主线。`loss_recall=1.00` 对 dense preservation、SAE-only top-rank 和
R@1000 有帮助，但代价是 postings 增大、query-hit@1000 降低，并且 full-corpus
BM25+SAE 主指标低于 `b2-recall020`。

`b2-teacherkl005` 也已完成 9000 steps 训练、fixed-profile full-corpus eval、
PAE rankings probe 和 follow-up geometry probe。训练 best checkpoint 选在
step 7000：

```text
run_key=b2-teacherkl005
loss_teacher_kl=0.05
best_step=7000
candidate_row_best_metric=1.926344
candidate_row_best_bm25_sae_mrr@20=0.838884
candidate_row_best_sae_mrr@20=0.829632
candidate_row_final_step=9000
candidate_row_final_metric=1.925513
candidate_row_final_bm25_sae_mrr@20=0.839594
candidate_row_final_sae_mrr@20=0.829886
checkpoint_output=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-ablate-b2-teacherkl005-v1
fixed_eval_output=/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-teacherkl005
```

`b2-teacherkl005` 的读法：

- 它的候选集 selection metric 高于 `b2-recall020` / `b2-recall100`，但
  full-corpus BM25+SAE `MRR@20=0.328928`，明显低于 `simple_c6`
  和两个 recall run；这是更强的候选集过拟合信号。
- SAE-only `MRR@20=0.325272` 只略高于 `b2-recall020`，但低于 `simple_c6`
  和 `b2-recall100`；小 teacher-KL 单项没有真正修复 SAE top-rank。
- PAE rankings probe 显示它的 dense preservation `0.777907` 与 `simple_c6`
  基本相同，dense-hit miss rate `0.018059` 也与 `b2-recall020` 相同；它没有
  创造新的 dense-preserving 几何优势。
- follow-up probe 显示 `query_hit@100=0.762980` 和 `query_hit@1000=0.874718`
  不差，但 SAE `R@100=0.337596`、`R@1000=0.498053` 低于 `b2-recall020`。
  这说明小 teacher-KL 可以维持一部分 query 级命中面，却没有提高相关文档覆盖率
  和最终排序质量。

因此，小 teacher-KL 单项不应作为主线继续放大。仍可跑
`b2-recall050-teacherkl005`，但它的目的应从“teacher-KL 单项有效”调整为：
验证 teacher-KL 是否能作为低剂量 regularizer，补偿 recall loss 的 SAE top-rank
副作用，而不是独立承担几何塑形。

### 2026-06-05: B2 recall+teacher-KL 组合项结果

`b2-recall050-teacherkl005` 已完成 9000 steps 训练、fixed-profile
full-corpus eval、PAE rankings probe 和 follow-up geometry probe。训练 best
checkpoint 选在 step 8000：

```text
run_key=b2-recall050-teacherkl005
loss_recall=0.50
loss_teacher_kl=0.005
best_step=8000
candidate_row_best_metric=1.924386
candidate_row_best_bm25_sae_mrr@20=0.838185
candidate_row_best_sae_mrr@20=0.827624
candidate_row_final_step=9000
candidate_row_final_metric=1.922866
candidate_row_final_bm25_sae_mrr@20=0.837742
candidate_row_final_sae_mrr@20=0.827673
checkpoint_output=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall050-teacherkl005-v1
fixed_eval_output=/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-recall050-teacherkl005
```

完成产物：

```text
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-recall050-teacherkl005/m110_full_corpus_index_eval.json
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-recall050-teacherkl005/m110_full_corpus_rankings.jsonl
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-recall050-teacherkl005/bm25sae_miss_taxonomy.json
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-geometry-v1/pae_rankings_top100_batch2/geometry_matrix.json
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-geometry-v1/followup/b2-recall050-teacherkl005/m160_followup_geometry_probe.json
```

加入组合项后的 full-corpus 关键指标：

```text
checkpoint                  bm25+sae_mrr@20  bm25+sae_map@100  bm25+sae_ndcg@10  bm25+sae_recall@100  sae_mrr@20  sae_map@100  sae_recall@100  sae_postings_touched
simple_c6                   0.334185         0.159863          0.241635          0.333443             0.330938    0.161333     0.337832        2093146.4
b1-recall050                0.333505         0.159701          0.242293          0.337679             0.330465    0.161971     0.340495        2105688.4
b2-recall020                0.335317         0.162296          0.243443          0.342193             0.323431    0.161897     0.342714        2064638.2
b2-recall100                0.333326         0.160237          0.244303          0.341054             0.326586    0.162461     0.342335        2104957.9
b2-teacherkl005             0.328928         0.159568          0.240117          0.336966             0.325272    0.161263     0.337596        2075139.6
b2-recall050-teacherkl005   0.333833         0.159086          0.240818          0.341591             0.329845    0.165256     0.344263        2084866.1
```

PAE rankings probe 和 follow-up probe 的关键指标：

```text
checkpoint                  dense_preserve  dense_hit_miss  pair_inv  sae_r100  sae_r1000  query_hit100  query_hit1000  rank_drift  atom_jacc  top1_df_share  doc_df_gini
simple_c6                   0.777907        0.021445        0.302617  0.337832  0.495963   0.759594      0.872460       87.259      0.147477   0.146050       0.723062
b2-recall020                0.779646        0.018059        0.302005  0.342714  0.497294   0.760722      0.874718       77.867      0.146913   0.144841       0.721157
b2-recall100                0.790664        0.012415        0.300337  0.342335  0.502183   0.761851      0.871332       75.447      0.144722   0.145781       0.724306
b2-teacherkl005             0.777907        0.018059        0.302083  0.337596  0.498053   0.762980      0.874718       75.634      0.145785   0.146110       0.722892
b2-recall050-teacherkl005   0.781096        0.016930        0.301763  0.344263  0.498786   0.766366      0.873589       70.337      0.144492   0.144952       0.721476
```

组合项读法：

- `b2-recall050-teacherkl005` 的 SAE-only `R@100=0.344263`、`MAP@100=0.165256`
  是当前已完成实验中的最高值，query_hit@100 也最高（0.766366）。
- 它的 first-positive rank drift 降到 70.337，明显好于 `b2-recall020`
  的 77.867，也好于 `simple_c6` 的 87.259；低剂量 teacher-KL 确实改善了
  局部连续性和覆盖稳定性。
- 但它的 BM25+SAE 主指标没有超过 `b2-recall020`：`MRR@20=0.333833`
  vs 0.335317，`MAP@100=0.159086` vs 0.162296，`R@100=0.341591`
  vs 0.342193。
- 它的 postings touched 高于 `b2-recall020`（2084866.1 vs 2064638.2），
  query_hit@1000 也低于 `b2-recall020`（0.873589 vs 0.874718）。因此它不是
  更低成本、更宽泛的全局检索面。
- 这个结果支持一个更窄的结论：teacher-KL 可以作为覆盖/连续性的 probe 或
  recall-control regularizer，但目前没有证明它能提升最终 fused ranking geometry。

当前 Batch 2 结论：

- 主线 checkpoint 仍应选择 `b2-recall020`。它在 BM25+SAE `MRR@20`、
  `MAP@100`、`NDCG@10`、`R@100` 上综合最好，并且 postings touched 低于
  `simple_c6`。
- `b2-recall050-teacherkl005` 可以保留为 recall-control / geometry-analysis
  checkpoint：它的 SAE-only 覆盖和局部连续性最好，但 fused 排名未转化。
- `b2-recall100` 说明“更像 dense”和更深的 SAE@1000 覆盖不等价于更好的
  BM25+SAE full-corpus 排名。
- `b2-teacherkl005` 单项不建议继续放大；它的候选集 metric 高，但 full-corpus
  外推较差。
- 下一步若继续跑第二批，应优先低权重 hard/complement 确认项：
  `b2-finalhard005`、`b2-complement010`。只有它们能超过 `b2-recall020` 的
  fused MRR/MAP 或以更低 fanout 接近同等质量，才值得继续更高权重 sweep。

### 2026-06-05: B2 final-hard 低权重确认项结果

`b2-finalhard005` 已完成 9000 steps 训练、fixed-profile full-corpus eval、
PAE rankings probe 和 follow-up geometry probe。训练 best checkpoint 选在
step 8000：

```text
run_key=b2-finalhard005
loss_final_hard_pairwise=0.05
best_step=8000
candidate_row_best_metric=1.926005
candidate_row_best_bm25_sae_mrr@20=0.840501
candidate_row_best_sae_mrr@20=0.829347
candidate_row_final_step=9000
candidate_row_final_metric=1.925067
candidate_row_final_bm25_sae_mrr@20=0.840202
candidate_row_final_sae_mrr@20=0.829901
checkpoint_output=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-ablate-b2-finalhard005-v1
fixed_eval_output=/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-finalhard005
```

完成产物：

```text
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-finalhard005/m110_full_corpus_index_eval.json
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-finalhard005/m110_full_corpus_rankings.jsonl
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-finalhard005/bm25sae_miss_taxonomy.json
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-geometry-v1/pae_rankings_top100_batch2/geometry_matrix.json
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-geometry-v1/followup/b2-finalhard005/m160_followup_geometry_probe.json
```

加入 `b2-finalhard005` 后的 full-corpus 关键指标：

```text
checkpoint                  bm25+sae_mrr@20  bm25+sae_map@100  bm25+sae_ndcg@10  bm25+sae_recall@100  sae_mrr@20  sae_map@100  sae_recall@100  sae_postings_touched
simple_c6                   0.334185         0.159863          0.241635          0.333443             0.330938    0.161333     0.337832        2093146.4
b2-recall020                0.335317         0.162296          0.243443          0.342193             0.323431    0.161897     0.342714        2064638.2
b2-recall050-teacherkl005   0.333833         0.159086          0.240818          0.341591             0.329845    0.165256     0.344263        2084866.1
b2-finalhard005             0.332505         0.158601          0.238710          0.338263             0.326864    0.162254     0.338679        2040560.1
```

PAE rankings probe 和 follow-up probe 的关键指标：

```text
checkpoint                  dense_preserve  dense_hit_miss  pair_inv  sae_r100  sae_r1000  query_hit100  query_hit1000  rank_drift  atom_jacc  top1_df_share  doc_df_gini
b2-recall020                0.779646        0.018059        0.302005  0.342714  0.497294   0.760722      0.874718       77.867      0.146913   0.144841       0.721157
b2-recall050-teacherkl005   0.781096        0.016930        0.301763  0.344263  0.498786   0.766366      0.873589       70.337      0.144492   0.144952       0.721476
b2-finalhard005             0.772688        0.018059        0.302310  0.338679  0.498528   0.765237      0.880361       76.229      0.145680   0.144663       0.720102
```

`b2-finalhard005` 的读法：

- 它确实降低了 full-corpus sparse fanout：SAE postings touched 为 2040560.1，
  低于 `b2-recall020` 的 2064638.2，也低于 `simple_c6` 的 2093146.4。
- 但主 ranking 指标没有超过 `b2-recall020`：BM25+SAE `MRR@20=0.332505`
  vs 0.335317，`MAP@100=0.158601` vs 0.162296，`NDCG@10=0.238710`
  vs 0.243443，`R@100=0.338263` vs 0.342193。
- PAE rankings probe 不支持它改善 dense/fused 几何：dense preservation
  `0.772688` 低于 `b2-recall020` 的 `0.779646`，pair inversion `0.302310`
  也略差。
- follow-up probe 有一个正面信号：`query_hit@1000=0.880361` 高于
  `b2-recall020` 的 `0.874718`，且 doc DF gini `0.720102`、top1% postings
  share `0.144663` 都略低，说明低剂量 final-hard 有一定深层覆盖和分布
  平滑效果。
- 这些收益没有转化到 top100 fused ranking；它更像是低 fanout / 深覆盖
  分析 checkpoint，而不是主线替代。

更新后的 Batch 2 判断：

- 主线 checkpoint 仍应选择 `b2-recall020`。`b2-finalhard005` 的成本更低，
  但 fused MRR/MAP/NDCG/R@100 均明显低于 `b2-recall020`。
- 若目标是低 fanout 近似，可以保留 `b2-finalhard005` 作为成本对照；若目标是
  最终 BM25+SAE 质量，它不优先。
- 未完成的下一项仍是 `b2-complement010`；需要完整训练、fixed eval、PAE 和
  follow-up 后才能判断 complement 方向是否有更好的质量/成本折中。

### 2026-06-05: B2 complement 低权重确认项结果

`b2-complement010` 已完成 9000 steps 训练、fixed-profile full-corpus eval、
PAE rankings probe 和 follow-up geometry probe。训练 best checkpoint 选在
step 9000：

```text
run_key=b2-complement010
loss_complement=0.10
best_step=9000
candidate_row_best_metric=1.925477
candidate_row_best_loss=1.922409
candidate_row_best_loss_complement=1.450736
candidate_row_best_bm25_sae_mrr@20=0.839549
candidate_row_best_sae_mrr@20=0.829559
checkpoint_output=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-ablate-b2-complement010-v1
fixed_eval_output=/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-complement010
```

完成产物：

```text
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-complement010/m110_full_corpus_index_eval.json
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-complement010/m110_full_corpus_rankings.jsonl
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-complement010/bm25sae_miss_taxonomy.json
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-geometry-v1/pae_rankings_top100_batch2/geometry_matrix.json
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-geometry-v1/followup/b2-complement010/m160_followup_geometry_probe.json
```

加入 `b2-complement010` 后的 full-corpus 关键指标：

```text
checkpoint          bm25+sae_mrr@20  bm25+sae_map@100  bm25+sae_ndcg@10  bm25+sae_recall@100  sae_mrr@20  sae_recall@100  sae_postings_touched
b2-recall020        0.335317         0.162296          0.243443          0.342193             0.323431    0.342714        2064638.2
b2-finalhard005     0.332505         0.158601          0.238710          0.338263             0.326864    0.338679        2040560.1
b2-complement010    0.319060         0.157385          0.234281          0.336832             0.322781    0.337688        2000758.7
```

PAE rankings probe 和 follow-up probe 的关键指标：

```text
checkpoint          dense_preserve  dense_hit_miss  pair_inv  sae_r100  sae_r1000  query_hit100  query_hit1000  rank_drift  atom_jacc  top1_df_share  doc_df_gini
b2-recall020        0.779646        0.018059        0.302005  0.342714  0.497294   0.760722      0.874718       77.867      0.146913   0.144841       0.721157
b2-finalhard005     0.772688        0.018059        0.302310  0.338679  0.498528   0.765237      0.880361       76.229      0.145680   0.144663       0.720102
b2-complement010    0.766889        0.015801        0.305450  0.337688  0.486425   0.762980      0.866817       64.071      0.155096   0.143863       0.719674
```

`b2-complement010` 的读法：

- 它是目前成本最低的已完成 Batch 2 checkpoint：SAE postings touched
  约 2000758.7，低于 `b2-finalhard005` 的 2040560.1，也低于
  `b2-recall020` 的 2064638.2。
- 但质量损失很大：BM25+SAE `MRR@20=0.319060`，明显低于
  `b2-recall020` 的 `0.335317` 和 `b2-finalhard005` 的 `0.332505`；
  `MAP@100`、`NDCG@10`、`R@100` 也都低于 `b2-recall020`。
- PAE 显示 complement loss 确实减少了一类 dense-hit miss：
  `dense_hit_miss=0.015801`，优于 `b2-recall020` / `b2-finalhard005` 的
  `0.018059`。但它同时破坏 dense/fused 排序面：dense preservation
  `0.766889` 最低，pair inversion `0.305450` 最高。
- follow-up probe 的分布指标更平滑：doc DF gini `0.719674`、top1% postings
  share `0.143863` 都是三者最低，rank drift `64.071` 也最低；但
  SAE `R@1000=0.486425` 和 `query_hit@1000=0.866817` 明显低于
  `b2-recall020` / `b2-finalhard005`。
- 因此 `b2-complement010` 不是主线候选。它适合作为“低 fanout / 平滑分布但
  排序质量坍缩”的负对照，说明 complement loss 单独使用会过度牺牲
  top100 ranking。

更新后的 Batch 2 判断：

- 主线 checkpoint 仍应选择 `b2-recall020`。它在 BM25+SAE `MRR@20`、
  `MAP@100`、`NDCG@10`、`R@100` 上仍是当前最强。
- `b2-finalhard005` 是更合理的低成本对照：fanout 低于 `b2-recall020`，且
  quality drop 远小于 `b2-complement010`。
- `b2-complement010` 不建议继续放大权重；若继续探索 complement，只应与
  recall 或 teacher KL 组合，并把 BM25+SAE fused quality 作为硬门槛。

### 2026-06-05: B2 SAE hard-pairwise 独立验证项结果

`b2-saehard010` 已完成 9000 steps 训练、fixed-profile full-corpus eval、
PAE rankings probe 和 follow-up geometry probe。训练 best checkpoint 选在
step 9000：

```text
run_key=b2-saehard010
loss_sae_hard_pairwise=0.10
best_step=9000
candidate_row_best_metric=1.923845
candidate_row_best_loss=1.750971
candidate_row_best_loss_sae_hard_pairwise=0.122686
candidate_row_best_bm25_sae_mrr@20=0.839548
candidate_row_best_sae_mrr@20=0.830743
checkpoint_output=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-ablate-b2-saehard010-v1
fixed_eval_output=/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-saehard010
```

完成产物：

```text
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-saehard010/m110_full_corpus_index_eval.json
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-saehard010/m110_full_corpus_rankings.jsonl
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-saehard010/bm25sae_miss_taxonomy.json
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-geometry-v1/pae_rankings_top100_batch2/geometry_matrix.json
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-geometry-v1/followup/b2-saehard010/m160_followup_geometry_probe.json
```

加入 `b2-saehard010` 后的 full-corpus 关键指标：

```text
checkpoint          bm25+sae_mrr@20  bm25+sae_map@100  bm25+sae_ndcg@10  bm25+sae_recall@100  sae_mrr@20  sae_recall@100  sae_postings_touched
b2-recall020        0.335317         0.162296          0.243443          0.342193             0.323431    0.342714        2064638.2
b2-finalhard005     0.332505         0.158601          0.238710          0.338263             0.326864    0.338679        2040560.1
b2-complement010    0.319060         0.157385          0.234281          0.336832             0.322781    0.337688        2000758.7
b2-saehard010       0.331550         0.158713          0.240531          0.337451             0.326867    0.338120        1979196.4
```

PAE rankings probe 和 follow-up probe 的关键指标：

```text
checkpoint          dense_preserve  dense_hit_miss  pair_inv  sae_r100  sae_r1000  query_hit100  query_hit1000  rank_drift  atom_jacc  top1_df_share  doc_df_gini
b2-recall020        0.779646        0.018059        0.302005  0.342714  0.497294   0.760722      0.874718       77.867      0.146913   0.144841       0.721157
b2-finalhard005     0.772688        0.018059        0.302310  0.338679  0.498528   0.765237      0.880361       76.229      0.145680   0.144663       0.720102
b2-complement010    0.766889        0.015801        0.305450  0.337688  0.486425   0.762980      0.866817       64.071      0.155096   0.143863       0.719674
b2-saehard010       0.766889        0.016930        0.303239  0.338120  0.491661   0.753950      0.869074       70.570      0.146718   0.142976       0.717600
```

`b2-saehard010` 的读法：

- 它是当前已完成 Batch 2 checkpoint 中 fanout 最低的一项：SAE postings
  touched 约 1979196.4，低于 `b2-complement010` 的 2000758.7、
  `b2-finalhard005` 的 2040560.1 和 `b2-recall020` 的 2064638.2。
- 质量没有跟随 fanout 一起坍缩，但也没有主线收益：BM25+SAE
  `MRR@20=0.331550`，低于 `b2-finalhard005` 的 `0.332505`，更低于
  `b2-recall020` 的 `0.335317`；`R@100=0.337451` 也明显低于
  `b2-recall020` 的 `0.342193`。
- 相比 `b2-complement010`，它保住了更多 top ranking：`NDCG@10=0.240531`
  明显高于 complement 的 `0.234281`，SAE-only `MRR@20=0.326867` 也高于
  complement 的 `0.322781`。因此 SAE hard-pairwise 比单项 complement 更适合
  做低成本对照。
- PAE 显示它没有修复 dense/fused 排序面：dense preservation
  `0.766889` 与 `b2-complement010` 并列最低，pair inversion `0.303239`
  高于 `b2-recall020` / `b2-finalhard005`。
- follow-up probe 的分布指标最好：doc DF gini `0.717600`、top1% postings
  share `0.142976` 是四者最低；但深层覆盖不足，SAE `R@1000=0.491661`、
  `query_hit@100=0.753950`、`query_hit@1000=0.869074` 都低于
  `b2-recall020` 和 `b2-finalhard005`。
- 因此 `b2-saehard010` 不是主线候选。它的价值是证明直接作用 SAE scores 的
  hard-pairwise sparse-geometry 项可以压低 fanout 和 DF 集中度，但单独使用
  不能换来 full-corpus fused quality 收益。

更新后的 Batch 2 gating 决策：

- 主线 checkpoint 仍应选择 `b2-recall020`。它在 BM25+SAE `MRR@20`、
  `MAP@100`、`NDCG@10`、`R@100` 上仍是当前最强。
- `b2-finalhard005` 和 `b2-saehard010` 都可作为低成本对照；前者质量更接近
  主线，后者 fanout 和 DF 集中度更低。
- `b2-complement010` 是低 fanout 但排序质量坍缩的负对照。
- 暂不继续 `teacherkl030`、`complement050`、`finalhard020`：对应低权重或
  单项已经证明没有主线质量收益。`b2-saehard010` 是 hard-pairwise sweep 中
  独立作用于 SAE score 的 sparse-geometry 本体验证项，已完成这一 gating
  问题的补充验证。

### 2026-06-05: B2 reconstruction 小权重验证项结果

`b2-recon001` 已完成 9000 steps 训练、fixed-profile full-corpus eval、
PAE rankings probe 和 follow-up geometry probe。训练 best checkpoint 选在
step 6000：

```text
run_key=b2-recon001
loss_reconstruction=0.001
best_step=6000
candidate_row_best_metric=1.923822
candidate_row_best_loss=2.204955
candidate_row_best_loss_reconstruction=195.934906
candidate_row_best_bm25_sae_mrr@20=0.837771
candidate_row_best_sae_mrr@20=0.830665
checkpoint_output=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-ablate-b2-recon001-v1
fixed_eval_output=/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-recon001
```

完成产物：

```text
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-recon001/m110_full_corpus_index_eval.json
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-recon001/m110_full_corpus_rankings.jsonl
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-recon001/bm25sae_miss_taxonomy.json
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-geometry-v1/pae_rankings_top100_batch2/geometry_matrix.json
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-geometry-v1/followup/b2-recon001/m160_followup_geometry_probe.json
```

加入 `b2-recon001` 后的 full-corpus 关键指标：

```text
checkpoint          bm25+sae_mrr@20  bm25+sae_map@100  bm25+sae_ndcg@10  bm25+sae_recall@100  sae_mrr@20  sae_recall@100  sae_postings_touched
b2-recall020        0.335317         0.162296          0.243443          0.342193             0.323431    0.342714        2064638.2
b2-finalhard005     0.332505         0.158601          0.238710          0.338263             0.326864    0.338679        2040560.1
b2-saehard010       0.331550         0.158713          0.240531          0.337451             0.326867    0.338120        1979196.4
b2-recon001         0.320773         0.154403          0.235556          0.338591             0.320670    0.339759        2275104.0
```

PAE rankings probe 和 follow-up probe 的关键指标：

```text
checkpoint          dense_preserve  dense_hit_miss  pair_inv  sae_r100  sae_r1000  query_hit100  query_hit1000  rank_drift  atom_jacc  top1_df_share  doc_df_gini
b2-recall020        0.779646        0.018059        0.302005  0.342714  0.497294   0.760722      0.874718       77.867      0.146913   0.144841       0.721157
b2-finalhard005     0.772688        0.018059        0.302310  0.338679  0.498528   0.765237      0.880361       76.229      0.145680   0.144663       0.720102
b2-saehard010       0.766889        0.016930        0.303239  0.338120  0.491661   0.753950      0.869074       70.570      0.146718   0.142976       0.717600
b2-recon001         0.778197        0.014673        0.299107  0.339759  0.500545   0.764108      0.870203       80.049      0.150064   0.149870       0.744036
```

`b2-recon001` 的读法：

- reconstruction 小权重确实把 PAE 排序面拉得更像 dense：dense-hit miss rate
  `0.014673` 是四个对照里最低，pair inversion `0.299107` 也最低。
- 它也提高了一部分深层 SAE 覆盖：SAE `R@1000=0.500545` 高于
  `b2-recall020`、`b2-finalhard005` 和 `b2-saehard010`；`atom_jacc=0.150064`
  高于三个对照，说明 query active atoms 的局部重叠更强。
- 但 local continuity 没有整体改善：first-positive rank drift `80.049`
  是四者最差，query_hit@1000 `0.870203` 低于 `b2-recall020` 和
  `b2-finalhard005`。它更像是提升 sparse/dense 表面相似性和原子重叠，
  但没有稳定正例的局部排名。
- atom stability / utilization 反而明显退化：top1% postings share
  `0.149870`、doc DF gini `0.744036` 都高于三个对照，SAE postings touched
  `2275104.0` 也显著高于 `b2-recall020` 的 `2064638.2` 和
  `b2-saehard010` 的 `1979196.4`。这说明 reconstruction 在当前权重下会
  增加高频 atom 集中度和 fanout。
- fused ranking 牺牲很大：BM25+SAE `MRR@20=0.320773`，低于
  `b2-recall020` 的 `0.335317`、`b2-finalhard005` 的 `0.332505`、
  `b2-saehard010` 的 `0.331550`；`MAP@100` 和 `NDCG@10` 也同样落后。

更新后的 Batch 2 gating 决策：

- `b2-recon001` 不应作为主线 checkpoint。它验证了 reconstruction 可以改善
  PAE 的 dense/fused 表面一致性和 SAE deep recall，但代价是 fanout、DF
  集中度和 full-corpus fused ranking 全部变差。
- 主线 checkpoint 仍应选择 `b2-recall020`；低成本对照仍以
  `b2-finalhard005` / `b2-saehard010` 为主。
- 暂不继续 `b2-recon005`，除非后续目标改为专门研究 dense-like sparse
  表面，而不是当前的 fused ranking 与 atom stability。

### 2026-06-05: B2 unfreeze scale 验证项结果

`b2-unfreeze-scale` 已完成 9000 steps 训练、fixed-profile full-corpus eval、
PAE rankings probe refresh 和 follow-up geometry probe。训练 best checkpoint
选在 step 7000：

```text
run_key=b2-unfreeze-scale
freeze_fusion_scales=false
loss_scale_regularization=0.0
target_sae_scale=1.0
target_bm25_scale=0.45
best_step=7000
candidate_row_best_metric=1.933285
candidate_row_best_bm25_sae_mrr@20=0.844646
candidate_row_best_sae_mrr@20=0.830233
best_scale_sae=1.237300
best_scale_bm25=0.388617
checkpoint_output=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-ablate-b2-unfreeze-scale-v1
fixed_eval_output=/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-unfreeze-scale
geometry_root=/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-geometry-v1
```

完成产物：

```text
/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-ablate-b2-unfreeze-scale-v1/bm25sae_stageb_best.pt
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-unfreeze-scale/m110_full_corpus_index_eval.json
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-unfreeze-scale/m110_full_corpus_rankings.jsonl
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-unfreeze-scale/bm25sae_miss_taxonomy.json
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-geometry-v1/pae_rankings_top100_batch2/geometry_matrix.json
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-geometry-v1/followup/b2-unfreeze-scale/m160_followup_geometry_probe.json
```

加入 `b2-unfreeze-scale` 后的 full-corpus 关键指标：

```text
checkpoint           bm25+sae_mrr@20  bm25+sae_map@100  bm25+sae_ndcg@10  bm25+sae_recall@100  sae_mrr@20  sae_map@100  sae_recall@100  sae_postings_touched
b2-recall020         0.335317         0.162296          0.243443          0.342193             0.323431    0.161897     0.342714        2064638.2
b2-finalhard005      0.332505         0.158601          0.238710          0.338263             0.326864    0.162254     0.338679        2040560.1
b2-saehard010        0.331550         0.158713          0.240531          0.337451             0.326867    0.162243     0.338120        1979196.4
b2-recon001          0.320773         0.154403          0.235556          0.338591             0.320670    0.161774     0.339759        2275104.0
b2-unfreeze-scale    0.329599         0.162048          0.241115          0.334884             0.320389    0.162238     0.338636        2070151.9
```

`b2-unfreeze-scale` 的 fixed eval 使用 checkpoint scale：

```text
score_fusion_sae_weight=1.237300
score_fusion_bm25_weight=0.388617
bm25_postings_touched=1829152.0
sae_accumulator_entries=793155.2
sae_postings_touched=2070151.9
```

PAE rankings probe 和 follow-up probe 的关键指标：

```text
checkpoint           dense_preserve  dense_hit_miss  pair_inv  sae_r100  sae_r1000  query_hit100  query_hit1000  rank_drift  atom_jacc  top1_df_share  doc_df_gini
b2-recall020         0.779646        0.018059        0.302005  0.342714  0.497294   0.760722      0.874718       77.867      0.146913   0.144841       0.721157
b2-finalhard005      0.772688        0.018059        0.302310  0.338679  0.498528   0.765237      0.880361       76.229      0.145680   0.144663       0.720102
b2-saehard010        0.766889        0.016930        0.303239  0.338120  0.491661   0.753950      0.869074       70.570      0.146718   0.142976       0.717600
b2-recon001          0.778197        0.014673        0.299107  0.339759  0.500545   0.764108      0.870203       80.049      0.150064   0.149870       0.744036
b2-unfreeze-scale    0.784865        0.016930        0.297339  0.338636  0.500143   0.766366      0.878104       83.137      0.146791   0.145645       0.723060
```

`b2-unfreeze-scale` 的读法：

- unfreeze scale 明确学成了 fusion calibrator：best scale 从初始
  SAE/BM25 `1.0/0.45` 漂到 `1.237300/0.388617`，candidate fused
  `MRR@20=0.844646` 明显高于 step 1 的 `0.836709`，但 candidate
  SAE-only `MRR@20=0.830233` 只是小幅高于 step 1 的 `0.827581`。
- full-corpus 不支持把它作为主线 checkpoint：BM25+SAE `MRR@20=0.329599`
  低于 `b2-recall020`、`b2-finalhard005`、`b2-saehard010`；`R@100=0.334884`
  也是这组对照里最低。
- 它没有同步改善 SAE-only top-rank：SAE `MRR@20=0.320389` 低于
  `b2-recall020`、`b2-finalhard005`、`b2-saehard010`，只在
  `MAP@100=0.162238` 和 `R@1000=0.500143` 上接近 recon 类的 dense-like
  深层覆盖。
- PAE 表面指标确实变好：dense preservation `0.784865` 高于
  `b2-recall020`，pair inversion `0.297339` 也是当前几项最低；但这没有
  转化为 full-corpus fused MRR/R@100。
- fanout 和 atom stability 没有同步改善：SAE postings `2070151.9` 高于
  `b2-recall020` 的 `2064638.2` 和 `b2-saehard010` 的 `1979196.4`；
  top1% postings share `0.145645`、doc DF gini `0.723060` 也不优于
  `b2-saehard010` / `b2-finalhard005`。first-positive rank drift
  `83.137` 是这些对照里最差，说明 local ranking continuity 退化。

更新后的 Batch 2 gating 决策：

- `b2-unfreeze-scale` 不应作为主线 checkpoint。它验证了 unfreeze scale 可以
  提高 candidate fused 表面和 PAE dense/fused 一致性，但收益主要来自融合权重
  重新标定，而不是 SAE-only、fanout 或 atom stability 的同步改善。
- 主线 checkpoint 仍应选择 `b2-recall020`；低成本对照仍以
  `b2-finalhard005` / `b2-saehard010` 为主。
- 暂不继续 `b2-unfreeze-scale-reg001`。除非后续目标改为单独研究 fusion
  calibration，否则当前证据不足以支持给 scale unfreeze 再加 regularization。

### 2026-06-05: step sweep provenance 修正

审计后确认，前一版写入的 `b2-recall020-step12000` 不是 broad Stage-B
initializer 出发的 run。它的 checkpoint config 中
`init_checkpoint=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1/bm25sae_stageb_best.pt`，
即 official dense-miss / complex C6 initializer。它应解释为
`official/complex-init continuation`，不能作为 true broad-init step12000
训练步数消融。

同样，`b2-init-complex-recall020-step12000-step12000` 与
`b2-recall020-step12000` 的 tensor 权重完全一致：

```text
old_step vs complex_step: compared=8, ndiff=0, max_abs_diff=0.0
old_best vs complex_best: compared=8, ndiff=0, max_abs_diff=0.0
```

因此 init ablation 中的 `complex_step12000` 只作为 provenance confirmation
保留，不能再计为一个独立胜出 run。此前关于 `b2-recall020-step12000`
“从 broad Stage-B initializer 重新训练”的表述作废。

### 2026-06-05: true broad-init `b2-recall020-broad-step12000`

为补齐真正的 broad Stage-B initializer 消融，重新运行同一 recall020/simple
objective：

```text
run_key=b2-recall020-broad-step12000
run_name=ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall020-broad-step12000-v1
init_checkpoint=/home/huoju/leask/runs/bm25sae-m160a-latest-stageb-direct-v1/bm25sae_stageb_best.pt
output_dir=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall020-broad-step12000-v1
fixed_eval_best=/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-recall020-broad-step12000
```

第一次启动时漏传 `--save-checkpoint-steps`，已停止该容器并将不完整输出备份为
`.20260605T172137Z.aborted-no-save-steps` 后缀；随后用相同参数重跑，并追加：

```text
--save-checkpoint-steps 3000,6000,9000,12000
```

训练 summary 记录：

```text
best_step=12000
best_metric=1.9260224163532258
saved_step_checkpoints=3000,6000,9000,12000
```

checkpoint provenance 验证：

```text
broad init_checkpoint=/home/huoju/leask/runs/bm25sae-m160a-latest-stageb-direct-v1/bm25sae_stageb_best.pt
old_step init_checkpoint=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1/bm25sae_stageb_best.pt
complex_step init_checkpoint=/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1/bm25sae_stageb_best.pt
broad vs old_step: compared=8, ndiff=8, max_abs_diff=0.171624
```

fixed-profile full-corpus eval 使用 Batch 2 固定 profile：doc/query active k
`96`，`max_df_ratio=0.12`，fusion scale `SAE=1.0, BM25=0.45`。

```text
checkpoint                                  bm25+sae_mrr@20  bm25+sae_map@100  bm25+sae_ndcg@10  bm25+sae_recall@100  sae_mrr@20  sae_recall@100  sae_postings_touched
b2-recall020                               0.335317         0.162296          0.243443          0.342193             0.323431    0.342714        2064638.2
b2-recall020-broad-step12000-step3000      0.278650         0.146063          0.212931          0.312418             0.275570    0.306193        2080786.0
b2-recall020-broad-step12000-step6000      0.321072         0.155307          0.236939          0.339786             0.320860    0.335747        2098094.5
b2-recall020-broad-step12000-step9000      0.331943         0.162537          0.243338          0.343872             0.325989    0.346194        2023121.5
b2-recall020-broad-step12000-best12000     0.342874         0.167841          0.249029          0.345412             0.330743    0.344541        1982764.9
b2-recall020-broad-step12000-step12000     0.333919         0.165609          0.246218          0.345480             0.330743    0.344541        1982764.9
b2-recall020-step12000                     0.344484         0.169034          0.250135          0.349537             0.332262    0.348399        2002974.3
b2-init-complex-recall020-step12000-step12000 0.347845      0.166170          0.248802          0.349539             0.332262    0.348399        2002974.3
```

`b2-recall020-broad-step12000-best12000` 和
`b2-recall020-broad-step12000-step12000` 的 checkpoint tensor 完全一致；
两次 full eval 的 SAE-only、R@100 和 postings 相同，但 BM25+SAE top-rank
指标存在重跑差异。报告主读法采用自动 best eval 目录
`b2-recall020-broad-step12000`，同时保留单独 step12000 目录作为 latest
复评证据。

PAE rankings matrix：

```text
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-geometry-v1/pae_rankings_top100_broad_step12000/geometry_matrix.json
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-geometry-v1/pae_rankings_top100_broad_step12000/geometry_matrix.md
```

关键 PAE 指标：

```text
checkpoint                                  dense_preserve  dense_hit_miss  pair_inv  dense_jaccard  bm25+sae_mrr@20  sae_r100  sae_postings_touched
b2-recall020                               0.779646        0.018059        0.302005  0.325461       0.335317         0.342714  2064638.2
b2-recall020-broad-step12000-best12000     0.768919        0.018059        0.307548  0.316108       0.342874         0.344541  1982764.9
b2-recall020-broad-step12000-step12000     0.768629        0.018059        0.307595  0.316081       0.333919         0.344541  1982764.9
b2-recall020-step12000                     0.752102        0.028217        0.311455  0.305239       0.344484         0.348399  2002974.3
b2-init-complex-recall020-step12000-step12000 0.752392     0.028217        0.311567  0.305239       0.347845         0.348399  2002974.3
```

follow-up probe 已生成：

```text
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-geometry-v1/followup/b2-recall020-broad-step12000/m160_followup_geometry_probe.json
/home/huoju/leask/runs/ii42-m160a-simple-c6-ablation-geometry-v1/followup/b2-recall020-broad-step12000/m160_followup_geometry_probe.md
```

关键 follow-up 指标：

```text
metric                                      b2-recall020-broad-step12000
sae_recall@100                              0.3445
sae_recall@1000                             0.4928
query_hit@100                               0.7743
query_hit@1000                              0.8758
first_positive_rank_drift_mean              62.4989
query_active_atom_jaccard_mean              0.1450
query_weighted_sparse_cosine_mean           0.3329
sae_top100_jaccard_mean                     0.0601
top_1pct_doc_atoms_postings_share           0.1409
doc_atom_df_gini                            0.7112
dead_doc_atom_ratio                         0.0907
dead_query_atom_ratio                       0.3676
doc_live_atoms                              14898
query_live_atoms                            10362
```

读法：

- true broad-init step sweep 与旧 provenance-tainted step sweep 的形状不同。
  Broad-init 到 step9000 才接近旧 `b2-recall020`，step12000/best12000 才明显
  超过旧主线的 BM25+SAE MRR/MAP/NDCG，同时 fanout 降到 `1982764.9`。
- true broad step12000 不复制 complex-init 的 deep SAE coverage。
  Broad `SAE R@100=0.344541`，低于 old/complex `0.348399`；但 dense-hit miss
  `0.018059` 与旧 `b2-recall020` 持平，优于 old/complex 的 `0.028217`。
- old `b2-recall020-step12000` 与
  `b2-init-complex-recall020-step12000-step12000` 是同权重 provenance confirmation，
  不应再当作 broad-init 训练步数胜利。
- 当前主线读法应改为：`b2-recall020-broad-step12000` 是真正 broad-init 的
  12000-step 结果；它在自动 best fixed eval 上优于 clean 9000-step
  `b2-recall020`，但没有全面超过 provenance-tainted/complex-init step12000。

### 2026-06-05: init ablation 修正

Stage-A init 结论不变：它不能替代 broad Stage-B initializer。`stagea_step12000`
BM25+SAE `MRR@20=0.302560`，明显低于 clean `b2-recall020` 和 true broad
`b2-recall020-broad-step12000`。

Complex init 结论改为 provenance confirmation：`complex_step12000` 与旧
`b2-recall020-step12000` tensor 完全相同，因此不能作为独立 checkpoint 胜出。
它只证明旧 step12000 结果来自 official/complex init，并解释了为什么该结果
与 true broad-init step sweep 不同。

### 当前完成状态

- 当前没有相关训练容器仍在运行；`b2-recall020-broad-step12000` correction
  probe、fixed eval、PAE matrix 和 follow-up probe 均已完成。
- Batch 1：complete。4 个 planned ablation run 全部完成并写入 fixed eval /
  geometry 记录。
- Batch 2：主要 gated runs 已完成。已完成并纳入 matrix 的方向包括
  `b2-recall020`、`b2-recall100`、`b2-teacherkl005`、
  `b2-recall050-teacherkl005`、`b2-finalhard005`、`b2-complement010`、
  `b2-saehard010`、`b2-recon001`、`b2-unfreeze-scale`、Stage-A init、
  complex/official-init provenance confirmation，以及 true broad-init
  `b2-recall020-broad-step12000` step sweep。
- Gated not run：`b2-teacherkl030`、`b2-complement050`、`b2-finalhard020`、
  `b2-recon005` 未启动；低权重结果没有支持继续做剂量曲线，本轮不补跑。
- `b2-unfreeze-scale-reg001`：partial/gated skipped。当前只存在 step-1
  artifact 和空 fixed eval 目录；由于 `b2-unfreeze-scale` 已证明收益主要来自
  fusion calibration，且没有超过主线 ranking/SAE geometry，本轮不把
  `b2-unfreeze-scale-reg001` 计为完成，也不需要补跑。
- 当前主线证据以 clean broad-init `b2-recall020`、true broad-init
  `b2-recall020-broad-step12000`，以及单独标注的 provenance-tainted
  `b2-recall020-step12000` 对照为准。
