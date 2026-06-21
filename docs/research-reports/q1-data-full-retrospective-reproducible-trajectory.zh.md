# Q1-DATA 全量实验回溯与可复现最佳轨迹

更新日期：2026-06-21T14:13:28Z

## 技术摘要

从 `q1-data-plan.md` 开始的 Q1-DATA 计划已经把最初的“补更多数据”收敛成一个可归因的数据与评估框架。当前可采用的主线结果是：

```text
checkpoint=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-soup-step7000-cont-lr2e6-v1/checkpoints/soup-b625-s1500w1875-s2000w1875.pt
score_fusion_latent_weight=1.0
score_fusion_bm25_weight=0.46
```

在 M311 三域 full-corpus 宏平均上，该配置相对 `step7000` 的 MRR@20 提升很小但 bootstrap 为正：

| Metric | Delta vs step7000 | 95% CI | P(delta > 0) |
|---|---:|---:|---:|
| MRR@20 | +0.000742 | [+0.000039, +0.001549] | 0.981 |
| NDCG@10 | +0.000396 | [-0.000183, +0.000974] | 0.909 |
| R@100 | +0.000132 | [-0.001052, +0.001576] | 0.553 |
| MAP@100 | +0.000026 | [-0.000372, +0.000407] | 0.560 |

因此，当前最佳结论不是“Q1-DATA 取得大幅突破”，而是：

```text
Q1-DATA/H160 clean + 足够 Stage-B 训练 + checkpoint soup + 轻量 fusion calibration
可以得到一个 MRR-oriented 的小幅稳定改进点；
但 R@100/MAP/TREC qrels gate 还没有证明同等稳定优势。
```

若以后以严格 qrels/noharm 为主，推荐保留 `step7000` 或 `bm25w=0.45` 作为保守配置；若以 M311 macro MRR 为主，采用 `soup-b625 @ bm25w0.46`。

## 当前最佳可复现轨迹

### 1. 数据与 root

Q1-DATA v1 数据 bank：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-v1
```

核心构建脚本：

```text
scripts/download_rlt_sae_q1_missing_data.sh
scripts/build_rlt_sae_q1_data_bank.py
scripts/build_rlt_sae_q1_balanced_splits.py
scripts/materialize_rlt_sae_q1_text_candidate_roots.py
```

H160 clean root 是当前最佳轨迹实际使用的数据 root：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean/q1_train_pplx_candidate_root_h160_clean
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean/q1_gate_dev_pplx_candidate_root_h160_clean
```

该 root 的关键条件：

| Item | Value |
|---|---|
| candidate_k | 160 |
| train rows | 87,219 |
| gate rows | 13,081 |
| embedding model | `perplexity-ai/pplx-embed-v1-0.6B` |
| embedding runner | `scripts/research_sae_m130_st_embed_jsonl.py` |
| inference stack | SentenceTransformer / PyTorch, not TEI |
| final doc/query embedding dim | 1024 |

### 2. H160 clean 9k

初始化 checkpoint：

```text
/home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-cont-e3-v1/bm25sae_stagea_best.pt
```

训练 wrapper：

```text
scripts/run_q1_mined_hard_v1_h160_clean_gpu0_remote.sh
remote=/home/huoju/leask/q1_train_scripts/run_q1_mined_hard_v1_h160_clean_gpu0.sh
```

复现关键参数：

```text
RUN_BENCH=0
RUN_TRAIN=1
TRAIN_BATCH_SIZE=24
TRAIN_STEPS=9000
TRAIN_EVAL_EVERY=500
TRAIN_SAVE_STEPS=500,1000,1500,2000,3000,4000,5000,6000,7000,8000,9000
CANDIDATE_K=160
INDEXED_DOC_BANK=1
INIT_LABEL=old_init
loss=clean multi-positive CE
GPU=remote 100.86.174.112 GPU0 only
```

输出：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-old_init-b9000-clean-ce-b24-v1
/home/huoju/leask/logs/q1_h160_clean_old_init_b9000_b24_gpu0.log
```

M311 sweep controller：

```text
scripts/run_q1_h160_clean_9k_m311_after_train_gpu0.sh
```

M311 条件：

```text
datasets=scifact nfcorpus fiqa
profile=q32/d64
top_k=100
max_df_ratio=0.12
skip_dense=1
primary=bm25_latent_bm25_score_fusion macro average
```

9k run 的 full-corpus 最优不是 candidate-surface best，而是 M311 sweep 的 `step7000`：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-old_init-b9000-clean-ce-b24-v1/bm25sae_stageb_step7000.pt
```

`step7000` M311 macro：

| Checkpoint | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| old_data old_init ref | 0.569991 | 0.482102 | 0.658088 | 0.392195 |
| H160 clean step7000 | 0.571730 | 0.484561 | 0.661440 | 0.395522 |
| Delta | +0.001739 | +0.002459 | +0.003352 | +0.003327 |

### 3. Low-LR continuation

Continuation 不是直接 promotion，而是为 model soup 提供邻近 checkpoint。

Wrapper：

```text
scripts/run_q1_h160_clean_step7000_cont_lr2e6_gpu0.sh
remote=/home/huoju/leask/q1_train_scripts/run_q1_h160_clean_step7000_cont_lr2e6_gpu0.sh
```

关键参数：

```text
INIT_CHECKPOINT=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-old_init-b9000-clean-ce-b24-v1/bm25sae_stageb_step7000.pt
LR=2.0e-6
TRAIN_BATCH_SIZE=24
TRAIN_STEPS=3000
TRAIN_SAVE_STEPS=500,1000,1500,2000,2500,3000
INDEXED_DOC_BANK=1
```

输出：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-step7000-cont-lr2e6-b3000-clean-ce-b24-v1
/home/huoju/leask/logs/q1_h160_clean_step7000_cont_lr2e6_b3000_gpu0.log
```

直接 continuation 的最强 MRR 点是 `cont step2000`，但 NDCG/R@100/MAP 没有同时超过 `step7000`，因此不直接 promote。

| Checkpoint | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| step7000 baseline | 0.571730 | 0.484561 | 0.661440 | 0.395522 |
| cont step2000 | 0.572670 | 0.484156 | 0.661395 | 0.395108 |

### 4. Checkpoint soup

Soup 脚本：

```text
scripts/run_q1_h160_soup_m311_gpu0.sh
scripts/research_sae_q1_checkpoint_soup.py
```

当前主 checkpoint 的成员权重：

| Member | Weight | Path |
|---|---:|---|
| base step7000 | 0.625 | `/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-old_init-b9000-clean-ce-b24-v1/bm25sae_stageb_step7000.pt` |
| cont step1500 | 0.1875 | `/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-step7000-cont-lr2e6-b3000-clean-ce-b24-v1/bm25sae_stageb_step1500.pt` |
| cont step2000 | 0.1875 | `/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-step7000-cont-lr2e6-b3000-clean-ce-b24-v1/bm25sae_stageb_step2000.pt` |

输出：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-soup-step7000-cont-lr2e6-v1/checkpoints/soup-b625-s1500w1875-s2000w1875.pt
```

M311 macro，默认 `bm25w=0.45`：

| Checkpoint | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| step7000 | 0.571730 | 0.484561 | 0.661440 | 0.395522 |
| soup-b625 | 0.572236 | 0.484793 | 0.661673 | 0.395545 |
| Delta | +0.000506 | +0.000232 | +0.000233 | +0.000023 |

### 5. Runtime fusion calibration

Fusion sweep 脚本：

```text
scripts/run_q1_h160_fusion_weight_m311_gpu0.sh
```

推荐 runtime：

```text
score_fusion_latent_weight=1.0
score_fusion_bm25_weight=0.46
```

`soup-b625` 的真实 M311 weight sweep：

| BM25 weight | MRR@20 | NDCG@10 | R@100 | MAP@100 | Decision |
|---:|---:|---:|---:|---:|---|
| 0.45 | 0.572236 | 0.484793 | 0.661673 | 0.395545 | all above step7000 |
| 0.46 | 0.572472 | 0.484957 | 0.661572 | 0.395548 | recommended M311 boundary |
| 0.47 | 0.573429 | 0.485632 | 0.661291 | 0.396388 | R@100 below step7000 |
| 0.50 | 0.573540 | 0.486458 | 0.660536 | 0.396495 | R@100 below step7000 |
| 0.55 | 0.577795 | 0.487342 | 0.660120 | 0.397209 | R@100 below step7000 |
| 0.60 | 0.579874 | 0.487819 | 0.659940 | 0.397673 | R@100 below step7000 |

`0.46` 是当前 M311 主集上可接受的 noharm 边界；再提高 BM25 weight 虽然提高 MRR/NDCG/MAP，但会让 R@100 低于 `step7000`。

## 实验回溯

### A. Q1-DATA 计划改写

原始计划没有被直接执行为“混更多数据”，而是改写为：

```text
RLT-SAE-Q1-DATA
= source-balanced data bank
+ typed hard-negative bank
+ noharm/failure-domain bank
+ frozen split / lineage tracking
+ matched Stage-B data ablation
```

保留下来的有效设计：

| 设计 | 后续结论 |
|---|---|
| C6 continuity rows | 必须保留，否则和 old_data/simple path 不可比 |
| BEIR/MTEB/StackExchange/TREC/MS MARCO 分角色 | 有效；但不能全量等权混入 |
| noharm/failure rows | 作为 gate/诊断有价值，直接加 loss 不一定有效 |
| frozen split / lineage | 有效，避免 data/init/steps 混在一起 |
| candidate source 与 hard-negative source 分离 | 有效，但 mined hard 的质量要求高 |

应该保留为以后约束的设计：

```text
human qrels > deep qrels > strong pseudo > dense teacher > heuristic pseudo
TREC DL / BRIGHT 优先做 heldout/gate，不直接主导 train
MS MARCO 用低权重 web-search weak rows / mining source，不覆盖多域 human qrels
成本指标在 Q1 只做诊断，不做早期 hard gate
```

### B. Q1-DATA v1 数据构建与 embedding

Q1-DATA v1 数据 bank 是 `partial`，但足够支撑第一轮 matched ablation：

| Kind | Rows |
|---|---:|
| BEIR qrel rows | 1,258,873 |
| BEIR query rows | 778,054 |
| local candidate rows | 32,100 |
| StackExchange pair rows | 27,289 |
| TREC DL candidate source rows | 420,576 |
| TREC DL qrel rows | 46,002 |
| TREC DL query rows | 400 |

Embedded root 规模：

| Split | Candidate rows | Query rows | Document rows | Qrel pairs |
|---|---:|---:|---:|---:|
| train | 84,966 | 47,469 | 95,296 | 129,378 |
| gate_dev | 15,050 | 8,597 | 135,857 | 16,846 |
| heldout | 15,093 | 7,201 | 15,517 | 11,423 |

有效结论：

```text
SentenceTransformer/PyTorch pplx embedding 可复现；
大 buffer encode 明显优于简单逐 batch；
H160 后必须用 indexed doc bank，否则 materialized [rows, candidate_k, dim] loader 会接近内存上限。
```

### C. 四格 matched Stage-B ablation

四格设计：

| Cell | Init | Data | 目的 |
|---|---|---|---|
| A | old_init | old_data | old baseline |
| B / D1 | old_init | Q1-DATA | 测新数据单独收益 |
| C | new_init | old_data | 测 new pretrain 单独收益 |
| D / D3 | new_init | Q1-DATA | 测组合收益 |

9k candidate-surface 结果：

| Cell | Selection | BM25+SAE MRR@20 | BM25+SAE Hit@20 | SAE MRR@20 | SAE Hit@20 |
|---|---:|---:|---:|---:|---:|
| A old_init + old_data | 1.779584 | 0.821908 | 0.957676 | 0.800246 | 0.958752 |
| B old_init + Q1-DATA | 1.810837 | 0.849508 | 0.961329 | 0.852853 | 0.971761 |
| C new_init + old_data | 1.763167 | 0.810155 | 0.953013 | 0.771793 | 0.934362 |
| D new_init + Q1-DATA | 1.794404 | 0.828158 | 0.966246 | 0.783075 | 0.960997 |

证明成立：

```text
Q1-DATA v1 在 candidate-surface 上有效。
old_init 和 new_init 下，Q1-DATA 都带来约 +0.031 selection。
```

证明错误或应丢弃：

```text
new_init 当前不适合作主线。
D1 在 2k/5k/8k/9k 学习曲线全程领先 D3；new_init 不是单纯训练步数不足。
```

### D. 早期 D1 full-corpus promotion 失败与后续修正

早期 D1 b9000 的 M311 macro 没有超过 old reference：

| Run | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| old_data old_init M329 q32 | 0.569991 | 0.482102 | 0.658088 | 0.392195 |
| Q1-DATA D1 old_init b9000 q32 | 0.566304 | 0.477445 | 0.657642 | 0.388573 |

当时的判断是“candidate-surface 收益没有转化为 full-corpus”。后续 H160 clean 9k 证明这个判断需要修正：

```text
不是 Q1-DATA 数据配方整体无效；
更准确地说，H80/candidate_k80 与当时训练/评估面不足以支持 promotion。
H160 clean + indexed loader + 9k M311 sweep 后，step7000 已经超过 old reference。
```

应保留的约束：

```text
以后不能只用 candidate-surface best 选 checkpoint；
必须对保存 checkpoint 做 M311 full-corpus sweep。
```

### E. E1/E2/E5 采样、row_weight、BM25 noharm

E1/E2/E5 目标是修复早期 full-corpus 转化：

| Exp | 改动 | 结果 |
|---|---|---|
| E1 | weighted row sampling | 不崩，但 final 不赢 clean |
| E2 | weighted + BM25 noharm | final selection 明显下降 |
| E5 | row_weight v2 + weighted sampling | best step 接近 clean，但仍未 clean beat |

2k final：

| Run | Selection | Delta | BM25+SAE MRR@20 | Delta | Decision |
|---|---:|---:|---:|---:|---|
| clean D1 b2000 | 1.813165 | 0.000000 | 0.850706 | 0.000000 | baseline |
| E1 weighted v1 | 1.811766 | -0.001399 | 0.850171 | -0.000536 | fail clean beat |
| E2 weighted + noharm | 1.808157 | -0.005008 | 0.845832 | -0.004875 | fail |
| E5 row_weight v2 | 1.810207 | -0.002958 | 0.848347 | -0.002360 | fail |

保留结论：

```text
row_weight 只有在 weighted-row-sampling 下才影响主 CE 采样。
简单 BM25 noharm pairwise 不能解决当前平台期。
```

丢弃方向：

```text
不再继续 E1/E2/E5 扩到 5k/9k。
不再把现有 row_weight/noharm 当作主突破口。
```

### F. Q1-DATA-MINED-HARD-v1

该分支试图从 full-corpus replay 中挖真实失败样本：

```text
high_score_false_positive
missed_positive
already_good_retention
```

关键产物：

```text
scripts/build_q1_mined_hard_v1.py
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1
```

重要结果：

| Variant | Candidate-surface | M311 full-corpus | Decision |
|---|---|---|---|
| H80 mined overlay | 未过 H1 | 未跑 | fail |
| H160 append-only mined | 未过 H160 clean gate | 未跑 | fail |
| H160 WRS | candidate-surface 略过线 | 低于 H160 clean | fail |
| no_retention | 未过 gate | 未跑 | fail |
| fp_only | candidate-surface 过线 | 低于 H160 clean，scifact 退化 | fail |
| missed_only | 未过 gate | 未跑 | fail |
| fp_no_scifact | 未过 gate | 未跑 | fail |
| fp_cap_0p8 | candidate-surface 过线 | 低于 H160 clean，scifact 仍退化 | fail |

代表性 M311：`fp_only` vs H160 clean。

| Dataset | MRR@20 delta | NDCG@10 delta | R@100 delta | MAP@100 delta |
|---|---:|---:|---:|---:|
| fiqa | +0.000703 | +0.000281 | -0.004270 | -0.000747 |
| nfcorpus | +0.002407 | -0.001659 | -0.001405 | +0.001138 |
| scifact | -0.008853 | -0.004989 | +0.000000 | -0.006660 |
| macro | -0.001914 | -0.002123 | -0.001892 | -0.002090 |

保留结论：

```text
high_score_false_positive 是 mined-hard 中唯一有 candidate-surface 信号的类型。
但 unjudged FP 作为训练负例风险很高，尤其会伤 scifact。
以后 mined-hard 必须先过 scifact-aware full-corpus smoke，不能只看 H160 gate。
```

丢弃方向：

```text
missed_positive、already_good_retention 当前不值得长训。
当前 mined-hard-v1 overlay 不进入 2k/5k/9k。
不继续单纯调 row_weight cap/scale。
```

### G. H160 clean 9k 主实验

这是 Q1-DATA 中真正改变主结论的实验。

它证明：

```text
H160 clean old_init + 足够 Stage-B 步数可以超过 old_data old_init reference。
训练不足和 candidate_k/root 条件是早期 full-corpus 失败的重要原因。
```

H160 clean 9k sweep：

| Checkpoint | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| step500 | 0.566020 | 0.476782 | 0.658630 | 0.387098 |
| step1000 | 0.570772 | 0.479778 | 0.659270 | 0.391272 |
| step2000 | 0.572235 | 0.481825 | 0.658927 | 0.392301 |
| step4000 | 0.570729 | 0.482886 | 0.659365 | 0.393206 |
| step6000 | 0.571047 | 0.483451 | 0.660704 | 0.394986 |
| step7000 | 0.571730 | 0.484561 | 0.661440 | 0.395522 |
| step8000 | 0.570276 | 0.483786 | 0.661812 | 0.394008 |
| step9000 | 0.570466 | 0.483558 | 0.661769 | 0.393179 |

保留结论：

```text
step7000 是 full-corpus 最优，不是训练末尾 step9000。
candidate-surface best step4500 不等于 M311 best。
```

### H. Continuation、interpolation、soup、fusion

Low-LR continuation 直接 checkpoint 不通过综合 gate，但提供了可以 soup 的邻近模型。

有效结果：

| Candidate | MRR@20 | NDCG@10 | R@100 | MAP@100 | Decision |
|---|---:|---:|---:|---:|---|
| interp cont2500 alpha0.25 | 0.572057 | 0.484880 | 0.661576 | 0.395619 | all above step7000 |
| soup b50 | 0.572200 | 0.484610 | 0.662191 | 0.395525 | all above step7000 |
| soup b625 | 0.572236 | 0.484793 | 0.661673 | 0.395545 | main candidate |
| soup b75 | 0.572143 | 0.485041 | 0.661380 | 0.395761 | R below step7000 |

Soup grid + bm25w0.46 没有超过 `soup-b625 @0.46`，因此继续扩大 checkpoint soup grid 的价值很低。

保留结论：

```text
base-heavy soup 是合理的单 checkpoint 增强方式。
不要采用 domain-aware router 作为主线；真实应用很难可靠判断 domain，且它更像评分时优势。
```

丢弃方向：

```text
继续扩大 checkpoint soup / fusion sweep 不值得。
0.47+ BM25 weight 虽然提高 MRR/NDCG/MAP，但 R@100 低于 step7000，不作为 noharm 配置。
```

### I. TREC DL explicit negatives、TREC-only、graded pairwise

TREC 显式非相关分三轮验证：

1. 少量 TREC DL 2019 judged negatives append 到 H160 clean root；
2. TREC-only sensitivity，看 objective 是否能推动 TREC 2019 train；
3. query-local graded pairwise，把 rel=3/2/1/0 分等级处理。

结果：

| Direction | Train movement | Heldout movement | Q1 gate impact | Decision |
|---|---|---|---|---|
| TREC overlay CE / pairwise | Q1 gate 不退化 | TREC 2020 无改善 | 基本持平 | 不进入主配方 |
| TREC-only CE | TREC 2019 MRR +0.10 左右 | TREC 2020 MRR 基本不升 | Q1 MRR -0.0017 到 -0.0021 | overfit, fail |
| TREC graded pairwise | TREC 2019 train 明显提升 | TREC 2020 无改善 | Q1 gate 下降 | fail |

TREC qrels fusion heldout gate 对当前主线的约束：

| Comparison | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| soup-b625@0.46 vs step7000@0.46, TREC 2020 g01 | +0.000000 | +0.000000 | -0.006173 | -0.000438 |
| soup-b625@0.46 vs step7000@0.46, TREC 2020 g0 | +0.000000 | +0.000000 | +0.000000 | -0.000256 |

保留结论：

```text
TREC DL judged qrels 应保留为 heldout gate / calibration diagnostic。
它不支持当前 soup-b625 相对 step7000 有 qrels-side 优势。
strict qrels/noharm recipe 应优先 step7000 或 bm25w=0.45。
```

丢弃方向：

```text
不继续 TREC overlay 训练。
不继续 TREC-only 或 graded pairwise 权重 sweep。
```

### J. bm25_noharm objective v1

最后一轮训练目标变更测试了 trainer 中已有的 `bm25_noharm_pairwise_loss`。

实验：

| Variant | Loss config |
|---|---|
| noharm02 | `multi_ce=0.8`, `final_bm25_noharm=0.2` |
| noharm05 | `multi_ce=0.6`, `final_bm25_noharm=0.5` |

M311 macro：

| Variant | BM25 weight | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|---:|
| step7000 baseline | 0.45 | 0.571730 | 0.484561 | 0.661440 | 0.395522 |
| soup-b625 reference | 0.46 | 0.572472 | 0.484957 | 0.661572 | 0.395548 |
| noharm02 | 0.46 | 0.571694 | 0.484795 | 0.660946 | 0.395352 |
| noharm05 | 0.46 | 0.571703 | 0.484837 | 0.660928 | 0.395389 |

结论：

```text
bm25_noharm_pairwise_loss 没有解决平台期。
R@100/MAP 没有被保护，反而低于 step7000 和 soup-b625。
不继续扫 noharm strength。
```

## 确定可行的结论

1. **Q1-DATA 作为数据基底可行。** 四格 matched ablation 证明它在 candidate-surface 上稳定优于 old_data。
2. **old_init 是当前主线。** new_init 在 old_data 和 Q1-DATA 下都弱，不应继续主线训练。
3. **H160 clean root + indexed doc bank 是必要基础设施。** H160 root 改善候选覆盖；indexed loader 解决内存问题。
4. **必须用 M311 full-corpus sweep 选 checkpoint。** candidate gate 与 full-corpus optimum 不一致。
5. **`step7000` 是当前保守主 checkpoint。** 它相对 old reference 四项 full-corpus macro 都提升。
6. **base-heavy soup 有小幅价值。** `soup-b625` 在 M311 macro 上四项高于 `step7000`。
7. **`bm25w=0.46` 是 M311 主集的 MRR-oriented calibration 边界。** 0.47+ 牺牲 R@100，不作为 noharm 配置。
8. **TREC qrels 应作为 gate，不作为当前训练 recipe。** 它揭示了 soup 的 qrels-side 风险。

## 已证明错误或应丢弃的实验/猜测

| 猜测或路线 | 证据 | 处理 |
|---|---|---|
| Q1-DATA 数据配方本身不能 full-corpus 转化 | H160 clean 9k step7000 反证，早期失败更多来自 H80/训练预算/root 条件 | 丢弃早期强否定，保留 M311 sweep 约束 |
| new_init 继续加步数会追上 old_init | D1 全程领先 D3，M311 new_init 明显弱 | 丢弃当前 new_init 主线 |
| E1/E2/E5 采样/row_weight/noharm 能修复转化 | 2k short gate 均未 clean beat | 丢弃扩训 |
| BM25 noharm loss 能保护 R/MAP | E2 和 noharm objective v1 均失败 | 丢弃 strength sweep |
| mined-hard overlay 可以直接长训 | H160 WRS/fp_only/fp_cap_0p8 M311 均低于 H160 clean | 丢弃当前 overlay recipe |
| missed_positive / already_good_retention 是正向 hard-row 类 | category ablation 未支持 | 丢弃长训 |
| 禁用 scifact FP overlay 可消除 scifact 退化 | fp_no_scifact 未过 candidate gate | 丢弃该解释 |
| TREC explicit negatives 可直接校准主模型 | overlay/TREC-only/graded pairwise 均无 heldout 泛化或伤 Q1 gate | 丢弃训练增补，保留 gate |
| Domain-aware router 值得主线采用 | 实际应用 domain 难准确判断，主要是评分便利 | 丢弃 deployment 路线 |
| 继续扩大 soup/fusion grid 会有明显收益 | soup grid 没超过 `soup-b625 @0.46` | 丢弃大网格 |

## 保留下来的未来约束

1. **任何新训练 recipe 必须同时报告 H160 gate 和 M311 full-corpus。** 只过 candidate-surface 不够。
2. **M311 需要至少 scifact/nfcorpus/fiqa 三域宏平均，并报告分域 delta。** scifact 是 mined-hard 退化的敏感域。
3. **TREC 2020 g0/g01 作为 heldout gate。** 如果主集提升但 TREC qrels R/MAP 明显下降，必须标记 qrels risk。
4. **不再做低覆盖 overlay 的长训。** FP/TREC/mined hard 必须先通过 500-step gate + M311 smoke。
5. **不再靠 domain router 获取 promotion。** 推荐 checkpoint 必须是单 checkpoint 或可真实部署的全局 runtime 配置。
6. **不再从训练末尾默认选 checkpoint。** 以 M311 full-corpus sweep 选 step。
7. **严格 noharm 场景优先 step7000 或 bm25w0.45。** `soup-b625 @0.46` 是 MRR-oriented 主线，不是所有 gate 的无条件最优。

## 下一步建议

如果继续沿 Q1-DATA 线推进，不建议再扩大数据配方、mined overlay、TREC overlay 或 soup/fusion 网格。下一步应该换更明确的训练目标或 scorer 结构：

1. **row_pairwise_preference + NDCG-gap weighting。** 这是最低成本的下一步，因为 trainer 已有 explicit pair/rank-weight 机制，只需确认 root 是否包含相关 pair 字段并补 wrapper env。
2. **query-local listwise / rank-risk objective。** 直接优化 top-k 排序风险，目标对齐当前 MRR/R/MAP tradeoff。
3. **frozen-SAE learned calibration head。** 冻结 SAE，学习轻量 scorer/calibrator，用 M311 + TREC gate 控制 R@100/MAP 退化。

如果这些仍失败，再考虑换训练目标或重做 Stage-A，而不是继续调 Q1-DATA v1 的采样权重。

## 证据与 artifact 索引

阶段报告：

```text
q1-data-plan.md
q1-data-mined-hard-v1-plan.md
docs/research-reports/q1-data-consolidated-experiment-report.zh.md
docs/research-reports/q1-data-hard-negative-sampling-experiment-results.zh.md
docs/research-reports/q1-data-mined-hard-v1-execution-report.zh.md
docs/research-reports/q1-data-mined-hard-v1-next-experiment-plan.zh.md
docs/research-reports/q1-data-trec-dl-explicit-negative-calibration-plan.zh.md
docs/research-reports/q1-data-trec-sensitivity-v2-plan.zh.md
docs/research-reports/q1-data-next-fp-quality-and-trec-graded-plan.zh.md
docs/research-reports/q1-data-h160-clean-9k-main-experiment.zh.md
docs/research-reports/q1-data-next-training-objective-noharm-plan.zh.md
```

关键远端 run：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-v1
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1
/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-old_init-b9000-clean-ce-b24-v1
/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-step7000-cont-lr2e6-b3000-clean-ce-b24-v1
/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-soup-step7000-cont-lr2e6-v1
/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-trec-qrels-fusion-gate-v1
/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-m311-bootstrap-audit-v1
/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-objective-noharm-v1
```

远端完成状态：

| Stage | Run / output | Log | Completion evidence |
|---|---|---|---|
| H160 clean 9k | `/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-old_init-b9000-clean-ce-b24-v1` | `/home/huoju/leask/logs/q1_h160_clean_old_init_b9000_b24_gpu0.log` | done `2026-06-20T14:49:03+00:00` |
| step7000 continuation | `/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-step7000-cont-lr2e6-b3000-clean-ce-b24-v1` | `/home/huoju/leask/logs/q1_h160_clean_step7000_cont_lr2e6_b3000_gpu0.log` | done `2026-06-20T19:11:28+00:00` |
| checkpoint soup + M311 | `/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-soup-step7000-cont-lr2e6-v1` | `/home/huoju/leask/logs/q1_h160_clean_soup_m311_gpu0.log` | done `2026-06-20T23:05:41+00:00` |
| TREC qrels fusion gate | `/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-trec-qrels-fusion-gate-v1` | `/home/huoju/leask/logs/q1_trec_qrels_fusion_gate_m311_gpu0.log` | done `2026-06-21T04:13:12+00:00` |
| noharm objective v1 | `/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-objective-noharm-v1` | `/home/huoju/leask/logs/q1_h160_objective_noharm_v1_gpu0.log` | done `2026-06-21T06:30:14+00:00` |

关键本地脚本：

```text
scripts/run_q1_mined_hard_v1_h160_clean_gpu0_remote.sh
scripts/run_q1_h160_clean_9k_m311_after_train_gpu0.sh
scripts/run_q1_h160_clean_step7000_cont_lr2e6_gpu0.sh
scripts/run_q1_h160_soup_m311_gpu0.sh
scripts/run_q1_h160_fusion_weight_m311_gpu0.sh
scripts/run_q1_h160_soup_grid_fusion46_m311_gpu0.sh
scripts/run_q1_trec_qrels_fusion_gate_m311_gpu0.sh
scripts/research_sae_m435_q1_m311_bootstrap_audit.py
scripts/run_q1_h160_objective_noharm_v1_gpu0.sh
```

关键日志：

```text
/home/huoju/leask/logs/q1_h160_clean_old_init_b9000_b24_gpu0.log
/home/huoju/leask/logs/q1_h160_clean_b9000_b24_m311_after_train_gpu0.log
/home/huoju/leask/logs/q1_h160_clean_step7000_cont_lr2e6_b3000_gpu0.log
/home/huoju/leask/logs/q1_h160_clean_soup_m311_gpu0.log
/home/huoju/leask/logs/q1_h160_soup_b625_fusion_weight_m311_gpu0.log
/home/huoju/leask/logs/q1_trec_qrels_fusion_gate_m311_gpu0.log
/home/huoju/leask/logs/q1_h160_objective_noharm_v1_gpu0.log
```

所有远端 GPU 训练、embedding 和 M311 GPU eval 均按当时约束只使用 `GPU0`，容器侧使用 `--gpus device=0`、`CUDA_VISIBLE_DEVICES=0`、`NVIDIA_VISIBLE_DEVICES=0`；GPU1 不作为本轮实验资源。
