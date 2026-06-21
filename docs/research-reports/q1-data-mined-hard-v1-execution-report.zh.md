# Q1-DATA-MINED-HARD-v1 执行报告

更新日期：2026-06-20

## 最终结论摘要

`Q1-DATA-MINED-HARD-v1` 当前形态不建议升级到长训或替代现有配方。H80 mined overlay 未通过 short gate；H160 append-only mined 也低于 H160 clean baseline。H160 mined + weighted-row-sampling 是第一个在 candidate-surface 上略过线的变体，但 best checkpoint 的 M311 full-corpus smoke 低于 H160 clean 和 old reference，只相对 D1 b9000 在 macro MRR@20 / R@100 上有很小改善。追加 category ablation 后，`high_score_false_positive` 单类在 candidate-surface 上更强，但 M311 full-corpus macro 仍低于 H160 clean；再追加 `fp_no_scifact` 也未过 candidate-surface。因此仍不进入长训。

核心结论：

```text
有效发现：row_weight 必须通过 weighted-row-sampling 才会影响主 CE 训练采样。
失败原因：当前 hard-row taxonomy / 权重组合带来局部收益，但 scifact 损失持续抵消收益。
执行判定：不启动 H5、5k/9k 或更长训练；下一步只保留 high-score false-positive 方向做权重强度/采样强度消融，不继续当前全强度配方。
```

## 目标

本轮按 `q1-data-mined-hard-v1-plan.md` 启动 `Q1-DATA-MINED-HARD-v1`。目标不是继续放大 E1/E2/E5，而是把 full-corpus replay 中真实出现的高分假阳性、掉队正例和 already-good 退化风险转成 Stage-B hard rows。

主线配置：

```text
old_init + Q1-DATA v1 clean base + mined hard-negative overlay
candidate_k = 80
short gate = 2k steps
GPU = remote 100.86.174.112 GPU0 only
```

## H0 当前结论

q32/q96 profile sanity 已完成。q96/d192 评估确实写入了更宽的 post-hoc clipping 参数，但 D1 checkpoint 本身的 sparse TopK 仍是 `query_feature_k=32`、`doc_feature_k=64`，因此 q96/d192 不能生成更多 active atoms。三域 rankings md5 完全相同，判断为 checkpoint fixed TopK 限制，不是简单的 summary 误标。

D1 vs old reference 的最终 M311 query-level 诊断也已完成，诊断文件：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/h0_diagnostic/h0_diagnostic.json
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/h0_diagnostic/h0_diagnostic.md
```

| Dataset | Common Q | MRR@20 Δ | MAP@100 Δ | R@100 Δ | MRR improved | MRR regressed |
|---|---:|---:|---:|---:|---:|---:|
| fiqa | 648 | -0.006321 | -0.005479 | -0.007933 | 54 | 93 |
| nfcorpus | 323 | +0.000224 | +0.000495 | -0.000073 | 26 | 36 |
| scifact | 300 | -0.004967 | -0.005885 | +0.006667 | 8 | 21 |

false-positive audit 说明 mined rows 的必要性：D1 fusion top20 中排在首个 qrel positive 前的非正例数量为 fiqa 4451、nfcorpus 2050、scifact 1246；这些非正例大量也在 latent top20 中出现，说明问题不是只靠 BM25 noharm 或 row_weight 能解决。

远端 Q1 split 原始规模：

| Split root | Dataset | Queries | Docs | Candidate rows |
|---|---:|---:|---:|---:|
| train | fiqa | 5061 | 51800 | 18151 |
| train | nfcorpus | 2531 | 3633 | 25396 |
| train | scifact | 624 | 5139 | 1175 |
| gate_dev | fiqa | 416 | 23709 | 980 |
| gate_dev | nfcorpus | 281 | 3622 | 5213 |
| gate_dev | scifact | 0 | 0 | 0 |

执行约束：

```text
heldout/final M311 query 不进入 mining。
train replay 只产 train mined rows。
gate_dev replay 只产 gate mined rows。
replay root 必须是 query split + official full-corpus docs，不能直接使用 split root 自带的 partial docs。
remote GPU 只允许 GPU0，docker/env 双重限制。
```

已修正 replay root 构建方式：queries/qrels 来自 Q1 train/gate split，documents 来自 `/home/huoju/leask/runs/ii42-m310b-official-roots-v1/{fiqa,nfcorpus,scifact}`。新 root：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/replay_roots_fullcorpus/train
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/replay_roots_fullcorpus/gate_dev
```

full-corpus replay roots 当前规模：

| Split | Dataset | Queries | Docs | Qrel entries | Status |
|---|---:|---:|---:|---:|---|
| train | fiqa | 5061 | 57638 | 13086 | ready |
| train | nfcorpus | 2531 | 3633 | 75347 | ready |
| train | scifact | 624 | 5183 | 701 | ready |
| gate_dev | fiqa | 416 | 57638 | 991 | ready |
| gate_dev | nfcorpus | 281 | 3633 | 6687 | ready |
| gate_dev | scifact | 0 | 5183 | 0 | empty |

## 产物

新增脚本：

```text
scripts/build_q1_mined_hard_v1.py
```

脚本入口：

```text
make-replay-roots      # 从 Q1 train/gate root 拆出 fiqa/nfcorpus/scifact replay roots
diagnose-final-m311    # 用最终 M311 artifacts 做 H0 诊断，不用于训练
build-mined-root       # 消费 replay rankings，生成 H80 mined candidate root
```

## 执行步骤状态

1. 在远端生成 train/gate_dev 三域 replay roots：已完成，使用 official full-corpus docs。
2. 同步 M311 evaluator 到远端训练脚本目录：已完成。
3. 在远端 GPU0 用 D1 b9000 checkpoint 和 old reference checkpoint 跑 train/gate_dev replay top200：已完成。
4. 构建并训练 H80 mined overlay：已完成，未通过 H1。
5. 构建 H160 clean text/embedding roots 和 H160 clean baseline：已完成，作为公平对照。
6. 构建并训练 H160 mined append-only：已完成，未通过 H4 candidate-surface。
7. 训练 H160 mined weighted-row-sampling：已完成，candidate-surface 略过线。
8. 对 WRS best checkpoint 跑 M311 full-corpus smoke，并补跑 H160 clean M311 smoke 作公平对照：已完成。
9. H5/长训：不启动，full-corpus smoke 未支持继续放大。

## Replay 进度

D1 b9000 top200 full-corpus replay 输出：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/replay_rankings/d1_b9000_top200_fullcorpus
```

| Split | Dataset | Queries | Docs | MRR@20 | MAP@100 | R@100 | Elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | fiqa | 5061 | 57638 | 0.464788 | 0.333218 | 0.716310 | 686.17s |
| train | nfcorpus | 2531 | 3633 | 0.504021 | 0.135713 | 0.301191 | 13.24s |
| train | scifact | 624 | 5183 | 0.693996 | 0.685510 | 0.948665 | 10.88s |
| gate_dev | fiqa | 416 | 57638 | 0.449141 | 0.322944 | 0.709227 | 86.38s |
| gate_dev | nfcorpus | 281 | 3633 | 0.473751 | 0.125634 | 0.302276 | 4.42s |

old reference replay 输出目标：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/replay_rankings/old_m329_top200_fullcorpus
```

old reference replay 已完成：

| Split | Dataset | Queries | Docs | MRR@20 | MAP@100 | R@100 |
|---|---:|---:|---:|---:|---:|---:|
| train | fiqa | 5061 | 57638 | 0.502364 | 0.359668 | 0.735677 |
| train | nfcorpus | 2531 | 3633 | 0.527958 | 0.142057 | 0.308016 |
| train | scifact | 624 | 5183 | 0.728308 | 0.717472 | 0.956677 |
| gate_dev | fiqa | 416 | 57638 | 0.440932 | 0.320281 | 0.711132 |
| gate_dev | nfcorpus | 281 | 3633 | 0.469503 | 0.126002 | 0.305542 |

## Mined Root

输出：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots/q1_train_pplx_candidate_root_mined_h80
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots/q1_gate_dev_pplx_candidate_root_mined_h80
```

train root：

```text
base_rows=84966
overlay_rows=8216
total_candidate_rows=93182
output_documents=101178
heldout_query_overlap=0
old_rankings_present=true
missing_doc_candidates_seen=0
```

train overlay categories：

| Category | Rows |
|---|---:|
| already_good_retention | 5086 |
| high_score_false_positive | 1080 |
| missed_positive | 2050 |

gate_dev root：

```text
base_rows=15050
overlay_rows=697
total_candidate_rows=15747
output_documents=174980
heldout_query_overlap=0
old_rankings_present=true
missing_doc_candidates_seen=0
```

independent JSON audit 结果：

```text
train: short=0, score_bad=0, no_pos=0, missing_doc_rows=0
gate_dev: short=0, score_bad=0, no_pos=0, missing_doc_rows=0
```

## H80 Short Gate

训练脚本：

```text
/home/huoju/leask/q1_train_scripts/run_q1_mined_hard_v1_h80_gpu0.sh
```

日志：

```text
/home/huoju/leask/logs/q1_mined_hard_v1_h80_gpu0.log
```

GPU guard 已通过：host 两张卡启动前均为空闲，容器内 `torch.cuda.device_count()==1`，可见设备为 GPU0。

batch bench 已完成：

| Batch | Steps | Elapsed | Seconds/step | Selection |
|---:|---:|---:|---:|---:|
| 16 | 30 | 88.80s | 2.951 | 1.827263 |
| 24 | 30 | 90.08s | 2.993 | 1.827263 |
| 32 | 30 | 90.22s | 2.998 | 1.827328 |

结论：显存和速度都允许 batch 24；H80 2k short gate 已按 batch 24 启动。

H80 2k short gate 已完成：

```text
output_dir=/home/huoju/leask/runs/ii42-rlt-sae-q1data-mined-h1-old_init-b2000-mined-h80-v1
summary=/home/huoju/leask/runs/ii42-rlt-sae-q1data-mined-h1-old_init-b2000-mined-h80-v1/bm25sae_stageb_summary.json
elapsed_seconds=1137.22
best_step=1500
```

严格 H1 阈值按 clean D1 b2000 best 计算：

```text
clean D1 b2000 best selection=1.813165
clean D1 b2000 best BM25+SAE MRR@20=0.850706
H1 pass line selection >= 1.812165
H1 pass line BM25+SAE MRR@20 >= 0.849706
```

H80 各 eval step：

| Step | Selection | BM25+SAE MRR@20 | BM25+SAE Hit@20 | SAE MRR@20 | Loss |
|---:|---:|---:|---:|---:|---:|
| 500 | 1.810525 | 0.848399 | 0.962126 | 0.851152 | 1.066472 |
| 1000 | 1.810510 | 0.848317 | 0.962193 | 0.850911 | 1.233576 |
| 1500 | 1.811292 | 0.849299 | 0.961993 | 0.852100 | 1.807771 |
| 2000 | 1.809804 | 0.847678 | 0.962126 | 0.852842 | 1.722929 |

判定：H80 mined overlay 未通过 H1。best step 1500 的 selection 低于严格线 0.000873，BM25+SAE MRR@20 低于严格线 0.000408。SAE MRR@20 未 collapse，但主 gate 未过，因此不启动 H2 / M311 full-corpus smoke。

## H160 Fallback Prep

计划中的 H160 不能只把训练参数 `candidate_k` 改成 160，因为当前 Q1 clean root 的 candidate rows 是 H80。直接训练会让 clean baseline 和 mined overlay 都不公平。H160 clean text-root 已完成：

```text
tmux_session=q1_mined_hard_v1_h160_materialize_clean
script=/home/huoju/Work/II-42-dev/scripts/run_q1_mined_hard_v1_h160_materialize_clean_local.sh
log=/home/huoju/leask/logs/q1_mined_hard_v1_h160_materialize_clean.log
output_dir=/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/text_candidate_roots_h160_clean
candidate_k=160
splits=train gate_dev heldout
```

H160 clean text roots 审计通过：所有 candidate row 的 `candidate_doc_ids / labels / bm25_scores / dense_scores` 长度均为 160，`no_positive_top160=0`，本地和远端 row counts 一致。

| Split | Candidate rows | Documents | Queries |
|---|---:|---:|---:|
| train | 87219 | 97611 | 46366 |
| gate_dev | 13081 | 273701 | 7303 |
| heldout | 12531 | 16303 | 5769 |

text roots 已同步到远端：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/text_candidate_roots_h160_clean
```

H160 pplx embedding 已在远端 GPU0 完成：

```text
tmux_session=q1_mined_hard_v1_h160_embed_gpu0
script=/home/huoju/leask/q1_embed_scripts/run_q1_mined_hard_v1_h160_embed_gpu0.sh
log=/home/huoju/leask/logs/q1_mined_hard_v1_h160_embed_gpu0.log
output_dir=/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean
```

GPU guard 已通过：host GPU0 可见并被容器使用，GPU1 空闲；容器内 `torch.cuda.device_count()==1`。

embedding batch sanity：

| File type | Batch | Rows/s | Peak CUDA allocated |
|---|---:|---:|---:|
| documents | 16 | 43.501 | 2751.5 MB |
| documents | 24 | 43.828 | 2985.4 MB |
| documents | 32 | 43.297 | 3219.5 MB |
| queries | 64 | 787.092 | 2385.2 MB |
| queries | 128 | 733.288 | 2483.6 MB |
| queries | 192 | 679.169 | 2581.9 MB |

实际长跑速度低于 512-row sanity：`DOC_BATCH=24` 时 train documents 约 29 rows/s。因为 GPU0 显存只使用约 3.8/24GB，已中断并用 `--resume` 调整为 `DOC_BATCH=64`；partial output 已验证 JSONL 可解析且 embedding dim=1024。单纯把 `DOC_BATCH` 提到 64 后约 27 rows/s，说明瓶颈不只是显存 batch。随后把 embedding 脚本改成大 buffer 调用 `SentenceTransformer.encode()`，让内部能在 4096 条文本范围内做长度排序/分批，输出格式不变。该改动后 train documents 约 61.6 rows/s，gate_dev documents 约 254.4 rows/s，最终在 `2026-06-19T20:55:13+00:00` 完成。最终运行配置：

```text
DOC_BATCH=64
QUERY_BATCH=128
ENCODE_BUFFER_SIZE=4096
MODEL_ID=perplexity-ai/pplx-embed-v1-0.6B
```

H160 embedding 完成行数：

| Split | Documents | Queries |
|---|---:|---:|
| train | 97611 | 46366 |
| gate_dev | 273701 | 7303 |
| heldout | 16303 | 5769 |

H160 embedded audit 已通过：

```text
audit=/home/huoju/leask/logs/q1_mined_hard_v1_h160_embedded_audit.json
ok=true
bad_length_rows=0
no_positive_rows=0
embedding_dim=1024
```

当前存储：

```text
text_candidate_roots_h160_clean: 1.4G
embedded_candidate_roots_h160_clean: 4.2G
H160 clean text + embedded total: ~5.6G
single Stage-B 2k run output reference: ~1.3G
```

已新增 H160 clean Stage-B wrapper，并同步到远端：

```text
local=scripts/run_q1_mined_hard_v1_h160_clean_gpu0_remote.sh
remote=/home/huoju/leask/q1_train_scripts/run_q1_mined_hard_v1_h160_clean_gpu0.sh
default_bench_batches="4 8 12 16"
default_RUN_TRAIN=0
```

H160 clean Stage-B batch bench 已完成：

```text
log=/home/huoju/leask/logs/q1_mined_hard_v1_h160_clean_bench_after_embed.log
```

| Batch | Steps | Elapsed | Seconds/step | Selection |
|---:|---:|---:|---:|---:|
| 4 | 20 | 119.78s | 5.969 | 1.746242 |
| 8 | 20 | 119.42s | 5.951 | 1.746242 |
| 12 | 20 | 119.68s | 5.964 | 1.746309 |
| 16 | 20 | 119.87s | 5.973 | 1.746242 |

结论：四个 batch 都稳定，速度几乎相同；正式 H160 clean baseline 使用 `TRAIN_BATCH_SIZE=16`，减少 optimizer update 数不变时的 wall-clock 和 row exposure 噪声。

第一次 H160 clean full train 使用 materialized doc bank，进程在加载阶段退出且无 Python traceback。诊断判断是 CPU 内存结构问题：原 loader 会把每条 row 的 160 个 doc embeddings 复制成 `[rows, candidate_k, 1024]`，H160 full train/eval 在 62GB RAM 机器上会接近或超过内存上限。

已修复为 indexed doc bank：

```text
scripts/research_sae_m109_diffsae_aligned_train.py
scripts/research_sae_m130_bm25sae_stage_b_train.py
scripts/q1_stageb_d1_gpu0_remote_job.sh
scripts/run_q1_mined_hard_v1_h160_clean_gpu0_remote.sh
```

新结构只保存 unique document embeddings 和 per-row candidate doc indices，batch 取用时再 gather；embedding 仍保持 float32，训练语义不变。indexed smoke 已通过：

```text
RUN_PREFIX=ii42-rlt-sae-q1data-h160-clean-indexed-smoke
BENCH_STEPS=5
BENCH_MAX_TRAIN_ROWS=512
BENCH_MAX_EVAL_ROWS=128
selection=1.759386
```

H160 clean b2000 baseline 已用 indexed doc bank 重新启动：

```text
tmux_session=q1_mined_hard_v1_h160_clean_train_gpu0
log=/home/huoju/leask/logs/q1_mined_hard_v1_h160_clean_train_gpu0.log
output_dir=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-old_init-b2000-clean-ce-v1
TRAIN_BATCH_SIZE=16
TRAIN_STEPS=2000
TRAIN_EVAL_EVERY=500
INDEXED_DOC_BANK=1
```

启动后检查：GPU0 正常进入训练，约 3.8GB / 91% utilization；GPU1 空闲；CPU RSS 约 7.1GB。

H160 clean b2000 baseline 已完成：

```text
output_dir=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-old_init-b2000-clean-ce-v1
summary=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-old_init-b2000-clean-ce-v1/bm25sae_stageb_summary.json
elapsed_seconds=1814.88
best_step=2000
best_selection=1.773577
```

H160 clean 各 eval step：

| Step | Selection | BM25+SAE MRR@20 | BM25+SAE Hit@20 | SAE MRR@20 | SAE Hit@20 | Loss |
|---:|---:|---:|---:|---:|---:|---:|
| 500 | 1.771026 | 0.818041 | 0.952985 | 0.816434 | 0.958260 | 1.531968 |
| 1000 | 1.771846 | 0.818708 | 0.953138 | 0.816969 | 0.959177 | 1.736831 |
| 1500 | 1.773371 | 0.820156 | 0.953215 | 0.816439 | 0.958872 | 1.881136 |
| 2000 | 1.773577 | 0.820363 | 0.953215 | 0.816038 | 0.959330 | 1.923408 |

结论：H160 clean baseline 低于 H80 clean baseline，但这是 `candidate_k=160` 下更难 candidate surface 的公平基线。H4 必须和这个 H160 clean baseline 比较，不能再用 H80 D1 b2000 作为阈值。

后续步骤：

```text
1. 构建 H160 mined overlay root。
2. 跑 H160 mined b2000；candidate-surface 默认仍评估 H160 clean gate，以便和 H160 clean baseline 直接比较。
3. 只有 H160 mined 在 clean gate 上不低于 H160 clean baseline，才继续跑 full-corpus smoke。
```

## H160 Mined Overlay

H160 mined overlay roots 已完成并通过审计：

```text
script=/home/huoju/leask/q1_train_scripts/run_q1_mined_hard_v1_h160_build_roots.sh
log=/home/huoju/leask/logs/q1_mined_hard_v1_h160_build_roots.log
train_root=/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots/q1_train_pplx_candidate_root_mined_h160
gate_root=/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots/q1_gate_dev_pplx_candidate_root_mined_h160
```

root 审计：

| Split | Base rows | Overlay rows | Total rows | Documents | already_good | high-score FP | missed positive |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 87219 | 8213 | 95432 | 101178 | 5085 | 1080 | 2048 |
| gate_dev | 13081 | 659 | 13740 | 307052 | 365 | 99 | 195 |

审计结果：

```text
candidate_k=160
bad_candidate_len_rows=0
no_positive_rows=0
missing_doc_rows=0
heldout_query_overlap=0
old_rankings_present=true
```

H160 mined b2000 已启动：

```text
tmux_session=q1_mined_hard_v1_h160_mined_train_gpu0
script=/home/huoju/leask/q1_train_scripts/run_q1_mined_hard_v1_h160_mined_gpu0.sh
log=/home/huoju/leask/logs/q1_mined_hard_v1_h160_mined_gpu0.log
output_dir=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-mined-old_init-b2000-mined-h160-v1
TRAIN_BATCH_SIZE=16
TRAIN_STEPS=2000
TRAIN_EVAL_EVERY=500
INDEXED_DOC_BANK=1
```

H4 的 candidate-surface 对照使用 H160 clean gate root：

```text
eval_root=/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean/q1_gate_dev_pplx_candidate_root_h160_clean
baseline_selection=1.773577
baseline_BM25+SAE_MRR@20=0.820363
baseline_BM25+SAE_Hit@20=0.953215
```

GPU guard 已通过：host 上 GPU0/GPU1 启动前均为空闲，容器内 `torch.cuda.device_count()==1`，可见设备为 GPU0。脚本先跑 b16/20-step bench，再自动进入 2000-step train。

H160 mined b16 bench 已完成：

| Batch | Steps | Elapsed | Seconds/step | Selection | Loss |
|---:|---:|---:|---:|---:|---:|
| 16 | 20 | 128.06s | 6.383 | 1.746577 | 1.393571 |

bench 后正式 b2000 训练已接上。启动检查：GPU0 进入训练后约 9.6GB / 88% utilization；GPU1 保持 1MB / 0%。CPU RSS 在 loading 阶段约 8.4GB，indexed doc bank 未复现 materialized loader 的内存问题。

H160 mined b2000 已完成：

```text
output_dir=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-mined-old_init-b2000-mined-h160-v1
summary=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-mined-old_init-b2000-mined-h160-v1/bm25sae_stageb_summary.json
elapsed_seconds=1948.62
best_step=1500
best_selection=1.772180
```

H160 mined 各 eval step：

| Step | Selection | BM25+SAE MRR@20 | BM25+SAE Hit@20 | SAE MRR@20 | SAE Hit@20 | Loss |
|---:|---:|---:|---:|---:|---:|---:|
| 500 | 1.770708 | 0.817799 | 0.952909 | 0.815558 | 0.958489 | 1.817054 |
| 1000 | 1.771539 | 0.819013 | 0.952527 | 0.814831 | 0.958795 | 1.487628 |
| 1500 | 1.772180 | 0.819730 | 0.952450 | 0.816180 | 0.958642 | 1.283252 |
| 2000 | 1.771375 | 0.818772 | 0.952603 | 0.817006 | 0.958566 | 1.590966 |

H160 clean best 对照：

```text
clean best step=2000
clean best selection=1.773577
clean best BM25+SAE MRR@20=0.820363
clean best BM25+SAE Hit@20=0.953215
```

判定：H160 mined overlay 未通过 H4 candidate-surface gate。best step 1500 相对 H160 clean best：

```text
selection_delta=-0.001397
BM25+SAE_MRR@20_delta=-0.000633
BM25+SAE_Hit@20_delta=-0.000765
```

SAE MRR@20 未 collapse，但主 selection 和 BM25+SAE MRR 均未达到 H160 clean baseline。因此不启动 full-corpus smoke / H5。

## H160 Mined Weighted Sampling

追加诊断确认：Stage-B 的 main multi-positive CE 默认不使用 `row_weight`，当前 H160 mined run 主要测试的是“append overlay rows”。`row_weight` 只在 `--weighted-row-sampling` 或 complement loss 中生效。因此下一步启动同 root 的采样变体：

```text
tmux_session=q1_mined_hard_v1_h160_mined_wrs_train_gpu0
script=/home/huoju/leask/q1_train_scripts/run_q1_mined_hard_v1_h160_mined_gpu0.sh
log=/home/huoju/leask/logs/q1_mined_hard_v1_h160_mined_wrs_gpu0.log
output_dir=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-mined-wrs-old_init-b2000-mined-h160-wrs-v1
WEIGHTED_ROW_SAMPLING=1
TRAIN_BATCH_SIZE=16
TRAIN_STEPS=2000
TRAIN_EVAL_EVERY=500
INDEXED_DOC_BANK=1
```

除 sampling 外，train root、clean gate eval root、loss 和 scorer 均保持不变。GPU guard 已通过：host 上 GPU0/GPU1 启动前均为空闲，容器内只看到 GPU0。

weighted sampling b16 bench 已完成：

| Batch | Steps | Elapsed | Seconds/step | Selection | Loss |
|---:|---:|---:|---:|---:|---:|
| 16 | 20 | 128.15s | 6.388 | 1.752376 | 2.658913 |

bench 分数高于 append-only mined bench（1.746577），正式 b2000 train 已接上。

weighted sampling b2000 已完成：

```text
output_dir=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-mined-wrs-old_init-b2000-mined-h160-wrs-v1
summary=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-mined-wrs-old_init-b2000-mined-h160-wrs-v1/bm25sae_stageb_summary.json
elapsed_seconds=1932.36
best_step=500
best_selection=1.773740
```

WRS 各 eval step：

| Step | Selection | BM25+SAE MRR@20 | BM25+SAE Hit@20 | SAE MRR@20 | SAE Hit@20 | Loss |
|---:|---:|---:|---:|---:|---:|---:|
| 500 | 1.773740 | 0.820984 | 0.952756 | 0.815780 | 0.958566 | 1.704177 |
| 1000 | 1.770634 | 0.817572 | 0.953062 | 0.814060 | 0.958642 | 1.454922 |
| 1500 | 1.771045 | 0.818748 | 0.952297 | 0.815934 | 0.958184 | 1.371839 |
| 2000 | 1.770472 | 0.818098 | 0.952374 | 0.816414 | 0.958184 | 1.771768 |

WRS best step 500 相对 H160 clean best：

```text
selection_delta=+0.000162
BM25+SAE_MRR@20_delta=+0.000621
BM25+SAE_Hit@20_delta=-0.000459
```

判定：WRS 是本轮第一个通过 H4 candidate-surface selection 的 H160 mined 变体，但收益很小且后续 step 回落。使用 best checkpoint（step 500）启动 M311 full-corpus smoke：

```text
tmux_session=q1_mined_hard_v1_wrs_m311_smoke_gpu0
script=/home/huoju/leask/q1_train_scripts/run_q1_mined_hard_v1_m311_smoke_gpu0.sh
log=/home/huoju/leask/logs/q1_mined_hard_v1_wrs_m311_smoke_gpu0.log
checkpoint=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-mined-wrs-old_init-b2000-mined-h160-wrs-v1/bm25sae_stageb_best.pt
run_name=ii42-rlt-sae-q1data-h160-mined-wrs-b500-m311-smoke-v1
datasets=scifact nfcorpus fiqa
top_k=100
doc_active_k=64
query_active_k=32
max_df_ratio=0.12
```

GPU guard 已通过：host 上 GPU0/GPU1 启动前均为空闲，容器内只看到 GPU0。

WRS M311 full-corpus smoke 已完成：

```text
output_dir=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-mined-wrs-b500-m311-smoke-v1
checkpoint=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-mined-wrs-old_init-b2000-mined-h160-wrs-v1/bm25sae_stageb_best.pt
score_fusion_latent_weight=1.0
bm25_weight=0.44999998807907104
```

WRS smoke `score_fusion` 结果：

| Dataset | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| fiqa | 0.493517 | 0.408470 | 0.718328 | 0.350513 |
| nfcorpus | 0.540196 | 0.330847 | 0.304909 | 0.156544 |
| scifact | 0.668075 | 0.692166 | 0.954333 | 0.658152 |
| macro | 0.567263 | 0.477161 | 0.659190 | 0.388403 |

为避免只和 H80/D1 旧条件比，已补跑 H160 clean b2000 best checkpoint 的同参数 M311 smoke：

```text
tmux_session=q1_mined_hard_v1_h160_clean_m311_smoke_gpu0
log=/home/huoju/leask/logs/q1_mined_hard_v1_h160_clean_m311_smoke_gpu0.log
output_dir=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-b2000-m311-smoke-v1
checkpoint=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-old_init-b2000-clean-ce-v1/bm25sae_stageb_best.pt
```

H160 clean M311 `score_fusion` 对照：

| Dataset | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| fiqa | 0.495275 | 0.409566 | 0.719079 | 0.351203 |
| nfcorpus | 0.536971 | 0.332013 | 0.304780 | 0.155290 |
| scifact | 0.674316 | 0.696506 | 0.954333 | 0.664526 |
| macro | 0.568854 | 0.479362 | 0.659397 | 0.390339 |

WRS - H160 clean delta：

| Dataset | MRR@20 Δ | NDCG@10 Δ | R@100 Δ | MAP@100 Δ |
|---|---:|---:|---:|---:|
| fiqa | -0.001758 | -0.001096 | -0.000750 | -0.000690 |
| nfcorpus | +0.003225 | -0.001167 | +0.000129 | +0.001254 |
| scifact | -0.006242 | -0.004340 | +0.000000 | -0.006373 |
| macro | -0.001592 | -0.002201 | -0.000207 | -0.001936 |

固定历史基线后，WRS macro 与 old reference / D1 b9000 对照：

| Baseline | MRR@20 Δ | NDCG@10 Δ | R@100 Δ | MAP@100 Δ |
|---|---:|---:|---:|---:|
| old_m329 | -0.002728 | -0.004941 | +0.001102 | -0.003792 |
| D1 b9000 | +0.000959 | -0.000284 | +0.001548 | -0.000170 |

判定：

```text
H4 candidate-surface: WRS best step 500 略过线。
H4 full-corpus smoke vs H160 clean: 未通过。
old reference 对照: 未通过。
D1 b9000 对照: macro MRR@20 / R@100 小幅优于 D1，但 NDCG@10 / MAP@100 仍略低。
```

因此，WRS 证明了“采样权重”方向值得继续拆解，但当前 `Q1-DATA-MINED-HARD-v1` mined-hard 配方本身不能证明优于 clean/H160 或 old reference，不应进入 H5 或更长训练。

## 最终建议

不继续当前配方的 5k/9k 长训。下一轮应改成小规模、可解释的采样消融，而不是继续放大同一 overlay：

1. 降低或禁用 `already_good_retention` 权重，先验证是否是它在 scifact/fiqa 上造成保守退化。
2. 将 `high_score_false_positive` 和 `missed_positive` 分开训练，避免 hard-negative 与补正例信号互相抵消。
3. 做 per-domain overlay 消融：先保留 nfcorpus hard rows，单独观察收益是否可迁移；fiqa/scifact 分别单独打开。
4. 测 WRS 强度：用 capped row_weight 或 temperature sampling，避免 step 500 之后快速回落。
5. candidate-surface selection 应继续要求过 H160 clean，同时 full-corpus smoke 必须至少不低于 H160 clean macro MRR/NDCG/MAP 后才允许长训。

GPU 使用记录：本轮所有远端 GPU 任务均通过 GPU guard，容器内只暴露 GPU0；GPU1 未用于本轮训练、embedding 或 M311 smoke。

## H160 Category Ablation

在 WRS 通过 candidate-surface 但 full-corpus 失败后，追加三组 500-step category ablation，用同一个 H160 clean gate 评估，目标是定位 hard-row 信号来源。

新增 builder 能力：

```text
scripts/build_q1_mined_hard_v1.py
--include-categories already_good_retention|high_score_false_positive|missed_positive
--exclude-categories already_good_retention|high_score_false_positive|missed_positive
--row-weight-scale
--max-row-weight
--category-row-weight CATEGORY=WEIGHT
```

执行脚本：

```text
local=scripts/run_q1_mined_hard_v1_h160_category_ablation_gpu0_remote.sh
remote=/home/huoju/leask/q1_train_scripts/run_q1_mined_hard_v1_h160_category_ablation_gpu0.sh
tmux_session=q1_mined_hard_v1_h160_category_ablation_gpu0
log=/home/huoju/leask/logs/q1_mined_hard_v1_h160_category_ablation_gpu0.log
TRAIN_STEPS=500
TRAIN_EVAL_EVERY=250
WEIGHTED_ROW_SAMPLING=1
```

三组 root 审计均通过：candidate length 160、no-positive rows 0、missing doc rows 0、heldout overlap 0。root 规模：

| Variant | Filter | Train overlay | Gate overlay | Train categories |
|---|---|---:|---:|---|
| no_retention | exclude `already_good_retention` | 3128 | 294 | FP 1080 + missed 2048 |
| fp_only | include `high_score_false_positive` | 1080 | 99 | FP 1080 |
| missed_only | include `missed_positive` | 2048 | 195 | missed 2048 |

Candidate-surface 500-step 结果：

| Variant | Best step | Selection | BM25+SAE MRR@20 | BM25+SAE Hit@20 | Loss | Decision |
|---|---:|---:|---:|---:|---:|---|
| H160 clean baseline | 2000 | 1.773577 | 0.820363 | 0.953215 | 1.923408 | baseline |
| full WRS | 500 | 1.773740 | 0.820984 | 0.952756 | 1.704177 | candidate-surface pass |
| no_retention | 500 | 1.772956 | 0.820124 | 0.952832 | 2.210922 | fail |
| fp_only | 500 | 1.773886 | 0.821283 | 0.952603 | 1.735577 | candidate-surface pass |
| missed_only | 500 | 1.770653 | 0.818433 | 0.952221 | 1.691842 | fail |
| fp_no_scifact | 250 | 1.772713 | 0.820033 | 0.952679 | 1.797527 | fail |

归因：

```text
high_score_false_positive 单类是当前最有效的 candidate-surface 信号。
missed_positive 单类明显拖低 selection。
去掉 already_good_retention 后没有恢复收益，说明问题不只是 retention rows。
```

因此只对 `fp_only` best checkpoint 跑 M311 full-corpus smoke：

```text
tmux_session=q1_mined_hard_v1_fp_only_m311_smoke_gpu0
log=/home/huoju/leask/logs/q1_mined_hard_v1_fp_only_m311_smoke_gpu0.log
checkpoint=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-mined-ablate-fp_only-old_init-b500-wrs-500step-v1/bm25sae_stageb_best.pt
run_name=ii42-rlt-sae-q1data-h160-mined-fp-only-b500-m311-smoke-v1
datasets=scifact nfcorpus fiqa
top_k=100
doc_active_k=64
query_active_k=32
max_df_ratio=0.12
```

fp_only M311 `score_fusion` 结果：

| Dataset | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| fiqa | 0.495978 | 0.409846 | 0.714809 | 0.350456 |
| nfcorpus | 0.539379 | 0.330354 | 0.303375 | 0.156427 |
| scifact | 0.665463 | 0.691517 | 0.954333 | 0.657866 |
| macro | 0.566940 | 0.477239 | 0.657506 | 0.388250 |

fp_only - H160 clean delta：

| Dataset | MRR@20 Δ | NDCG@10 Δ | R@100 Δ | MAP@100 Δ |
|---|---:|---:|---:|---:|
| fiqa | +0.000703 | +0.000281 | -0.004270 | -0.000747 |
| nfcorpus | +0.002407 | -0.001659 | -0.001405 | +0.001138 |
| scifact | -0.008853 | -0.004989 | +0.000000 | -0.006660 |
| macro | -0.001914 | -0.002123 | -0.001892 | -0.002090 |

fp_only - full WRS delta：

| Dataset | MRR@20 Δ | NDCG@10 Δ | R@100 Δ | MAP@100 Δ |
|---|---:|---:|---:|---:|
| fiqa | +0.002461 | +0.001376 | -0.003519 | -0.000057 |
| nfcorpus | -0.000818 | -0.000493 | -0.001534 | -0.000117 |
| scifact | -0.002612 | -0.000649 | +0.000000 | -0.000287 |
| macro | -0.000323 | +0.000078 | -0.001685 | -0.000153 |

fp_only macro 与历史基线：

| Baseline | MRR@20 Δ | NDCG@10 Δ | R@100 Δ | MAP@100 Δ |
|---|---:|---:|---:|---:|
| old_m329 | -0.003051 | -0.004863 | -0.000582 | -0.003945 |
| D1 b9000 | +0.000636 | -0.000206 | -0.000136 | -0.000323 |

判定：

```text
fp_only 通过 candidate-surface，但未通过 full-corpus smoke vs H160 clean。
主要失败仍来自 scifact；fiqa/nfcorpus 的 MRR 小幅收益不足以抵消 scifact 损失。
相对 full WRS，fp_only 改善 fiqa 和 macro NDCG，但牺牲 nfcorpus/scifact 与 recall。
```

### fp_no_scifact Follow-up

为验证 scifact full-corpus 退化是否来自 scifact FP overlay，又追加 `fp_no_scifact`：base 保持全域 H160 clean，只在 fiqa/nfcorpus 上追加 `high_score_false_positive` overlay。

```text
tmux_session=q1_mined_hard_v1_h160_fp_no_scifact_gpu0
script=/home/huoju/leask/q1_train_scripts/run_q1_mined_hard_v1_h160_fp_no_scifact_gpu0.sh
log=/home/huoju/leask/logs/q1_mined_hard_v1_h160_fp_no_scifact_gpu0.log
train_root=/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_category_ablation/q1_train_pplx_candidate_root_h160_fp_no_scifact
output_dir=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-mined-ablate-fp_no_scifact-old_init-b500-wrs-500step-v1
```

root 审计：

| Split | Overlay rows | Categories | Datasets | Heldout overlap |
|---|---:|---|---|---:|
| train | 1034 | high_score_false_positive | fiqa 769, nfcorpus 265 | 0 |
| gate_dev | 99 | high_score_false_positive | fiqa 59, nfcorpus 40 | 0 |

训练结果：

```text
best_step=250
selection=1.772713
BM25+SAE_MRR@20=0.820033
BM25+SAE_Hit@20=0.952679
SAE_MRR@20=0.816437
SAE_Hit@20=0.958566
elapsed_seconds=918.97
```

判定：`fp_no_scifact` 没有通过 H160 clean candidate-surface gate，因此不跑 M311。禁用 scifact FP overlay 并不能解释 full-corpus scifact 退化；更可能是训练采样强度、FP row 质量或跨域共享参数造成了全局几何变化。

因此，`high_score_false_positive` 是唯一值得保留的 mined-hard 方向，但当前 fp-only/全强度 WRS 配方不应直接 5k/9k 长训。下一步若继续，应只做强度消融：

1. `fp_only` + `--max-row-weight 1.0` 或更低 cap。
2. `fp_only` + `--row-weight-scale 0.5`。
3. 不再做 missed_positive / already_good_retention 长训，除非有新的 mining 质量证据。

## H160 FP Strength Ablation

按下一步计划文件执行：

```text
plan=docs/research-reports/q1-data-mined-hard-v1-next-experiment-plan.zh.md
tmux_session=q1_mined_hard_v1_h160_fp_strength_gpu0
script=/home/huoju/leask/q1_train_scripts/run_q1_mined_hard_v1_h160_fp_strength_gpu0.sh
log=/home/huoju/leask/logs/q1_mined_hard_v1_h160_fp_strength_gpu0.log
```

实验矩阵：

| Variant | Builder args |
|---|---|
| fp_scale_0p5 | `--include-categories high_score_false_positive --row-weight-scale 0.5` |
| fp_cap_1p0 | `--include-categories high_score_false_positive --max-row-weight 1.0` |
| fp_cap_0p8 | `--include-categories high_score_false_positive --max-row-weight 0.8` |

三组 root audit 均通过：candidate length 160、no-positive rows 0、missing doc rows 0、heldout overlap 0。所有训练均通过 GPU guard，容器内只暴露 GPU0。

Candidate-surface 结果：

| Variant | Best step | Selection | BM25+SAE MRR@20 | BM25+SAE Hit@20 | SAE MRR@20 | SAE Hit@20 | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| H160 clean baseline | 2000 | 1.773577 | 0.820363 | 0.953215 | 0.816038 | 0.959330 | baseline |
| fp_only previous | 500 | 1.773886 | 0.821283 | 0.952603 | n/a | n/a | previous pass |
| fp_scale_0p5 | 500 | 1.773278 | 0.820751 | 0.952527 | 0.816243 | 0.958642 | fail selection |
| fp_cap_1p0 | 500 | 1.773141 | 0.820232 | 0.952909 | 0.816458 | 0.959407 | fail |
| fp_cap_0p8 | 500 | 1.774348 | 0.821515 | 0.952832 | 0.816100 | 0.958413 | pass |

只有 `fp_cap_0p8` 过 H160 clean gate，因此对它跑 M311 smoke：

```text
tmux_session=q1_mined_hard_v1_fp_cap_0p8_m311_smoke_gpu0
log=/home/huoju/leask/logs/q1_mined_hard_v1_fp_cap_0p8_m311_smoke_gpu0.log
checkpoint=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-mined-fp-strength-fp_cap_0p8-old_init-b500-wrs-500step-v1/bm25sae_stageb_best.pt
run_name=ii42-rlt-sae-q1data-h160-mined-fp-cap-0p8-b500-m311-smoke-v1
```

`fp_cap_0p8` M311 `score_fusion`：

| Dataset | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| fiqa | 0.492687 | 0.409037 | 0.718448 | 0.350577 |
| nfcorpus | 0.540182 | 0.331485 | 0.302772 | 0.156720 |
| scifact | 0.666266 | 0.690927 | 0.954333 | 0.656552 |
| macro | 0.566378 | 0.477150 | 0.658518 | 0.387950 |

`fp_cap_0p8` - H160 clean delta：

| Dataset | MRR@20 Δ | NDCG@10 Δ | R@100 Δ | MAP@100 Δ |
|---|---:|---:|---:|---:|
| fiqa | -0.002588 | -0.000529 | -0.000630 | -0.000626 |
| nfcorpus | +0.003211 | -0.000529 | -0.002008 | +0.001431 |
| scifact | -0.008051 | -0.005579 | +0.000000 | -0.007974 |
| macro | -0.002476 | -0.002212 | -0.000879 | -0.002390 |

判定：`fp_cap_0p8` 在 candidate-surface 上强于 previous fp_only，但 M311 macro 仍低于 H160 clean，并且 scifact MRR@20 仍退化约 0.008。因此本轮强度消融不进入 2k/5k/9k。当前瓶颈更可能是 FP row 质量、scifact gate 缺失和 full-corpus 几何副作用，而不是单纯 row_weight 强度。
