# Q1-DATA H160 Clean 9k 主实验记录

更新时间：2026-06-21T06:37:48Z

## 目标

验证 `H160 clean old_init` 在更充分 Stage-B 训练后，是否能把 candidate-surface 收益转化为 M311 full-corpus 收益。

核心判断不再只看 H160 gate，而看 fiqa / nfcorpus / scifact 的 M311 full-corpus checkpoint sweep。

## 输入

训练 root：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean/q1_train_pplx_candidate_root_h160_clean
```

gate root：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean/q1_gate_dev_pplx_candidate_root_h160_clean
```

old init checkpoint：

```text
/home/huoju/leask/runs/bm25sae-m160a-pplx16384k96-stagea-cont-e3-v1/bm25sae_stagea_best.pt
```

训练池审计：

| split | candidate rows | candidate_k | bad rows | no-positive rows |
|---|---:|---:|---:|---:|
| train | 87,219 | 160 | 0 | 0 |
| gate | 13,081 | 160 | 0 | 0 |

## Speedcheck

远端：`100.86.174.112` / `homeai`

GPU 约束：只允许 host GPU0。speedcheck 的 docker guard 已确认容器内只看到 1 张 GPU：`NVIDIA GeForce RTX 3090`。

命令摘要：

```text
RUN_BENCH=1 RUN_TRAIN=0 BENCH_BATCHES="16 24" BENCH_STEPS=20
```

结果：

| batch | elapsed seconds | seconds/step | selection |
|---:|---:|---:|---:|
| 16 | 118.156 | 5.888 | 1.746242 |
| 24 | 119.932 | 5.977 | 1.746309 |

结论：batch24 与 batch16 速度基本相同，且每 step 覆盖更多训练 row，因此正式 9k 使用 `TRAIN_BATCH_SIZE=24`。

## 正式训练配置

计划 run：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-old_init-b9000-clean-ce-b24-v1
```

日志：

```text
/home/huoju/leask/logs/q1_h160_clean_old_init_b9000_b24_gpu0.log
```

配置：

| item | value |
|---|---|
| train steps | 9000 |
| batch size | 24 |
| candidate_k | 160 |
| eval every | 500 |
| save steps | 500,1000,1500,2000,3000,4000,5000,6000,7000,8000,9000 |
| indexed doc bank | 1 |
| weighted row sampling | 0 |
| loss | clean CE / multi CE only |
| scorer | latent_bm25 + normalized SAE + frozen fusion scales |

预计 row samples：216,000；预计 unique row coverage 约 91.6%；query-doc candidate exposures：34.56M。

## M311 Sweep

训练完成后，对保存的 step checkpoint 顺序运行 GPU0-only M311 smoke：

```text
datasets=scifact nfcorpus fiqa
profile=q32/d64, top_k=100, max_df_ratio=0.12
```

每个 step 输出到：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-b24-step<STEP>-m311-v1
```

验收基线：

| baseline | macro MRR@20 | macro NDCG@10 | macro R@100 | macro MAP@100 |
|---|---:|---:|---:|---:|
| H160 clean b2000 | 0.566940 | 0.477239 | 0.657506 | 0.388250 |
| old_data old_init ref | 0.569991 | 0.482102 | 0.658088 | 0.392195 |

通过标准：

1. 至少一个 checkpoint 的 M311 macro MRR/NDCG/MAP 不低于 H160 clean b2000。
2. 更强标准：同时达到或超过 old_data old_init ref。
3. 若 candidate gate 上升但 M311 不升，判定为训练更充分仍不能解决 full-corpus transfer。

## Launch 状态

正式训练已启动：

```text
started_at=2026-06-20T12:32:13Z
host=100.86.174.112/homeai
tmux_session=q1_h160_clean_old_init_b9000_b24_gpu0
pid=197649
```

启动后检查：

```text
GPU0 memory ~= 5.4GB, utilization ~= 97%
GPU1 memory = 1MB, utilization = 0%
```

post-train M311 controller 已启动，当前等待训练 session 结束：

```text
tmux_session=q1_h160_clean_b9000_b24_m311_after_train_gpu0
log=/home/huoju/leask/logs/q1_h160_clean_b9000_b24_m311_after_train_gpu0.log
```

b2000 参考训练耗时为 1814.9 秒 / 2000 step，约 0.91 秒/step。9k 训练本体粗估约 2.3 小时；考虑 batch24、周期 eval 和 checkpoint 写入，实际预计约 2.5-3.5 小时。M311 sweep 会在训练完成后顺序运行。

## 结果

训练已完成：

```text
train_done_at=2026-06-20T14:49:03Z
train_elapsed_seconds=8196.384
```

M311 sweep 已完成：

```text
m311_done_at=2026-06-20T15:18:35Z
```

candidate-surface best：

| item | value |
|---|---:|
| best step | 4500 |
| selection | 1.774375 |
| BM25+SAE hit@20 | 0.952985 |
| BM25+SAE MRR@20 | 0.821390 |
| SAE hit@20 | 0.960248 |
| SAE MRR@20 | 0.819325 |

M311 macro `score_fusion` checkpoint sweep：

| checkpoint | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| H160 clean b2000 baseline | 0.566940 | 0.477239 | 0.657506 | 0.388250 |
| old_data old_init ref | 0.569991 | 0.482102 | 0.658088 | 0.392195 |
| step500 | 0.566020 | 0.476782 | 0.658630 | 0.387098 |
| step1000 | 0.570772 | 0.479778 | 0.659270 | 0.391272 |
| step1500 | 0.569167 | 0.479683 | 0.659178 | 0.390802 |
| step2000 | 0.572235 | 0.481825 | 0.658927 | 0.392301 |
| step3000 | 0.567710 | 0.480988 | 0.659059 | 0.391521 |
| step4000 | 0.570729 | 0.482886 | 0.659365 | 0.393206 |
| step5000 | 0.570405 | 0.482601 | 0.658864 | 0.392972 |
| step6000 | 0.571047 | 0.483451 | 0.660704 | 0.394986 |
| step7000 | 0.571730 | 0.484561 | 0.661440 | 0.395522 |
| step8000 | 0.570276 | 0.483786 | 0.661812 | 0.394008 |
| step9000 | 0.570466 | 0.483558 | 0.661769 | 0.393179 |
| candidate best step4500 | 0.570282 | 0.482347 | 0.659962 | 0.392417 |

## 结论

主实验通过。

`H160 clean old_init b9000/b24` 证明了“训练不足”确实是前一轮 H160 clean b2000 的主要限制之一。与 H160 clean b2000 baseline 相比，多个 checkpoint 在 M311 macro 上整体提升；与 `old_data old_init ref` 相比，`step7000` 同时超过 MRR/NDCG/R@100/MAP：

| delta vs old_data old_init ref | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| step7000 | +0.001739 | +0.002459 | +0.003352 | +0.003327 |

推荐把 `step7000` 作为当前 full-corpus 优先 checkpoint：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-old_init-b9000-clean-ce-b24-v1/bm25sae_stageb_step7000.pt
```

candidate-surface best checkpoint 也超过 old reference 的 M311 macro，但 full-corpus 最优不完全等于 candidate gate 最优，后续仍应以 M311/full-corpus sweep 选 checkpoint。

## Continuation 计划

用户同意继续增加训练步数，但不从 `step9000` 继续，而从 M311 full-corpus 当前最优 `step7000` 做低学习率 continuation。

配置：

| item | value |
|---|---|
| init checkpoint | `bm25sae_stageb_step7000.pt` |
| LR | `2.0e-6` |
| continuation steps | 3000 |
| batch size | 24 |
| eval every | 500 |
| save steps | 500,1000,1500,2000,2500,3000 |
| M311 selection baseline | 9k run `step7000` |

计划 run：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-step7000-cont-lr2e6-b3000-clean-ce-b24-v1
```

训练日志：

```text
/home/huoju/leask/logs/q1_h160_clean_step7000_cont_lr2e6_b3000_gpu0.log
```

post-train M311 controller：

```text
tmux_session=q1_h160_clean_step7000_cont_lr2e6_m311_after_train_gpu0
log=/home/huoju/leask/logs/q1_h160_clean_step7000_cont_lr2e6_m311_after_train_gpu0.log
```

验收标准：任一 continuation checkpoint 的 M311 macro `score_fusion` 超过当前 `step7000`：

| baseline | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| 9k step7000 | 0.571730 | 0.484561 | 0.661440 | 0.395522 |

### Checkpoint Interpolation Launch

实验已启动：

```text
started_at=2026-06-20T22:26:13Z
tmux_session=q1_h160_interp_m311_gpu0
log=/home/huoju/leask/logs/q1_h160_clean_interp_m311_gpu0.log
run_root=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-interp-step7000-cont-lr2e6-v1
```

启动检查：

```text
GPU0 memory = 1MB before M311 eval
GPU1 memory = 1MB
container CUDA guard = one NVIDIA GeForce RTX 3090 visible
```

## Continuation Launch 状态

`step7000` low-LR continuation 已启动：

```text
started_at=2026-06-20T18:23:50Z
host=100.86.174.112/homeai
tmux_session=q1_h160_clean_step7000_cont_lr2e6_b3000_gpu0
pid=217625
```

实际运行参数已从进程命令行确认：

```text
init_checkpoint=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-old_init-b9000-clean-ce-b24-v1/bm25sae_stageb_step7000.pt
lr=2.0e-6
steps=3000
batch_size=24
save_steps=500,1000,1500,2000,2500,3000
```

GPU 检查：

```text
GPU0 memory ~= 5.4GB, utilization ~= 96%
GPU1 memory = 1MB, utilization = 0%
```

post-train M311 controller 已启动并等待训练结束：

```text
tmux_session=q1_h160_clean_step7000_cont_lr2e6_m311_after_train_gpu0
log=/home/huoju/leask/logs/q1_h160_clean_step7000_cont_lr2e6_m311_after_train_gpu0.log
```

## Continuation 结果

训练已完成：

```text
train_done_at=2026-06-20T19:11:28Z
train_elapsed_seconds=2852.141
```

M311 sweep 已完成：

```text
m311_done_at=2026-06-20T19:30:56Z
```

candidate-surface best：

| item | value |
|---|---:|
| best step | 3000 |
| selection | 1.773350 |
| BM25+SAE hit@20 | 0.952527 |
| BM25+SAE MRR@20 | 0.820824 |
| SAE hit@20 | 0.962312 |
| SAE MRR@20 | 0.822421 |

M311 macro `score_fusion` continuation sweep：

| checkpoint | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| 9k step7000 baseline | 0.571730 | 0.484561 | 0.661440 | 0.395522 |
| cont step500 | 0.571740 | 0.484575 | 0.662141 | 0.395400 |
| cont step1000 | 0.572155 | 0.483808 | 0.661583 | 0.394644 |
| cont step1500 | 0.572393 | 0.484485 | 0.661504 | 0.395176 |
| cont step2000 | 0.572670 | 0.484156 | 0.661395 | 0.395108 |
| cont step2500 | 0.572008 | 0.483660 | 0.662340 | 0.394707 |
| cont step3000 | 0.571508 | 0.483822 | 0.661746 | 0.394560 |
| cont candidate best step3000 | 0.571508 | 0.483822 | 0.661746 | 0.394560 |

分域检查显示 continuation 的 macro MRR 改善主要来自 `nfcorpus` 和 `scifact`，但 `fiqa` 退化抵消了 NDCG/MAP：

| checkpoint | domain | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---|---:|---:|---:|---:|
| 9k step7000 | scifact | 0.679216 | 0.701254 | 0.955000 | 0.670942 |
| 9k step7000 | nfcorpus | 0.532173 | 0.333420 | 0.308477 | 0.156257 |
| 9k step7000 | fiqa | 0.503800 | 0.419009 | 0.720843 | 0.359368 |
| cont step2000 | scifact | 0.679718 | 0.701532 | 0.955000 | 0.671379 |
| cont step2000 | nfcorpus | 0.537372 | 0.334509 | 0.305981 | 0.156128 |
| cont step2000 | fiqa | 0.500921 | 0.416427 | 0.723205 | 0.357817 |

结论：low-LR continuation 没有通过主线 promotion gate。`cont step2000` 是 MRR-only 最强点，但 NDCG/R@100/MAP 没有同时超过 `9k step7000`。当前主线 checkpoint 仍保持：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-old_init-b9000-clean-ce-b24-v1/bm25sae_stageb_step7000.pt
```

若后续继续做训练步数实验，应避免全域继续 CE 训练，优先考虑 fiqa-noharm、显式 qrels 校准，或继续采用单 checkpoint interpolation/soup。

## Checkpoint Interpolation 计划

由于 domain-aware router 不适合真实应用，下一步采用单 checkpoint 的 model soup / interpolation。

目标：从 `9k step7000` 保留 fiqa 稳定性，同时吸收 continuation 对 scifact/nfcorpus 的小幅收益。

base checkpoint：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-old_init-b9000-clean-ce-b24-v1/bm25sae_stageb_step7000.pt
```

target checkpoints：

```text
cont_step500
cont_step1500
cont_step2000
cont_step2500
```

alpha：

```text
0.25, 0.50, 0.75
```

共 12 个插值 checkpoint，全部用同一套 M311 profile 验收：

```text
datasets=scifact nfcorpus fiqa
profile=q32/d64, top_k=100, max_df_ratio=0.12
```

实验输出：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-interp-step7000-cont-lr2e6-v1
```

脚本：

```text
scripts/research_sae_q1_checkpoint_interpolate.py
scripts/run_q1_h160_interp_m311_gpu0.sh
```

验收标准仍是超过 `9k step7000` baseline：

| baseline | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| 9k step7000 | 0.571730 | 0.484561 | 0.661440 | 0.395522 |

## Checkpoint Interpolation 结果

12 个插值 checkpoint 已完成 M311 full-corpus 评估：

```text
done_at=2026-06-20T22:55:38Z
log=/home/huoju/leask/logs/q1_h160_clean_interp_m311_gpu0.log
run_root=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-interp-step7000-cont-lr2e6-v1
```

启动和运行中均确认只使用 GPU0；结束后 GPU0/GPU1 均为空闲。

M311 macro `score_fusion`：

| checkpoint | MRR@20 | NDCG@10 | R@100 | MAP@100 | vs step7000 |
|---|---:|---:|---:|---:|---|
| 9k step7000 baseline | 0.571730 | 0.484561 | 0.661440 | 0.395522 | base |
| interp cont_step500 alpha0.25 | 0.571870 | 0.484601 | 0.660674 | 0.395388 | MRR/NDCG up, R/MAP down |
| interp cont_step500 alpha0.50 | 0.571981 | 0.484655 | 0.661422 | 0.395509 | MRR/NDCG up, R/MAP tiny down |
| interp cont_step500 alpha0.75 | 0.572133 | 0.484561 | 0.661558 | 0.395451 | MAP down |
| interp cont_step1500 alpha0.25 | 0.572400 | 0.485182 | 0.661329 | 0.395775 | R down |
| interp cont_step1500 alpha0.50 | 0.572152 | 0.484627 | 0.662125 | 0.395490 | MAP down |
| interp cont_step1500 alpha0.75 | 0.572153 | 0.484397 | 0.662224 | 0.395340 | NDCG/MAP down |
| interp cont_step2000 alpha0.25 | 0.572415 | 0.485085 | 0.661380 | 0.395799 | R down |
| interp cont_step2000 alpha0.50 | 0.572251 | 0.484640 | 0.661875 | 0.395503 | MAP tiny down |
| interp cont_step2000 alpha0.75 | 0.571782 | 0.484125 | 0.661422 | 0.395087 | NDCG/R/MAP down |
| interp cont_step2500 alpha0.25 | 0.572057 | 0.484880 | 0.661576 | 0.395619 | all up |
| interp cont_step2500 alpha0.50 | 0.571916 | 0.484596 | 0.662261 | 0.395498 | MAP down |
| interp cont_step2500 alpha0.75 | 0.571298 | 0.483899 | 0.662198 | 0.395145 | MRR/NDCG/MAP down |

插值结论：

`interp cont_step2500 alpha0.25` 是第一组严格四指标都超过 `9k step7000` 的单 checkpoint：

| delta vs step7000 | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| interp cont_step2500 alpha0.25 | +0.000327 | +0.000319 | +0.000136 | +0.000097 |

checkpoint：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-interp-step7000-cont-lr2e6-v1/checkpoints/interp-cont_step2500-alpha0.25.pt
```

## Checkpoint Soup 结果

为了确认 interpolation 之外是否有更稳的单 checkpoint，补跑 3 个 base-heavy soup：

```text
done_at=2026-06-20T23:05:41Z
log=/home/huoju/leask/logs/q1_h160_clean_soup_m311_gpu0.log
run_root=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-soup-step7000-cont-lr2e6-v1
```

候选：

| soup | base step7000 | cont step1500 | cont step2000 |
|---|---:|---:|---:|
| b50-s1500w25-s2000w25 | 0.500 | 0.250 | 0.250 |
| b625-s1500w1875-s2000w1875 | 0.625 | 0.1875 | 0.1875 |
| b75-s1500w125-s2000w125 | 0.750 | 0.125 | 0.125 |

M311 macro `score_fusion`：

| checkpoint | MRR@20 | NDCG@10 | R@100 | MAP@100 | vs step7000 |
|---|---:|---:|---:|---:|---|
| 9k step7000 baseline | 0.571730 | 0.484561 | 0.661440 | 0.395522 | base |
| soup b50-s1500w25-s2000w25 | 0.572200 | 0.484610 | 0.662191 | 0.395525 | all up |
| soup b625-s1500w1875-s2000w1875 | 0.572236 | 0.484793 | 0.661673 | 0.395545 | all up |
| soup b75-s1500w125-s2000w125 | 0.572143 | 0.485041 | 0.661380 | 0.395761 | R down |

主 promotion candidate：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-soup-step7000-cont-lr2e6-v1/checkpoints/soup-b625-s1500w1875-s2000w1875.pt
```

选择理由：它是单 checkpoint、无 domain router，四个 M311 macro 指标均超过 `9k step7000`，且相对插值候选 `interp cont_step2500 alpha0.25` 有更高 MRR@20 和 R@100；代价是 NDCG@10/MAP@100 比插值候选略低，但仍高于原始 baseline。

| delta vs step7000 | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| soup b625-s1500w1875-s2000w1875 | +0.000506 | +0.000232 | +0.000233 | +0.000023 |

保守备选：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-interp-step7000-cont-lr2e6-v1/checkpoints/interp-cont_step2500-alpha0.25.pt
```

如果后续更重视 NDCG@10 / MAP@100，而不是 MRR@20 / R@100，可优先采用该插值 checkpoint。

最终判断：

1. Low-LR continuation 本身不应直接 promote；它存在明显的 MRR 与 MAP/NDCG/R@100 tradeoff。
2. Checkpoint interpolation / soup 能把 continuation 的部分收益折回成单 checkpoint，并避免 domain-aware router 的真实部署问题。
3. 当前可以把 `soup-b625-s1500w1875-s2000w1875.pt` 作为下一步主候选，但提升幅度很小，应表述为小幅稳定改进，而不是新的大幅突破。

## Global Fusion Calibration 计划

目标：在不使用 domain router、不继续训练 SAE 的前提下，确认是否存在一个全局 score-fusion calibration，使 `soup-b625` 进一步超过 `9k step7000` 和上一轮 soup/interp 候选。

第一步先做 CPU-only ranking policy sweep，基于已有 `m311_full_corpus_latent_bm25_rankings.jsonl` 复算，不重新编码模型。

诊断对象：

| label | source |
|---|---|
| step7000 | `/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-b24-step7000-m311-v1` |
| soup_b625 | `/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-soup-b625-s1500w1875-s2000w1875-m311-v1` |
| interp2500a025 | `/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-interp-cont_step2500-alpha0p25-m311-v1` |

CPU-only sweep 输出：

```text
/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-calibration-v1/step7000_policy_sweep.json
/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-calibration-v1/soup_b625_policy_sweep.json
/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-calibration-v1/interp2500a025_policy_sweep.json
```

三域等权 macro 诊断结论：

1. 简单 additive policy 的 `bm25_plus_latent_add_w1.25` 在 MRR/NDCG/MAP 上很强，但稳定损失 R@100。
2. 对 `soup_b625`，唯一四指标都不低于 `9k step7000` 的固定 policy 仍是已有 `bm25_latent_bm25_score_fusion`。
3. 因此不直接采用 additive policy；需要用真实 M311 eval 扫 `score_fusion_bm25_weight`。

真实 M311 weight sweep：

| item | value |
|---|---|
| checkpoint | `soup-b625-s1500w1875-s2000w1875.pt` |
| SAE weight | 1.0 |
| BM25 weights | 0.35, 0.40, 0.45, 0.50, 0.55, 0.60 |
| datasets | scifact, nfcorpus, fiqa |
| profile | q32/d64, top_k=100, max_df_ratio=0.12 |
| GPU constraint | remote GPU0 only |

脚本：

```text
scripts/run_q1_h160_fusion_weight_m311_gpu0.sh
```

## Global Fusion Calibration 结果

真实 M311 weight sweep 已完成：

```text
coarse_done_at=2026-06-21T00:27:xxZ
fine_done_at=2026-06-21T00:37:xxZ
log_coarse=/home/huoju/leask/logs/q1_h160_soup_b625_fusion_weight_m311_gpu0.log
log_fine=/home/huoju/leask/logs/q1_h160_soup_b625_fusion_weight_fine_m311_gpu0.log
run_prefix=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-soup-b625-fusion-weight-bm25w*
```

运行期间只使用 GPU0；结束后 GPU0/GPU1 均为空闲。

M311 macro `score_fusion`：

| BM25 weight | MRR@20 | NDCG@10 | R@100 | MAP@100 | vs step7000 |
|---:|---:|---:|---:|---:|---|
| 0.35 | 0.560117 | 0.476962 | 0.660876 | 0.388204 | all down |
| 0.40 | 0.565348 | 0.480250 | 0.662311 | 0.390868 | R up, others down |
| 0.45 | 0.572236 | 0.484793 | 0.661673 | 0.395545 | all up |
| 0.46 | 0.572472 | 0.484957 | 0.661572 | 0.395548 | all up |
| 0.47 | 0.573429 | 0.485632 | 0.661291 | 0.396388 | R down |
| 0.48 | 0.573147 | 0.485627 | 0.661216 | 0.396293 | R down |
| 0.49 | 0.573425 | 0.486329 | 0.660699 | 0.396496 | R down |
| 0.50 | 0.573540 | 0.486458 | 0.660536 | 0.396495 | R down |
| 0.55 | 0.577795 | 0.487342 | 0.660120 | 0.397209 | R down |
| 0.60 | 0.579874 | 0.487819 | 0.659940 | 0.397673 | R down |

结论：

`BM25_WEIGHT=0.46` 是当前可接受的全局 calibration 边界点。它相对 `soup-b625` 进一步提高 MRR/NDCG/MAP，同时 R@100 仍高于 `9k step7000`，但低于 `soup-b625`：

| delta vs soup-b625 @0.45 | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| BM25 weight 0.46 | +0.000236 | +0.000164 | -0.000101 | +0.000003 |

推荐更新为：

```text
checkpoint=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-soup-step7000-cont-lr2e6-v1/checkpoints/soup-b625-s1500w1875-s2000w1875.pt
score_fusion_latent_weight=1.0
score_fusion_bm25_weight=0.46
```

注意：0.47 以上虽然显著提高 MRR/NDCG/MAP，但 R@100 已低于 `9k step7000`，不满足 no-harm gate。

## Soup Grid + Fusion 0.46 计划

目标：固定运行时 `score_fusion_bm25_weight=0.46`，在 `base step7000`、`cont step1500/2000/2500` 周围做小范围 checkpoint soup grid。这样可以检验上一轮 `soup-b625` 是否只是局部可行点，或附近还有更稳的单 checkpoint。

候选：

| candidate | base | cont1500 | cont2000 | cont2500 |
|---|---:|---:|---:|---:|
| b60-s1500w20-s2000w20 | 0.60 | 0.20 | 0.20 | 0.00 |
| b65-s1500w175-s2000w175 | 0.65 | 0.175 | 0.175 | 0.00 |
| b70-s1500w15-s2000w15 | 0.70 | 0.15 | 0.15 | 0.00 |
| b60-s1500w15-s2000w15-s2500w10 | 0.60 | 0.15 | 0.15 | 0.10 |
| b625-s1500w15-s2000w15-s2500w075 | 0.625 | 0.15 | 0.15 | 0.075 |
| b65-s1500w15-s2000w15-s2500w05 | 0.65 | 0.15 | 0.15 | 0.05 |
| b70-s1500w10-s2000w10-s2500w10 | 0.70 | 0.10 | 0.10 | 0.10 |
| b75-s2500w25 | 0.75 | 0.00 | 0.00 | 0.25 |

验收基线：

| baseline | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| step7000 | 0.571730 | 0.484561 | 0.661440 | 0.395522 |
| soup-b625 @ bm25w0.46 | 0.572472 | 0.484957 | 0.661572 | 0.395548 |

脚本：

```text
scripts/run_q1_h160_soup_grid_fusion46_m311_gpu0.sh
```

## Soup Grid + Fusion 0.46 结果

8 个 soup grid 候选已完成 M311 full-corpus 评估：

```text
done_at=2026-06-21T00:59:xxZ
log=/home/huoju/leask/logs/q1_h160_soup_grid_fusion46_m311_gpu0.log
run_root=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-soup-grid-fusion46-v1
```

运行期间只使用 GPU0；结束后 GPU0/GPU1 均为空闲。

M311 macro `score_fusion`，固定 `score_fusion_bm25_weight=0.46`：

| candidate | MRR@20 | NDCG@10 | R@100 | MAP@100 | vs step7000 |
|---|---:|---:|---:|---:|---|
| soup-b625 @0.46 reference | 0.572472 | 0.484957 | 0.661572 | 0.395548 | all up |
| b60-s1500w20-s2000w20 | 0.572472 | 0.484947 | 0.661200 | 0.395527 | R down |
| b65-s1500w175-s2000w175 | 0.572418 | 0.484949 | 0.661564 | 0.395567 | all up |
| b70-s1500w15-s2000w15 | 0.572334 | 0.484981 | 0.661320 | 0.395502 | R/MAP down |
| b60-s1500w15-s2000w15-s2500w10 | 0.572412 | 0.484912 | 0.661302 | 0.395506 | R/MAP down |
| b625-s1500w15-s2000w15-s2500w075 | 0.572453 | 0.484911 | 0.661307 | 0.395492 | R/MAP down |
| b65-s1500w15-s2000w15-s2500w05 | 0.572486 | 0.484960 | 0.661307 | 0.395561 | R down |
| b70-s1500w10-s2000w10-s2500w10 | 0.572339 | 0.485059 | 0.661306 | 0.395562 | R down |
| b75-s2500w25 | 0.572338 | 0.484987 | 0.661323 | 0.395633 | R down |

结论：

1. 小范围 soup grid 没有找到优于 `soup-b625 @ bm25w0.46` 的 no-harm candidate。
2. `b65-s1500w175-s2000w175` 是唯一四指标仍不低于 `step7000` 的 grid 候选，但相对 `soup-b625 @0.46` 没有优势。
3. 少量混入 `cont2500` 会提高某些排序指标，但几乎都让 R@100 低于 `step7000`，不适合作为主线增强。

当前阶段推荐保持：

```text
checkpoint=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-soup-step7000-cont-lr2e6-v1/checkpoints/soup-b625-s1500w1875-s2000w1875.pt
score_fusion_latent_weight=1.0
score_fusion_bm25_weight=0.46
```

下一步应转向 qrels/noharm calibration，而不是继续扩大 checkpoint soup grid。

## TREC qrels Fusion Gate 计划

背景：TREC 显式负例 overlay、TREC-only sensitivity、TREC graded pairwise 都已经证明“可训练但不泛化”，不适合再作为主训练 recipe。本轮不继续训练 SAE，也不做 embedding 预计算，只把 TREC DL 2019/2020 judged qrels 当作 heldout gate，检查当前推荐 checkpoint 和全局 fusion 权重是否引入额外风险。

目标：

```text
1. 用同一套 M311 full-corpus latent-BM25 评估口径，对 TREC qrels roots 做 score-fusion sweep；
2. 比较 step7000 与 soup-b625 在 TREC 2019 train / TREC 2020 heldout 上的表现；
3. 判断主线推荐的 bm25w=0.46 是否只是在 fiqa/nfcorpus/scifact 上有效，还是对显式 qrels gate 也没有明显伤害。
```

固定条件：

```text
checkpoint_a=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-old_init-b9000-clean-ce-b24-v1/bm25sae_stageb_step7000.pt
checkpoint_b=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-clean-soup-step7000-cont-lr2e6-v1/checkpoints/soup-b625-s1500w1875-s2000w1875.pt
roots=/home/huoju/leask/runs/ii42-rlt-sae-q1-data-trec-sensitivity-v2/roots/trec_g01_ce_w1/{train,eval}
bm25_weights=0.45,0.46,0.47,0.50
score_fusion_latent_weight=1.0
GPU=remote 100.86.174.112 GPU0 only
```

验收口径：

```text
primary gate = TREC 2020 g01 heldout MRR@20 / NDCG@10 / MAP@100 / R@100
secondary = TREC 2019 g01 train movement
noharm reference = step7000 under the same bm25 weight and root
```

如果 `soup-b625 @ bm25w0.46` 在 TREC 2020 heldout 上相对 `step7000 @ bm25w0.46` 没有明显退化，则当前推荐配置保持。如果 M311 主指标提升但 TREC qrels gate 退化，则报告中标为“主线可用但 qrels risk 未消除”，不再扩大 BM25 weight。

脚本：

```text
scripts/run_q1_trec_qrels_fusion_gate_m311_gpu0.sh
remote=/home/huoju/leask/q1_train_scripts/run_q1_trec_qrels_fusion_gate_m311_gpu0.sh
log=/home/huoju/leask/logs/q1_trec_qrels_fusion_gate_m311_gpu0.log
run_root=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-trec-qrels-fusion-gate-v1
```

## TREC qrels Fusion Gate 结果

执行完成：

```text
done_at=2026-06-21T04:13:xxZ
tmux_session=q1_trec_qrels_fusion_gate_m311_gpu0
log=/home/huoju/leask/logs/q1_trec_qrels_fusion_gate_m311_gpu0.log
g0_supplement_log=/home/huoju/leask/logs/q1_trec_qrels_fusion_gate_g0_m311_gpu0.log
run_root=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-trec-qrels-fusion-gate-v1
summary=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-trec-qrels-fusion-gate-v1/trec_qrels_fusion_gate_summary.tsv
```

运行期间 Docker 只暴露 GPU0；结束后 GPU0/GPU1 均为空闲。

TREC 2019 g01 train，M311 `bm25_latent_bm25_score_fusion`：

| checkpoint | BM25 weight | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|---:|
| step7000 | 0.45 | 0.730630 | 0.525803 | 0.931158 | 0.476505 |
| step7000 | 0.46 | 0.719002 | 0.522724 | 0.931158 | 0.475591 |
| step7000 | 0.47 | 0.717064 | 0.522260 | 0.931158 | 0.474881 |
| step7000 | 0.50 | 0.717064 | 0.523377 | 0.931158 | 0.473282 |
| soup-b625 | 0.45 | 0.730630 | 0.525689 | 0.931158 | 0.476216 |
| soup-b625 | 0.46 | 0.719002 | 0.522609 | 0.931158 | 0.475104 |
| soup-b625 | 0.47 | 0.717064 | 0.522146 | 0.931158 | 0.474478 |
| soup-b625 | 0.50 | 0.717064 | 0.523263 | 0.931158 | 0.472869 |

TREC 2020 g01 heldout：

| checkpoint | BM25 weight | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|---:|
| step7000 | 0.45 | 0.783804 | 0.567817 | 0.913733 | 0.483068 |
| step7000 | 0.46 | 0.783804 | 0.567242 | 0.914890 | 0.482005 |
| step7000 | 0.47 | 0.783905 | 0.566137 | 0.914890 | 0.481707 |
| step7000 | 0.50 | 0.783959 | 0.562875 | 0.916047 | 0.479981 |
| soup-b625 | 0.45 | 0.783804 | 0.567464 | 0.907560 | 0.482237 |
| soup-b625 | 0.46 | 0.783804 | 0.567242 | 0.908717 | 0.481567 |
| soup-b625 | 0.47 | 0.783905 | 0.566137 | 0.908717 | 0.481310 |
| soup-b625 | 0.50 | 0.783959 | 0.562823 | 0.909875 | 0.479388 |

TREC 2020 g0 heldout 补充：

| checkpoint | BM25 weight | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|---:|
| step7000 | 0.45 | 0.856658 | 0.670711 | 0.931234 | 0.591722 |
| step7000 | 0.46 | 0.853571 | 0.668571 | 0.931234 | 0.590470 |
| step7000 | 0.47 | 0.853571 | 0.666393 | 0.931234 | 0.590007 |
| step7000 | 0.50 | 0.853880 | 0.664447 | 0.932391 | 0.588401 |
| soup-b625 | 0.45 | 0.856658 | 0.670711 | 0.931234 | 0.591469 |
| soup-b625 | 0.46 | 0.853571 | 0.668571 | 0.931234 | 0.590214 |
| soup-b625 | 0.47 | 0.853571 | 0.666393 | 0.931234 | 0.589616 |
| soup-b625 | 0.50 | 0.853880 | 0.664322 | 0.932391 | 0.588003 |

关键对比：

| Comparison | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| soup-b625@0.46 vs step7000@0.46, TREC 2020 | +0.000000 | +0.000000 | -0.006173 | -0.000438 |
| soup-b625@0.45 vs step7000@0.45, TREC 2020 | +0.000000 | -0.000353 | -0.006173 | -0.000832 |
| soup-b625@0.46 vs soup-b625@0.45, TREC 2020 | +0.000000 | -0.000222 | +0.001157 | -0.000669 |
| soup-b625@0.46 vs step7000@0.46, TREC 2020 g0 | +0.000000 | +0.000000 | +0.000000 | -0.000256 |

结论：

1. TREC qrels gate 不支持 `soup-b625` 相对 `step7000` 有额外收益。TREC 2020 g0/g01 heldout 上，MRR/NDCG 基本持平；g0 只看到 MAP 小幅下降，g01 还看到 R@100 下降。
2. `bm25w=0.46` 在 TREC heldout 上不是明显更优点。g01 下它相对 `0.45` 用少量 MAP/NDCG 换来约 `+0.00116` 的 R@100；g0 下 `0.45` 反而更稳。这和 M311 主集上“0.46 是 noharm 边界”的结论方向不同。
3. 因此当前主线推荐应表述为：`soup-b625 @ bm25w0.46` 在 fiqa/nfcorpus/scifact M311 macro 上小幅通过 noharm；但在 TREC qrels heldout gate 上没有证明优于 `step7000`，存在轻微 MAP/R@100 风险。

决策：

```text
primary_m311_recipe = keep soup-b625 @ bm25w0.46
strict_qrels_noharm_recipe = prefer step7000, or keep bm25w=0.45 when TREC qrels is the gate
do_not_expand = checkpoint soup grid, TREC overlay training, TREC-only calibration training
```

## M311 Bootstrap / Per-query Audit

目标：当前 `soup-b625 @ bm25w0.46` 相对 `step7000` 的 M311 macro 提升很小，需要判断它是稳定信号还是评测噪声。本轮不训练、不重算 embedding、不用 GPU，只基于已有 `m311_full_corpus_latent_bm25_rankings.jsonl` 做 paired bootstrap 和 per-query delta audit。

脚本：

```text
scripts/research_sae_m435_q1_m311_bootstrap_audit.py
remote=/home/huoju/leask/q1_train_scripts/scripts/research_sae_m435_q1_m311_bootstrap_audit.py
output=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-m311-bootstrap-audit-v1
bootstrap_samples=20000
```

比较矩阵：

```text
1. soup-b625 @ bm25w0.45 vs step7000
2. soup-b625 @ bm25w0.46 vs step7000
3. soup-b625 @ bm25w0.46 vs soup-b625 @ bm25w0.45
```

### 主比较：soup-b625 @ bm25w0.46 vs step7000

M311 macro delta 与 95% paired bootstrap CI：

| Metric | Exact delta | 95% CI | P(delta > 0) |
|---|---:|---:|---:|
| MRR@20 | +0.000742 | [+0.000039, +0.001549] | 0.981 |
| NDCG@10 | +0.000396 | [-0.000183, +0.000974] | 0.909 |
| R@100 | +0.000132 | [-0.001052, +0.001576] | 0.553 |
| MAP@100 | +0.000026 | [-0.000372, +0.000407] | 0.560 |

Per-dataset delta：

| Dataset | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| scifact | +0.000236 | +0.000106 | +0.000000 | +0.000122 |
| nfcorpus | +0.001971 | +0.001460 | -0.001918 | +0.000002 |
| fiqa | +0.000020 | -0.000378 | +0.002315 | -0.000045 |

Query-level win/loss：

| Metric | Wins | Losses | Ties | Mean query delta | Median |
|---|---:|---:|---:|---:|---:|
| MRR@20 | 36 | 13 | 1222 | +0.000567 | 0.000000 |
| NDCG@10 | 43 | 22 | 1206 | +0.000204 | 0.000000 |
| R@100 | 9 | 14 | 1248 | +0.000693 | 0.000000 |
| MAP@100 | 204 | 167 | 900 | +0.000006 | 0.000000 |

### 分解：soup 与 fusion 的贡献

`soup-b625 @ bm25w0.45` vs `step7000`：

| Metric | Exact delta | 95% CI | P(delta > 0) |
|---|---:|---:|---:|
| MRR@20 | +0.000507 | [-0.000185, +0.001294] | 0.923 |
| NDCG@10 | +0.000232 | [-0.000298, +0.000763] | 0.801 |
| R@100 | +0.000233 | [-0.000954, +0.001678] | 0.611 |
| MAP@100 | +0.000023 | [-0.000343, +0.000381] | 0.554 |

`soup-b625 @ bm25w0.46` vs `soup-b625 @ bm25w0.45`：

| Metric | Exact delta | 95% CI | P(delta > 0) |
|---|---:|---:|---:|
| MRR@20 | +0.000236 | [+0.000079, +0.000422] | 0.9997 |
| NDCG@10 | +0.000164 | [-0.000089, +0.000425] | 0.898 |
| R@100 | -0.000101 | [-0.000267, +0.000044] | 0.091 |
| MAP@100 | +0.000004 | [-0.000163, +0.000151] | 0.543 |

Interpretation：

1. `soup-b625 @ bm25w0.46` 的 MRR@20 提升是真实的、但很小；95% CI 刚好高于 0，主要来自少量 query 的 first relevant rank 前移。
2. NDCG@10 是边缘正向；R@100 和 MAP@100 没有统计稳定性。
3. `bm25w=0.46` 的额外贡献几乎只在 MRR@20，代价是 R@100 方向变负。这与 TREC qrels gate 的风险一致。
4. Query-level audit 显示 1271 个 query 中，MRR 只有 36 win / 13 loss / 1222 tie；MAP 有 204 win / 167 loss。收益不是广覆盖改善，而是少数 query 的头部排序变化。

结论：

```text
1. 当前 recipe 可以冻结为一个小幅 MRR-oriented improvement，但不能声称全面质量上限被明显抬高。
2. 若线上/下一阶段主目标偏 MRR@20，可继续使用 soup-b625 @ bm25w0.46。
3. 若主目标强调 noharm、R@100、MAP 或显式 qrels，step7000 / bm25w0.45 仍是更保守基线。
4. 继续扩大 Q1-DATA 数据采样、TREC overlay、checkpoint soup、fusion weight sweep 的预期收益很低。
```

下一步应切换到训练目标实验，而不是继续数据 recipe 消融。新的目标应直接约束“头部 MRR 改善不得牺牲 R@100/MAP”，例如 recall-preserving listwise/pairwise objective 或 query-local rank-risk regularization。

## Objective Noharm v1 结果

按 bootstrap audit 结论，执行了第一轮训练目标切换实验：不新增数据，只在 H160 clean root 上从 `step7000` 继续 500 step，并加入 `final_bm25_noharm` pairwise loss，试图保护 BM25-high qrel positives。

计划与完整记录：

```text
docs/research-reports/q1-data-next-training-objective-noharm-plan.zh.md
script=scripts/run_q1_h160_objective_noharm_v1_gpu0.sh
remote_script=/home/huoju/leask/q1_train_scripts/run_q1_h160_objective_noharm_v1_gpu0.sh
log=/home/huoju/leask/logs/q1_h160_objective_noharm_v1_gpu0.log
summary=/home/huoju/leask/runs/ii42-rlt-sae-q1data-h160-objective-noharm-v1/objective_noharm_v1_summary.tsv
```

运行期间只使用 GPU0；结束后无残留 tmux session，GPU0/GPU1 均为空闲。

M311 macro：

| Variant | BM25 weight | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|---:|
| step7000 baseline | 0.45 | 0.571730 | 0.484561 | 0.661440 | 0.395522 |
| soup-b625 reference | 0.46 | 0.572472 | 0.484957 | 0.661572 | 0.395548 |
| `noharm02` | 0.45 | 0.571396 | 0.484550 | 0.661159 | 0.395288 |
| `noharm02` | 0.46 | 0.571694 | 0.484795 | 0.660946 | 0.395352 |
| `noharm05` | 0.45 | 0.571415 | 0.484572 | 0.661244 | 0.395313 |
| `noharm05` | 0.46 | 0.571703 | 0.484837 | 0.660928 | 0.395389 |

结论：

```text
1. bm25_noharm_pairwise_loss 没有解决当前平台期；
2. 两组 noharm objective 都没有超过 step7000，更没有超过 soup-b625@0.46；
3. R@100/MAP 没有被保护，反而下降；
4. 不建议继续扫 noharm loss strength。
```

至此，Q1-DATA 的“数据 recipe + 简单目标修补”路线基本收敛。下一步若继续提升质量，应切到更明确的新训练目标或 scorer 结构，而不是继续围绕数据采样、TREC overlay、checkpoint soup、fusion weight、bm25_noharm 做小消融。
