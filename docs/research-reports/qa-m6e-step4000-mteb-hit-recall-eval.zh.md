# QA M6E Step4000 MTEB Hit/Recall Eval

日期：2026-06-29

## 结论

`M6E step4000` 仍然是当前 QA recall gate 的 canonical best checkpoint，但在这组
10-task MTEB full-corpus retrieval eval 上，它不应被提升为 MTEB hit/recall best。

按本轮关注的 hit/recall 质量看，`bm25_sae_score_fusion` 的宏平均为
`H@20=0.858758`、`H@100=0.930030`、`R@20=0.579091`、`R@100=0.710252`；
相对 Simple C6 baseline 分别是 `dH@20=-0.004884`、`dH@100=-0.006248`、
`dR@20=-0.006957`、`dR@100=-0.011592`。因此：M6E 是 QA gate best，不是
当前 MTEB hit/recall best。

Ranking 指标已计算，但本轮不作为强制 gate。作为背景，M6E 的
`bm25_sae_score_fusion` 在 NDCG@10 上是 `0.540441`，相对 Simple C6 为
`+0.014411`；`sae` NDCG@10 是 `0.517830`，相对 Simple C6 为 `+0.033094`。
这说明 M6E 的前排排序形态并不差，但 hit/recall 覆盖没有超过 Simple C6。

## Eval Scope

运行类型：local full-corpus MTEB retrieval eval，不是 official MTEB submission。

Checkpoint:

```text
label = qa_recall_gate_best_m6e_step4000
checkpoint = /home/huoju/leask/runs/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt
query/doc active = q192/d384
top_k = 1000
max_df_ratio = 0.12
bm25_sae_fusion_mode = checkpoint -> additive
score_fusion_sae_weight = 1.0
score_fusion_bm25_weight = 1.0
```

Tasks:

```text
ArguAna
CQADupstackGamingRetrieval
CQADupstackUnixRetrieval
ClimateFEVERHardNegatives
FEVERHardNegatives
FiQA2018
HotpotQAHardNegatives
SCIDOCS
TRECCOVID
Touche2020Retrieval.v3
```

Artifacts:

```text
run_root = /home/huoju/leask/runs/mteb-eng-v2-retrieval-qa-m6e-step4000-q192d384-v1
raw_report = /home/huoju/leask/runs/mteb-eng-v2-retrieval-qa-m6e-step4000-q192d384-v1/m6e_step4000_q192d384/_report/mteb_retrieval_scores.md
hit_recall_report = /home/huoju/leask/runs/mteb-eng-v2-retrieval-qa-m6e-step4000-q192d384-v1/_report/m6e_step4000_mteb_hit_recall_summary.md
log = /home/huoju/leask/logs/mteb_eng_v2_retrieval_qa_m6e_step4000_q192d384_v1.log
runner = scripts/run_qa_m6e_step4000_mteb_eval_local_tmux.sh
hit_recall_renderer = scripts/research_sae_mteb_hit_recall_report.py
```

## Macro Hit / Recall

| Source | Tasks | H@20 | H@100 | H@1000 | R@20 | R@100 | R@1000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25_sae_score_fusion` | 10 | 0.858758 | 0.930030 | 0.981188 | 0.579091 | 0.710252 | 0.862295 |
| `sae` | 10 | 0.853284 | 0.924632 | 0.977755 | 0.568170 | 0.696403 | 0.848924 |
| `bm25_dense_score_fusion` | 10 | 0.872592 | 0.946445 | 0.988390 | 0.595798 | 0.737432 | 0.890860 |
| `dense` | 10 | 0.892757 | 0.954294 | 0.990147 | 0.618959 | 0.748034 | 0.899309 |
| `bm25` | 10 | 0.725424 | 0.843678 | 0.943597 | 0.445683 | 0.595782 | 0.777714 |

## Delta vs Simple C6

Simple C6 baseline:

```text
baseline_json = /home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/simple_c6/_report/mteb_retrieval_scores.json
```

| Source | dH@20 | dH@100 | dH@1000 | dR@20 | dR@100 | dR@1000 | dNDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25_sae_score_fusion` | -0.004884 | -0.006248 | -0.002627 | -0.006957 | -0.011592 | -0.009822 | +0.014411 |
| `sae` | +0.003839 | -0.005333 | -0.004899 | +0.005013 | -0.006201 | -0.015689 | +0.033094 |
| `bm25_dense_score_fusion` | -0.018880 | -0.007347 | -0.000754 | -0.022537 | -0.015688 | -0.004835 | -0.031320 |

`dense` 和 `bm25` 在 delta 表中为 0 是预期现象：它们不是 checkpoint-specific SAE
输出，只是同一批 MTEB task/corpus 上的共同上下文基线。

## Ranking Context

| Source | NDCG@10 | MAP@100 | MRR@10 | MRR@20 |
| --- | ---: | ---: | ---: | ---: |
| `bm25_sae_score_fusion` | 0.540441 | 0.401822 | 0.614818 | 0.618389 |
| `sae` | 0.517830 | 0.385636 | 0.596074 | 0.599474 |
| `bm25_dense_score_fusion` | 0.551429 | 0.409176 | 0.616547 | 0.620153 |
| `dense` | 0.572630 | 0.435354 | 0.648707 | 0.651790 |
| `bm25` | 0.392817 | 0.274353 | 0.463426 | 0.467729 |

## Task Detail

Primary source: `bm25_sae_score_fusion`

| Task | H@20 | H@100 | H@1000 | R@20 | R@100 | R@1000 | NDCG@10 | MRR@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ArguAna` | 0.953600 | 0.990010 | 1.000000 | 0.953600 | 0.990010 | 1.000000 | 0.429770 | 0.295000 |
| `CQADupstackGamingRetrieval` | 0.796240 | 0.886520 | 0.954230 | 0.754030 | 0.859180 | 0.939920 | 0.572520 | 0.555070 |
| `CQADupstackUnixRetrieval` | 0.652990 | 0.792910 | 0.935630 | 0.591640 | 0.744300 | 0.906760 | 0.415470 | 0.408770 |
| `ClimateFEVERHardNegatives` | 0.741000 | 0.873000 | 0.971000 | 0.437180 | 0.597420 | 0.817620 | 0.311090 | 0.412630 |
| `FEVERHardNegatives` | 0.986000 | 0.998000 | 0.999000 | 0.953110 | 0.975220 | 0.989550 | 0.862390 | 0.861150 |
| `FiQA2018` | 0.794750 | 0.905860 | 0.983020 | 0.587860 | 0.763750 | 0.936990 | 0.433450 | 0.519640 |
| `HotpotQAHardNegatives` | 0.990000 | 0.997000 | 1.000000 | 0.813000 | 0.892500 | 0.966500 | 0.740490 | 0.892360 |
| `SCIDOCS` | 0.673000 | 0.857000 | 0.969000 | 0.268120 | 0.432880 | 0.666850 | 0.194300 | 0.333970 |
| `TRECCOVID` | 1.000000 | 1.000000 | 1.000000 | 0.036700 | 0.137880 | 0.467440 | 0.731460 | 0.890000 |
| `Touche2020Retrieval.v3` | 1.000000 | 1.000000 | 1.000000 | 0.395670 | 0.709380 | 0.931320 | 0.713470 | 0.979590 |

## Interpretation

1. M6E 的 QA gate 强度没有自动迁移成 MTEB hit/recall 优势。它在 QA/M7 系列里仍是
   single-checkpoint anchor，但 Simple C6 仍是当前 MTEB hit/recall 参考 baseline。
2. `bm25_sae_score_fusion` 相比 `sae` 有稳定小幅提升：
   `H@100 +0.005398`、`R@100 +0.013849`、`NDCG@10 +0.022611`。因此 MTEB
   full-corpus 下仍应优先看 fused source，而不是只看 SAE-only。
3. Dense 在这组 MTEB task 上仍是最强上下文 baseline：
   `H@100=0.954294`、`R@100=0.748034`、`NDCG@10=0.572630`。
   这不改变 QA sparse retriever 的目标，但说明 MTEB 通用 retrieval 仍偏向 dense。
4. Strong pockets: `FEVERHardNegatives`、`HotpotQAHardNegatives`、`Touche2020`、
   `TRECCOVID` 的 hit@100 都很高。Weak pockets: `SCIDOCS`、`ClimateFEVER`、
   `CQADupstackUnix` 拉低整体 recall。
5. 下一步如果继续追求“最佳质量”，不建议为了 MTEB hit/recall 直接改 M6E 配方。
   更合理的是保留 M6E 作为 QA anchor，并单独比较 Simple C6 vs M6E 的 task/family
   分布差异，再决定是否需要一条通用 MTEB-oriented base retriever 路线。
