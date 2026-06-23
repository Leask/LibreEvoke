# Q2 Stage-B vs M310B Cached Gate Comparison

日期：2026-06-23

## 结论

在 `192.168.100.11` 的 M310B cached-gate / source-fusion scorer 下，当前 Q2
最强三个 checkpoint 不能接近 old M310B。差距不是小幅质量波动，而是 latent /
SAE channel 明显失配。

如果只看同一 M310B surface 中的 BM25 分量，Q2 三个 checkpoint 基本等价；一旦
启用 M310B latent/source-fusion policy，分数大幅低于 BM25，也大幅低于 old
M310B。

因此：

- Q2 B5 step1500 仍可作为 Q2/M311-main quality profile。
- Q2 checkpoint 不应作为 M310B scorer 的 drop-in replacement。
- 若目标是 M310B-style deployment，需要单独训练/校准到 M310B source-fusion
  surface，而不是直接拿 Q2 checkpoint 代入。

## 执行记录

远程机器：

```text
host=192.168.100.11
hostname=gx10-0aa9
session=q2_stageb_m310b_gate_v1
log=/home/huoju/leask/logs/q2_stageb_m310b_gate_v1.log
run_root=/home/huoju/leask/runs/ii42-q2-stageb-m310b-cached-gate-v1
```

先从 `100.86.174.112` 复制三个冻结 checkpoint 到：

```text
/home/huoju/leask/runs/ii42-q2-stageb-checkpoints-for-m310b-v1
```

sha256 已匹配 Q2 delivery manifest：

```text
b5_step1500  9dabda2194bbe380b152f7f33d6df236e57f06c3dd4978027fbc5cd357cdda80
b2_step6000  3ef803f1dee6ba70ba6e3b6b8c4a80031fd4b8fe57069ccdc71f1998a8e4d761
b5_step2500  091ca7ad8a127b8635ad748aa74a4b3567c3127e0ddf9afdc84644364a88845e
```

评测范围：

```text
datasets=scifact,nfcorpus,fiqa
doc_active_k=96
query_active_k=64
latent_weight=0.35
candidate_k=300
no_force_positives=1
```

本地结果文件：

```text
docs/research-reports/q2-stageb-m310b-cached-gate-v1/q2_stageb_m310b_cached_gate_summary.json
docs/research-reports/q2-stageb-m310b-cached-gate-v1/q2_stageb_m310b_cached_gate_summary.md
```

## 三域 Macro：Q2 Checkpoints under M310B Scorer

| label | policy | R@100 | MRR@20 | NDCG@10 | MAP@100 |
|---|---|---:|---:|---:|---:|
| B5 step1500 | BM25 only | 0.544657 | 0.481878 | 0.401233 | 0.315769 |
| B5 step1500 | M310B w0.5 latent fusion | 0.267238 | 0.053585 | 0.044567 | 0.030364 |
| B5 step1500 | M310B source fusion main | 0.152501 | 0.035558 | 0.026091 | 0.017464 |
| B2 step6000 | BM25 only | 0.544673 | 0.481878 | 0.401233 | 0.315781 |
| B2 step6000 | M310B w0.5 latent fusion | 0.263394 | 0.052198 | 0.041130 | 0.027676 |
| B2 step6000 | M310B source fusion main | 0.145529 | 0.033249 | 0.023058 | 0.014806 |
| B5 step2500 | BM25 only | 0.544657 | 0.481878 | 0.401233 | 0.315770 |
| B5 step2500 | M310B w0.5 latent fusion | 0.273368 | 0.053342 | 0.044076 | 0.030510 |
| B5 step2500 | M310B source fusion main | 0.158335 | 0.035425 | 0.025969 | 0.017754 |

Q2 内部排序只在极低分区间内有意义：

- w0.5 latent fusion: B5 step1500 NDCG 略高，B5 step2500 MAP/Recall 略高。
- source-fusion main: B5 step1500 与 B5 step2500 接近，均高于 B2。
- 但所有 Q2 latent/source-fusion policy 都明显低于 BM25-only。

## Old M310B 三域 Baseline

来自：

```text
/home/huoju/leask/runs/ii42-m310b-cached-scaleup-v1/m310_official_full_matrix_report.json
```

只取 `scifact/nfcorpus/fiqa` 三域 macro：

| M310B policy | R@100 | MRR@20 | NDCG@10 | MAP@100 |
|---|---:|---:|---:|---:|
| BM25 only | 0.550307 | 0.481964 | 0.401233 | 0.315983 |
| SAE | 0.668318 | 0.593842 | 0.504637 | 0.413769 |
| latent_binary_bm25 | 0.666617 | 0.575177 | 0.491631 | 0.402359 |
| M310B w0.35 latent fusion | 0.686331 | 0.604102 | 0.524093 | 0.429825 |
| M310B w0.5 latent fusion | 0.684021 | 0.607566 | 0.524548 | 0.430376 |
| best_m310_fixed | 0.686210 | 0.608511 | 0.526497 | 0.431324 |

## Direct Delta

以最公平的同类 policy 粗看：

| comparison | R@100 delta | MRR@20 delta | NDCG@10 delta | MAP@100 delta |
|---|---:|---:|---:|---:|
| Q2 B5 step1500 w0.5 vs old M310B w0.5 | -0.416783 | -0.553981 | -0.479981 | -0.400012 |
| Q2 B5 step2500 w0.5 vs old M310B w0.5 | -0.410653 | -0.554224 | -0.480472 | -0.399866 |
| Q2 B2 step6000 w0.5 vs old M310B w0.5 | -0.420627 | -0.555368 | -0.483418 | -0.402700 |

Q2 的 BM25-only 与 old M310B 的 BM25-only 接近；问题集中在 Q2 checkpoint
产生的 SAE/latent postings 在 M310B source-fusion scoring 下没有形成有效排序。

## 判断

这次结果说明：M310B scorer 不是 Q2 checkpoint 的有效验证面。Q2 的 M311 /
official-sparse 结果仍应按 Q2 自己的 scorer/gate 解释；反过来，old M310B 的
优势也不能用 Q2 checkpoint 直接继承。

若下一步要追 M310B-style 上限，应开独立 targeted branch：

- 使用 M310B cached surface / source-fusion policy 作为直接 promotion gate；
- 不把 Q2 B5/B2 checkpoint 当作即插即用初始化的充分证据；
- 先定位 latent/SAE channel 为何在 M310B surface 上接近失效，再决定是否训练。
