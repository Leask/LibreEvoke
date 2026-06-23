# Q2 Stage-B B16 M311 Top-Rank Gap Audit

更新日期：2026-06-23

## 结论

B16 是 no-update rankings audit，不训练。它补齐了 B5 step1500、B2 step6000、
B5 step2500 在 M311 三域上的 query-level top-rank 明细。

结论仍支持：

```text
B5 step1500 = M311-main default
B2 step6000 = lower-concentration / strict fallback
B5 step2500 = official/TREC/oldpos diagnostic
B13 = do_not_start
```

但 B16 也说明：如果继续做 targeted repair，优先级不应是 high-DF，而应是
小范围 top-rank gap repair，重点看 FIQA/NFCorpus 的回退样本，以及 TREC /
official sparse 方向。

## Run

```text
session=ii42_q2_stageb_b16_m311_toprank_rankings_v1
run_name=ii42-q2-stageb-b16-m311-toprank-rankings-v1
status=completed
log=/home/huoju/leask/logs/ii42_q2_stageb_b16_m311_toprank_rankings_v1.log
output_dir=/home/huoju/leask/runs/ii42-q2-stageb-b16-m311-toprank-rankings-v1
rankings_files=9
```

输出：

```text
/home/huoju/leask/runs/ii42-q2-stageb-b16-m311-toprank-rankings-v1/q2_stageb_b16_m311_toprank_gap_audit.json
/home/huoju/leask/runs/ii42-q2-stageb-b16-m311-toprank-rankings-v1/q2_stageb_b16_m311_toprank_gap_audit.md
```

本地副本：

```text
docs/research-reports/q2-stageb-b16-m311-toprank-gap-audit.json
docs/research-reports/q2-stageb-b16-m311-toprank-gap-audit.md
```

## Aggregate

| candidate | dataset | hit20 | hit100 | mrr20 | missing |
|---|---|---:|---:|---:|---:|
| B5 step1500 | fiqa | 0.450617 | 0.629630 | 0.098864 | 240 |
| B5 step1500 | nfcorpus | 0.653251 | 0.795666 | 0.181077 | 66 |
| B5 step1500 | scifact | 0.743333 | 0.876667 | 0.217183 | 37 |
| B2 step6000 | fiqa | 0.447531 | 0.634259 | 0.096610 | 237 |
| B2 step6000 | nfcorpus | 0.665635 | 0.786378 | 0.183136 | 69 |
| B2 step6000 | scifact | 0.750000 | 0.873333 | 0.209910 | 38 |
| B5 step2500 | fiqa | 0.453704 | 0.626543 | 0.099786 | 242 |
| B5 step2500 | nfcorpus | 0.653251 | 0.798762 | 0.176720 | 65 |
| B5 step2500 | scifact | 0.746667 | 0.876667 | 0.215482 | 37 |

## B5 step1500 vs B2 step6000

| dataset | B5 better | B2 better | tied | B2 top20 -> B5 miss20 | B2 top100 -> B5 miss100 |
|---|---:|---:|---:|---:|---:|
| fiqa | 169 | 143 | 336 | 9 | 3 |
| nfcorpus | 96 | 79 | 148 | 6 | 1 |
| scifact | 105 | 68 | 127 | 2 | 0 |

解读：

- SciFact 是 B5 step1500 的主要正向来源：MRR 更高，query-level better 数也更高。
- FIQA 有 top-rank 净收益，但存在 3 个 B2 top100 被 B5 miss100 的 recall 回退。
- NFCorpus aggregate hit20/MRR 弱于 B2，但 query-level better 数仍高于 B2；说明问题不是全域 collapse，而是少数高影响 top-rank 样本拖动指标。

## B5 step1500 vs B5 step2500

| dataset | step1500 better | step2500 better | tied | step2500 top20 -> step1500 miss20 | step2500 top100 -> step1500 miss100 |
|---|---:|---:|---:|---:|---:|
| fiqa | 79 | 77 | 492 | 2 | 0 |
| nfcorpus | 42 | 48 | 233 | 0 | 2 |
| scifact | 30 | 49 | 221 | 1 | 0 |

解读：

- step2500 在 official/TREC/oldpos diagnostic 方向更像 late tradeoff 点。
- step1500 与 step2500 的差异集中在少量 query；没有证据支持直接用 step2500 替代 main。
- 如果做 repair，应抽取这些 query 做 targeted pair audit，而不是继续 B5 全域训练。

## Repair Trigger

当前不建议立即训练。B16 的信息支持下一步做更窄的 sample audit：

```text
1. 收集 B5 step1500 相对 B2 step6000 的 FIQA/NFCorpus top20->miss20 和 top100->miss100 query。
2. 收集 B5 step1500 相对 B5 step2500 的 SciFact/NFCorpus regression query。
3. 对这些 query 检查：
   - relevant doc 是否在 BM25 top100；
   - relevant doc 是否在 latent top100；
   - B5 score 是否被 broad false positive 压过；
   - false positive 是否 judged nonrelevant 或 unjudged。
4. 只有当 regression 样本有稳定、可训练的 judged pair pattern 时，再做 250/500-step targeted repair。
```

不建议：

```text
1. 不直接继续 B5 训练。
2. 不启动 B13/B14。
3. 不做 oldpos positive-only injection。
4. 不用 unjudged false positive 构造训练 negative。
```

## Example Regression Seeds

B5 step1500 vs B2 step6000 的最大回退样本见自动报告：

```text
docs/research-reports/q2-stageb-b16-m311-toprank-gap-audit.md
```

重点样本：

```text
FIQA:
  beir15:fiqa:q:3735
  beir15:fiqa:q:7145
  beir15:fiqa:q:7178

NFCorpus:
  beir15:nfcorpus:q:PLAIN-2760
  beir15:nfcorpus:q:PLAIN-2590
  beir15:nfcorpus:q:PLAIN-468

SciFact:
  beir15:scifact:q:1179
  beir15:scifact:q:544
  beir15:scifact:q:300
```

这些样本适合作下一步 targeted pair audit 的 seed，不适合直接训练。
