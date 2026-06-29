# QA M7 Stage2 B8d1 Supervised Ranker Smoke

日期：2026-06-29

## 结论

B8d1 已完成。它训练了轻量 pairwise linear ranker，并用 RRF-relative gate
评估是否可以替代 always-RRF。结论是：不 promotion。

核心原因：

- `qa_heldout` train 上有微小增益，但 val/test 对 RRF 退化。
- `mix_dev_fullold` train 上只有极小增益，val/test 不稳定；全量 top100 不超过 RRF。
- family-heldout 中仍出现负 fold：例如 `qa_heldout fold3` 和
  `mix_dev_fullold fold0/fold3` 的 selected policy 相对 RRF `delta@100 < 0`。
- feature-only supervised ranker 没有稳定利用 B800 pool 的深层 recall headroom。

因此当前 baseline 不变：

```text
B800/B400/B200 always-RRF score order
```

B8d1 的价值是把“浅层 supervised ranker 是否足够”这个问题排除了。
如果继续追求质量，下一步应做机制诊断和更强 reranker 目标设计，而不是继续调线性
feature blend。

## 运行信息

```text
session = ii42_qa_m7_stage2_b8d_supervised_ranker_smoke_v1
log = /home/huoju/leask/logs/ii42_qa_m7_stage2_b8d_supervised_ranker_smoke_v1.log
output root = /home/huoju/leask/runs/ii42-qa-m7-stage2-b8d-supervised-ranker-smoke-v1
finished = 2026-06-28T22:01:09+00:00
```

输入：

```text
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8-feature-table-v1/b8_candidate_feature_table.tsv.gz
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8-feature-table-v1/b8_query_split_manifest_balanced.tsv
```

输出：

```text
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8d-supervised-ranker-smoke-v1/supervised_ranker_smoke_summary.json
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8d-supervised-ranker-smoke-v1/supervised_ranker_smoke_summary.md
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8d-supervised-ranker-smoke-v1/supervised_ranker_policy_summary.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8d-supervised-ranker-smoke-v1/supervised_ranker_selection.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8d-supervised-ranker-smoke-v1/supervised_ranker_family_summary.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8d-supervised-ranker-smoke-v1/supervised_ranker_model_weights.tsv
```

规模：

| train queries / epoch | epochs | eval queries | candidate rows |
| ---: | ---: | ---: | ---: |
| 12639 | 2 | 15879 | 12703200 |

模型：

| model | final pair updates | features |
| --- | ---: | ---: |
| `global_pairwise` | 1201280 | 34 |
| `mix_dev_fullold_pairwise` | 751360 | 34 |
| `qa_heldout_pairwise` | 449920 | 34 |

远端环境没有 `numpy`、`sklearn`、`xgboost`、`lightgbm`；本轮实现为纯 Python
pairwise linear smoke。

## 方法

训练：

- 只使用 query-hash `train`。
- pairwise positive vs RRF hard negatives。
- 每个 positive 采样最多 32 个 hard negatives。
- 训练 `global_pairwise`、`qa_heldout_pairwise`、`mix_dev_fullold_pairwise`。

评估：

- 候选池固定为 B800。
- 对比 `rrf`、纯 linear、以及 `rrf + alpha * model_score_z` blend。
- policy 选择只看 train；报告 train/val/test/all。
- family-heldout 使用 leave-one-fold-out。

禁止输入 feature：

- qrels `label`
- M6E target rank/hit
- `family_audit_only`
- split/fold 字段

这些字段只用于 target、split、audit。

## 关键结果

### Query-hash selected policy

| surface | selected policy | eval | delta vs RRF@20 | delta vs RRF@50 | delta vs RRF@100 | loss vs RRF@100 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `mix_dev_fullold` | `qa_heldout_pairwise_rrf_blend_0p25` | train | +0.000000 | +0.000374 | +0.000125 | 0 |
| `mix_dev_fullold` | `qa_heldout_pairwise_rrf_blend_0p25` | val | +0.000000 | +0.000000 | -0.000954 | 1 |
| `mix_dev_fullold` | `qa_heldout_pairwise_rrf_blend_0p25` | test | +0.000000 | +0.002882 | +0.000000 | 0 |
| `qa_heldout` | `mix_dev_fullold_pairwise_rrf_blend_1p0` | train | +0.000217 | -0.001083 | +0.001299 | 10 |
| `qa_heldout` | `mix_dev_fullold_pairwise_rrf_blend_1p0` | val | +0.000000 | +0.001704 | -0.001704 | 1 |
| `qa_heldout` | `mix_dev_fullold_pairwise_rrf_blend_1p0` | test | +0.000000 | -0.001773 | -0.001773 | 3 |

### All-query comparison

| surface | policy | hit@20 | hit@50 | hit@100 | delta vs RRF@100 | gain vs M6E@100 | loss vs M6E@100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qa_heldout` | RRF | 0.901543 | 0.933437 | 0.952851 | +0.000000 | 76 | 14 |
| `qa_heldout` | `global_pairwise_rrf_blend_0p5` | 0.901716 | 0.933611 | 0.953198 | +0.000347 | 76 | 12 |
| `qa_heldout` | `mix_dev_fullold_pairwise_rrf_blend_1p0` | 0.901716 | 0.932571 | 0.953545 | +0.000693 | 79 | 13 |
| `mix_dev_fullold` | RRF | 0.938576 | 0.958061 | 0.969139 | +0.000000 | 75 | 24 |
| `mix_dev_fullold` | `qa_heldout_pairwise_rrf_blend_0p25` | 0.938576 | 0.958655 | 0.969139 | +0.000000 | 76 | 25 |
| `mix_dev_fullold` | `global_pairwise_rrf_blend_0p5` | 0.938576 | 0.958655 | 0.968942 | -0.000198 | 74 | 25 |

All-query 上 `qa_heldout` 有轻微改善，但 query-hash val/test 和 family fold 不稳；
`mix_dev_fullold` 没有超过 RRF。

### Family-heldout 退化点

| surface | fold | selected policy | delta vs RRF@100 | loss vs RRF@100 |
| --- | --- | --- | ---: | ---: |
| `mix_dev_fullold` | fold0 | `qa_heldout_pairwise_rrf_blend_1p0` | -0.000751 | 2 |
| `mix_dev_fullold` | fold3 | `qa_heldout_pairwise_rrf_blend_0p5` | -0.001147 | 2 |
| `qa_heldout` | fold0 | `global_pairwise_rrf_blend_1p0` | -0.000891 | 3 |
| `qa_heldout` | fold1 | `global_pairwise_rrf_blend_0p5` | -0.001033 | 2 |
| `qa_heldout` | fold3 | `qa_heldout_pairwise_rrf_blend_2p0` | -0.003578 | 4 |

## 判断

B8d1 没有通过 promotion gate：

- `qa_heldout` test `hit@100` 低于 RRF。
- `mix_dev_fullold` test `hit@100` 不高于 RRF。
- family-heldout 存在负 fold。
- 增益幅度远小于 B800 pool 的理论 headroom，说明当前 rank/score feature 不能充分解释
  为什么某些 deep candidates 应该进入 top100。

后续 B9 机制诊断已完成，确认 B8d1 主要是 top100 边界扰动，不能解释 B800 深层
headroom。下一步不建议继续调线性 blend；应做 B10a richer evidence feature audit，
先确认 query-doc / atom interaction 信号是否能区分 RRF miss 的 positives。
