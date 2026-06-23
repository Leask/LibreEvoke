# Q2 StageB B16 LLM 弱伪判定记录 v1

日期：2026-06-23

## 范围

- 输入批次：`docs/research-reports/q2-stageb-b16-llm-adjudication-batch-v1.jsonl`
- 输出标签：`docs/research-reports/q2-stageb-b16-llm-pseudo-adjudication-v1.jsonl`
- 样本数：60 对
- 覆盖：`b2_step6000`、`b5_step2500` 两组对比，各自覆盖 `fiqa`、`nfcorpus`、`scifact`
- 抽样规则：每个对比/数据集取 B16 judged-pair audit 中前 5 个 regression query，每个 query 取前 2 个 blocker candidate

## 结果

| label | count |
| --- | ---: |
| `clearly_nonrelevant` | 55 |
| `possibly_relevant` | 5 |
| `clearly_relevant` | 0 |
| `insufficient_context` | 0 |

其中 `clearly_nonrelevant && confidence >= 0.75` 的候选数为 55。

## 判定口径

这批结果只能作为弱伪标注和人工替代的初筛证据，不能视为官方 qrel，也不能视为已验证的 safe judged negative。

可使用口径：

- `clearly_nonrelevant` 且 confidence >= 0.75：可以进入弱负样本候选池。
- `possibly_relevant`、`clearly_relevant`、`insufficient_context`：必须排除，不能作为负样本。

## 结论

B16 的官方 judged-pair audit 已确认 M311 roots 没有可直接使用的 judged negative。当前 subagent 弱伪判定在 60 个抽样 pair 中找到了 55 个高置信弱负样本候选，但它仍然不足以直接启动正式修复训练。

建议下一步只做有边界的 weak-label repair smoke 设计：构建独立的弱伪标注输入集，明确 provenance、权重和排除策略，再跑小规模诊断实验。若实验结果进入训练路径，必须在报告中继续标记为 pseudo-label，不得回写或替换官方 qrel。
