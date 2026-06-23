# Q2 StageB B16 LLM 弱伪负样本 smoke 数据集

本数据集来自 LLM 弱伪判定，仅可作为后续 weak-label repair smoke 的输入。
它不是官方 qrel，也不是 safe judged negative；未经额外 gate 不得作为正式训练数据使用。

## 生成参数

- batch-jsonl: `docs/research-reports/q2-stageb-b16-llm-adjudication-batch-v1.jsonl`
- labels-jsonl: `docs/research-reports/q2-stageb-b16-llm-pseudo-adjudication-v1.jsonl`
- min-confidence: `0.75`
- negative-label: `clearly_nonrelevant`

## 统计

- total_pairs: 60
- included_pairs: 55
- excluded_pairs: 5
- trainable_without_additional_gate: false

## Included by dataset

- fiqa: 20
- nfcorpus: 16
- scifact: 19

## Included by compare_label

- b2_step6000: 29
- b5_step2500: 26
