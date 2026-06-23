# Q2 StageB B16 pseudo pair candidate root smoke

本产物只用于 pairwise plumbing/root smoke，用来验证 weak-label repair 的候选根目录装载链路。
它不是正式训练集，不是 official qrel，也不是 safe judged negative。

## 输入输出

- weak-pairs-jsonl: `docs/research-reports/q2-stageb-b16-llm-pseudo-smoke-dataset-v1/weak_pairs.jsonl`
- corpus-base: `/home/huoju/leask/runs/ii42-m310b-official-roots-v1`
- output-root: `/home/huoju/leask/runs/ii42-q2-stageb-b16-pseudo-pair-root-v1`
- candidate-k: `2`

## 统计

- candidate_rows: 55
- queries: 28
- documents: 77
- ready_for_load_candidate_bank: true
- trainable_without_additional_gate: false

## 风险标记

- bm25_scores 是 placeholder zero。
- dense_scores 是 placeholder zero。
- 如果后续启动训练，必须设置 `BM25_WEIGHT=0`，或明确接受 bm25 placeholder zero 对训练的影响。
- 未经额外 gate 不得作为正式训练数据使用。
