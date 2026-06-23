# Q2 StageB B16 weak-label repair smoke 接入计划

## 结论

- `ready_for_training=false`
- 本次没有启动训练；脚本只做 CPU-only 静态检查和报告生成。
- 现有 55 条 `weak_pairs.jsonl` 不能直接作为 `scripts/research_sae_m130_bm25sae_stage_b_train.py` 的 `--train-root`。它们是 pair 意图/LLM pseudo label，不是训练脚本要求的 candidate root。
- 最小安全路径是：从已有完整 candidate root 出发，回查每条 weak pair 的 `query_id`、`positive_doc_id`、`negative_doc_id` 是否能落到同一条 candidate row 的 `candidate_doc_ids` 中，再写入 `old_teacher_pairwise_preferences` 的 row-local index。

## 输入概况

- weak pairs: 55
- unique queries: 28
- unique positive docs: 27
- unique negative docs: 50
- dataset counts: `{"fiqa": 20, "nfcorpus": 16, "scifact": 19}`
- compare label counts: `{"b2_step6000": 29, "b5_step2500": 26}`
- pseudo label counts: `{"clearly_nonrelevant": 55}`

## 训练脚本字段契约

`--loss-row-pairwise-preference` 只消费 candidate rows 中已经解析好的 `old_teacher_pairwise_preferences`。最小 pair schema 是：

- `positive_index`: row-local candidate index
- `negative_index`: row-local candidate index

同时 `load_candidate_bank` 还要求完整 candidate root：

- `candidate_rows.jsonl`
- `queries.jsonl` 中每个 query 的 embedding
- `documents.jsonl` 中每个 candidate doc 的 embedding
- candidate row 内 `candidate_doc_ids`、`labels`、`dense_scores`、`bm25_scores` 长度至少为 `candidate_k`
- 每条可训练 row 在 `candidate_k` 内至少有一个 positive label

## 现有 weak_pairs 的缺口

- weak-pair 输入没有提供 candidate root 的 `candidate_rows.jsonl`。
- `weak_pairs.jsonl` 只有 `positive_doc_id`/`negative_doc_id`，没有 row-local `candidate_doc_ids` 数组。
- `weak_pairs.jsonl` 没有把正负样本放到 candidate index 上的 `labels` 数组。
- `weak_pairs.jsonl` 没有 `load_candidate_bank` 必需的 `dense_scores` 或 `bm25_scores` 数组。
- `weak_pairs.jsonl` 没有 `load_candidate_bank` 必需的 query/document embedding 记录。
- `weak_pairs.jsonl` 没有 `old_teacher_pairwise_preferences`；必须先把正负 doc id 映射成 row-local index。

## 可复用代码路径

- `scripts/research_sae_q2_a2_build_oldpos_injection_root.py`: 可部分复用。它提供了保守注入 candidate row、保留 `bm25_scores`/`dense_scores`/`embedding_status` 的模式，但当前逻辑面向 old qrel positives 和已有 roots，不是裸 LLM weak pairs。
- `scripts/research_sae_q2_a2_build_oldonly_overlay_root.py`: 可部分复用。它提供 overlay row 和 metadata flag 模式，但明确把 pairwise preferences 留空，单独使用不足以支持 `--loss-row-pairwise-preference`。
- `scripts/research_sae_m330_teacher_v2_rows.py`: 可作为格式参考。它展示了训练实际消费的 `old_teacher_pairwise_preferences` schema：`positive_index`、`negative_index`，以及可选诊断 margin/doc id。
- `scripts/research_sae_mteb_weakshape_candidate_root.py`: 可作为格式参考。它展示了另一个写入兼容 candidate rows 和可选 `old_teacher_pairwise_preferences` 的 builder。

## 推荐最小安全接入路径

- 确定 StageB B16 要增强的 base train candidate root 和 `candidate_k`。
- 扫描 `candidate_rows.jsonl`，按 `query_id` 找到候选 row，并在 `candidate_doc_ids` 中定位 `positive_doc_id` 与 `negative_doc_id`。
- 若正负 doc 同时存在于同一 row，追加 `old_teacher_pairwise_preferences`，字段为 `positive_index` 与 `negative_index`。
- 若任一 doc 缺失，本 smoke 步骤不要临时合成 embedding；先回查 corpus embeddings/candidate rows，或使用保守注入 builder。
- LLM pseudo label 不写入 official qrels，并在产物 manifest 中标记为 weak-label smoke only。
- 任何 GPU 训练前，先做 CPU preflight 或 `load_candidate_bank` dry-run。

## 风险判断

- 直接训练：不安全。
- 作为 weak repair preference 增强已有 candidate root：低到中风险，前提是先完成 row-local index 回查、embedding/score 覆盖验证和 CPU preflight。
- source manifest 已声明 `not_official_qrel=true`、`not_safe_judged_negative=true`、`trainable_without_additional_gate=false`，所以不得把这些 pseudo negatives 直接写成官方 qrels。
