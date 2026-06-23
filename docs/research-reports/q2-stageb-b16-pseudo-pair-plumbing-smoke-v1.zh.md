# Q2 StageB B16 pseudo-pair plumbing smoke v1

日期：2026-06-23

## 结论

20-step GPU0 plumbing smoke 已完成，链路打通，但不构成质量修复证据，也不能 promotion。

本次 run 的目的只是验证：

- B16 LLM 弱伪负样本可以构造成 `candidate_k=2` 的 candidate root；
- `load_candidate_bank` 能读入 55 行和 55 个 row-local pairwise preference；
- Stage-B 训练脚本可以只打开 `loss_row_pairwise_preference` 跑完整保存/eval/summary 链路。

## 运行信息

- output: `/home/huoju/leask/runs/ii42-q2-stageb-b16-pseudo-pair-plumbing-smoke-v1`
- log: `/home/huoju/leask/logs/ii42_q2_stageb_b16_pseudo_pair_plumbing_smoke_v1.log`
- init checkpoint: B5 step1500
- train/eval root: `/home/huoju/leask/runs/ii42-q2-stageb-b16-pseudo-pair-root-v1`
- steps: 20
- candidate_k: 2
- loss: only `loss_row_pairwise_preference=1.0`
- BM25 branch: disabled for smoke (`BM25_WEIGHT=0.0`; root 中 dense/bm25 scores 是 placeholder zero)

## 结果

| step | loss_row_pairwise | selection_metric | hit@1 | mrr@20 |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 2.171098 | 1.509091 | 0.018182 | 0.509091 |
| 20 | 2.171098 | 1.509091 | 0.018182 | 0.509091 |

保存的 smoke checkpoint：

- `bm25sae_stageb_step10.pt`
- `bm25sae_stageb_step20.pt`
- `bm25sae_stageb_best.pt`，best step = 10

这些 checkpoint 只证明 plumbing 可运行，不是候选 checkpoint。

## 修复过的工程问题

- 远端 `diffsae` 的 `DifferentiableSparseRetriever.forward()` 不支持 `query_active_k_override/doc_active_k_override`。训练脚本已加兼容 wrapper：支持时传 override，不支持时在 `active_k_schedule=none` 下省略；若启用 active-k schedule 且 API 不支持，会报错。
- `rank_metrics` 只产出 `hit@1/5/10/20` 和 `mrr@10/20`，因此 runner 的 selection metric 从 `hit@2` 改成 `hit@20`。由于 candidate_k=2，`hit@20` 实际窗口仍截到 2。

## 判断

本次 smoke 的结论是 `plumbing pass, quality no-improvement`。后续不应基于这个 pseudo-pair root 继续正式训练。

如果要继续做 weak repair，下一步必须先设计真正的 candidate root：不能使用 placeholder dense/bm25 scores，也不能把 LLM pseudo negative 写成 official qrel。
