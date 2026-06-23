# Q2 Stage-B B5-B13 计划任务完成总结

更新日期：2026-06-23

## 总体结论

`Q2-StageB-LT-B5-B13.md` 中列出的主线任务已经完成到可结案状态。当前不需要继续
B13/B14/B15 训练，也不需要继续基于 B16 pseudo-pair root 做正式训练。

最终冻结角色如下：

| role | checkpoint | 状态 |
|---|---|---|
| `C_main` / `q2_stageb_current` | `/home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/bm25sae_stageb_step1500.pt` | 当前主推 |
| `C_safe` / `q2_stageb_safe` | `/home/huoju/leask/runs/ii42-q2-stageb-b2-main-a1-h160-clean-ce-q64d96-m310profile-b9000-v1/bm25sae_stageb_step6000.pt` | lower-concentration / strict fallback |
| `C_official_diag` / `q2_stageb_official_diag` | `/home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/bm25sae_stageb_step2500.pt` | official/TREC/oldpos 诊断点 |

B5 step1500 通过 M311 macro promotion gate，但 strict noharm / official sparse /
TREC / cost gate 是 mixed。因此它可以作为当前主线候选，但不能表述为通过所有
strict gate。

## 按计划逐项状态

| 计划项 | 状态 | 结论 |
|---|---|---|
| Step 1：冻结 `C_main` / `C_safe` / `C_official_diag` | 已完成 | checkpoint alias manifest 已冻结，默认主线为 B5 step1500。 |
| Step 2：promotion pack / closure report | 已完成 | M311、official sparse、TREC、oldpos、M313 geometry/cost 均已汇总。 |
| Step 3：B10/B11/B12 high-DF causal audit | 已完成 | audit 完成 `507` rows / `169` macro rows；没有证明 high-DF 是 B5 step1500 的主要质量或 candidate-generation 根因。 |
| Step 4：如果 high-DF 不伤质量，做 promotion/noharm/cost/index policy 判断 | 已完成 | B5 step1500 作为 M311-main promote；strict gate mixed；B13 不启动。 |
| Step 5：只有 high-DF 有害才跑 B13/B14 | 未启动，且按计划不启动 | B10/B11/B12 未触发训练期 high-DF control 条件。 |
| B15：high-DF dropout robustness | 未启动，且按计划不启动 | 原计划中 B15 只是 B13/B14 之后的低成本补充，触发条件未满足。 |
| Step 6：SciFact / top-rank repair | 已完成前置审计；未进入正式修复训练 | B16 top-rank gap、judged pair audit、LLM pseudo、candidate-root、20-step plumbing smoke 已完成；没有得到可直接训练和 promotion 的安全修复信号。 |
| oldpos repair / positive-only injection | 未启动，且不建议启动 | oldpos 支持 B5 family，不支持回退 B2；positive-only injection 仍不是安全修复路径。 |

## 关键证据

### Promotion pack

M311 full-corpus macro 使用 `bm25_latent_bm25_score_fusion`：

| candidate | MRR@20 | NDCG@10 | R@100 | MAP@100 |
|---|---:|---:|---:|---:|
| B5 step1500 | 0.165708 | 0.180414 | 0.504613 | 0.109107 |
| B2 step6000 | 0.163219 | 0.178031 | 0.504517 | 0.106013 |
| B5 step2500 | 0.163996 | 0.178514 | 0.503339 | 0.108185 |

B5 step1500 在主线 M311 macro MRR/MAP 上领先，因此 promotion 成立。TREC qrels
gate 对 B5 step1500 是 strict fail，official sparse 和 cost/geometry 为 mixed，
所以 B2 step6000 与 B5 step2500 仍需保留为 fallback/diagnostic。

### High-DF causal audit

high-DF 审计产物：

```text
output_dir=/home/huoju/leask/runs/ii42-q2-stageb-b10-b12-highdf-causal-audit-v1
log=/home/huoju/leask/logs/ii42_q2_stageb_b10_b12_highdf_causal_audit_v1.log
```

关键结果：

| audit | result |
|---|---|
| B10 fixed H4 mask on B5 step1500 | `delta_mrr20=0.000000`, `delta_map100=0.000000` |
| B10 dynamic `df>0.12` final-all | `delta_mrr20=+0.000303`, `delta_map100=+0.000290`, `delta_recall100=-0.001931` |
| B11 candidate-gen nonhead / rerank full | 与 full/full 相同 |
| B11 rerank nonhead | `delta_mrr20=-0.000006`, `delta_map100=+0.000002` |

结论：当前 high-DF 不是足够明确的质量或 candidate-generation failure cause，
因此 B13/B14/B15 不启动。

### B16 targeted repair 前置审计

B16 是在 Step 6 方向上的前置审计和工程验证，不是主线 promotion 训练。

| 子任务 | 状态 | 结论 |
|---|---|---|
| M311 top-rank gap audit | 已完成 | 可作为 targeted pair audit seed，不能直接训练。 |
| judged pair audit | 已完成 | safe judged negative pairs = `0`；不能从 M311 unjudged blockers 启动正式 repair training。 |
| LLM pseudo adjudication | 已完成 | 60 pairs 中 55 个 weak negative candidates；只能作 weak seed，不可升格为 official qrel。 |
| weak pseudo dataset | 已完成 | 55 included / 5 excluded；`trainable_without_additional_gate=false`。 |
| pseudo-pair candidate root | 已完成 | `candidate_k=2`、55 rows；loader dry-run 通过，但只是 loader/root 验证。 |
| 20-step GPU0 plumbing smoke | 已完成 | training/eval/save 链路打通；`promotion_status=do_not_promote`，质量无改善。 |

B16 smoke 输出：

```text
output=/home/huoju/leask/runs/ii42-q2-stageb-b16-pseudo-pair-plumbing-smoke-v1
log=/home/huoju/leask/logs/ii42_q2_stageb_b16_pseudo_pair_plumbing_smoke_v1.log
```

Step 20 指标：

```text
loss_row_pairwise_preference = 2.17109751701355
hit@1 = 0.0181818176060915
mrr@20 = 0.5090909004211426
```

判断：plumbing pass, quality no-improvement。后续不应基于这个 pseudo-pair root
继续正式训练。

## 明确停止或不继续的事项

- B13 DF-aware TopK selection bias：不启动。
- B14 hard-presence penalty：不启动。
- B15 high-DF dropout robustness：不启动。
- B8/B9 路线：负结果保留，不作为继续训练依据。
- B5 step2500：保留为 diagnostic，不替代 B5 step1500 主线。
- B2 step8000：只作历史 reference，不作为当前候选。
- soup grid / B5 更长 continuation：不继续。
- oldpos positive-only repair：不做。
- B16 pseudo-pair root：不进入正式训练，除非先重做真实 candidate root 和额外 gate。

## 当前运行状态

远程 `100.86.174.112` 当前没有新的训练任务在跑；GPU0/GPU1 均为空闲状态：

```text
gpu0: 1 MiB, 0%
gpu1: 1 MiB, 0%
```

只保留旧 tmux session `0` 和 `1`；B16 smoke session 已结束。

## 下一步建议

原计划中的必须项没有未完成任务。下一步应从“继续训练”切到“主候选交付/下游验证”：

1. 使用 B5 step1500 作为 `q2_stageb_current` 做下游 runtime/noharm validation。
2. 在需要 strict fallback 时使用 B2 step6000；在 official/TREC-oriented 分析时参考 B5 step2500。
3. 如果后续 deployment gate 明确暴露 high-DF 造成的质量或成本问题，再重新打开 B13；否则不要为 high-DF 继续训练。
4. 如果还要做 weak repair，必须先构造真实 candidate root，不能使用 placeholder dense/BM25 scores，也不能把 LLM pseudo negative 当作 official qrel。

## 主要产物

```text
docs/research-reports/q2-stageb-b5-b13-promotion-closure-report.zh.md
docs/research-reports/q2-stageb-b5-step1500-noharm-cost-gate.zh.md
docs/research-reports/q2-stageb-checkpoint-aliases.json
docs/research-reports/q2-stageb-b5-b13-promotion-manifest.json
docs/research-reports/q2-stageb-b16-m311-toprank-gap-audit.zh.md
docs/research-reports/q2-stageb-b16-judged-pair-audit.zh.md
docs/research-reports/q2-stageb-b16-llm-pseudo-adjudication-v1.zh.md
docs/research-reports/q2-stageb-b16-llm-pseudo-smoke-dataset-v1.zh.md
docs/research-reports/q2-stageb-b16-weakpair-smoke-plan.zh.md
docs/research-reports/q2-stageb-b16-pseudo-pair-root-v1.zh.md
docs/research-reports/q2-stageb-b16-pseudo-pair-plumbing-smoke-v1.zh.md
```
