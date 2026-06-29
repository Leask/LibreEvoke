# QA M7 Stage2 实验总结与下一步计划

日期：2026-06-29

## 总结

Stage2 已经完成 multi-profile candidate pool 和 rerank 方向的主要诊断。当前
canonical anchor 仍是 M6E step4000；M6E/M7F/M7I union 能提供更大的 candidate
pool，但 B10c 已确认把这些 headroom 通过全局 rerank 转成 topK 会伤害
RRF-hit/boundary controls。

当前结论：

1. `M6E step4000` 仍是单 checkpoint canonical anchor。
2. `M7F/M7I` 不应作为单 checkpoint promotion，但适合作为 expansion profiles。
3. `M6E + M7F + M7I` 的 full-corpus union 明显提高 candidate-pool coverage。
4. 当前最强 no-training baseline 仍是 budgeted union 的 always-RRF score order。
5. B8c calibrated fusion 和 B8d1 pairwise linear supervised ranker 都没有稳健超过 RRF。
6. B9 transition audit 已确认：质量 headroom 仍然存在，但现有 rank/score/support
   feature 只会造成少量边界扰动，不足以稳定利用它。
7. B10a atom/evidence audit 已确认：RRF miss 的 B800 positives 有可学习的
   richer evidence signal，但不是靠裸 sparse-dot / 单特征 policy 解决。
8. B10b constrained feature reranker 已确认：headroom 内最强信号仍是
   `lexical_query_coverage`；轻量监督 pairwise/listwise 没有超过它，oracle-gated
   all-query 增益不能作为可部署 no-harm 证据。
9. B10c control-set audit 已确认：`lexical_query_coverage` 和单特征 atom/evidence
   rerank 会伤害 RRF-hit controls，尤其是 RRF rank 51-100 的 boundary queries。

因此，在当前“暂时放弃 reranking，同时暂不考虑 cost/speed”的决策下，不需要立刻做
B10d，也不应继续调浅层 feature policy 或启动重型 Stage-C。B10d 保留为未来恢复
reranking 时的诊断项；当前下一步应回到 base retriever 本身的质量提升路径。

## 当前 Canonical 状态

单 checkpoint anchor：

```text
label = qa_recall_gate_best_m6e_step4000
checkpoint = /home/huoju/leask/runs/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt
query/doc active = q192/d384
```

M6E 配方速查：

```text
model:
  input embedding dim = 1024
  SAE atoms = 16384
  shared query/doc SAE dictionary
  feature_k = 192
  coverage / eval active = q192/d384
  retrieval objective k = 100

training:
  from-zero Stage-A
  max_steps = 10000
  selected checkpoint = step4000
  batch_size = 384
  lr = 5.0e-5

data:
  train root = /home/huoju/leask/runs/ii42-qa-m6a-recall-bucket-oversample-v1/data/train_weighted
  rows = 120,521
  raw mix = 87,219 old QA base + 17,302 source-doc base + 16,000 recall-memory replay
  effective weight mix ~= 43.78% old QA + 6.69% source-doc + 49.53% recall-memory

recall memory:
  teacher = M5B step9000
  filter = teacher positive rank >= 51
  raw rows = 631
  oversampled rows = 16,000
  memory row_weight = 6.0
  rank buckets = 51-100: 10,770; >100: 5,230

loss:
  weight_coverage_recall = 0.25
  weight_coverage_old_pairwise = 0.05
  weight_coverage_admission_noharm = 0.03
  coverage_admission_margin = 4.0
```

完整数据分布和配方细节见
`docs/research-reports/sae-best-checkpoints.zh.md` 的
`M6E Recipe Snapshot`。

Qa1/M1 到 M7/Stage2 的完整 lineage 和阶段跳转记录见：

```text
docs/research-reports/qa-m1-to-m7-lineage-summary.zh.md
```

当前 no-training retrieval baseline：

```text
M6E top100 anchor
+ M6E/M7F/M7I best-rank fill
+ B800/B400/B200 RRF score order
```

质量优先阶段推荐继续使用 B800 做探索；速度/成本仍按用户要求后置。

M6E step4000 的 MTEB full-corpus 复核已补充完成。结论是：M6E 仍是 QA recall
gate best，但不是当前 MTEB hit/recall best；在 10-task MTEB matrix 上，
`bm25_sae_score_fusion` 宏平均 `H@100=0.930030`、`R@100=0.710252`，
相对 Simple C6 为 `dH@100=-0.006248`、`dR@100=-0.011592`。Ranking 指标只作
背景：M6E `bm25_sae_score_fusion` 的 `NDCG@10=0.540441`，相对 Simple C6 为
`+0.014411`。完整报告见：

```text
docs/research-reports/qa-m6e-step4000-mteb-hit-recall-eval.zh.md
```

## 关键实验结果

### R1/R2: Full-corpus union

| surface | M6E hit@100 | best single hit@100 | union hit@100 | union hit@1000 |
| --- | ---: | ---: | ---: | ---: |
| `qa_heldout` | 0.942104 | 0.945744 | 0.964119 | 0.990813 |
| `mix_dev_fullold` | 0.964095 | 0.965381 | 0.976360 | 0.993571 |

结论：candidate-pool headroom 是真实存在的。

### B4/B6: Budgeted RRF baseline

| surface | M6E hit@100 | B800 RRF hit@20 | B800 RRF hit@50 | B800 RRF hit@100 | B800 pool hit@800 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `qa_heldout` | 0.942104 | 0.901543 | 0.933437 | 0.952851 | 0.985093 |
| `mix_dev_fullold` | 0.964095 | 0.938576 | 0.958061 | 0.969139 | 0.988823 |

结论：RRF 稳定优于 M6E top100，但不是 hard no-harm。

### B7a/B7c: Router / hand-written feature policy

| surface | policy | delta@20 | delta@50 | delta@100 | loss@100 |
| --- | --- | ---: | ---: | ---: | ---: |
| `qa_heldout` | always RRF | +0.009534 | +0.009187 | +0.010747 | 14 |
| `qa_heldout` | B7a family upper bound | +0.009187 | +0.009707 | +0.010227 | 12 |
| `qa_heldout` | `risk_combo_v1` | +0.007800 | +0.009360 | +0.010227 | 10 |
| `mix_dev_fullold` | always RRF | +0.007319 | +0.006034 | +0.005045 | 24 |
| `mix_dev_fullold` | B7a family upper bound | +0.007616 | +0.006231 | +0.005143 | 18 |
| `mix_dev_fullold` | `risk_combo_v1` | +0.006924 | +0.005737 | +0.005440 | 19 |

结论：family-label upper bound 有价值，但可泛化手写规则不能稳定复现它。

### B8a/B8b: Feature table 与 split

| surface | queries | candidate rows | positive labels |
| --- | ---: | ---: | ---: |
| `qa_heldout` | 5769 | 4615200 | 8777 |
| `mix_dev_fullold` | 10110 | 8088000 | 14870 |
| total | 15879 | 12703200 | 23647 |

产物：

```text
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8-feature-table-v1/b8_candidate_feature_table.tsv.gz
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8-feature-table-v1/b8_query_split_manifest_balanced.tsv
```

结论：后续 supervised / calibrated 实验已有固定输入和 heldout split。

### B8c: Calibrated fusion smoke

| surface | policy | hit@20 | hit@50 | hit@100 | delta@100 | gain@100 | loss@100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qa_heldout` | RRF | 0.901543 | 0.933437 | 0.952851 | +0.010747 | 76 | 14 |
| `qa_heldout` | `rrf_anchor100_2` | 0.902063 | 0.933437 | 0.953198 | +0.011094 | 72 | 8 |
| `mix_dev_fullold` | RRF | 0.938576 | 0.958061 | 0.969139 | +0.005045 | 75 | 24 |
| `mix_dev_fullold` | `rrf_expansion_025` | 0.938279 | 0.958061 | 0.969139 | +0.005045 | 79 | 28 |

判断：`qa_heldout` 有局部改善，但 val/test 不足以 promotion；`mix_dev_fullold`
没有超过 RRF。

### B8d1: Pairwise linear supervised ranker

| surface | selected policy | eval | delta vs RRF@20 | delta vs RRF@50 | delta vs RRF@100 | loss vs RRF@100 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `mix_dev_fullold` | `qa_heldout_pairwise_rrf_blend_0p25` | train | +0.000000 | +0.000374 | +0.000125 | 0 |
| `mix_dev_fullold` | `qa_heldout_pairwise_rrf_blend_0p25` | val | +0.000000 | +0.000000 | -0.000954 | 1 |
| `mix_dev_fullold` | `qa_heldout_pairwise_rrf_blend_0p25` | test | +0.000000 | +0.002882 | +0.000000 | 0 |
| `qa_heldout` | `mix_dev_fullold_pairwise_rrf_blend_1p0` | train | +0.000217 | -0.001083 | +0.001299 | 10 |
| `qa_heldout` | `mix_dev_fullold_pairwise_rrf_blend_1p0` | val | +0.000000 | +0.001704 | -0.001704 | 1 |
| `qa_heldout` | `mix_dev_fullold_pairwise_rrf_blend_1p0` | test | +0.000000 | -0.001773 | -0.001773 | 3 |

判断：B8d1 不通过 RRF-relative gate，不 promotion。

### B9: Mechanism / Error Transition Audit

产物：

```text
/home/huoju/leask/runs/ii42-qa-m7-stage2-b9-transition-audit-v1/b9_transition_audit_summary.json
/home/huoju/leask/runs/ii42-qa-m7-stage2-b9-transition-audit-v1/b9_transition_audit_summary.md
docs/research-reports/qa-m7-stage2-b9-transition-audit.zh.md
```

Surface 结果：

| surface | M6E@100 | RRF@100 | B8c@100 | B8d@100 | RRF vs M6E | B8c vs RRF | B8d vs RRF | RRF miss 但 B800 有 positive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qa_heldout` | 0.942104 | 0.952851 | 0.953198 | 0.953545 | +0.010747 | +0.000347 | +0.000693 | 186 |
| `mix_dev_fullold` | 0.964095 | 0.969139 | 0.969139 | 0.969139 | +0.005045 | +0.000000 | +0.000000 | 199 |

Transition 计数：

| surface | RRF gain/loss vs M6E@100 | B8c gain/loss vs RRF@100 | B8d gain/loss vs RRF@100 |
| --- | ---: | ---: | ---: |
| `qa_heldout` | 76 / 14 | 6 / 4 | 18 / 14 |
| `mix_dev_fullold` | 75 / 24 | 4 / 4 | 1 / 1 |

判断：

- RRF 仍是主信号；B8c/B8d 只移动很少 top100 边界样本。
- `qa_heldout` 的 B8d all-query 有微弱正数，但 query-hash val/test 仍为负：
  val `-0.001704`，test `-0.001773`。
- `mix_dev_fullold` 上 B8d 基本没有 top100 净增益。
- RRF top100 miss 但 B800 pool 有 positive 的 query 仍有
  `qa_heldout=186`、`mix_dev_fullold=199`，说明 headroom 真实存在。
- 这些 headroom 不会靠继续调 rank/score/support blend 解决。

### B10a: Richer Atom / Evidence Feature Audit

产物：

```text
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10a-atom-evidence-audit-v1/b10a_atom_evidence_summary.json
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10a-atom-evidence-audit-v1/b10a_atom_evidence_summary.md
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10a-atom-evidence-audit-v1/b10a_headroom_candidate_features.tsv.gz
docs/research-reports/qa-m7-stage2-b10a-atom-evidence-audit.zh.md
```

Scope:

| surface | headroom queries | candidate rows | positives | unique docs |
| --- | ---: | ---: | ---: | ---: |
| `qa_heldout` | 186 | 148,800 | 198 | 15,859 |
| `mix_dev_fullold` | 199 | 159,200 | 278 | 92,615 |

最强 feature-only 排序：

| surface | feature | hit@20 | hit@50 | hit@100 | mean first positive rank |
| --- | --- | ---: | ---: | ---: | ---: |
| `mix_dev_fullold` | lexical_query_coverage | 0.331658 | 0.477387 | 0.592965 | 133.51 |
| `mix_dev_fullold` | atom_tail_abs_share_max | 0.060302 | 0.125628 | 0.246231 | 283.19 |
| `mix_dev_fullold` | lexical_jaccard | 0.110553 | 0.150754 | 0.226131 | 273.22 |
| `qa_heldout` | lexical_query_coverage | 0.123656 | 0.225806 | 0.322581 | 266.10 |
| `qa_heldout` | lexical_jaccard | 0.075269 | 0.150538 | 0.220430 | 304.26 |
| `qa_heldout` | m7i_sparse_dot | 0.000000 | 0.048387 | 0.161290 | 309.27 |

机制判断：

- Raw sparse-dot / atom overlap 单独排序不够强；`m6e/m7f/m7i_sparse_dot` 和
  `atom_sparse_dot_max` 的 top100 整体都只有约 7.5%-16.1%。
- `lexical_query_coverage` 说明很多 RRF miss positive 有表层证据，但这不能覆盖所有
  QA heldout hard cases。
- `atom_top1_contrib_share_max` 在 positive vs top false pair-diff 中很强：
  `qa_heldout climate-fever/cqadupstack/hotpotqa/scidocs/argument_failure:nfcorpus`
  以及 `mix_dev_fullold c6/nfcorpus、argument_failure:nfcorpus、nq、hotpotqa、fever`
  等主要 family 上有明显正分离。
- B10a 通过“存在 richer evidence signal”的验收，但不 promotion 任何单特征 policy。

### B10b: Constrained Feature/Listwise Reranker Smoke

产物：

```text
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10b-constrained-feature-reranker-v1/b10b_constrained_reranker_summary.json
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10b-constrained-feature-reranker-v1/b10b_constrained_reranker_summary.md
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10b-constrained-feature-reranker-v1/b10b_constrained_reranker_policy_summary.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10b-constrained-feature-reranker-v1/b10b_oracle_allquery_impact.tsv
docs/research-reports/qa-m7-stage2-b10b-constrained-feature-reranker.zh.md
```

Scope:

| item | value |
| --- | ---: |
| headroom queries | 385 |
| candidate rows | 308,000 |
| train / val / test queries | 310 / 43 / 32 |

Train-selected policy：

| surface | selected policy | eval | hit@20 | hit@50 | hit@100 | gain@100 vs RRF | loss@100 vs RRF |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `mix_dev_fullold` | `feature_lexical_query_coverage` | all | 0.331658 | 0.477387 | 0.592965 | 118 | 0 |
| `qa_heldout` | `feature_lexical_query_coverage` | all | 0.123656 | 0.225806 | 0.322581 | 60 | 0 |

Best supervised pairwise policy 没有超过 lexical coverage：

| surface | best supervised policy | hit@20 | hit@50 | hit@100 |
| --- | --- | ---: | ---: | ---: |
| `mix_dev_fullold` | `mix_dev_fullold_full_pairwise_rrf_blend_0p01` | 0.135678 | 0.261307 | 0.376884 |
| `qa_heldout` | `global_full_pairwise_rrf_blend_0p01` | 0.026882 | 0.096774 | 0.198925 |

Oracle-gated all-query upper bound：

| surface | gated headroom queries | RRF hit@100 | oracle-gated hit@100 | delta@100 | gain@100 | loss@100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qa_heldout` | 186 | 0.952851 | 0.963252 | +0.010400 | 60 | 0 |
| `mix_dev_fullold` | 199 | 0.969139 | 0.980811 | +0.011672 | 118 | 0 |

判断：

- B10b 作为诊断实验通过：B800 headroom 内确有约 +1.0pp 到 +1.2pp top100
  的可取回上界。
- B10b 作为 promotion 实验不通过：监督 pairwise/listwise 没有超过
  `lexical_query_coverage`。
- Oracle-gated all-query 结果使用 B9/B10a label-derived headroom gate，不能作为
  可部署 no-harm 证据。

### B10c: Control-Set Evidence / No-Harm Audit

产物：

```text
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10c-control-evidence-noharm-v1/b10c_control_evidence_noharm_summary.json
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10c-control-evidence-noharm-v1/b10c_control_evidence_noharm_summary.md
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10c-control-evidence-noharm-v1/b10c_control_candidate_features.tsv.gz
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10c-control-evidence-noharm-v1/b10c_policy_noharm_summary.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b10c-control-evidence-noharm-v1/b10c_family_noharm_summary.tsv
docs/research-reports/qa-m7-stage2-b10c-control-evidence-noharm.zh.md
```

Scope:

| surface | cohort | queries | candidate rows | positives |
| --- | --- | ---: | ---: | ---: |
| `qa_heldout` | headroom | 186 | 148,800 | 198 |
| `qa_heldout` | RRF boundary 51-100 | 112 | 89,600 | 126 |
| `qa_heldout` | RRF-hit control | 400 | 320,000 | 1,837 |
| `mix_dev_fullold` | headroom | 199 | 159,200 | 278 |
| `mix_dev_fullold` | RRF boundary 51-100 | 112 | 89,600 | 171 |
| `mix_dev_fullold` | RRF-hit control | 400 | 320,000 | 1,465 |

`lexical_query_coverage` 的 headroom/control tradeoff：

| surface | cohort | hit@20 | hit@50 | hit@100 | gain@100 vs RRF | loss@100 vs RRF |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `mix_dev_fullold` | headroom | 0.331658 | 0.477387 | 0.592965 | 118 | 0 |
| `mix_dev_fullold` | RRF-hit control | 0.825000 | 0.905000 | 0.930000 | 0 | 28 |
| `mix_dev_fullold` | RRF boundary 51-100 | 0.491071 | 0.580357 | 0.785714 | 0 | 24 |
| `qa_heldout` | headroom | 0.123656 | 0.225806 | 0.322581 | 60 | 0 |
| `qa_heldout` | RRF-hit control | 0.740000 | 0.845000 | 0.895000 | 0 | 42 |
| `qa_heldout` | RRF boundary 51-100 | 0.214286 | 0.383929 | 0.589286 | 0 | 46 |

判断：

- B10c 通过 control-set audit 的执行验收。
- B10c 明确否决全局 lexical/evidence rerank：`lexical_query_coverage` 在
  `qa_heldout` control loss@100 = 88，在 `mix_dev_fullold` control loss@100 = 52。
- `atom_sparse_dot_max` / `m7i_sparse_dot` 对普通 RRF-hit control 更安全，但 boundary
  hit 仍有明显 loss，且 headroom gain 小。
- 下一步必须转向 leakage-safe query gate，而不是继续找单特征 reranker。

## Promotion 决策

| item | decision | reason |
| --- | --- | --- |
| M7F/M7I as standalone checkpoints | reject | 单 checkpoint gate 不稳定，但可作 expansion profile |
| B800/B400/B200 RRF | keep baseline | 当前最强稳定 no-training baseline |
| B7a family guard | diagnostic upper bound | 依赖 eval family label，不可部署 |
| B7c hand-written policy | reject promotion | 降 loss 但牺牲 top20/top50，不稳 |
| B8c calibrated fusion | reject promotion | val/test 和 cross-surface 不稳 |
| B8d1 pairwise linear ranker | reject promotion | RRF-relative gate 未通过 |
| B9 transition audit | complete | 证明下一步需要 richer evidence features |
| B10a atom/evidence audit | complete | 证明存在 richer evidence signal，但裸 sparse-dot / 单特征不能 promotion |
| B10b constrained feature reranker | reject promotion | headroom 上界成立，但监督模型不超 lexical coverage；oracle gate 不可部署 |
| B10c control-set no-harm audit | complete / reject global rerank | lexical/evidence rerank 会伤 RRF-hit controls，必须先做 query gate |

## 风险与解释

1. B800 pool 的 top100 headroom 还没被利用：
   - `qa_heldout` B800 pool hit@800 = 0.985093，而 RRF hit@100 = 0.952851。
   - `mix_dev_fullold` B800 pool hit@800 = 0.988823，而 RRF hit@100 = 0.969139。
2. rank/score/support feature 有信号，但不能解释足够多的 hard cases。
3. family-level 行为差异是真实风险；只看 aggregate 会误判。
4. B9 已经显示 B8c/B8d 主要在 top100 边界做小扰动；RRF miss 的深层 positives
   需要 query-doc / atom interaction 级别的新证据。
5. B10a 进一步显示：新证据存在，但需要组合 RRF anchor、lexical coverage 和 atom
   contribution-shape；直接上 atom-only sparse-dot rerank 风险很高。
6. B10b 显示 lexical coverage 是当前最强 headroom recovery signal，但只有在
   label-derived headroom gate 下才表现为 no-loss；部署前必须补 control-set
   no-harm 审计。
7. B10c 显示 control-set loss 是真实 blocker：不能把 headroom recovery signal
   直接变成全局 reranker。

## 下一步计划

### 当前决策：暂停 reranking / cost-speed 实验

B10d 本质上仍是 reranking 的 query-level gate 实验：它判断什么时候允许从 RRF
top100 外提拔候选。既然当前已经决定暂时放弃 reranking，那么 B10d 不再是立即执行项。

同理，serving cost/speed audit 仍然后置；当前质量上限尚未突破，成本和速度不是下一步
决策门槛。

### 当前 next：质量优先的 base retriever 路线

下一步应先写并审阅一个 M8A quality-only base retriever proposal，而不是直接开长训练。
这个 proposal 只考虑 checkpoint / training data / objective 的质量提升，不引入
serving-time rerank，也不以 cost/speed 为目标。

建议输入：

1. M6E canonical recipe 和 `sae-best-checkpoints.zh.md`。
2. M7A-M7I recall 回合总结，尤其是 family-specific recall mass 交换现象。
3. B9/B10a/B10b/B10c 的 headroom/error 诊断，用于 mining 训练数据或 objective
   约束，而不是作为线上 rerank policy。

建议 proposal 覆盖：

1. 是否能把 B9/B10 中“RRF miss 但 candidate pool 有 positive”的证据转成训练样本。
2. 如何避免 M7 系列出现的 family 间 hit@100 质量迁移。
3. 是否需要 family-balanced / boundary-aware 的训练集重采样或 loss 约束。
4. smoke 验收线：必须对 M6E step4000 做 hard no-harm，至少覆盖 hit@20/hit@50/hit@100
   和 family-level loss hotspots。

当前不建议直接启动 full training；先把 M8A 的数据配方、目标函数、验收标准写清楚。

### Deferred: B10d Leakage-Safe Query Gate Smoke

B10c 的最大结论是：需要先判断 query 是否允许 rerank。下一步应从 B10c
candidate features 构造 query-level gate dataset，只使用 inference-time 可见特征，
验证是否能区分可 recovery headroom 与必须保护的 RRF-hit/boundary queries。

建议输入：

1. `b10c_control_candidate_features.tsv.gz`
2. `b10c_policy_noharm_summary.tsv`
3. B9 transition table 的 query-hash split / family fold。

建议输出：

1. query-level gate features：RRF score/rank shape、top100 vs 101-200 evidence gap、
   lexical/evidence margin、profile agreement。
2. train-selected gate policy 的 headroom gain 和 control loss。
3. query-hash val/test 和 family fold 的稳定性。
4. 若 gate 不能压低 boundary/control loss，停止 reranker 方向。

验收：

```text
必须同时报告 hit@20/hit@50/hit@100。
必须与 always-RRF 做 gain/loss 计数。
必须包含 headroom recovery gain 和 RRF-hit/boundary control loss。
如果 gate 后 control loss 仍明显，不 promotion rerank，也不启动 Stage-C。
```

### 暂不做

- 暂不做 serving cost/speed audit。
- 暂不启动重型 Stage-C 训练。
- 暂不 promotion B8c/B8d/B10b/B10c policy。
- 暂不把 oracle-gated all-query impact 当作正式 no-harm baseline。

当前最合理下一步是 M8A quality-only base retriever proposal；B10d 暂缓。
