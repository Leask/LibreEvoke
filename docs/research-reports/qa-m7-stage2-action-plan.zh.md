# Qa M7 Stage2 行动计划

日期：2026-06-28

## 当前状态

`Qa-m7-plan-stage2.md` 的核心结论成立：如果目标仍然是单 checkpoint 的
top100 hard no-harm，`M6E step4000` 仍是当前 Qa recall anchor；M7F/M7I
没有通过 promotion gate，但它们显示出和 M6E 互补的 family-specific recall
信号。

当前 canonical anchor：

```text
label = qa_recall_gate_best_m6e_step4000
checkpoint = /home/huoju/leask/runs/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt
query/doc active = q192/d384
```

M6E 配方固定入口：

```text
docs/research-reports/sae-best-checkpoints.zh.md -> M6E Recipe Snapshot
```

Qa1/M1 到 M7/Stage2 的 lineage 固定入口：

```text
docs/research-reports/qa-m1-to-m7-lineage-summary.zh.md
```

速记：M6E 是 1024-d embedding -> 16,384 shared SAE atoms 的 from-zero
Stage-A retriever；训练数据为 87,219 old QA base + 17,302 leakage-safe
source-doc base + 16,000 高权重 recall-memory replay，最终有效训练压力约
43.78% old QA、6.69% source-doc、49.53% recall memory。q192/d384 是在
q128/d256 不足、q224/d448/q256/d512 伤 old-tail hit@100 后保留下来的当前
empirical sweet spot。

当前最值得验证的问题不再是“再训练一个全局 checkpoint 是否超过 M6E”，而是：

```text
M6E + M7F + M7I 是否能组成更高覆盖的 candidate pool？
如果可以，后续应走 multi-profile candidate pool + Stage-C atom-only rerank。
```

注意：已有 focused gate eval 是固定 `candidate_rows.jsonl` 内的 rerank eval，候选宽度通常
是 160。它能诊断 top100 边界交换，但不能回答真实 full-corpus `@200/@500/@1000`
candidate-pool recall。Stage2 第一阶段必须补 full-corpus topK rankings。

## 行动顺序

1. **R0: 输入盘点与边界确认**
   - 已确认 M6E/M7F/M7I checkpoint、gate eval root、两个 gate surface root 均在远端
     `100.86.174.112:/home/huoju/leask/runs`。
   - 已确认现有 focused gate JSON 只保存聚合 metrics，不保存 per-query rank 或候选列表。
   - 已确认两个 gate surface root 同时包含 `documents.jsonl`、`queries.jsonl`、
     `quality_qrels.json`，可以跑 full-corpus evaluator。

2. **R1: 生成 full-corpus top1000 rankings**
   - 使用 SAE-only wrapper `scripts/research_sae_qa_m7_full_corpus_sae_rankings.py`，
     复用 M110 full-corpus sparse index/eval 实现，但跳过本轮不需要的 BM25/dense controls。
   - Profiles:
     - `m6e`: M6E step4000
     - `m7f`: M7F step5000
     - `m7i`: M7I step10000
   - Surfaces:
     - `qa_heldout`: `ii42-qa-sparse-dot-first-v1/data/qa_heldout_fullcorpus_proxy_v2`
     - `mix_dev_fullold`: `ii42-qa-medium-mixed-fromzero-m1b-fullold-v1/data/full_old_plus_new/dev`
   - 输出每个 profile/surface 的 `m110_full_corpus_rankings.jsonl` 和 eval JSON。

3. **R2: Union / oracle / bucket 审计**
   - 消费 R1 rankings，输出：
     - per-profile `hit@20/50/100/200/500/1000`
     - M6E vs M7F/M7I rank bucket transition
     - `M6E ∪ M7F ∪ M7I` candidate union hit@K 和 unique candidate cost
     - oracle best-of-profile hit@K
     - paired win/loss counts
     - family-level gain/loss table

4. **R3: 判断分支**
   - 如果 union@1000 比 M6E 明显提升，并且 unique candidate cost 可接受：
     继续做 Stage-C atom-only rerank 输入池。
   - 如果 oracle selector 提升明显但 union cost 偏高：
     先做 query/family router。
   - 如果 full-corpus union 没有额外 coverage：
     M7F/M7I 不应作为 candidate expansion profile，回到机制诊断。

5. **R4: 后续机制定位**
   - Cross-profile eval：`Q=M6E/D=M7I`、`Q=M7I/D=M6E`、`Q=M6E/D=M7F`、
     `Q=M7F/D=M6E`。
   - Budgeted q/doc atom union。
   - 这些依赖 R2 结果，不在第一批启动训练。

## 本轮执行结果

运行信息：

```text
remote = 100.86.174.112
session = ii42_qa_m7_stage2_full_corpus_union_audit_gpu0_v1
log = /home/huoju/leask/logs/ii42_qa_m7_stage2_full_corpus_union_audit_gpu0_v1.log
output root = /home/huoju/leask/runs/ii42-qa-m7-stage2-full-corpus-union-audit-v1
finished = 2026-06-28T15:46:02+00:00
```

Full-corpus SAE ranking 已完成 6/6：

```text
qa_heldout:       m6e, m7f, m7i
mix_dev_fullold:  m6e, m7f, m7i
topK = 1000
source = sae
```

关键 audit 结果：

| surface | baseline | best single hit@100 | union hit@100 | union hit@200 | union hit@500 | union hit@1000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qa_heldout` | M6E 0.942104 | M7I 0.945744 | 0.964119 | 0.977292 | 0.986306 | 0.990813 |
| `mix_dev_fullold` | M6E 0.964095 | M7F 0.965381 | 0.976360 | 0.983778 | 0.990208 | 0.993571 |

Union candidate 成本：

| surface | mean unique@100 | mean unique@200 | mean unique@500 | mean unique@1000 | max unique@1000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `qa_heldout` | 181.44 | 366.36 | 917.44 | 1814.25 | 2138 |
| `mix_dev_fullold` | 185.71 | 375.10 | 955.30 | 1937.50 | 2587 |

结论：

- `M6E + M7F + M7I` 的 full-corpus candidate-pool coverage 明显高于任一单
  checkpoint；M7F/M7I 虽不适合替代 M6E 做单 checkpoint anchor，但适合作为 expansion
  profiles。
- `@1000` raw union 的 mean unique candidates 接近 1.8k-1.9k，直接交给 Stage-C
  rerank 成本偏高；更合理的下一步是 budgeted union。
- `@200` union 已经给出稳定增益：`qa_heldout` 相比 M6E +1.72pp，`mix_dev_fullold`
  相比 M6E +0.98pp，mean unique candidates 约 366-375。第一批 Stage-C smoke
  应优先试 `B=400`，同时保留 `B=200/800` 作为成本曲线。

产物：

```text
/home/huoju/leask/runs/ii42-qa-m7-stage2-full-corpus-union-audit-v1/audit/qa_m7_stage2_union_audit_summary.json
/home/huoju/leask/runs/ii42-qa-m7-stage2-full-corpus-union-audit-v1/audit/qa_m7_stage2_union_audit.md
/home/huoju/leask/runs/ii42-qa-m7-stage2-full-corpus-union-audit-v1/audit/per_query_profiles.jsonl
/home/huoju/leask/runs/ii42-qa-m7-stage2-full-corpus-union-audit-v1/audit/rank_bucket_transition.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-full-corpus-union-audit-v1/audit/family_summary.tsv
```

## 下一批行动

1. **B1: Budgeted union builder**
   - 输入 R1 rankings，生成 `B=200/400/800` candidate pools。
   - 默认排序策略：保留 M6E topK 主干，再按 best reciprocal rank / profile score
     补入 M7F/M7I unique candidates。
   - 输出每个 candidate 的 `profile_hits`、各 profile rank、各 profile score、union rank。

2. **B2: Budgeted recall audit**
   - 对 B1 candidate pools 计算 hit@20/50/100/200/400/800。
   - 验收线：`B=400` 应接近 raw union@200 coverage，且明显高于 M6E top400。

3. **B3: Stage-C atom-only rerank smoke**
   - 只使用 B1 candidate pools，不启动新 Stage-A 训练。
   - 先跑 `qa_heldout` 和 `mix_dev_fullold` smoke，判断 reranker 能否把 union 增益转化到
     top100/top20。

4. **B4: Router / cross-profile 诊断**
   - 如果 B2/B3 显示 union 成本仍偏高，再做 family/query router。
   - Cross-profile `Q/D` 互换和 budgeted atom union 排在 B2 之后。

## B1/B2/B3 执行结果

B1/B2 运行信息：

```text
session = ii42_qa_m7_stage2_budgeted_union_v1
log = /home/huoju/leask/logs/ii42_qa_m7_stage2_budgeted_union_v1.log
output root = /home/huoju/leask/runs/ii42-qa-m7-stage2-budgeted-union-v1
finished = 2026-06-28T16:45:44+00:00
```

B400 budgeted union 达到进入 B3 的条件：固定 400 candidates/query 后，pool
hit@400 接近 R2 raw union@200 覆盖。

| surface | B200 hit@200 | B400 hit@400 | B800 hit@800 | B400 candidate root |
| --- | ---: | ---: | ---: | --- |
| `qa_heldout` | 0.967412 | 0.978159 | 0.985093 | `/home/huoju/leask/runs/ii42-qa-m7-stage2-budgeted-union-v1/candidate_roots/qa_heldout/B400` |
| `mix_dev_fullold` | 0.977547 | 0.983778 | 0.988823 | `/home/huoju/leask/runs/ii42-qa-m7-stage2-budgeted-union-v1/candidate_roots/mix_dev_fullold/B400` |

注意：B1 初版写逐候选 profile metadata，文件达到 GB 级后被中断；随后改为默认不写
`candidate_metadata.jsonl`，保留轻量 summary 和兼容 loader 的 `candidate_rows.jsonl`。

B3 运行信息：

```text
session = ii42_qa_m7_stage2_b3_atom_only_smoke_gpu0_v1
log = /home/huoju/leask/logs/ii42_qa_m7_stage2_b3_atom_only_smoke_gpu0_v1.log
output root = /home/huoju/leask/runs/ii42-qa-m7-stage2-b3-atom-only-smoke-v1
finished = 2026-06-28T16:59:09+00:00
```

B3 是 eval-only smoke：对 B400 roots 跑 M6E/M7F/M7I checkpoint 的
`sae_model` scorer；没有启动 Stage-C training。由于现有 candidate-root loader 会丢弃
pool miss rows，表中 unconditional 指标用 `pool_hit@400 * conditional_hit` 折算。
这里的 `rrf` 是 B1 写入 `bm25_scores` 的 budgeted union RRF 分数，不是真 BM25。

| surface | scorer | best checkpoint | uncond hit@20 | uncond hit@100 | conditional mrr@20 |
| --- | --- | --- | ---: | ---: | ---: |
| `qa_heldout` | atom-only `sae_model` | M7F/M7I split | 0.877102 | 0.938811 | 0.733248 |
| `qa_heldout` | budgeted RRF score | n/a | 0.901543 | 0.952851 | 0.758191 |
| `mix_dev_fullold` | atom-only `sae_model` | M7F/M6E split | 0.925519 | 0.962512 | 0.814013 |
| `mix_dev_fullold` | budgeted RRF score | n/a | 0.938576 | 0.969139 | 0.831423 |

解释：

- B400 pool 有效，但纯 atom-only rerank 没有稳定把新增 coverage 转化到 top100/top20；
  unconditional top100 低于或仅接近 M6E 单 profile anchor。
- B1 的 RRF/fusion 分数明显更强：`qa_heldout` uncond hit@100 约 0.952851，
  `mix_dev_fullold` uncond hit@100 约 0.969139，均高于 M6E 单 profile top100。
- 下一步不应直接训练 Stage-C；应先把 B400 RRF/fusion path 做成正式 no-training
  retrieval baseline，再决定是否需要 supervised Stage-C。

更新后的下一步：

1. **B4: Direct RRF score audit**
   - 对 B200/B400/B800 candidate roots 直接按 `bm25_scores`/RRF 排序计算
     unconditional hit@20/50/100/200/400/800，避免 loader 丢弃 miss rows带来的折算。
   - 若 B400 RRF 仍稳定超过 M6E anchor，记录为 Stage2 no-training retrieval baseline。

2. **B5: Fusion / router 设计**
   - 以 B400 RRF 为 baseline，比较是否需要 query/family router 或轻量 score fusion。
   - 只有当 no-training fusion 的上限明确不足时，再启动任何 Stage-C training 方案。

## B4 执行结果

B4 运行信息：

```text
session = ii42_qa_m7_stage2_b4_rrf_score_audit_v1
log = /home/huoju/leask/logs/ii42_qa_m7_stage2_b4_rrf_score_audit_v1.log
output root = /home/huoju/leask/runs/ii42-qa-m7-stage2-b4-rrf-score-audit-v1
finished = 2026-06-28T17:04:03+00:00
```

直接 unconditional score audit 结果：

| surface | budget | ranker | hit@20 | hit@50 | hit@100 | hit@200 | hit@400 | hit@800 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qa_heldout` | B200 | RRF (`bm25_scores`) | 0.901543 | 0.933437 | 0.952851 | 0.967412 | 0.967412 | 0.967412 |
| `qa_heldout` | B400 | RRF (`bm25_scores`) | 0.901543 | 0.933437 | 0.952851 | 0.969145 | 0.978159 | 0.978159 |
| `qa_heldout` | B800 | RRF (`bm25_scores`) | 0.901543 | 0.933437 | 0.952851 | 0.969145 | 0.979026 | 0.985093 |
| `mix_dev_fullold` | B200 | RRF (`bm25_scores`) | 0.938576 | 0.958061 | 0.969139 | 0.977547 | 0.977547 | 0.977547 |
| `mix_dev_fullold` | B400 | RRF (`bm25_scores`) | 0.938576 | 0.958061 | 0.969139 | 0.976855 | 0.983778 | 0.983778 |
| `mix_dev_fullold` | B800 | RRF (`bm25_scores`) | 0.938576 | 0.958061 | 0.969139 | 0.976855 | 0.985460 | 0.988823 |

结论：

- 对 top100 目标，B200/B400/B800 的 RRF hit@100 当前相同；这说明 top100 排序
  质量主要来自 multi-profile RRF，而不是更大 candidate budget 本身。
- 成本/速度暂不作为下一阶段决策门槛。2026-06-28 用户明确要求先追求最佳质量，
  达到质量上限后再考虑速度和成本。
- B400/B800 的价值是保留更高 pool hit@400/@800，适合作为后续 reranker、
  router 或 Stage-C 输入池，用来探索质量上限。
- 当前 Stage2 最强 no-training 路径是 `M6E top100 anchor + M7F/M7I best-rank fill +
  RRF score order`；但下一阶段不以 serving cost 为目标，而以 no-harm 和更高质量为目标。

## B6 执行结果

B6 运行信息：

```text
session = ii42_qa_m7_stage2_b6_family_noharm_audit_v1
log = /home/huoju/leask/logs/ii42_qa_m7_stage2_b6_family_noharm_audit_v1.log
output root = /home/huoju/leask/runs/ii42-qa-m7-stage2-b6-family-noharm-audit-v1
finished = 2026-06-28T18:18:40+00:00
```

B6 已写入独立报告：

```text
docs/research-reports/qa-m7-stage2-family-noharm-audit.zh.md
```

默认 RRF ranker，即 candidate root 中的 `bm25_scores`，相对 M6E full-corpus baseline
的 surface-level delta：

| surface | budget | delta@20 | delta@50 | delta@100 | delta@400 | delta@800 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `qa_heldout` | B200 | +0.009534 | +0.009187 | +0.010747 | -0.006760 | -0.013521 |
| `qa_heldout` | B400 | +0.009534 | +0.009187 | +0.010747 | +0.003987 | -0.002773 |
| `qa_heldout` | B800 | +0.009534 | +0.009187 | +0.010747 | +0.004854 | +0.004160 |
| `mix_dev_fullold` | B200 | +0.007319 | +0.006034 | +0.005045 | -0.004055 | -0.009001 |
| `mix_dev_fullold` | B400 | +0.007319 | +0.006034 | +0.005045 | +0.002176 | -0.002770 |
| `mix_dev_fullold` | B800 | +0.007319 | +0.006034 | +0.005045 | +0.003858 | +0.002275 |

结论：

- RRF 的 aggregate `hit@20/50/100` 增益稳定；B800 是当前质量上限探索的最好
  no-training 输入池，因为它同时保留 `hit@800` 正增益。
- RRF 不是 hard no-harm。默认 RRF 在 `mix_dev_fullold` 的
  `c6_continuity:nfcorpus` family 上稳定 `delta@100 = -0.014085`
  (`gain@100=2`, `loss@100=3`, `queries=71`)。
- `qa_heldout argument_failure:nfcorpus` 出现目标冲突：`delta@100 = +0.038961`，
  但 `delta@50 = -0.038961`。B7 不能只优化单一 aggregate top100。
- `dense_scores` 退化更多，只作为诊断对照，不作为默认 ranker。

## B7a 执行结果

B7a 运行信息：

```text
session = ii42_qa_m7_stage2_b7a_family_router_policy_v1
log = /home/huoju/leask/logs/ii42_qa_m7_stage2_b7a_family_router_policy_v1.log
output root = /home/huoju/leask/runs/ii42-qa-m7-stage2-b7a-family-router-policy-v1
finished = 2026-06-28T18:25:11+00:00
```

B7a 已写入独立报告：

```text
docs/research-reports/qa-m7-stage2-family-router-policy.zh.md
```

B7a 是 no-training policy simulation，直接使用 B6 family metrics 做 fallback/router
决策，因此是质量上限模拟，不是最终可部署 router。

B800 关键结果：

| surface | policy | candidate families | delta@20 | delta@50 | delta@100 | delta@800 | loss@100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qa_heldout` | always RRF | 11 | +0.009534 | +0.009187 | +0.010747 | +0.004160 | 14 |
| `qa_heldout` | guard 20/50/100 | 10 | +0.009187 | +0.009707 | +0.010227 | +0.004160 | 12 |
| `mix_dev_fullold` | always RRF | 16 | +0.007319 | +0.006034 | +0.005045 | +0.002275 | 24 |
| `mix_dev_fullold` | guard 20/50/100 | 13 | +0.007616 | +0.006231 | +0.005143 | +0.001879 | 18 |

结论：

- `family_delta_guard_20_50_100` 是当前最均衡的 no-training policy：基本保留
  aggregate top100 增益，同时降低 `loss@100`。
- 完全 `no_loss@100` policy 能把 `loss@100` 降到 0，但 aggregate 增益基本归零，
  不适合作为主线策略。
- B7a 支持继续做可泛化 router / score fusion；暂不启动 Stage-C training。

## B7b/B7c 执行结果

B7b/B7c 已写入独立报告：

```text
docs/research-reports/qa-m7-stage2-score-fusion-feature-audit.zh.md
```

B7b 运行信息：

```text
session = ii42_qa_m7_stage2_b7b_score_fusion_feature_v1
log = /home/huoju/leask/logs/ii42_qa_m7_stage2_b7b_score_fusion_feature_v1.log
output root = /home/huoju/leask/runs/ii42-qa-m7-stage2-b7b-score-fusion-feature-v1
finished = 2026-06-28T18:40:58+00:00
query feature rows = 47637
```

B7c 运行信息：

```text
session = ii42_qa_m7_stage2_b7c_feature_policy_sim_v1
log = /home/huoju/leask/logs/ii42_qa_m7_stage2_b7c_feature_policy_sim_v1.log
output root = /home/huoju/leask/runs/ii42-qa-m7-stage2-b7c-feature-policy-sim-v1
finished = 2026-06-28T18:45:10+00:00
policy summary rows = 66
```

B800 policy simulation 结果：

| surface | policy | use RRF | delta@20 | delta@50 | delta@100 | gain@100 | loss@100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qa_heldout` | always RRF | 1.000000 | +0.009534 | +0.009187 | +0.010747 | 76 | 14 |
| `qa_heldout` | B7a family guard upper bound | 0.986653 | +0.009187 | +0.009707 | +0.010227 | 71 | 12 |
| `qa_heldout` | `risk_combo_v1` | 0.857341 | +0.007800 | +0.009360 | +0.010227 | 69 | 10 |
| `mix_dev_fullold` | always RRF | 1.000000 | +0.007319 | +0.006034 | +0.005045 | 75 | 24 |
| `mix_dev_fullold` | B7a family guard upper bound | 0.941147 | +0.007616 | +0.006231 | +0.005143 | 70 | 18 |
| `mix_dev_fullold` | `risk_combo_v1` | 0.763106 | +0.006924 | +0.005737 | +0.005440 | 74 | 19 |

结论：

- R1 rankings 可以重建 profile overlap/support 特征；candidate root 本身不够，
  因为没有 profile-rank metadata。
- 简单可泛化规则能降低部分 `loss@100`，但不能完全复现 B7a family upper bound。
- `risk_combo_v1` 是当前最好的手写 feature policy，但它牺牲 `hit@20`，不适合作为
  最终策略。
- `always RRF` 仍是最强简单 aggregate baseline。下一步应设计 score calibration 或
  supervised objective，而不是直接部署手写 threshold。

## B8a/B8b 执行结果

B8a/B8b 已写入目标/切分设计报告：

```text
docs/research-reports/qa-m7-stage2-b8-objective-design.zh.md
```

B8 feature table 运行信息：

```text
session = ii42_qa_m7_stage2_b8_feature_table_v1
log = /home/huoju/leask/logs/ii42_qa_m7_stage2_b8_feature_table_v1.log
output root = /home/huoju/leask/runs/ii42-qa-m7-stage2-b8-feature-table-v1
finished = 2026-06-28T20:11:40+00:00
```

主要产物：

```text
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8-feature-table-v1/b8_candidate_feature_table.tsv.gz
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8-feature-table-v1/b8_candidate_feature_table_sample.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8-feature-table-v1/b8_feature_table_schema.json
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8-feature-table-v1/b8_query_split_manifest.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8-feature-table-v1/b8_query_split_manifest_balanced.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8-feature-table-v1/b8_family_balanced_fold_assignment.tsv
```

Feature table 规模：

| surface | queries | candidate rows | positive labels |
| --- | ---: | ---: | ---: |
| `qa_heldout` | 5769 | 4615200 | 8777 |
| `mix_dev_fullold` | 10110 | 8088000 | 14870 |
| total | 15879 | 12703200 | 23647 |

Query-hash split：

| surface | train | val | test |
| --- | ---: | ---: | ---: |
| `qa_heldout` | 4618 | 587 | 564 |
| `mix_dev_fullold` | 8021 | 1048 | 1041 |

Balanced family fold：

| surface | fold0 | fold1 | fold2 | fold3 | fold4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `qa_heldout` | 2244 | 1936 | 595 | 559 | 435 |
| `mix_dev_fullold` | 2662 | 2221 | 1747 | 1744 | 1736 |

结论：

- B8a/B8b 已完成训练前必要输入：B800 per-doc feature table、schema、query-hash split、
  balanced family-heldout manifest。
- `family_audit_only` 与 qrels-derived target 字段只允许用于 target/split/audit，
  不能作为部署 feature。
- `qa_heldout` family 数少且 family 大小不均，family-heldout fold 不可能完全均衡；
  后续报告必须同时看 query-hash、family-heldout 和 cross-surface。

更新后的下一步：

1. **B8c: no-training calibrated fusion smoke**
   - 读取 B8 feature table 和 split manifest。
   - 先做 rank/RRF/score 的小规模 calibration 或 grid，不训练深模型。
   - 验收：是否能在 val/test 上超过 always-RRF，且降低 `loss@100`。

2. **B8d: Stage-C / reranker training proposal**
   - 只有当 B8c 仍不能接近质量上限时，再写训练 proposal 和 runner。
   - 暂不做 serving cost audit；速度和成本在质量达到阶段上限后再评估。

## B8c 执行结果

B8c 已完成 no-training calibrated fusion smoke；没有启动训练。

运行信息：

```text
session = ii42_qa_m7_stage2_b8c_calibrated_fusion_smoke_v1
log = /home/huoju/leask/logs/ii42_qa_m7_stage2_b8c_calibrated_fusion_smoke_v1.log
output root = /home/huoju/leask/runs/ii42-qa-m7-stage2-b8c-calibrated-fusion-smoke-v1
finished = 2026-06-28T20:35:46+00:00
```

产物：

```text
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8c-calibrated-fusion-smoke-v1/calibrated_fusion_smoke_summary.json
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8c-calibrated-fusion-smoke-v1/calibrated_fusion_smoke_summary.md
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8c-calibrated-fusion-smoke-v1/calibrated_fusion_policy_summary.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8c-calibrated-fusion-smoke-v1/calibrated_fusion_selection.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8c-calibrated-fusion-smoke-v1/calibrated_fusion_family_summary.tsv
```

独立报告：

```text
docs/research-reports/qa-m7-stage2-b8c-calibrated-fusion-smoke.zh.md
```

关键结果：

| surface | policy | hit@20 | hit@50 | hit@100 | delta@100 | gain@100 | loss@100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qa_heldout` | RRF | 0.901543 | 0.933437 | 0.952851 | +0.010747 | 76 | 14 |
| `qa_heldout` | `rrf_anchor100_2` | 0.902063 | 0.933437 | 0.953198 | +0.011094 | 72 | 8 |
| `mix_dev_fullold` | RRF | 0.938576 | 0.958061 | 0.969139 | +0.005045 | 75 | 24 |
| `mix_dev_fullold` | `rrf_expansion_025` | 0.938279 | 0.958061 | 0.969139 | +0.005045 | 79 | 28 |

判断：

- B8c 未找到稳健替代 always-RRF 的单一 no-training policy。
- `qa_heldout` 的 `rrf_anchor100_2` 全量更好且 loss 更少，但 query-hash
  val/test 的 `hit@100` 不超过 RRF，不能 promotion。
- `mix_dev_fullold` 上 selected policy 不超过 RRF，且 all `loss@100` 更高。
- always-RRF 继续作为 no-training baseline；B8c 支持进入 B8d supervised reranker
  proposal。

## B8d proposal

B8d 训练提案已写入：

```text
docs/research-reports/qa-m7-stage2-b8d-reranker-training-proposal.zh.md
```

## B8d1 执行结果

B8d1 pairwise linear supervised ranker smoke 已完成；没有触碰 checkpoint。

运行信息：

```text
session = ii42_qa_m7_stage2_b8d_supervised_ranker_smoke_v1
log = /home/huoju/leask/logs/ii42_qa_m7_stage2_b8d_supervised_ranker_smoke_v1.log
output root = /home/huoju/leask/runs/ii42-qa-m7-stage2-b8d-supervised-ranker-smoke-v1
finished = 2026-06-28T22:01:09+00:00
```

独立报告：

```text
docs/research-reports/qa-m7-stage2-b8d-supervised-ranker-smoke.zh.md
```

关键结果：

| surface | selected policy | eval | delta vs RRF@20 | delta vs RRF@50 | delta vs RRF@100 | loss vs RRF@100 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `mix_dev_fullold` | `qa_heldout_pairwise_rrf_blend_0p25` | train | +0.000000 | +0.000374 | +0.000125 | 0 |
| `mix_dev_fullold` | `qa_heldout_pairwise_rrf_blend_0p25` | val | +0.000000 | +0.000000 | -0.000954 | 1 |
| `mix_dev_fullold` | `qa_heldout_pairwise_rrf_blend_0p25` | test | +0.000000 | +0.002882 | +0.000000 | 0 |
| `qa_heldout` | `mix_dev_fullold_pairwise_rrf_blend_1p0` | train | +0.000217 | -0.001083 | +0.001299 | 10 |
| `qa_heldout` | `mix_dev_fullold_pairwise_rrf_blend_1p0` | val | +0.000000 | +0.001704 | -0.001704 | 1 |
| `qa_heldout` | `mix_dev_fullold_pairwise_rrf_blend_1p0` | test | +0.000000 | -0.001773 | -0.001773 | 3 |

判断：

- B8d1 没有通过 RRF-relative promotion gate。
- 线性 feature-only ranker 在 train 上有微小信号，但 val/test 和 family-heldout 不稳。
- always-RRF 继续作为当前 no-training baseline。

## B9 执行结果

B9 mechanism / error transition audit 已完成；没有训练，没有触碰 checkpoint。

运行信息：

```text
session = ii42_qa_m7_stage2_b9_transition_audit_v1
log = /home/huoju/leask/logs/ii42_qa_m7_stage2_b9_transition_audit_v1.log
output root = /home/huoju/leask/runs/ii42-qa-m7-stage2-b9-transition-audit-v1
started = 2026-06-29T00:38:59+00:00
finished = 2026-06-29T00:45:25+00:00
queries = 15879
candidate rows = 12703200
```

独立报告：

```text
docs/research-reports/qa-m7-stage2-b9-transition-audit.zh.md
```

关键产物：

```text
/home/huoju/leask/runs/ii42-qa-m7-stage2-b9-transition-audit-v1/b9_transition_audit_summary.json
/home/huoju/leask/runs/ii42-qa-m7-stage2-b9-transition-audit-v1/b9_query_transition_table.tsv
/home/huoju/leask/runs/ii42-qa-m7-stage2-b9-transition-audit-v1/b9_transition_examples.jsonl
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

- B8c/B8d 只影响少数 top100 边界样本，不能解释 B800 pool 里仍未转化的 headroom。
- B8d 在 `qa_heldout` all-query 上有微弱正数，但 query-hash val/test 仍为负，
  不可 promotion。
- `mix_dev_fullold` 上 B8d top100 净增益为 0。
- 不应继续做浅层 rank/score/support blend 调参。
- B9 当时指向 B10a richer evidence feature audit；B10a 现已完成，结果见下文。

## Stage2 总结与下一步

整理后的总报告：

```text
docs/research-reports/qa-m7-stage2-summary-next-plan.zh.md
```

## B10a 执行结果

B10a richer atom/evidence feature audit 已完成；没有训练，没有触碰 checkpoint。

运行信息：

```text
session = ii42_qa_m7_stage2_b10a_atom_evidence_audit_v1
log = /home/huoju/leask/logs/ii42_qa_m7_stage2_b10a_atom_evidence_audit_v1.log
output root = /home/huoju/leask/runs/ii42-qa-m7-stage2-b10a-atom-evidence-audit-v1
started = 2026-06-29T05:16:06+00:00
finished = 2026-06-29T05:21:33+00:00
```

独立报告：

```text
docs/research-reports/qa-m7-stage2-b10a-atom-evidence-audit.zh.md
```

Scope：

| surface | headroom queries | candidate rows | positives | unique docs |
| --- | ---: | ---: | ---: | ---: |
| `qa_heldout` | 186 | 148,800 | 198 | 15,859 |
| `mix_dev_fullold` | 199 | 159,200 | 278 | 92,615 |

关键结果：

| surface | strongest feature-only signal | hit@20 | hit@50 | hit@100 |
| --- | --- | ---: | ---: | ---: |
| `qa_heldout` | lexical_query_coverage | 0.123656 | 0.225806 | 0.322581 |
| `mix_dev_fullold` | lexical_query_coverage | 0.331658 | 0.477387 | 0.592965 |

判断：

- RRF miss 的 B800 positives 确实有可学习的 richer evidence signal。
- Raw sparse-dot / atom overlap 单独排序不够强，不应 promotion。
- `atom_top1_contrib_share_max` 在 positive vs top false pair-diff 中很强，适合作为
  listwise/local reranker feature。
- B10a 支持继续做 B10b constrained feature/listwise reranker smoke，但不支持直接启动
  重型 Stage-C 训练。

后续建议：

1. **B10b: Constrained Feature/Listwise Reranker Smoke**
   - 合并 B8 rank/support features 与 B10a richer evidence features。
   - 以 always-RRF 为 baseline，加入 RRF-relative no-harm penalty。
   - 同时报 hit@20/hit@50/hit@100、gain/loss、query-hash split、family fold。
2. **B10c: Control-Set Evidence / No-Harm Audit**
   - 只有 B10b 显示可取回上界后，再扩展到 RRF-hit control queries。
   - 验证 lexical/evidence rerank 是否会伤害已有 RRF top100 hits。
   - 继续以质量优先，不做 serving cost/speed audit。

## B10b 执行结果

B10b constrained feature/listwise reranker smoke 已完成；没有训练或修改 checkpoint。

运行信息：

```text
session = ii42_qa_m7_stage2_b10b_constrained_feature_reranker_v1
log = /home/huoju/leask/logs/ii42_qa_m7_stage2_b10b_constrained_feature_reranker_v1.log
output root = /home/huoju/leask/runs/ii42-qa-m7-stage2-b10b-constrained-feature-reranker-v1
started = 2026-06-29T06:00:47+00:00
finished = 2026-06-29T06:03:24+00:00
```

独立报告：

```text
docs/research-reports/qa-m7-stage2-b10b-constrained-feature-reranker.zh.md
```

关键结果：

| surface | train-selected policy | headroom hit@20 | headroom hit@50 | headroom hit@100 |
| --- | --- | ---: | ---: | ---: |
| `qa_heldout` | `feature_lexical_query_coverage` | 0.123656 | 0.225806 | 0.322581 |
| `mix_dev_fullold` | `feature_lexical_query_coverage` | 0.331658 | 0.477387 | 0.592965 |

Best supervised pairwise policy 没有超过 lexical coverage：

| surface | best supervised policy | hit@20 | hit@50 | hit@100 |
| --- | --- | ---: | ---: | ---: |
| `qa_heldout` | `global_full_pairwise_rrf_blend_0p01` | 0.026882 | 0.096774 | 0.198925 |
| `mix_dev_fullold` | `mix_dev_fullold_full_pairwise_rrf_blend_0p01` | 0.135678 | 0.261307 | 0.376884 |

Oracle-gated all-query upper bound：

| surface | RRF hit@100 | oracle-gated hit@100 | delta@100 | gain@100 | loss@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `qa_heldout` | 0.952851 | 0.963252 | +0.010400 | 60 | 0 |
| `mix_dev_fullold` | 0.969139 | 0.980811 | +0.011672 | 118 | 0 |

判断：

- B10b 作为诊断实验通过：B800 headroom 内存在约 +1.0pp 到 +1.2pp top100 上界。
- B10b 作为 promotion 实验不通过：监督 pairwise/listwise 没有超过
  `lexical_query_coverage`。
- Oracle gate 使用 B9/B10a label-derived headroom 集合，不能作为可部署 no-harm 证据。
- 后续已做 B10c control-set evidence/no-harm audit，继续否决全局 rerank。

## B10c 执行结果

B10c control-set evidence/no-harm audit 已完成；没有训练或修改 checkpoint。

运行信息：

```text
session = ii42_qa_m7_stage2_b10c_control_evidence_noharm_v1
log = /home/huoju/leask/logs/ii42_qa_m7_stage2_b10c_control_evidence_noharm_v1.log
output root = /home/huoju/leask/runs/ii42-qa-m7-stage2-b10c-control-evidence-noharm-v1
started = 2026-06-29T06:20:46+00:00
finished = 2026-06-29T06:34:31+00:00
```

独立报告：

```text
docs/research-reports/qa-m7-stage2-b10c-control-evidence-noharm.zh.md
```

Scope：

| surface | cohort | queries | candidate rows | positives |
| --- | --- | ---: | ---: | ---: |
| `qa_heldout` | headroom | 186 | 148,800 | 198 |
| `qa_heldout` | RRF boundary 51-100 | 112 | 89,600 | 126 |
| `qa_heldout` | RRF-hit control | 400 | 320,000 | 1,837 |
| `mix_dev_fullold` | headroom | 199 | 159,200 | 278 |
| `mix_dev_fullold` | RRF boundary 51-100 | 112 | 89,600 | 171 |
| `mix_dev_fullold` | RRF-hit control | 400 | 320,000 | 1,465 |

`lexical_query_coverage` no-harm 结果：

| surface | cohort | hit@100 | gain@100 vs RRF | loss@100 vs RRF |
| --- | --- | ---: | ---: | ---: |
| `qa_heldout` | headroom | 0.322581 | 60 | 0 |
| `qa_heldout` | RRF-hit control | 0.895000 | 0 | 42 |
| `qa_heldout` | RRF boundary 51-100 | 0.589286 | 0 | 46 |
| `mix_dev_fullold` | headroom | 0.592965 | 118 | 0 |
| `mix_dev_fullold` | RRF-hit control | 0.930000 | 0 | 28 |
| `mix_dev_fullold` | RRF boundary 51-100 | 0.785714 | 0 | 24 |

判断：

- B10c 通过 control-set audit 的执行验收。
- B10c 明确否决全局 lexical/evidence rerank：control loss 真实存在，尤其是
  RRF rank 51-100 boundary queries。
- `atom_sparse_dot_max` / `m7i_sparse_dot` 对普通 RRF-hit control 更安全，但 boundary
  hit 仍有明显 loss，且 headroom gain 小。
- 如果未来恢复 reranking，应先做 B10d leakage-safe query gate smoke；如果 gate 不能
  压低 control loss，则停止 reranker 方向。
- 当前已暂时放弃 reranking，且 cost/speed 仍然后置；因此 B10d 不作为立即执行项。
- 当前下一步应转为 M8A quality-only base retriever proposal：把 B9/B10 的 headroom
  诊断转化为训练数据/目标函数设计，而不是 serving-time rerank policy。

## 验收标准

- 不启动新训练，不删除 checkpoint，不修改远端分支。
- 长时间 full-corpus eval 通过 tmux detached session 运行，并记录 command、output root、
  log path、session。
- 产出文件：
  - `scripts/research_sae_qa_m7_full_corpus_sae_rankings.py`
  - `scripts/research_sae_qa_m7_rankings_audit.py`
  - `scripts/run_qa_m7_stage2_full_corpus_rankings_gpu0_remote.sh`
  - `/home/huoju/leask/runs/ii42-qa-m7-stage2-full-corpus-union-audit-v1/audit/qa_m7_stage2_union_audit_summary.json`
  - `/home/huoju/leask/runs/ii42-qa-m7-stage2-full-corpus-union-audit-v1/audit/qa_m7_stage2_union_audit.md`

## 当前执行状态

- R0: done
- R1: done
  - session: `ii42_qa_m7_stage2_full_corpus_union_audit_gpu0_v1`
  - log: `/home/huoju/leask/logs/ii42_qa_m7_stage2_full_corpus_union_audit_gpu0_v1.log`
  - output root: `/home/huoju/leask/runs/ii42-qa-m7-stage2-full-corpus-union-audit-v1`
  - started: 2026-06-28T15:18:36+00:00
  - finished: 2026-06-28T15:46:02+00:00
  - note: initial M110 run was stopped because BM25/dense controls were not needed for
    the Stage2 SAE union audit; rerun uses the SAE-only wrapper.
- R2: done
- R3: done; branch = budgeted union + Stage-C atom-only smoke
- R4: deferred until B2/B3 results
- B1: done; budgeted candidate roots written for B200/B400/B800
- B2: done; B400 selected as smoke budget
- B3: done; atom-only not sufficient, RRF/fusion path preferred
- B4: done; RRF direct score audit complete, cost/speed decision deferred
- B5: done; standalone no-training baseline report written to
  `docs/research-reports/qa-m7-stage2-budgeted-rrf-baseline.zh.md`
- B6: done; standalone family no-harm report written to
  `docs/research-reports/qa-m7-stage2-family-noharm-audit.zh.md`
- B7a: done; standalone family router policy report written to
  `docs/research-reports/qa-m7-stage2-family-router-policy.zh.md`
- B7b: done; score-fusion feature audit written to
  `docs/research-reports/qa-m7-stage2-score-fusion-feature-audit.zh.md`
- B7c: done; no-training feature policy simulation included in B7b report
- B8a: done; B800 supervised/calibrated feature table written
- B8b: done; query-hash and balanced family-heldout split manifests written
- B8c: done; no-training calibrated fusion smoke complete, not promoted
- B8d: done; pairwise linear supervised ranker smoke complete, not promoted
- B9: done; mechanism / error transition audit complete, not a promotion experiment
- B10a: done; richer atom/evidence feature audit complete
- B10b: done; constrained feature/listwise reranker smoke complete, not promoted
- B10c: done; control-set evidence / no-harm audit complete, global rerank rejected
- B10d: deferred; only needed if reranking direction is resumed
- M8A: next proposal; quality-only base retriever data/objective plan, no rerank and no cost/speed
