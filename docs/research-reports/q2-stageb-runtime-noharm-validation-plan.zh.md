# Q2 Stage-B Runtime / Noharm Validation Plan

更新日期：2026-06-23

## 目标

下一步不是继续训练，而是验证冻结交付包在部署侧是否该采用：

```text
quality profile = q2_stageb_current      # B5 step1500
safe/cost profile = q2_stageb_safe       # B2 step6000
diagnostic = q2_stageb_official_diag     # B5 step2500
```

如果 B5 step1500 的成本超预算且质量收益不足，则 deployment default 应切到 B2
step6000，B5 step1500 保留为 quality-mode profile。

## Gate A：Runtime

对比对象：B5 step1500 vs B2 step6000。

必看指标：

- latency proxy
- postings touched
- candidate docs opened
- index size
- query active atom count
- doc active atom count
- top1% postings contribution

验收判断：

- B5 成本可接受：保留 B5 为 default quality profile。
- B5 成本不可接受且质量收益不足：B2 作为 deployment default，B5 作为 quality-mode。
- 如果两者各有优势：保留双 profile，不强行单点选择。

## Gate B：Noharm

至少覆盖：

- already_good@10
- already_good@20
- already_good@100
- first_positive_top20
- first_positive_top100
- oldpos_all
- oldpos_injected
- TREC g0/g01
- CN-T0 / entity-confusion / broad-topic stress

注意：旧 probe 已明确要求最终 promotion 必须通过 full-corpus quality、noharm、
domain robustness、pseudo/CN-T0、postings/cost gate。probe 本身不能单独支持
checkpoint promotion。

## Gate C：Official Sparse

B5 step1500 在 official sparse 上是 mixed，必须分域写清：

- 哪些域 B5 赢；
- 哪些域 B2 更安全；
- 是否存在 SciFact top-rank regression；
- 是否存在 nfcorpus / webis-style 反例域风险。

BM25 latent 路线不能作为 ungated global replacement。nfcorpus、webis 等反例域
需要 fallback 或 gate。

## Gate D：Cost Frontier

不要强行只选一个 checkpoint。更合理的交付形态是：

```text
quality profile:
  B5 step1500

safe/cost profile:
  B2 step6000
```

这符合历史 cost/fanout 结论：产品工程需要 tunable cost frontier，不是单点追最高质量。

## 明确不做

本阶段不启动：

- B13/B14/B15
- B8/B9
- B16 pseudo-pair training
- oldpos positive-only repair
- soup grid
- B5 longer continuation
- TREC overlay
- mined-hard overlay
- BM25 noharm loss
- teacher-KL / dense-KL / reconstruction / complement

## 如果要追更高上限

如果目标从“当前主候选交付”切到“下一代更强模型”，应另开 Q3，而不是继续在 B5
上小修。

Q3-A：更好的真实 pair root

- 只使用 official judged negatives、graded qrels、manual adjudicated hard negatives、
  query-disjoint split。
- 目标集中在 SciFact top-rank、oldpos gap、entity-confusion。
- 不使用 LLM pseudo negative 直接当 qrel，不使用 `candidate_k=2` placeholder root，
  不把 unjudged blocker 当 negative。

Q3-B：score-policy / deployment gate

- quality profile = B5 step1500
- safe profile = B2 step6000
- diagnostic = B5 step2500
- 如必须自动选择，先做可审计、少规则 gate，不做复杂 domain router。

## 输出要求

validation 完成后应生成：

```text
docs/research-reports/q2-stageb-runtime-noharm-validation-report.zh.md
docs/research-reports/q2-stageb-runtime-noharm-validation.json
```

报告必须明确是否维持 B5 为 default、是否切 B2 为 default、是否保留双 profile，
以及哪些 gate 是 pass / mixed / fail。
