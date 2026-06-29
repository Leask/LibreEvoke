# QA M7 Stage2 Budgeted RRF Baseline

日期：2026-06-28

## 结论

`M6E step4000` 仍是单 checkpoint anchor；本报告不是 checkpoint promotion。

Stage2 的新结论是：`M6E + M7F + M7I` 可以组成有效的 multi-profile
candidate/rank pipeline。当前最强 no-training 路径是：

```text
M6E top100 anchor
+ M6E/M7F/M7I best-rank fill
+ RRF score order
```

推荐保留三个预算点用于质量探索：

- `B200 RRF`: 已观察到的 no-training top100 baseline，hit@100 与 B400/B800 相同。
- `B400 RRF`: reranker / Stage-C 输入池，保留更高 hit@400 pool coverage。
- `B800 RRF`: 深层 recall 上限探针，保留更高 hit@800 pool coverage。

2026-06-28 决策更新：暂不优先做速度/成本审计。下一阶段先追求最佳质量；
速度和成本在质量达到阶段上限后再考虑。

## 输入

Checkpoints：

```text
M6E = /home/huoju/leask/runs/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt
M7F = /home/huoju/leask/runs/ii42-qa-m7f-anchor-union-q192d384-fromzero-b10000-v1/bm25sae_stagea_step5000.pt
M7I = /home/huoju/leask/runs/ii42-qa-m7i-familyguard-q192d384-fromzero-b10000-v1/bm25sae_stagea_step10000.pt
```

Full-corpus rankings：

```text
/home/huoju/leask/runs/ii42-qa-m7-stage2-full-corpus-union-audit-v1/rankings
```

Budgeted candidate roots：

```text
/home/huoju/leask/runs/ii42-qa-m7-stage2-budgeted-union-v1/candidate_roots
```

Direct RRF audit：

```text
/home/huoju/leask/runs/ii42-qa-m7-stage2-b4-rrf-score-audit-v1/candidate_score_audit_summary.json
/home/huoju/leask/runs/ii42-qa-m7-stage2-b4-rrf-score-audit-v1/candidate_score_audit_summary.md
```

## Direct RRF Metrics

`bm25_scores` 在这些 candidate roots 中是 budgeted union RRF score，不是真 BM25。

| surface | budget | hit@20 | hit@50 | hit@100 | hit@200 | hit@400 | hit@800 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qa_heldout` | B200 RRF | 0.901543 | 0.933437 | 0.952851 | 0.967412 | 0.967412 | 0.967412 |
| `qa_heldout` | B400 RRF | 0.901543 | 0.933437 | 0.952851 | 0.969145 | 0.978159 | 0.978159 |
| `qa_heldout` | B800 RRF | 0.901543 | 0.933437 | 0.952851 | 0.969145 | 0.979026 | 0.985093 |
| `mix_dev_fullold` | B200 RRF | 0.938576 | 0.958061 | 0.969139 | 0.977547 | 0.977547 | 0.977547 |
| `mix_dev_fullold` | B400 RRF | 0.938576 | 0.958061 | 0.969139 | 0.976855 | 0.983778 | 0.983778 |
| `mix_dev_fullold` | B800 RRF | 0.938576 | 0.958061 | 0.969139 | 0.976855 | 0.985460 | 0.988823 |

For comparison, M6E single-profile full-corpus top100 was:

```text
qa_heldout:      0.942104
mix_dev_fullold: 0.964095
```

Therefore B200 RRF improves top100 by:

```text
qa_heldout:      +0.010747
mix_dev_fullold: +0.005044
```

## Atom-Only Smoke

B3 evaluated M6E/M7F/M7I checkpoints on B400 candidate roots with `sae_model`.
The existing candidate-root loader drops rows where the pool misses the positive,
so unconditional values below are `pool_hit@400 * conditional_hit`.

| surface | best atom-only uncond hit@20 | best atom-only uncond hit@100 | B400 RRF hit@20 | B400 RRF hit@100 |
| --- | ---: | ---: | ---: | ---: |
| `qa_heldout` | 0.877102 | 0.938811 | 0.901543 | 0.952851 |
| `mix_dev_fullold` | 0.925519 | 0.962512 | 0.938576 | 0.969139 |

Pure atom-only rerank does not convert the B400 pool gains into better top100.
The no-training RRF score is currently stronger.

## Family No-Harm Audit

B6 family-level paired audit:

```text
/home/huoju/leask/runs/ii42-qa-m7-stage2-b6-family-noharm-audit-v1/family_noharm_audit_summary.json
/home/huoju/leask/runs/ii42-qa-m7-stage2-b6-family-noharm-audit-v1/family_noharm_audit_summary.md
docs/research-reports/qa-m7-stage2-family-noharm-audit.zh.md
```

Default RRF (`bm25_scores`) relative to M6E full-corpus baseline:

| surface | budget | delta@20 | delta@50 | delta@100 | delta@400 | delta@800 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `qa_heldout` | B200 | +0.009534 | +0.009187 | +0.010747 | -0.006760 | -0.013521 |
| `qa_heldout` | B400 | +0.009534 | +0.009187 | +0.010747 | +0.003987 | -0.002773 |
| `qa_heldout` | B800 | +0.009534 | +0.009187 | +0.010747 | +0.004854 | +0.004160 |
| `mix_dev_fullold` | B200 | +0.007319 | +0.006034 | +0.005045 | -0.004055 | -0.009001 |
| `mix_dev_fullold` | B400 | +0.007319 | +0.006034 | +0.005045 | +0.002176 | -0.002770 |
| `mix_dev_fullold` | B800 | +0.007319 | +0.006034 | +0.005045 | +0.003858 | +0.002275 |

Interpretation:

- B800 is the best quality-probing pool among the current no-training budgets.
- Default RRF improves aggregate `hit@20/50/100`, but it is not hard no-harm.
- The stable default-RRF `hit@100` risk is
  `mix_dev_fullold c6_continuity:nfcorpus`: `delta@100=-0.014085`,
  `gain@100=2`, `loss@100=3`, `queries=71`.
- B7 should test family guard/router policies before any new supervised Stage-C training.

## Family Router Policy Audit

B7a no-training policy simulation:

```text
/home/huoju/leask/runs/ii42-qa-m7-stage2-b7a-family-router-policy-v1/policy_audit_summary.json
/home/huoju/leask/runs/ii42-qa-m7-stage2-b7a-family-router-policy-v1/policy_audit_summary.md
docs/research-reports/qa-m7-stage2-family-router-policy.zh.md
```

B800 comparison:

| surface | policy | delta@20 | delta@50 | delta@100 | delta@800 | loss@100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `qa_heldout` | always RRF | +0.009534 | +0.009187 | +0.010747 | +0.004160 | 14 |
| `qa_heldout` | guard 20/50/100 | +0.009187 | +0.009707 | +0.010227 | +0.004160 | 12 |
| `mix_dev_fullold` | always RRF | +0.007319 | +0.006034 | +0.005045 | +0.002275 | 24 |
| `mix_dev_fullold` | guard 20/50/100 | +0.007616 | +0.006231 | +0.005143 | +0.001879 | 18 |

`family_delta_guard_20_50_100` is the best current no-training policy simulation:
it preserves most aggregate top100 gain and reduces top100 losses. Because it uses eval
family labels directly, it should be treated as an upper-bound target for a later
generalizable router or score-fusion policy.

## Score-Fusion Feature Audit

B7b/B7c no-training feature audit:

```text
/home/huoju/leask/runs/ii42-qa-m7-stage2-b7b-score-fusion-feature-v1/score_fusion_feature_audit_summary.json
/home/huoju/leask/runs/ii42-qa-m7-stage2-b7c-feature-policy-sim-v1/feature_policy_sim_summary.json
docs/research-reports/qa-m7-stage2-score-fusion-feature-audit.zh.md
```

The candidate roots do not contain profile-rank metadata, so B7b reconstructs features
from R1 full-corpus rankings. Simple deployable feature policies reduce some top100 losses,
but they do not fully match the B7a family-label upper bound.

B800 comparison:

| surface | policy | delta@20 | delta@50 | delta@100 | gain@100 | loss@100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `qa_heldout` | always RRF | +0.009534 | +0.009187 | +0.010747 | 76 | 14 |
| `qa_heldout` | B7a family upper bound | +0.009187 | +0.009707 | +0.010227 | 71 | 12 |
| `qa_heldout` | `risk_combo_v1` | +0.007800 | +0.009360 | +0.010227 | 69 | 10 |
| `mix_dev_fullold` | always RRF | +0.007319 | +0.006034 | +0.005045 | 75 | 24 |
| `mix_dev_fullold` | B7a family upper bound | +0.007616 | +0.006231 | +0.005143 | 70 | 18 |
| `mix_dev_fullold` | `risk_combo_v1` | +0.006924 | +0.005737 | +0.005440 | 74 | 19 |

Interpretation:

- `risk_combo_v1` is useful as a diagnostic lower bound, not a final router.
- Always-RRF remains the strongest simple aggregate baseline.
- The next quality step is calibrated score fusion or supervised objective design with
  heldout validation, not more hand-written thresholds.

## B8c Calibrated Fusion Smoke

B8c no-training calibrated fusion smoke:

```text
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8c-calibrated-fusion-smoke-v1/calibrated_fusion_smoke_summary.json
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8c-calibrated-fusion-smoke-v1/calibrated_fusion_policy_summary.tsv
docs/research-reports/qa-m7-stage2-b8c-calibrated-fusion-smoke.zh.md
```

It evaluated fixed rank/RRF/score/support policies over the B800 feature table.
No training was performed.

Key all-query comparison:

| surface | policy | hit@20 | hit@50 | hit@100 | delta@100 | gain@100 | loss@100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qa_heldout` | RRF | 0.901543 | 0.933437 | 0.952851 | +0.010747 | 76 | 14 |
| `qa_heldout` | `rrf_anchor100_2` | 0.902063 | 0.933437 | 0.953198 | +0.011094 | 72 | 8 |
| `mix_dev_fullold` | RRF | 0.938576 | 0.958061 | 0.969139 | +0.005045 | 75 | 24 |
| `mix_dev_fullold` | `rrf_expansion_025` | 0.938279 | 0.958061 | 0.969139 | +0.005045 | 79 | 28 |

Interpretation:

- B8c found a useful `qa_heldout` M6E-retention signal, but it was not robust enough
  across query-hash val/test to replace RRF.
- `mix_dev_fullold` did not get a better calibrated policy; selected policy increased
  `loss@100`.
- Therefore B8c does not change the no-training baseline: always-RRF remains the
  reference baseline for future B8d supervised reranker work.

## B8d1 Supervised Ranker Smoke

B8d1 pairwise linear supervised ranker smoke:

```text
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8d-supervised-ranker-smoke-v1/supervised_ranker_smoke_summary.json
/home/huoju/leask/runs/ii42-qa-m7-stage2-b8d-supervised-ranker-smoke-v1/supervised_ranker_policy_summary.tsv
docs/research-reports/qa-m7-stage2-b8d-supervised-ranker-smoke.zh.md
```

It trained lightweight pairwise linear rankers over the B800 feature table. No checkpoint
was touched.

Query-hash selected policies:

| surface | selected policy | eval | delta vs RRF@20 | delta vs RRF@50 | delta vs RRF@100 | loss vs RRF@100 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `mix_dev_fullold` | `qa_heldout_pairwise_rrf_blend_0p25` | train | +0.000000 | +0.000374 | +0.000125 | 0 |
| `mix_dev_fullold` | `qa_heldout_pairwise_rrf_blend_0p25` | val | +0.000000 | +0.000000 | -0.000954 | 1 |
| `mix_dev_fullold` | `qa_heldout_pairwise_rrf_blend_0p25` | test | +0.000000 | +0.002882 | +0.000000 | 0 |
| `qa_heldout` | `mix_dev_fullold_pairwise_rrf_blend_1p0` | train | +0.000217 | -0.001083 | +0.001299 | 10 |
| `qa_heldout` | `mix_dev_fullold_pairwise_rrf_blend_1p0` | val | +0.000000 | +0.001704 | -0.001704 | 1 |
| `qa_heldout` | `mix_dev_fullold_pairwise_rrf_blend_1p0` | test | +0.000000 | -0.001773 | -0.001773 | 3 |

Interpretation:

- Train-set gains are tiny and do not hold on both val/test surfaces.
- Family-heldout still has negative folds.
- B8d1 does not change the baseline: always-RRF remains the reference.

## Recommendation

1. Treat `B200/B400/B800 RRF` as quality exploration baselines, not a cost decision.
2. Use B800 first for quality probing; use B400 only when later cost/speed constraints matter.
3. Do not promote M7F/M7I as standalone checkpoints.
4. B8c calibrated fusion did not produce a robust replacement for RRF; do not promote
   B8c selected policies as the new baseline.
5. B8d1 pairwise linear supervised ranker also failed the RRF-relative promotion gate.
6. Use B7b/B7c/B8c/B8d1 as evidence that rank/score/support feature-only policies are
   not enough.
7. B9 mechanism / error transition audit is complete and confirms that shallow
   feature-only blending is not enough.
8. Defer serving-speed and cost audit until the best quality path is identified.
9. The next quality step is B10a richer evidence feature audit over RRF miss / B800
   positive-headroom queries.

## B9 Transition Audit

B9 report:

```text
docs/research-reports/qa-m7-stage2-b9-transition-audit.zh.md
/home/huoju/leask/runs/ii42-qa-m7-stage2-b9-transition-audit-v1/b9_transition_audit_summary.json
```

Surface summary:

| surface | M6E@100 | RRF@100 | B8c@100 | B8d@100 | RRF vs M6E | B8c vs RRF | B8d vs RRF | RRF miss but B800 has positive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qa_heldout` | 0.942104 | 0.952851 | 0.953198 | 0.953545 | +0.010747 | +0.000347 | +0.000693 | 186 |
| `mix_dev_fullold` | 0.964095 | 0.969139 | 0.969139 | 0.969139 | +0.005045 | +0.000000 | +0.000000 | 199 |

Interpretation:

- Always-RRF remains the baseline.
- B8c/B8d move only a small number of top100 boundary cases.
- There is still meaningful B800 headroom after RRF, but it needs richer query-doc
  evidence features rather than more rank/score/support blend tuning.
