# Stage-D1 Stage4 Results

## Run Summary

Stage4 followed `docs/stage-d-1-plan-stage4.md`:

1. Cleaned failed/obsolete checkpoint files from prior Stage3 runs.
2. Ran fine-grained D0-D7 interpolation sweep.
3. Implemented and ran D12 intruder-aware noharm training.
4. Cleaned failed Stage4/D12 checkpoint files after reports were written.

Important output paths:

```text
/home/huoju/leask/runs/ii42-m160a-stage-d1-stage4-v1/_report/stage_d_summary.md
/home/huoju/leask/runs/ii42-m160a-stage-d1-stage4-v1/_report/stage_d_summary.json
/home/huoju/leask/runs/ii42-m160a-stage-d1-d12-v1/_report/stage_d_summary.md
/home/huoju/leask/runs/ii42-m160a-stage-d1-d12-v1/_report/stage_d_summary.json
```

## Cleanup

Removed obsolete Stage3 checkpoint files:

```text
D9 all checkpoint .pt files
D11 all checkpoint .pt files
D10 step1500/best checkpoint .pt files
D9 aborted-no-fragile-overlap checkpoint .pt files
```

Kept D10 step500/step1000 because Stage4 plan names them as possible D13 mining inputs.

After Stage4/D12 reports were complete, removed failed experimental checkpoint `.pt` files from:

```text
/home/huoju/leask/runs/ii42-m160a-stage-d1-stage4-v1/interpolations
/home/huoju/leask/runs/ii42-m160a-stage-d1-d12-v1/d12
```

Reports, JSON metadata, eval outputs, rankings, summaries, and logs were kept.

Final checked sizes:

```text
stage3-v1: 5.4G
stage4-v1: 2.2G
d12-v1:    1.9G
root FS:   74G available
```

## Stage4 Fine Interpolation

The plan text says `0.020~0.035`, but existing checkpoint metadata confirms `d0_d7_a020/a030/a050` correspond to alpha `0.20/0.30/0.50`. The sweep therefore used:

```text
0.20, 0.22, 0.24, 0.26, 0.28, 0.30, 0.32, 0.35
```

| run | compressible->100 | already_good@100 | SAE R@100 | BM25+SAE MRR@20 | postings |
| --- | ---: | ---: | ---: | ---: | ---: |
| D0 | 0/54 | 32/32 | 0.749485 | 0.654207 | 1129895.1 |
| d0_d7_a020 | 3/54 | 32/32 | 0.755935 | 0.663280 | 1106243.3 |
| d0_d7_a022 | 3/54 | 30/32 | 0.757252 | 0.665348 | 1113691.7 |
| d0_d7_a024 | 3/54 | 29/32 | 0.758022 | 0.665158 | 1109484.0 |
| d0_d7_a026 | 4/54 | 30/32 | 0.758738 | 0.667449 | 1105112.8 |
| d0_d7_a028 | 4/54 | 30/32 | 0.758951 | 0.667368 | 1101194.7 |
| d0_d7_a030 | 4/54 | 30/32 | 0.760399 | 0.667841 | 1097331.4 |
| d0_d7_a032 | 4/54 | 29/32 | 0.760285 | 0.668112 | 1093228.7 |
| d0_d7_a035 | 5/54 | 29/32 | 0.762474 | 0.670831 | 1093025.2 |

Fine interpolation did not hit the planned target:

```text
No point reached 4/54 with already_good >= 31/32.
No point reached 5/54 with already_good >= 30/32.
```

Current best choices remain:

```text
strict safe: d0_d7_a020
tradeoff:    d0_d7_a030
```

## D12 Training

D12 added:

```text
L_pos_retention
L_intruder_no_increase
rank80~150 fragile already_good noharm guard
```

Implementation touched:

```text
scripts/research_sae_stage_d_train.py
scripts/run_ii42_m160a_stage_d1_local.sh
```

D12 command shape:

```text
MODE=d12
RUN_ROOT=/home/huoju/leask/runs/ii42-m160a-stage-d1-d12-v1
SWEEP_VARIANTS=d12
SWEEP_STEPS=500,1000,1500,3000
STAGE3_STEPS=3000
```

D12 final report:

| run | compressible->100 | already_good@100 | SAE R@100 | BM25+SAE MRR@20 | postings |
| --- | ---: | ---: | ---: | ---: | ---: |
| D0 | 0/54 | 32/32 | 0.749485 | 0.654207 | 1129895.1 |
| d12_step500 | 3/54 | 29/32 | 0.747886 | 0.649148 | 1097708.0 |
| d12_step1000 | 2/54 | 26/32 | 0.747598 | 0.642517 | 1091334.2 |
| d12_step1500 | 3/54 | 28/32 | 0.748049 | 0.642290 | 1073563.7 |
| d12_step3000 | 3/54 | 27/32 | 0.749897 | 0.642438 | 1046258.6 |
| d12_best | 3/54 | 27/32 | 0.749897 | 0.642455 | 1046258.6 |

Training-internal eval showed the new intruder loss was active and decreased:

```text
step1:    loss_intruder_no_increase = 0.789552
step500:  loss_intruder_no_increase = 0.100103
step1500: loss_intruder_no_increase = 0.005827
step3000: loss_intruder_no_increase = 0.002033
```

But full-corpus/heldout evaluation failed:

```text
D12 did not beat D0-D7 interpolation.
D12 hurt already_good quickly.
D12 reduced postings but lost BM25+SAE MRR and did not improve Stage-D frontier.
```

## Conclusion

Stage4 confirms the current Pareto frontier is still interpolation, not continued Stage-D training:

```text
strict safe candidate: d0_d7_a020
tradeoff candidate:    d0_d7_a030
best MRR/postings in sweep: d0_d7_a035, but noharm is too low
```

D12's score-level intruder no-increase is not enough. It optimizes the intended loss locally, but does not preserve the heldout already_good set.

Recommended next step:

```text
Run D13 only if it uses actual mined displacing docs / boundary intruders.
Do not continue generic D12-style loss tuning.
If D13 also fails, move to atom relation graph as described in the plan.
```
