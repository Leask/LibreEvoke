# M546 Stage 1 Seed Variance Summary

Scope: broad10, full1024, frozen dense root, monotonic output compiler, no BM25, no qrels, no ranking objective.

## Seed Summary

| Seed | Checkpoint | Gamma | Support Drop | Active Drop | KL Before | KL After | KL Rel Improve | top256/T128 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5478 | step 300 | 1.025745 | 0.000298 | 0.000000 | 0.17811 | 0.15395 | 13.56% | 0.988223 |
| 5479 | step 300 | 1.025148 | 0.000287 | 0.000000 | 0.18689 | 0.16272 | 12.93% | 0.986735 |
| 5480 | step 300 | 1.025983 | 0.000300 | 0.000000 | 0.18309 | 0.15838 | 13.49% | 0.987295 |

## Aggregate

| Metric | Mean | Std | Min | Max |
| --- | ---: | ---: | ---: | ---: |
| gamma | 1.025625 | 0.000351 | 1.025148 | 1.025983 |
| support_drop | 0.000295 | 0.000006 | 0.000287 | 0.000300 |
| active_drop | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| kl_rel_improvement | 13.329683% | 0.282751% | 12.931952% | 13.564328% |
| best_support_cosine | 0.986962 | 0.000416 | 0.986560 | 0.987535 |
| best_active_recall | 0.934075 | 0.001053 | 0.933127 | 0.935544 |
| best_soft_support_kl | 0.158352 | 0.003579 | 0.153954 | 0.162720 |
| top256_recall_teacher_top128 | 0.987418 | 0.000614 | 0.986735 | 0.988223 |

## Per-Task Selected Metrics

| Task | Support Cos Mean | Support Cos Std | Active Recall Mean | Soft KL Mean | top256/T128 Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ArguAna` | 0.993761 | 0.000861 | 0.950277 | 0.08604 | 0.995705 |
| `CQADupstackGamingRetrieval` | 0.996848 | 0.000189 | 0.970932 | 0.06505 | 0.997419 |
| `CQADupstackUnixRetrieval` | 0.982397 | 0.001108 | 0.925608 | 0.25057 | 0.981603 |
| `ClimateFEVERHardNegatives` | 0.986933 | 0.000364 | 0.919596 | 0.16884 | 0.989489 |
| `FEVERHardNegatives` | 0.993921 | 0.000495 | 0.955678 | 0.11372 | 0.995603 |
| `FiQA2018` | 0.989857 | 0.000714 | 0.946109 | 0.13084 | 0.990504 |
| `HotpotQAHardNegatives` | 0.999186 | 0.000102 | 0.980291 | 0.05314 | 0.999957 |
| `SCIDOCS` | 0.993076 | 0.001272 | 0.944862 | 0.09091 | 0.995888 |
| `TRECCOVID` | 0.988007 | 0.000582 | 0.913307 | 0.14185 | 0.993474 |
| `Touche2020Retrieval.v3` | 0.945632 | 0.003407 | 0.834086 | 0.48256 | 0.934535 |

## Interpretation

- All three seeds selected step300 under the same multi-constraint gate.
- Active recall did not drop in any seed.
- Support cosine drop stayed under the declared 0.0005 budget in every seed.
- Soft support KL improved by roughly 12.9-13.6% across seeds.
- This validates the stage 1 teacher-fit compiler enough to proceed to dense-only retrieval verification, still before BM25 or ranking fusion.
