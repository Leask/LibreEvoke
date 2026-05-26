# BM25v Deep Fusion Scheduler Oracle Report

This report asks a deliberately optimistic question: if a perfect
source scheduler already knew when the cheaper vector entry source was
safe, how much vector scoring work could it save while preserving the
`fused_probe` quality target?

The alternate source here is `fused_lexprobe_vector_knn`. Final graph
traversal and rerank remain exact over admitted candidates; this report
only evaluates whether a scheduler can avoid the broad vector probe.

## Inputs

| Label | Queries | Target overlap | Alternate overlap | Target vector work | Alternate vector work |
| --- | ---: | ---: | ---: | ---: | ---: |
| k32_b2048 | 100 | 0.9858 | 0.9368 | 4727 | 3072 |
| k64_b2048 | 100 | 0.9858 | 0.9416 | 4727 | 3072 |
| k32_b3072 | 100 | 0.9858 | 0.9696 | 4727 | 4096 |
| k32_b4096 | 100 | 0.9858 | 0.9817 | 4727 | 5026 |

## Perfect Scheduler Upper Bound

`epsilon` means the cheaper KNN path is allowed when its overlap is
within `epsilon` of the `fused_probe` overlap for that query. `0.00` is
the no-quality-loss upper bound.

| Label | epsilon | Safe queries | Oracle overlap | Oracle vector work | Vector work saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| k32_b2048 | 0.00 | 13.0% | 0.9860 | 4531 | 4.1% |
| k32_b2048 | 0.01 | 27.0% | 0.9846 | 4302 | 9.0% |
| k32_b2048 | 0.02 | 37.0% | 0.9826 | 4123 | 12.8% |
| k32_b2048 | 0.05 | 66.0% | 0.9715 | 3659 | 22.6% |
| k64_b2048 | 0.00 | 19.0% | 0.9859 | 4429 | 6.3% |
| k64_b2048 | 0.01 | 38.0% | 0.9840 | 4103 | 13.2% |
| k64_b2048 | 0.02 | 42.0% | 0.9832 | 4026 | 14.8% |
| k64_b2048 | 0.05 | 65.0% | 0.9746 | 3692 | 21.9% |
| k32_b3072 | 0.00 | 38.0% | 0.9861 | 4533 | 4.1% |
| k32_b3072 | 0.01 | 63.0% | 0.9836 | 4389 | 7.1% |
| k32_b3072 | 0.02 | 79.0% | 0.9804 | 4272 | 9.6% |
| k32_b3072 | 0.05 | 93.0% | 0.9755 | 4159 | 12.0% |
| k32_b4096 | 0.00 | 75.0% | 0.9864 | 4987 | -5.5% |
| k32_b4096 | 0.01 | 88.0% | 0.9851 | 5012 | -6.0% |
| k32_b4096 | 0.02 | 96.0% | 0.9835 | 5022 | -6.2% |
| k32_b4096 | 0.05 | 99.0% | 0.9824 | 5025 | -6.3% |

## Decision

A perfect scheduler over the tested kNN entry sources is not enough to
make deep-fusion graph entry selection a promotion candidate:

- at zero quality loss, the best saving is only about `6%` vector work;
- allowing roughly `0.01` overlap slack raises the best saving to about
  `13%`, but this already accepts measurable ranking loss;
- the higher-quality `4096` kNN budget is more expensive than the broad
  vector probe once hub seed scoring is counted;
- therefore the remaining blocker is not scheduler policy alone. It is
  the lack of a genuinely cheaper vector evidence source or a physical
  layout that avoids broad vector score materialization.

This closes the current fixed-budget ANN/source-scheduler exploration.
Source-Union V0 remains the productization baseline. Further deep
fusion work should require a new physical idea, not more threshold
tuning over the same sources.
