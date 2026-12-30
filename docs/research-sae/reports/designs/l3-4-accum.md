# L3.4p: can shared multi-head accumulation be cheaper without altering a tie?

2026-12-29 UTC. Ann CPU only, generated data. The prior
[load screen](../l3-4-load.zh.md) crossed its prespecified 50% accumulation
share at both 6 and 18 hits per position (including lexical and validation).
Do not change any existing code, weights, exposure, pilot, scorer, endpoint,
or authorization. This measures the cost of future offline *comparisons*,
not the speed of a single production model. The frozen reader stays default.

## Mechanism and veto

The baseline collects and scatters a full 43-wide FP64 working set per
posting list, plus a product temporary. Reuse canonical ascending atom order
and update a contiguous head row directly. Keep original lexical order,
normalization, FP16 rounding, component columns and reductions. No DF cap,
approximation, alternate order or BLAS reduction. Count every hit once.

First try the existing SciPy CSC times dense kernel on selected columns.
Probe a two-key row and all 43 heads: 0.75 plus 1.25 times the successor
of 1 in FP64. Rounding the multiply first gives exactly 2 (ties to even
after the addition). Fusing the two operations instead gives the successor
of 2. Include a rival at 2. A single divergent bit or any changed row
rejects that kernel on this platform. If vetoed or if the timing screen
fails, allow one portable C11 posting loop with contraction and fast math
disabled, bounds checks and explicit binary64 operations. No further search
and no adjustment to gate thresholds. Bind any local helper by digest.
Verify runtime/build identity separately on any future target. No code
distribution or live experiment under this plan.

## Evidence required

- Small, irregular random fixtures with gaps, repeated terms, empty hits,
  ties, short tail, 1 and 43 head endpoints, half extremes, non-dyadic
  weights and the two-key adversary. Reject malformed inputs. Compare
  all raw score bytes, offsets, visit counts, original traced metrics,
  support, ties and judged ranks against the unchanged reader.
- If those pass, use the four existing L3.4m cases (seed 34073), no
  retuning. One tile warmup per method. At 2,303,643 positions first
  verify every score byte and work count in matching blocks outside
  timing. Check the original published ledger hash for each. Measure
  three paired wall times per method with trace and grading, alternating
  first method between pairs and reversing initial order in the next
  case. Include data conversion and validation, exclude fixture setup,
  comparisons, compilation and loading. One numerical thread, serial
  cases, each <= 120 s wall and < 3 GiB RSS; preserve failures.
- Require paired median baseline/candidate wall ratio >= 1.20 at both
  six-hit loads and the high load, >= 0.95 at low. Report each pair and
  local memory, not a general confidence interval. Passing qualifies
  only for a target-host parity check after existing work, not adoption.
  Failure retains the baseline. No training, label lookup, independent
  evidence, new retrieval methods or new quality claims.
